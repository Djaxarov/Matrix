from __future__ import annotations

import torch
import torch.nn as nn
import pytest

from seed_utils import set_seed
from EI_block import EIBlock, EIBlockTemporal, ei_sparsity_loss


def _make_ei(hard_gate: bool = False, **kwargs) -> EIBlock:
    return EIBlock(in_features=4, out_features=3, hard_gate=hard_gate, **kwargs)


def test_reproducibility():
    set_seed(42)
    m1 = _make_ei()
    x = torch.randn(2, 4)
    y1 = m1(x)
    set_seed(42)
    m2 = _make_ei()
    y2 = m2(x)
    assert torch.allclose(y1, y2)


def test_output_non_negative():
    m = _make_ei()
    x = torch.randn(8, 4)
    y = m(x)
    assert (y >= 0).all()


def test_gradients_reach_Wi_and_bi():
    m = _make_ei()
    with torch.no_grad():
        m.W_e.bias.fill_(1.0)
    x = torch.randn(4, 4, requires_grad=True)
    y = m(x)
    loss = y.sum()
    loss.backward()
    assert m.W_i.weight.grad is not None and m.W_i.weight.grad.abs().sum() > 0
    assert m.W_i.bias.grad is not None and m.W_i.bias.grad.abs().sum() > 0


def test_hard_gate_binary_mask():
    m = _make_ei(hard_gate=True, threshold=0.5)
    x = torch.randn(16, 4)
    y, e, i_eff = m.forward_with_internals(x)
    gate = 1.0 - i_eff
    is_zero = (gate == 0.0)
    is_one = (gate == 1.0)
    assert (is_zero | is_one).all()


def test_hard_gate_gradients_still_flow():
    m = _make_ei(hard_gate=True, threshold=0.5)
    with torch.no_grad():
        m.W_e.bias.fill_(1.0)
    x = torch.randn(4, 4, requires_grad=True)
    y = m(x)
    loss = y.sum()
    loss.backward()
    assert m.W_i.weight.grad is not None and m.W_i.weight.grad.abs().sum() > 0
    assert m.W_i.bias.grad is not None and m.W_i.bias.grad.abs().sum() > 0


def test_temporal_lambda0_matches_static():
    set_seed(7)
    static = EIBlock(in_features=5, out_features=4, hard_gate=False)
    temporal = EIBlockTemporal(
        in_features=5, out_features=4, hard_gate=False, lambda_=0.0
    )
    temporal.block.load_state_dict(static.state_dict())
    x = torch.randn(3, 6, 5)
    y_static = torch.stack([static(x[:, t]) for t in range(6)], dim=1)
    y_temp = temporal(x)
    assert torch.allclose(y_static, y_temp, atol=1e-6)


def test_impulse_and_silence_tail():
    model = EIBlockTemporal(
        in_features=1, out_features=1, hard_gate=False, lambda_=0.7,
    )
    with torch.no_grad():
        model.block.W_e.weight.zero_()
        model.block.W_e.bias.fill_(1.0)
        model.block.W_i.weight.fill_(20.0)
        model.block.W_i.bias.fill_(-10.0)
    T = 10
    x = torch.zeros(1, T, 1)
    x[0, 2, 0] = 1.0
    y = model(x).squeeze()
    assert y[0].item() > 0.9
    assert y[1].item() > 0.9
    assert abs(y[2].item()) < 1e-5
    assert y[3].item() < 0.35
    assert y[4].item() < 0.55
    assert y[9].item() > y[5].item()


def test_impulse_silence_tail_normalized():
    test_impulse_and_silence_tail()


def test_sparsity_loss_zero_alphas():
    e = torch.randn(4, 3).abs()
    i = torch.rand(4, 3)
    loss = ei_sparsity_loss(e, i, alpha_e=0.0, alpha_i=0.0)
    assert loss.item() == 0.0


def test_sparsity_loss_positive():
    e = torch.ones(4, 3)
    i = torch.ones(4, 3) * 0.5
    loss = ei_sparsity_loss(e, i, alpha_e=0.1, alpha_i=0.2)
    expected = 0.1 * 1.0 + 0.2 * 0.5
    assert abs(loss.item() - expected) < 1e-6


def test_temporal_hard_gate_binary():
    model = EIBlockTemporal(
        in_features=3, out_features=2, hard_gate=True, lambda_=0.3
    )
    x = torch.randn(2, 5, 3)
    y = model(x)
    assert y.shape == (2, 5, 2)
    assert (y >= 0).all()