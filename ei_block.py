from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class EIBlock(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        hard_gate: bool = False,
        threshold: float = 0.5,
        bias: bool = True,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.hard_gate = hard_gate
        self.threshold = threshold
        self.W_e = nn.Linear(in_features, out_features, bias=bias)
        self.W_i = nn.Linear(in_features, out_features, bias=bias)
        self.b_i = self.W_i.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = F.relu(self.W_e(x))
        i = torch.sigmoid(self.W_i(x))
        if self.hard_gate:
            i_hard = (i >= self.threshold).float()
            i_eff = i + (i_hard - i).detach()
        else:
            i_eff = i
        y = e * (1.0 - i_eff)
        return y

    def forward_with_internals(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e = F.relu(self.W_e(x))
        i = torch.sigmoid(self.W_i(x))
        if self.hard_gate:
            i_hard = (i >= self.threshold).float()
            i_eff = i + (i_hard - i).detach()
        else:
            i_eff = i
        y = e * (1.0 - i_eff)
        return y, e, i_eff


class EIBlockTemporal(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        hard_gate: bool = False,
        threshold: float = 0.5,
        lambda_: float = 0.0,
        learnable_lambda: bool = False,
        bias: bool = True,
    ):
        super().__init__()
        self.block = EIBlock(
            in_features=in_features,
            out_features=out_features,
            hard_gate=hard_gate,
            threshold=threshold,
            bias=bias,
        )
        self.out_features = out_features
        self.learnable_lambda = learnable_lambda
        if learnable_lambda:
            self.raw_lambda = nn.Parameter(torch.tensor(0.0))
        else:
            self.register_buffer("lambda_fixed", torch.tensor(float(lambda_)))

    @property
    def lambda_value(self) -> torch.Tensor:
        if self.learnable_lambda:
            return torch.sigmoid(self.raw_lambda)
        return self.lambda_fixed

    def forward(
        self,
        x: torch.Tensor,
        return_r: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        B, T, _ = x.shape
        device = x.device
        dtype = x.dtype
        ys = []
        rs = []
        r = torch.zeros(B, self.out_features, device=device, dtype=dtype)
        lam = self.lambda_value
        for t in range(T):
            xt = x[:, t, :]
            e = F.relu(self.block.W_e(xt))
            i = torch.sigmoid(self.block.W_i(xt))
            if self.block.hard_gate:
                i_hard = (i >= self.block.threshold).float()
                i_eff = i + (i_hard - i).detach()
            else:
                i_eff = i
            r = torch.clamp(lam * r + i_eff, 0.0, 1.0)
            y = e * (1.0 - r)
            ys.append(y)
            rs.append(r)
        y_seq = torch.stack(ys, dim=1)
        if return_r:
            r_seq = torch.stack(rs, dim=1)
            return y_seq, r_seq
        return y_seq

    def forward_step(
        self,
        x_t: torch.Tensor,
        r_prev: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if r_prev is None:
            r_prev = torch.zeros(
                x_t.size(0), self.out_features, device=x_t.device, dtype=x_t.dtype
            )
        e = F.relu(self.block.W_e(x_t))
        i = torch.sigmoid(self.block.W_i(x_t))
        if self.block.hard_gate:
            i_hard = (i >= self.block.threshold).float()
            i_eff = i + (i_hard - i).detach()
        else:
            i_eff = i
        r = torch.clamp(self.lambda_value * r_prev + i_eff, 0.0, 1.0)
        y = e * (1.0 - r)
        return y, r


def ei_sparsity_loss(
    e: torch.Tensor,
    i: torch.Tensor,
    alpha_e: float = 0.0,
    alpha_i: float = 0.0,
) -> torch.Tensor:
    loss = e.new_zeros(())
    if alpha_e != 0.0:
        loss = loss + alpha_e * e.mean()
    if alpha_i != 0.0:
        loss = loss + alpha_i * i.mean()
    return loss