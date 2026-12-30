import torch
from seed_utils import set_seed


def test_seed_reproducibility():
    set_seed(42)
    a = torch.randn(4, 8)
    loss_a = torch.nn.Linear(8, 1)(a).pow(2).mean().item()

    set_seed(42)
    b = torch.randn(4, 8)
    loss_b = torch.nn.Linear(8, 1)(b).pow(2).mean().item()

    assert torch.equal(a, b)
    assert round(loss_a, 5) == round(loss_b, 5)
