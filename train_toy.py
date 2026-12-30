import torch
from seed_utils import set_seed


def main() -> None:
    set_seed(42)
    x = torch.randn(4, 8)
    layer = torch.nn.Linear(8, 1)
    loss = layer(x).pow(2).mean().item()
    print(f"loss={loss:.6f}")


if __name__ == "__main__":
    main()
