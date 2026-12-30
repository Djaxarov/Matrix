from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from seed_utils import set_seed
from EI_block import EIBlock, EIBlockTemporal, ei_sparsity_loss

ARTIFACTS = Path(__file__).parent
ARTIFACTS.mkdir(exist_ok=True)


def generate_stop_crane(
    n_samples: int = 2000,
    T: int = 20,
    K: int = 2,
    in_dim: int = 4,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = np.random.RandomState(seed)
    signal_dim = in_dim - 1
    X = rng.randn(n_samples, T, in_dim).astype(np.float32) * 0.5
    veto = (rng.rand(n_samples, T) < 0.08).astype(np.float32)
    X[:, :, -1] = veto
    Y = X[:, :, :signal_dim].copy()
    silence = np.zeros((n_samples, T), dtype=np.float32)
    for n in range(n_samples):
        for t in range(T):
            if veto[n, t] > 0.5:
                for k in range(K + 1):
                    if t + k < T:
                        Y[n, t + k, :] = 0.0
                        silence[n, t + k] = 1.0
    return (
        torch.from_numpy(X),
        torch.from_numpy(Y),
        torch.from_numpy(silence),
    )


class LinearReLU(nn.Module):
    def __init__(self, in_f, out_f):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_f, out_f), nn.ReLU())

    def forward(self, x):
        B, T, F = x.shape
        return self.net(x.reshape(B * T, F)).reshape(B, T, -1)


class StaticEI(nn.Module):
    def __init__(self, in_f, out_f, hard_gate=False):
        super().__init__()
        self.block = EIBlock(in_f, out_f, hard_gate=hard_gate)

    def forward(self, x):
        B, T, F = x.shape
        return self.block(x.reshape(B * T, F)).reshape(B, T, -1)


class TemporalEI(nn.Module):
    def __init__(self, in_f, out_f, hard_gate=True, learnable_lambda=True):
        super().__init__()
        self.block = EIBlockTemporal(
            in_f, out_f,
            hard_gate=hard_gate,
            learnable_lambda=learnable_lambda,
            lambda_=0.5,
        )

    def forward(self, x):
        return self.block(x)

    @property
    def lambda_value(self):
        return self.block.lambda_value.item()


def train_one(
    model: nn.Module,
    train_loader: DataLoader,
    val_X: torch.Tensor,
    val_Y: torch.Tensor,
    val_silence: torch.Tensor,
    epochs: int = 30,
    lr: float = 1e-3,
    alpha_e: float = 0.0,
    alpha_i: float = 0.0,
    device: str = "cpu",
) -> Dict:
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for ep in range(epochs):
        model.train()
        total_loss = 0.0
        for xb, yb, _ in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = F.mse_loss(pred, yb)
            if alpha_e > 0 or alpha_i > 0:
                loss = loss + alpha_e * pred.abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item() * xb.size(0)
        model.eval()
        with torch.no_grad():
            pred = model(val_X.to(device)).cpu()
            mse = F.mse_loss(pred, val_Y).item()
            sil = val_silence.bool()
            err_silence = F.mse_loss(pred[sil], val_Y[sil]).item() if sil.any() else 0.0
            err_outside = F.mse_loss(pred[~sil], val_Y[~sil]).item() if (~sil).any() else 0.0
            zero_frac = (pred.abs() < 1e-6).float().mean().item()
        history.append({
            "epoch": ep,
            "train_loss": total_loss / len(train_loader.dataset),
            "val_mse": mse,
            "err_silence": err_silence,
            "err_outside": err_outside,
            "zero_frac": zero_frac,
        })
    last = history[-1]
    result = {
        "val_mse": last["val_mse"],
        "err_silence": last["err_silence"],
        "err_outside": last["err_outside"],
        "zero_frac": last["zero_frac"],
        "history": history,
    }
    if hasattr(model, "lambda_value"):
        result["lambda"] = model.lambda_value
    return result


def run_comparison(seed: int = 42, epochs: int = 25) -> Dict:
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    X, Y, silence = generate_stop_crane(n_samples=2000, T=20, K=2, in_dim=5, seed=seed)
    n_train = int(0.8 * len(X))
    train_X, val_X = X[:n_train], X[n_train:]
    train_Y, val_Y = Y[:n_train], Y[n_train:]
    train_sil, val_sil = silence[:n_train], silence[n_train:]
    train_ds = TensorDataset(train_X, train_Y, train_sil)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    in_f = X.shape[-1]
    out_f = Y.shape[-1]
    configs = {
        "Linear+ReLU": LinearReLU(in_f, out_f),
        "EIBlock (soft, no memory)": StaticEI(in_f, out_f, hard_gate=False),
        "EIBlockTemporal (hard_gate, learnable λ)": TemporalEI(
            in_f, out_f, hard_gate=True, learnable_lambda=True
        ),
    }
    results = {}
    for name, model in configs.items():
        print(f"\n=== Training: {name} ===")
        set_seed(seed)
        if name.startswith("Linear"):
            model = LinearReLU(in_f, out_f)
        elif "Temporal" in name:
            model = TemporalEI(in_f, out_f, hard_gate=True, learnable_lambda=True)
        else:
            model = StaticEI(in_f, out_f, hard_gate=False)
        res = train_one(
            model, train_loader, val_X, val_Y, val_sil,
            epochs=epochs, lr=1e-3, device=device,
        )
        results[name] = res
        print(f"  val_mse       = {res['val_mse']:.6f}")
        print(f"  err_silence   = {res['err_silence']:.6f}")
        print(f"  err_outside   = {res['err_outside']:.6f}")
        print(f"  zero_frac     = {res['zero_frac']*100:.1f}%")
        if "lambda" in res:
            print(f"  learned λ     = {res['lambda']:.4f}")
    return results


def make_report(results: Dict, build001_path: Path | None = None) -> Dict:
    report = {
        "build": "pre-alpha-002",
        "results": {},
        "criteria": {},
        "status": "UNKNOWN",
    }
    for name, res in results.items():
        report["results"][name] = {
            "val_mse": res["val_mse"],
            "err_silence": res["err_silence"],
            "err_outside": res["err_outside"],
            "zero_frac": res["zero_frac"],
        }
        if "lambda" in res:
            report["results"][name]["lambda"] = res["lambda"]
    temporal = results.get("EIBlockTemporal (hard_gate, learnable λ)", {})
    static = results.get("EIBlock (soft, no memory)", {})
    linear = results.get("Linear+ReLU", {})
    better_than_static = temporal.get("err_silence", 1e9) < static.get("err_silence", 0)
    better_than_linear = temporal.get("err_silence", 1e9) < linear.get("err_silence", 0)
    criterion_beat = better_than_static and better_than_linear
    zero_ok = temporal.get("zero_frac", 0.0) >= 0.25
    outside_ok = temporal.get("err_outside", 1e9) <= linear.get("err_outside", 0) * 1.5 + 1e-4
    report["criteria"] = {
        "temporal_beats_static_and_linear_on_silence": criterion_beat,
        "zero_frac_ge_25pct": zero_ok,
        "no_quality_collapse_outside_silence": outside_ok,
    }
    all_pass = all(report["criteria"].values())
    report["status"] = "PASS" if all_pass else "FAIL"
    if build001_path and build001_path.exists():
        with open(build001_path) as f:
            old = json.load(f)
        report["diff_vs_build_001"] = {
            "note": "Сравнение ключевых метрик Temporal vs то, что было в 001",
            "old_status": old.get("status"),
        }
    return report


def main():
    print("=" * 60)
    print("Pre-alpha build 002 — comparative run (PA-013 / PA-014)")
    print("=" * 60)
    results = run_comparison(seed=42, epochs=30)
    build001 = ARTIFACTS / "build_001_report.json"
    report = make_report(results, build001_path=build001 if build001.exists() else None)
    out_path = ARTIFACTS / "build_002_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("\n" + "=" * 60)
    print(f"Report saved to {out_path}")
    print(f"STATUS: {report['status']}")
    for k, v in report["criteria"].items():
        print(f"  {'✓' if v else '✗'} {k}")
    print("=" * 60)
    return report


if __name__ == "__main__":
    main()