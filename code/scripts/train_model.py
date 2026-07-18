"""Train one model on one prospectively generated dataset."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "d"))
sys.path.insert(0, str(ROOT / "g"))
sys.path.insert(0, str(ROOT / "src"))
import torch  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402
from gpd.models import build_model  # noqa: E402


def relative_l2(prediction, target):
    numerator = torch.linalg.vector_norm((prediction - target).flatten(1), dim=1)
    denominator = torch.linalg.vector_norm(target.flatten(1), dim=1).clamp_min(1e-12)
    return (numerator / denominator).mean()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", choices=["unet", "fno", "deeponet", "ffno", "mgno"],
                        required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--modes", type=int, default=10)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--min-epochs", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    blob = np.load(args.data)
    x = torch.from_numpy(blob["input"]).float()
    y = torch.from_numpy(blob["target"]).float()
    n_val = max(1, round(0.2 * len(x)))
    generator = torch.Generator().manual_seed(args.seed)
    order = torch.randperm(len(x), generator=generator)
    val_idx, train_idx = order[:n_val], order[n_val:]
    train_loader = DataLoader(TensorDataset(x[train_idx], y[train_idx]),
                              batch_size=args.batch_size, shuffle=True, generator=generator)
    model = build_model(args.model, tuple(x.shape[1:]), args.width, args.modes,
                        out_channels=y.shape[1]).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    started = time.time()
    history = []
    best_val = float("inf")
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(args.device), yb.to(args.device)
            loss = torch.mean((model(xb) - yb) ** 2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            val_l2 = float(relative_l2(model(x[val_idx].to(args.device)),
                                       y[val_idx].to(args.device)).cpu())
        history.append({"epoch": epoch, "train_mse": float(np.mean(losses)),
                        "val_relative_l2": val_l2})
        if val_l2 < best_val:
            best_val = val_l2
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epoch == 1 or epoch == args.epochs or epoch % 10 == 0:
            print(json.dumps(history[-1]))
        if epoch >= args.min_epochs and epochs_without_improvement >= args.patience:
            print(json.dumps({"early_stop_epoch": epoch, "best_epoch": best_epoch,
                              "best_val_relative_l2": best_val}))
            break

    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output.with_suffix(".pt")
    if best_state is None:
        raise RuntimeError("training produced no validation result")
    model.load_state_dict(best_state)
    torch.save({"model_state": best_state, "input_shape": tuple(x.shape[1:]),
                "out_channels": int(y.shape[1]),
                "model": args.model, "width": args.width, "modes": args.modes,
                "seed": args.seed, "best_epoch": best_epoch,
                "best_val_relative_l2": best_val,
                "learning_rate": args.learning_rate,
                "batch_size": args.batch_size,
                "max_epochs": args.epochs,
                "patience": args.patience,
                "data": str(args.data)}, checkpoint)
    result = {
        "data": str(args.data), "model": args.model, "seed": args.seed,
        "device": args.device, "parameters": sum(p.numel() for p in model.parameters()),
        "torch_version": torch.__version__, "cuda_runtime": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else None,
        "elapsed_seconds": time.time() - started, "history": history,
        "final_val_relative_l2": history[-1]["val_relative_l2"],
        "best_val_relative_l2": best_val, "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "validation_indices": val_idx.tolist(),
        "checkpoint": str(checkpoint),
    }
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("model", "parameters", "best_val_relative_l2",
                                             "best_epoch", "epochs_completed",
                                             "elapsed_seconds", "checkpoint")}, indent=2))


if __name__ == "__main__":
    main()
