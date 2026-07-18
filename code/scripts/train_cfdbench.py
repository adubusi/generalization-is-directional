"""Train one baseline on an explicit, case-separated CFDBench split."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "d"))
sys.path.insert(0, str(ROOT / "g"))
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402
from gpd.models import build_model  # noqa: E402


def relative_l2_per_sample(prediction, target):
    numerator = torch.linalg.vector_norm((prediction - target).flatten(1), dim=1)
    denominator = torch.linalg.vector_norm(target.flatten(1), dim=1).clamp_min(1e-12)
    return numerator / denominator


def evaluate(model, x, y, batch_size, device):
    errors = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            xb = x[start:start + batch_size].to(device)
            yb = y[start:start + batch_size].to(device)
            errors.append(relative_l2_per_sample(model(xb), yb).cpu())
    return float(torch.cat(errors).mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--model", choices=["unet", "fno", "deeponet", "ffno", "mgno"],
                        required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--min-epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--modes", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)

    train_blob = np.load(args.train)
    dev_blob = np.load(args.dev)
    train_x = torch.from_numpy(train_blob["input"]).float()
    train_y = torch.from_numpy(train_blob["target"]).float()
    dev_x = torch.from_numpy(dev_blob["input"]).float()
    dev_y = torch.from_numpy(dev_blob["target"]).float()
    if train_x.shape[1:] != dev_x.shape[1:] or train_y.shape[1:] != dev_y.shape[1:]:
        raise ValueError("train and development tensor shapes do not match")

    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        TensorDataset(train_x, train_y), batch_size=args.batch_size,
        shuffle=True, generator=generator, pin_memory=args.device.startswith("cuda"),
    )
    model = build_model(
        args.model, tuple(train_x.shape[1:]), args.width, args.modes,
        out_channels=train_y.shape[1],
    ).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best_val, best_epoch, best_state = float("inf"), 0, None
    epochs_without_improvement = 0
    history = []
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for xb, yb in loader:
            xb = xb.to(args.device, non_blocking=True)
            yb = yb.to(args.device, non_blocking=True)
            prediction = model(xb)
            loss = torch.mean((prediction - yb) ** 2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        scheduler.step()
        dev_l2 = evaluate(model, dev_x, dev_y, args.batch_size, args.device)
        row = {"epoch": epoch, "train_mse": float(np.mean(losses)),
               "dev_relative_l2": dev_l2,
               "learning_rate": optimizer.param_groups[0]["lr"]}
        history.append(row)
        if dev_l2 < best_val:
            best_val, best_epoch = dev_l2, epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(json.dumps(row), flush=True)
        if epoch >= args.min_epochs and epochs_without_improvement >= args.patience:
            break

    if best_state is None:
        raise RuntimeError("training produced no retained state")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output.with_suffix(".pt")
    torch.save({
        "model_state": best_state,
        "model": args.model,
        "input_shape": tuple(train_x.shape[1:]),
        "out_channels": int(train_y.shape[1]),
        "width": args.width,
        "modes": args.modes,
        "seed": args.seed,
        "train": str(args.train),
        "dev": str(args.dev),
        "best_epoch": best_epoch,
        "best_dev_relative_l2": best_val,
    }, checkpoint_path)
    result = {
        "model": args.model,
        "seed": args.seed,
        "device": args.device,
        "gpu_name": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else None,
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "parameters": sum(p.numel() for p in model.parameters()),
        "best_epoch": best_epoch,
        "best_dev_relative_l2": best_val,
        "epochs_completed": len(history),
        "elapsed_seconds": time.time() - started,
        "checkpoint": str(checkpoint_path),
        "history": history,
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: result[key] for key in (
        "model", "seed", "parameters", "best_epoch", "best_dev_relative_l2",
        "epochs_completed", "elapsed_seconds", "checkpoint",
    )}, indent=2))


if __name__ == "__main__":
    main()
