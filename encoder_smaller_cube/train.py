#!/usr/bin/env python3
"""Train the 81 -> latent small-cube autoencoder on build_dataset.py outputs.

Optimiser, learning rate, batch size and loss match the v1 production encoder
(Adam, 1e-4, 4096, MSE + 5e-5 * mean(z^2)). Writes to a new output directory:

- ``best.pt``           state dict + config of the best-validation epoch
- ``best_scripted.pt``  TorchScript of the same weights (trusted use only)
- ``history.csv``       per-epoch train/val loss and elapsed seconds
- ``summary.json``      best epoch, validation RMSE (all 81 values and centre
                        point), parameter count, compression ratio, wall time

Example:

    python encoder_smaller_cube/train.py \
        --data-dir /Users/kkreth/PycharmProjects/data/encoder_smaller_cube \
        --output-dir encoder_smaller_cube/runs/latent10_seed42 --device auto
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from encoder_smaller_cube.cube_columns import CENTER_INDEX, INPUT_DIM, LATENT_DIM, SMALL_CUBE_COLUMNS  # noqa: E402
from encoder_smaller_cube.console import BOLD, CYAN, GREEN, MAGENTA, YELLOW, get_logger, paint  # noqa: E402
from encoder_smaller_cube.models import SmallCubeAttentionSE  # noqa: E402

log = get_logger("encoder_smaller_cube.train")


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_split(path, limit=None):
    with np.load(path, allow_pickle=False) as f:
        if tuple(f["columns"].tolist()) != SMALL_CUBE_COLUMNS:
            raise ValueError(f"{path}: column order differs from SMALL_CUBE_COLUMNS")
        cubes = f["cubes"][:limit].astype(np.float32)
    if cubes.ndim != 2 or cubes.shape[1] != INPUT_DIM or not np.isfinite(cubes).all() or len(cubes) == 0:
        raise ValueError(f"{path}: expected finite non-empty (N, {INPUT_DIM}) cubes")
    return torch.from_numpy(cubes)


@torch.no_grad()
def evaluate(model, loader, device, progress=False):
    model.eval()
    sq = centre_sq = loss_sum = 0.0
    n = 0
    for (x,) in tqdm(loader, desc="  validate", leave=False, dynamic_ncols=True, disable=not progress):
        x = x.to(device)
        recon, z = model(x)
        loss_sum += model.loss_function(recon, x, z)[0].item() * len(x)
        err = (recon - x) ** 2
        sq += err.sum().item()
        centre_sq += err[:, CENTER_INDEX:CENTER_INDEX + 3].sum().item()
        n += len(x)
    return {"loss": loss_sum / n, "rmse": (sq / (n * INPUT_DIM)) ** 0.5, "centre_rmse": (centre_sq / (n * 3)) ** 0.5}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True, help="Contains train_small_cube.npz and val_small_cube.npz")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--latent-dim", type=int, default=LATENT_DIM)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--patience", type=int, default=50, help="Stop after this many epochs without val improvement (0 = off)")
    p.add_argument("--limit", type=int, help="Use only the first N rows of each split (smoke tests)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    p.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars")
    a = p.parse_args(argv)
    if min(a.latent_dim, a.epochs, a.batch_size) < 1 or a.lr <= 0 or a.patience < 0:
        raise ValueError("latent-dim, epochs and batch-size must be positive; lr > 0; patience >= 0")
    if a.output_dir.exists() and any(a.output_dir.iterdir()):
        raise FileExistsError(f"{a.output_dir} is not empty; choose a new --output-dir")
    torch.manual_seed(a.seed)
    device = pick_device(a.device)
    train_x = load_split(a.data_dir / "train_small_cube.npz", a.limit)
    val_x = load_split(a.data_dir / "val_small_cube.npz", a.limit)
    g = torch.Generator().manual_seed(a.seed)
    train_loader = DataLoader(TensorDataset(train_x), batch_size=a.batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(TensorDataset(val_x), batch_size=a.batch_size)
    model = SmallCubeAttentionSE(INPUT_DIM, a.latent_dim, a.dropout).to(device)
    progress = not a.no_progress
    n_params = sum(p.numel() for p in model.parameters())
    log.info(paint("Small-cube encoder training", BOLD, MAGENTA))
    log.info(f"device {paint(device, BOLD)} | train {len(train_x):,} | val {len(val_x):,} | "
             f"{INPUT_DIM} -> {a.latent_dim} ({INPUT_DIM / a.latent_dim:.1f}x) | {n_params:,} params")
    log.info(f"epochs {a.epochs} | batch {a.batch_size} | lr {a.lr:g} | patience {a.patience or 'off'} | output {a.output_dir}")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    config = {"input_dim": INPUT_DIM, "latent_dim": a.latent_dim, "dropout_rate": a.dropout}
    best, best_epoch, history, start = float("inf"), 0, [], time.perf_counter()
    epochs = tqdm(range(1, a.epochs + 1), desc=paint("Epochs", BOLD), unit="epoch", dynamic_ncols=True, disable=not progress)
    for epoch in epochs:
        model.train()
        total = 0.0
        batches = tqdm(train_loader, desc=f"  epoch {epoch}", unit="batch", leave=False, dynamic_ncols=True, disable=not progress)
        for (x,) in batches:
            x = x.to(device)
            recon, z = model(x)
            loss = model.loss_function(recon, x, z)[0]
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
            batches.set_postfix(loss=f"{loss.item():.3e}")
        val = evaluate(model, val_loader, device, progress)
        row = {"epoch": epoch, "train_loss": total / len(train_x), "val_loss": val["loss"], "val_rmse": val["rmse"],
               "val_centre_rmse": val["centre_rmse"], "elapsed_s": time.perf_counter() - start}
        history.append(row)
        if val["loss"] < best:
            best, best_epoch = val["loss"], epoch
            torch.save({"model_state_dict": model.state_dict(), "config": config, "epoch": epoch}, a.output_dir / "best.pt")
        improved = best_epoch == epoch
        epochs.set_postfix(val=f"{val['loss']:.3e}", best=f"{best:.3e}@{best_epoch}")
        val_txt = paint(format(val["loss"], ".3e"), GREEN if improved else YELLOW)
        centre_txt = paint(format(val["centre_rmse"], ".3e"), CYAN)
        log.info(f"epoch {epoch:4d} | train {row['train_loss']:.3e} | val {val_txt}"
                 f" | rmse {val['rmse']:.3e} | centre {centre_txt}"
                 + (paint("  * new best", BOLD, GREEN) if improved else f"  (best {best_epoch}, {epoch - best_epoch} since)"))
        if a.patience and epoch - best_epoch >= a.patience:
            log.warning(f"Early stop: no improvement for {a.patience} epochs")
            break
    epochs.close()
    wall = time.perf_counter() - start
    with open(a.output_dir / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    model.load_state_dict(torch.load(a.output_dir / "best.pt", map_location=device)["model_state_dict"])
    final = evaluate(model, val_loader, device, progress)
    model.cpu().eval()
    torch.jit.script(model).save(str(a.output_dir / "best_scripted.pt"))
    summary = {"best_epoch": best_epoch, "epochs_run": len(history), "wall_time_s": wall, "device": str(device),
               "train_rows": len(train_x), "val_rows": len(val_x), **config,
               "compression_ratio": INPUT_DIM / a.latent_dim,
               "parameters": n_params,
               "val_loss": final["loss"], "val_rmse_scaled": final["rmse"], "val_centre_rmse_scaled": final["centre_rmse"],
               "units": "RMSE is in the scaled velocity units stored in the cube files (not m/s).",
               "args": {k: str(v) for k, v in vars(a).items()}}
    (a.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    rmse_txt = paint(format(final["rmse"], ".3e"), BOLD, GREEN)
    centre_txt = paint(format(final["centre_rmse"], ".3e"), BOLD, GREEN)
    log.info(paint("Done", BOLD, GREEN) + f" in {wall / 60:.1f} min | best epoch {best_epoch} | "
             f"val RMSE {rmse_txt} | centre RMSE {centre_txt} (scaled units)")
    log.info(f"wrote {a.output_dir / 'best.pt'}, best_scripted.pt, history.csv, summary.json")


if __name__ == "__main__":
    main()
