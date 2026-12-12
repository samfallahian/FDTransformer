#!/usr/bin/env python3
"""Train the 81 -> latent small-cube autoencoder on build_dataset.py outputs.

Defaults match the v1 production encoder (Adam, lr 1e-4, batch 4096, dropout 0.2,
MSE + 5e-5 * mean(z^2), constant LR). ``--init-from`` warm-starts from an earlier
``best.pt`` (weights only; optimiser state starts fresh). A rainbow banner states
whether the run is a warm start or from scratch.

Both splits are loaded onto the device once and shuffled there; losses are
accumulated on the device and read back once per epoch (no per-batch sync).

Errors are reported with the project's existing definitions (see ``metrics.py``):
global_centroid_l2, mean_centroid_l2, component_rmse, component_mae, in m/s, at
the cube centre and over all 27 inner points, plus scaled-unit RMSE over all 81
values. Outputs (new directory only):

- ``best.pt``           state dict + config of the best-validation-loss epoch
- ``best_scripted.pt``  TorchScript of the same weights (trusted use only)
- ``history.csv``       per-epoch losses, LR, centre metrics (m/s), elapsed time
- ``summary.json``      final train/validation metrics, warm-start provenance, cost

Example (warm start with the tuned settings):

    python encoder_smaller_cube/train.py \
        --data-dir /Users/kkreth/PycharmProjects/data/encoder_smaller_cube \
        --output-dir encoder_smaller_cube/runs/latent10_seed42_ft1 \
        --init-from encoder_smaller_cube/runs/latent10_seed42/best.pt \
        --lr 1e-3 --scheduler cosine --warmup-epochs 5 --batch-size 1024 \
        --dropout 0 --epochs 400 --patience 0 --device mps
"""
import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from encoder_smaller_cube.console import BOLD, CYAN, GREEN, MAGENTA, YELLOW, get_logger, paint, rainbow  # noqa: E402
from encoder_smaller_cube.cube_columns import CENTER_INDEX, INPUT_DIM, LATENT_DIM, SMALL_CUBE_COLUMNS  # noqa: E402
from encoder_smaller_cube.metrics import METRIC_KEYS, centre_metrics, fmt, point_metrics  # noqa: E402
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
    return cubes


@torch.no_grad()
def reconstruct(model, x, batch_size):
    """Return (mean loss, reconstruction as numpy) for device tensor x; one host sync."""
    model.eval()
    loss_sum = torch.zeros((), device=x.device)
    parts = []
    for i in range(0, len(x), batch_size):
        xb = x[i:i + batch_size]
        recon, z = model(xb)
        loss_sum += model.loss_function(recon, xb, z)[0] * len(xb)
        parts.append(recon)
    return (loss_sum / len(x)).item(), torch.cat(parts).cpu().numpy()


def full_metrics(truth, recon, loss):
    return {"loss": loss,
            "rmse_scaled_all_81": float(np.sqrt(np.mean((recon.astype(np.float64) - truth) ** 2))),
            "centre_m_per_s": centre_metrics(recon, truth, CENTER_INDEX),
            "inner_27_points_m_per_s": point_metrics(recon, truth)}


def lr_factor(epoch, args):
    """Multiplier on --lr for a 1-based epoch."""
    if args.warmup_epochs and epoch <= args.warmup_epochs:
        return epoch / args.warmup_epochs
    if args.scheduler == "cosine":
        span = max(1, args.epochs - args.warmup_epochs - 1)
        t = min(1.0, (epoch - args.warmup_epochs - 1) / span)  # 0 after warm-up, 1 on the last epoch
        floor = args.min_lr / args.lr
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t))
    return 1.0


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True, help="Contains train_small_cube.npz and val_small_cube.npz")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--init-from", type=Path, help="Warm-start weights from an earlier best.pt")
    p.add_argument("--latent-dim", type=int, help=f"Default {LATENT_DIM}, or the --init-from checkpoint's value")
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--scheduler", choices=("none", "cosine", "plateau"), default="none",
                   help="none = constant LR (v1); cosine = decay to --min-lr; plateau = halve after 15 flat epochs")
    p.add_argument("--warmup-epochs", type=int, default=0, help="Linear LR warm-up epochs (none/cosine)")
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--patience", type=int, default=50, help="Stop after this many epochs without val improvement (0 = off)")
    p.add_argument("--limit", type=int, help="Use only the first N rows of each split (smoke tests)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    p.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars")
    a = p.parse_args(argv)
    if min(a.epochs, a.batch_size) < 1 or a.lr <= 0 or a.patience < 0 or a.warmup_epochs < 0 \
            or not 0 <= a.dropout < 1 or not 0 < a.min_lr <= a.lr or (a.latent_dim is not None and a.latent_dim < 1):
        raise ValueError("Invalid hyperparameters (epochs/batch/latent > 0, lr >= min-lr > 0, 0 <= dropout < 1)")
    if a.output_dir.exists() and any(a.output_dir.iterdir()):
        raise FileExistsError(f"{a.output_dir} is not empty; choose a new --output-dir")

    init = None
    if a.init_from is not None:
        if not a.init_from.is_file():
            raise FileNotFoundError(a.init_from)
        init = torch.load(a.init_from, map_location="cpu", weights_only=True)  # trusted checkpoints only
        cfg = init["config"]
        if cfg["input_dim"] != INPUT_DIM:
            raise ValueError(f"Checkpoint input_dim {cfg['input_dim']} != {INPUT_DIM}")
        if a.latent_dim is not None and a.latent_dim != cfg["latent_dim"]:
            raise ValueError(f"--latent-dim {a.latent_dim} conflicts with checkpoint latent_dim {cfg['latent_dim']}")
        a.latent_dim = cfg["latent_dim"]
    a.latent_dim = a.latent_dim or LATENT_DIM

    torch.manual_seed(a.seed)
    device = pick_device(a.device)
    train_np = load_split(a.data_dir / "train_small_cube.npz", a.limit)
    val_np = load_split(a.data_dir / "val_small_cube.npz", a.limit)
    train_x, val_x = torch.from_numpy(train_np).to(device), torch.from_numpy(val_np).to(device)
    model = SmallCubeAttentionSE(INPUT_DIM, a.latent_dim, a.dropout).to(device)
    progress = not a.no_progress
    n_params = sum(p.numel() for p in model.parameters())

    log.info(paint("Small-cube encoder training", BOLD, MAGENTA))
    if init is not None:
        model.load_state_dict(init["model_state_dict"])
        log.info(rainbow("=" * 72))
        log.info(rainbow(f"WARM START from {a.init_from} (epoch {init.get('epoch', '?')})"))
        log.info(rainbow("Weights loaded; optimiser and LR schedule start fresh"))
        log.info(rainbow("=" * 72))
    else:
        log.info(rainbow("=" * 72))
        log.info(rainbow("TRAINING FROM SCRATCH (random initialisation, no --init-from)"))
        log.info(rainbow("=" * 72))
    log.info(f"device {paint(device, BOLD)} | train {len(train_x):,} | val {len(val_x):,} (both on device) | "
             f"{INPUT_DIM} -> {a.latent_dim} ({INPUT_DIM / a.latent_dim:.1f}x) | {n_params:,} params")
    log.info(f"epochs {a.epochs} | batch {a.batch_size} | lr {a.lr:g} ({a.scheduler}, warm-up {a.warmup_epochs}, "
             f"min {a.min_lr:g}) | dropout {a.dropout} | patience {a.patience or 'off'} | output {a.output_dir}")

    start_metrics = None
    if init is not None:
        loss0, recon0 = reconstruct(model, val_x, a.batch_size)
        start_metrics = full_metrics(val_np, recon0, loss0)
        log.info(paint("starting point (val): ", BOLD) + f"loss {loss0:.3e} | rmse81 {start_metrics['rmse_scaled_all_81']:.3e}"
                 f" | centre {fmt(start_metrics['centre_m_per_s'])} m/s")

    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=15, min_lr=a.min_lr) \
        if a.scheduler == "plateau" else None
    a.output_dir.mkdir(parents=True, exist_ok=True)
    config = {"input_dim": INPUT_DIM, "latent_dim": a.latent_dim, "dropout_rate": a.dropout}
    best, best_epoch, history, start = float("inf"), 0, [], time.perf_counter()
    gen = torch.Generator().manual_seed(a.seed)
    steps = math.ceil(len(train_x) / a.batch_size)
    postfix_every = max(1, steps // 10)
    epochs = tqdm(range(1, a.epochs + 1), desc=paint("Epochs", BOLD), unit="epoch", dynamic_ncols=True, disable=not progress)
    for epoch in epochs:
        if plateau is None:
            for group in opt.param_groups:
                group["lr"] = a.lr * lr_factor(epoch, a)
        lr = opt.param_groups[0]["lr"]
        model.train()
        total = torch.zeros((), device=device)
        order = torch.randperm(len(train_x), generator=gen).to(device)
        batches = tqdm(range(steps), desc=f"  epoch {epoch}", unit="batch", leave=False, dynamic_ncols=True, disable=not progress)
        for step in batches:
            x = train_x[order[step * a.batch_size:(step + 1) * a.batch_size]]
            recon, z = model(x)
            loss = model.loss_function(recon, x, z)[0]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.detach() * len(x)
            if progress and step % postfix_every == 0:
                batches.set_postfix(loss=f"{loss.item():.3e}")
        train_loss = (total / len(train_x)).item()
        val_loss, recon = reconstruct(model, val_x, a.batch_size)
        if plateau is not None:
            plateau.step(val_loss)
        centre = centre_metrics(recon, val_np, CENTER_INDEX)
        rmse81 = float(np.sqrt(np.mean((recon.astype(np.float64) - val_np) ** 2)))
        row = {"epoch": epoch, "lr": lr, "train_loss": train_loss, "val_loss": val_loss, "val_rmse_scaled_all_81": rmse81,
               **{f"val_centre_{k}_m_per_s": centre[k] for k in METRIC_KEYS}, "elapsed_s": time.perf_counter() - start}
        history.append(row)
        improved = val_loss < best
        if improved:
            best, best_epoch = val_loss, epoch
            torch.save({"model_state_dict": model.state_dict(), "config": config, "epoch": epoch,
                        "init_from": str(a.init_from) if a.init_from else None}, a.output_dir / "best.pt")
        epochs.set_postfix(val=f"{val_loss:.3e}", best=f"{best:.3e}@{best_epoch}", lr=f"{lr:.1e}")
        val_txt = paint(format(val_loss, ".3e"), GREEN if improved else YELLOW)
        centre_txt = paint(f"L2 {centre['global_centroid_l2']:.3e} RMSE {centre['component_rmse']:.3e} "
                           f"MAE {centre['component_mae']:.3e}", CYAN)
        log.info(f"epoch {epoch:4d} | lr {lr:.1e} | train {train_loss:.3e} | val {val_txt} | rmse81 {rmse81:.3e}"
                 f" | centre m/s {centre_txt}"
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

    model.load_state_dict(torch.load(a.output_dir / "best.pt", map_location=device, weights_only=True)["model_state_dict"])
    final = {}
    for name, truth_np, x in (("train", train_np, train_x), ("validation", val_np, val_x)):
        loss, recon = reconstruct(model, x, a.batch_size)
        final[name] = full_metrics(truth_np, recon, loss)
    model.cpu().eval()
    torch.jit.script(model).save(str(a.output_dir / "best_scripted.pt"))
    summary = {"best_epoch": best_epoch, "epochs_run": len(history), "wall_time_s": wall, "device": str(device),
               "train_rows": len(train_x), "val_rows": len(val_x), **config,
               "compression_ratio": INPUT_DIM / a.latent_dim, "parameters": n_params,
               "warm_start": None if init is None else {
                   "init_from": str(a.init_from.resolve()), "sha256": sha256(a.init_from),
                   "init_epoch": init.get("epoch"), "validation_metrics_at_start": start_metrics},
               "metrics": final,
               "metric_definitions": {
                   "global_centroid_l2": "sqrt(mean squared velocity-vector norm) [m/s]",
                   "mean_centroid_l2": "mean velocity-vector norm [m/s]",
                   "component_rmse": "sqrt(mean squared component error) [m/s]",
                   "component_mae": "mean absolute component error [m/s]",
                   "rmse_scaled_all_81": "RMSE over all 81 values in scaled cube units",
                   "source": "performance_experiments/autoencoder_baseline.errors; m/s via helpers.TransformLatent.FloatConverter"},
               "selection": "best validation loss (MSE + 5e-5 * mean(z^2), scaled units)",
               "args": {k: str(v) for k, v in vars(a).items()}}
    (a.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    v = final["validation"]
    log.info(paint("Done", BOLD, GREEN) + f" in {wall / 60:.1f} min | best epoch {best_epoch} | rmse81 "
             + paint(format(v["rmse_scaled_all_81"], ".3e"), BOLD, GREEN) + " (scaled)")
    log.info("validation centre  m/s: " + paint(fmt(v["centre_m_per_s"]), BOLD, GREEN))
    log.info("validation 27 pts  m/s: " + paint(fmt(v["inner_27_points_m_per_s"]), BOLD, GREEN))
    log.info(f"wrote {a.output_dir / 'best.pt'}, best_scripted.pt, history.csv, summary.json")
    log.info(rainbow("WARM-STARTED RUN COMPLETE" if init is not None else "FROM-SCRATCH RUN COMPLETE"))


if __name__ == "__main__":
    main()
