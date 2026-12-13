#!/usr/bin/env python3
"""Train OrderedTransformerV1 on small-cube latent windows (the "small" input size).

The model class is v1's own ``transformer/transformer_model_v1.OrderedTransformerV1``,
unmodified, with v1's trained hyperparameters (embed 256, 8 heads, 6 layers,
dropout 0.1, AdamW, lr 1e-4, next-token MSE on latents, constant LR). Only the token
width changes: 10 latents + x, y, z, relative time, parameter = 15 (v1: 52).

Windows are the v1 windows recovered by ``index_v1_windows.py``, assembled from
the latent field built by ``build_latent_field.py``.

v1 itself trained on CUDA with effective batch 2,051 (7 × 293 accumulation), 100
epochs over 250k windows. Defaults here (batch 8 × 4 = 32) fit an Apple-silicon
GPU; pass ``--batch-size 7 --accum-steps 293`` on a CUDA machine to reproduce
v1's protocol.

Each epoch draws ``--windows-per-epoch`` windows from the training pool. After
each epoch it writes ``last.pt`` (full state, resumable), ``best.pt`` (best
validation loss), ``history.csv`` and ``summary.json``. Validation reports
teacher-forced next-token loss and centre-velocity errors in m/s with the
project's four metrics (``encoder_smaller_cube/metrics.py``), for the transformer,
two persistence baselines and the encoder's reconstruction ceiling, over all
predicted frames and over the final frame only:
  persistence         true centre velocity, same x, previous frame (physical yardstick)
  latent persistence  decoded latent, same x, previous frame. It carries the same
                      encoder/decoder error as the transformer, so the gap between the
                      two isolates what the transformer adds (the headline criterion)
  linear              decoded least-squares linear prediction (see Scaling below)
  reconstruction      decoded true latent of the target frame (encoder ceiling)

Objective (``--predict-delta``):
  absolute (default, v1)  the head outputs the next latent directly
  delta                   the head outputs a change, added to the same-x token of the
                          previous frame (26 tokens back, causally visible), so a zero
                          output IS persistence. The head starts at zero, so training
                          starts exactly at the persistence baseline. Frame-0 targets have no
                          previous frame in the window and use the previous token instead.
  Validation loss is the latent-space MSE of the final prediction in both modes,
  so the two are directly comparable.

Scaling (``--normalize``): raw tokens mix latents (std ~0.05, frame-to-frame change
~0.006) with metadata in raw units (x +-49, rel_time 0..79, y, z, param), so the
signal is ~1e-4 of the input vector. With --normalize, every token feature is
standardised with training statistics, and the model output is in units of the
target's typical size: the same-x frame-to-frame change (delta mode, frames 1..79),
the x-to-x change (delta mode, frame-0 targets), or the latent std (absolute mode).
Training minimises the MSE in those units; the reported losses stay in latent units.

Reference statistics are computed once from ``--reference-windows`` training windows
and stored in every checkpoint (resume reuses them): token means/stds, change stds,
and a least-squares **linear baseline** fitted in latent space (last
``LINEAR_HISTORY`` same-x changes + the x-1 neighbour's current-frame change, which is
visible under teacher forcing like it is to the transformer). It is scored at
validation next to the persistence baselines.

Start modes, each announced with a rainbow banner:
  (none)          from scratch
  --init-from P   weights only from checkpoint P (fresh optimiser, epoch 0)
  --resume P      full state from P (model, optimiser, epoch, history)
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
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT, PROJECT_ROOT / "transformer"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from encoder_smaller_cube.console import BOLD, CYAN, GREEN, MAGENTA, RED, YELLOW, get_logger, paint, rainbow  # noqa: E402
from encoder_smaller_cube.cube_columns import CENTER_INDEX  # noqa: E402
from encoder_smaller_cube.metrics import METRIC_KEYS, point_metrics  # noqa: E402
from transformer_model_v1 import OrderedTransformerV1  # noqa: E402
from transformer_smaller_cube.common import META_DIM, NUM_TIME, NUM_X, SEQ_LEN, LatentField, load_manifest  # noqa: E402

log = get_logger("transformer_smaller_cube.train")
LINEAR_HISTORY = 3
V1_PROTOCOL = {"effective_batch": 2051, "physical_batch": 7, "accum_steps": 293, "epochs": 100, "windows": 250000,
               "lr": 1e-4, "device": "cuda", "best_val_latent_mse_v1_space": 8.517e-05}


class ModelConfig:
    def __init__(self, latent_dim, embed=256, heads=8, layers=6, dropout=0.1):
        self.LATENT_DIM, self.INPUT_DIM = latent_dim, latent_dim + META_DIM
        self.EMBED_SIZE, self.N_HEADS, self.N_LAYERS, self.DROPOUT, self.BIAS = embed, heads, layers, dropout, True
        self.NUM_TIME, self.NUM_X = NUM_TIME, NUM_X

    def as_dict(self):
        return {k: getattr(self, k) for k in ("LATENT_DIM", "INPUT_DIM", "EMBED_SIZE", "N_HEADS", "N_LAYERS", "DROPOUT", "BIAS", "NUM_TIME", "NUM_X")}


class WindowDataset(Dataset):
    """Windows from an index .npz; opens the memory-mapped field lazily (worker-safe)."""

    def __init__(self, field_dir, index_path, positions=None):
        self.field_dir = str(field_dir)
        with np.load(index_path, allow_pickle=False) as f:
            self.cases = [str(c) for c in f["cases"]]
            self.case, self.yi, self.zi, self.start = (f[k] for k in ("case", "yi", "zi", "start"))
        self.positions = np.arange(len(self.case)) if positions is None else np.asarray(positions)
        self._field = None

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, i):
        if self._field is None:
            self._field = LatentField(self.field_dir)
        j = self.positions[i]
        tokens, centre = self._field.window(self.cases[self.case[j]], int(self.yi[j]), int(self.zi[j]), int(self.start[j]))
        return torch.from_numpy(tokens.reshape(SEQ_LEN, -1)), torch.from_numpy(centre.reshape(SEQ_LEN, 3))


def persistence_base(tokens, latent_dim):
    """Base latent for predicting tokens 1..SEQ_LEN-1: same x, previous frame (frame 0: previous token)."""
    lat = tokens[..., :latent_dim]
    return torch.cat([lat[:, :NUM_X - 1], lat[:, :SEQ_LEN - NUM_X]], dim=1)


def predict(model, tokens, latent_dim, delta, norm=None):
    """Next-token latent predictions for tokens 1..SEQ_LEN-1 (absolute, or persistence base + delta).

    With ``norm`` (see ``make_norm``) the inputs are standardised and the output is rescaled to latent units.
    """
    x = tokens[:, :-1]
    if norm is not None:
        x = (x - norm["in_mean"]) / norm["in_std"]
    out = model(x)
    if norm is not None:
        out = out * norm["out_scale"] + norm["out_shift"]
    return out + persistence_base(tokens, latent_dim) if delta else out


def linear_features(z, k=LINEAR_HISTORY):
    """Features for predicting frames 1..79 from latents z (B, NUM_TIME, NUM_X, L): last k same-x changes
    (zero where the window has no history), the x-1 neighbour's change into the target frame (0 at x=0), 1."""
    dz = z[:, 1:] - z[:, :-1]                                          # dz[:, f] = change into frame f+1
    b, f, nx, l = dz.shape
    hist = [torch.cat([dz.new_zeros(b, 1 + i, nx, l), dz[:, :f - 1 - i]], 1) for i in range(k)]
    nb = torch.cat([dz.new_zeros(b, f, 1, l), dz[:, :, :-1]], 2)
    return torch.cat(hist + [nb, dz.new_ones(b, f, nx, 1)], -1)


def linear_predict(tokens, weights, latent_dim):
    """Linear-baseline latents for tokens NUM_X..SEQ_LEN-1 (frames 1..79), shape (B, SEQ_LEN - NUM_X, L)."""
    z = tokens[..., :latent_dim].reshape(len(tokens), NUM_TIME, NUM_X, latent_dim)
    pred = z[:, :-1] + linear_features(z) @ weights
    return pred.reshape(len(tokens), -1, latent_dim)


@torch.no_grad()
def fit_reference(dataset, latent_dim, batch_size, progress):
    """One pass over training windows: token stats, change stds and the linear baseline (normal equations)."""
    d = latent_dim + META_DIM
    n_feat = latent_dim * (LINEAR_HISTORY + 1) + 1
    s1, s2, n = torch.zeros(d, dtype=torch.float64), torch.zeros(d, dtype=torch.float64), 0
    lat_mean, temporal, spatial, n_t, n_s = torch.zeros(latent_dim, dtype=torch.float64), 0.0, 0.0, 0, 0
    xtx, xty = torch.zeros(n_feat, n_feat, dtype=torch.float64), torch.zeros(n_feat, latent_dim, dtype=torch.float64)
    for tokens, _ in tqdm(DataLoader(dataset, batch_size=batch_size), desc="  reference stats + linear fit",
                          unit="batch", leave=False, dynamic_ncols=True, disable=not progress):
        t = tokens.double()
        flat = t.reshape(-1, d)
        s1, s2, n = s1 + flat.sum(0), s2 + (flat ** 2).sum(0), n + len(flat)
        z = t[..., :latent_dim].reshape(len(t), NUM_TIME, NUM_X, latent_dim)
        dz = z[:, 1:] - z[:, :-1]
        temporal, n_t = temporal + (dz ** 2).sum((0, 1, 2)), n_t + dz[..., 0].numel()
        ds = z[:, 0, 1:] - z[:, 0, :-1]
        spatial, n_s = spatial + (ds ** 2).sum((0, 1)), n_s + ds[..., 0].numel()
        x = linear_features(z).reshape(-1, n_feat)
        xtx += x.T @ x
        xty += x.T @ dz.reshape(-1, latent_dim)
    mean = s1 / n
    std = (s2 / n - mean ** 2).clamp_min(0).sqrt()
    std = torch.where(std > 1e-6, std, torch.ones_like(std))           # constant features: centre only
    w = torch.linalg.solve(xtx + 1e-9 * torch.eye(n_feat, dtype=torch.float64), xty)
    return {"windows": len(dataset), "in_mean": mean.float(), "in_std": std.float(),
            "temporal_change_std": (temporal / n_t).sqrt().float(), "spatial_change_std": (spatial / n_s).sqrt().float(),
            "linear_history": LINEAR_HISTORY, "linear_weights": w.float()}


def make_norm(ref, latent_dim, delta, device):
    """Tensors used by ``predict`` for --normalize. Output scale per predicted token (SEQ_LEN - 1, L)."""
    if delta:
        scale = torch.cat([ref["spatial_change_std"].expand(NUM_X - 1, latent_dim),
                           ref["temporal_change_std"].expand(SEQ_LEN - NUM_X, latent_dim)])
        shift = torch.zeros(latent_dim)
    else:
        scale = ref["in_std"][:latent_dim].expand(SEQ_LEN - 1, latent_dim)
        shift = ref["in_mean"][:latent_dim]
    return {"in_mean": ref["in_mean"].to(device), "in_std": ref["in_std"].to(device),
            "out_scale": scale.contiguous().to(device), "out_shift": shift.to(device)}


def zero_head(model):
    with torch.no_grad():
        model.output_head.weight.zero_()
        if model.output_head.bias is not None:
            model.output_head.bias.zero_()


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def subset(n_total, n, seed):
    return np.sort(np.random.default_rng(seed).permutation(n_total)[:n])


@torch.no_grad()
def validate(model, decoder, loader, latent_dim, device, progress, delta=False, norm=None, linear_w=None,
             centre_index=CENTER_INDEX):
    """Teacher-forced validation. Returns loss and m/s metrics for transformer / persistence / ceiling."""
    model.eval()
    crit = nn.MSELoss(reduction="sum")
    loss_sum, count = 0.0, 0
    keep = {k: [] for k in ("pred", "persist", "latent_persist", "linear", "recon", "truth")}
    for tokens, centre in tqdm(loader, desc="  validate", unit="batch", leave=False, dynamic_ncols=True, disable=not progress):
        tokens, centre = tokens.to(device), centre.to(device)
        out = predict(model, tokens, latent_dim, delta, norm)     # out[:, j] predicts token j+1
        target = tokens[:, 1:, :latent_dim]
        loss_sum += crit(out, target).item()
        count += target.numel()
        k = slice(NUM_X - 1, SEQ_LEN - 1)                         # predictions for tokens 26..2079 (frames 1..79)
        b = len(tokens)

        def centre_of(lat):
            return decoder.decode(lat.reshape(-1, latent_dim))[:, centre_index:centre_index + 3].reshape(b, -1, 3)

        keep["pred"].append(centre_of(out[:, k]).cpu())
        keep["recon"].append(centre_of(tokens[:, NUM_X:, :latent_dim]).cpu())
        keep["persist"].append(centre[:, :SEQ_LEN - NUM_X].cpu())
        keep["latent_persist"].append(centre_of(tokens[:, :SEQ_LEN - NUM_X, :latent_dim]).cpu())
        if linear_w is not None:
            keep["linear"].append(centre_of(linear_predict(tokens, linear_w, latent_dim)).cpu())
        keep["truth"].append(centre[:, NUM_X:].cpu())
    arr = {k: torch.cat(v).numpy() for k, v in keep.items() if v}  # (N, 2054, 3) scaled
    last = slice(-NUM_X, None)
    metrics = {}
    for scope, sl in (("all_frames", slice(None)), ("final_frame", last)):
        metrics[scope] = {name: point_metrics(arr[src][:, sl], arr["truth"][:, sl])
                          for name, src in (("transformer", "pred"), ("persistence", "persist"),
                                            ("latent_persistence", "latent_persist"), ("linear", "linear"),
                                            ("reconstruction", "recon")) if src in arr}
    return loss_sum / count, metrics


def lr_at(step, total, a):
    if a.warmup_steps and step < a.warmup_steps:
        return a.lr * (step + 1) / a.warmup_steps
    if a.scheduler == "cosine":
        t = min(1.0, (step - a.warmup_steps) / max(1, total - a.warmup_steps))
        return a.min_lr + (a.lr - a.min_lr) * 0.5 * (1 + math.cos(math.pi * t))
    return a.lr


def write_outputs(out_dir, history, summary):
    with open(out_dir / "history.csv", "w", newline="") as f:
        fields = list(dict.fromkeys(k for row in history for k in row))   # union: rows from older versions may lack columns
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(history)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


def banner(lines):
    log.info(rainbow("=" * 78))
    for line in lines:
        log.info(rainbow(line))
    log.info(rainbow("=" * 78))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--field-dir", type=Path, required=True)
    p.add_argument("--train-index", type=Path, required=True, help="index_v1_windows.py output (.npz) for training_data.h5")
    p.add_argument("--val-index", type=Path, required=True, help="index_v1_windows.py output (.npz) for validation_data.h5")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--decoder", type=Path, help="Small-cube TorchScript model for m/s metrics (default: the field's encoder)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--init-from", type=Path, help="Warm start: weights only")
    g.add_argument("--resume", type=Path, help="Resume: full state from last.pt (output-dir must be its directory)")
    p.add_argument("--predict-delta", action="store_true",
                   help="Predict the change from the same-x previous-frame latent (zero output = persistence)")
    p.add_argument("--normalize", action="store_true",
                   help="Standardise token features and scale the output to the target's typical size (see Scaling)")
    p.add_argument("--reference-windows", type=int, default=1000,
                   help="Training windows for the reference statistics and the linear baseline")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--windows-per-epoch", type=int, help="Windows drawn from the training pool each epoch (default: all)")
    p.add_argument("--val-windows", type=int, default=400, help="Fixed validation subset size")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--accum-steps", type=int, default=4, help="Gradient accumulation (effective batch = batch × accum)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--scheduler", choices=("none", "cosine"), default="none", help="none = constant LR (v1)")
    p.add_argument("--warmup-steps", type=int, default=0, help="Linear warm-up, in optimiser steps")
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    p.add_argument("--no-progress", action="store_true")
    a = p.parse_args(argv)
    if min(a.epochs, a.batch_size, a.accum_steps, a.val_windows) < 1 or a.lr <= 0 or not 0 < a.min_lr <= a.lr \
            or a.warmup_steps < 0 or (a.windows_per_epoch is not None and a.windows_per_epoch < 1) or a.reference_windows < 1:
        raise ValueError("Invalid hyperparameters")
    out = a.output_dir
    if a.resume is not None:
        if not a.resume.is_file():
            raise FileNotFoundError(a.resume)
        if a.resume.resolve().parent != out.resolve():
            raise ValueError("--output-dir must be the directory containing the --resume checkpoint")
    elif out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; choose a new --output-dir (or --resume {out}/last.pt)")

    torch.manual_seed(a.seed)
    device = pick_device(a.device)
    progress = not a.no_progress
    manifest = load_manifest(a.field_dir)
    latent_dim = int(manifest["latent_dim"])
    centre_index = int(manifest.get("centre_index", CENTER_INDEX))      # older small-cube fields lack the key
    decoder_path = a.decoder or Path(manifest["encoder"])
    decoder = torch.jit.load(str(decoder_path), map_location=device).eval()
    if int(decoder.latent_dim) != latent_dim:
        raise ValueError(f"Decoder latent_dim {decoder.latent_dim} != field latent_dim {latent_dim}")
    cfg = ModelConfig(latent_dim)
    model = OrderedTransformerV1(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    n_params = sum(q.numel() for q in model.parameters())

    train_pool = WindowDataset(a.field_dir, a.train_index)
    val_full = WindowDataset(a.field_dir, a.val_index)
    val_set = WindowDataset(a.field_dir, a.val_index, subset(len(val_full), min(a.val_windows, len(val_full)), a.seed))
    per_epoch = min(a.windows_per_epoch or len(train_pool), len(train_pool))
    steps_per_epoch = math.ceil(math.ceil(per_epoch / a.batch_size) / a.accum_steps)
    total_steps = steps_per_epoch * a.epochs

    start_epoch, step, best, best_epoch, history, init_info = 0, 0, float("inf"), 0, [], None
    objective = "delta" if a.predict_delta else "absolute"
    head_zeroed, ref, ck = False, None, None
    size = ("LARGE 5x5x5 CONTROL (stored v1 latents)" if manifest.get("latent_source") == "stored"
            else "SMALL 3x3x3 (v2 encoder latents)")
    log.info(paint(f"Transformer training: {size} | OrderedTransformerV1, token width {cfg.INPUT_DIM}", BOLD, MAGENTA))
    log.info(rainbow(f"INPUT SIZE: {size}"))
    if a.resume is not None:
        ck = torch.load(a.resume, map_location=device, weights_only=False)  # trusted checkpoints only
        if bool(ck.get("predict_delta", False)) != a.predict_delta:
            raise ValueError(f"{a.resume} was trained with predict_delta={bool(ck.get('predict_delta', False))}; "
                             "pass the same --predict-delta setting to resume (or use --init-from to switch objective)")
        if bool(ck.get("normalize", False)) != a.normalize:
            raise ValueError(f"{a.resume} was trained with normalize={bool(ck.get('normalize', False))}; "
                             "pass the same --normalize setting to resume")
        model.load_state_dict(ck["model_state_dict"])
        opt.load_state_dict(ck["optimizer_state_dict"])
        start_epoch, step, best, best_epoch, history = ck["epoch"], ck["step"], ck["best_val_loss"], ck["best_epoch"], ck["history"]
        init_info = {"mode": "resume", "path": str(a.resume.resolve()), "epoch": start_epoch}
        banner([f"RESUMING FROM CHECKPOINT {a.resume}",
                f"model + optimiser restored | continuing after epoch {start_epoch} (step {step}) | best val {best:.4e} @ {best_epoch}"])
    elif a.init_from is not None:
        ck = torch.load(a.init_from, map_location=device, weights_only=False)  # trusted checkpoints only
        src_delta = bool(ck.get("predict_delta", False))
        if src_delta and not a.predict_delta:
            raise ValueError(f"{a.init_from} was trained with --predict-delta; pass --predict-delta to warm start from it")
        if bool(ck.get("normalize", False)) != a.normalize:
            raise ValueError(f"{a.init_from} was trained with normalize={bool(ck.get('normalize', False))}; the weights "
                             "expect differently scaled inputs. Match --normalize, or train from scratch")
        model.load_state_dict(ck["model_state_dict"])
        if a.predict_delta and not src_delta:
            zero_head(model)                                        # absolute head -> delta head: start at persistence
            head_zeroed = True
        init_info = {"mode": "warm_start", "path": str(a.init_from.resolve()), "epoch": ck.get("epoch"),
                     "sha256": hashlib.sha256(a.init_from.read_bytes()).hexdigest(),
                     "source_objective": "delta" if src_delta else "absolute", "output_head_zeroed": head_zeroed}
        banner([f"WARM START FROM CHECKPOINT {a.init_from} (epoch {ck.get('epoch', '?')})",
                "weights loaded | optimiser, LR schedule and epoch counter start fresh"]
               + (["objective switched absolute -> DELTA | backbone kept, output head zeroed = starts AT persistence"]
                  if head_zeroed else []))
    else:
        if a.predict_delta:
            zero_head(model)
            head_zeroed = True
        banner(["TRAINING FROM SCRATCH", "random initialisation | no --init-from / --resume checkpoint loaded"]
               + (["DELTA objective | output head zeroed = starts AT persistence"] if head_zeroed else []))
    if ck is not None and ck.get("reference") is not None:
        ref = {k: v.cpu() if torch.is_tensor(v) else v for k, v in ck["reference"].items()}
        log.info(f"reference statistics + linear baseline: from checkpoint ({ref['windows']:,} windows)")
    else:
        g_ref = torch.Generator().manual_seed(a.seed + 1_000_003)
        ref_pick = torch.randperm(len(train_pool), generator=g_ref)[:min(a.reference_windows, len(train_pool))].sort().values
        t_ref = time.perf_counter()
        ref = fit_reference(WindowDataset(a.field_dir, a.train_index, train_pool.positions[ref_pick.numpy()]),
                            latent_dim, 50, progress)
        log.info(f"reference statistics + linear baseline: fitted on {ref['windows']:,} training windows "
                 f"in {time.perf_counter() - t_ref:.0f} s")
    norm = make_norm(ref, latent_dim, a.predict_delta, device) if a.normalize else None
    linear_w = ref["linear_weights"].to(device)
    log.info(paint(f"scaling: {'NORMALIZED' if a.normalize else 'RAW (v1)'}", BOLD, CYAN)
             + (f" | inputs standardised | output unit = typical change "
                f"(same-x frame-to-frame std {ref['temporal_change_std'].mean():.2e}, latent units)" if a.normalize
                else " | raw token units (latents ~0.05 next to metadata up to ~80)"))
    log.info(paint(f"objective: {objective.upper()}", BOLD, CYAN) + (
        " | prediction = same-x previous-frame latent + model output (zero output = persistence)" if a.predict_delta
        else " | prediction = model output (v1)"))
    log.info(f"device {paint(device, BOLD)} | {n_params:,} params | latent {latent_dim} (+{META_DIM} meta) | "
             f"field {a.field_dir.name} | decoder {decoder_path.name}")
    log.info(f"train pool {len(train_pool):,} windows ({per_epoch:,}/epoch) | val {len(val_set):,} windows | "
             f"batch {a.batch_size} × accum {a.accum_steps} = {a.batch_size * a.accum_steps} | "
             f"lr {a.lr:g} ({a.scheduler}, warm-up {a.warmup_steps}) | epochs {a.epochs} | {steps_per_epoch} steps/epoch")
    log.info(paint(f"v1 protocol for reference: effective batch {V1_PROTOCOL['effective_batch']}, "
                   f"{V1_PROTOCOL['epochs']} epochs × {V1_PROTOCOL['windows']:,} windows on CUDA", YELLOW))
    out.mkdir(parents=True, exist_ok=True)
    val_loader = DataLoader(val_set, batch_size=a.batch_size, num_workers=a.num_workers)
    crit = nn.MSELoss()
    run_start = time.perf_counter()

    epochs = tqdm(range(start_epoch + 1, a.epochs + 1), desc=paint("Epochs", BOLD), unit="epoch",
                  initial=start_epoch, total=a.epochs, dynamic_ncols=True, disable=not progress)
    for epoch in epochs:
        model.train()
        pick = subset(len(train_pool), per_epoch, a.seed + epoch)
        train_set = WindowDataset(a.field_dir, a.train_index, train_pool.positions[pick])
        loader = DataLoader(train_set, batch_size=a.batch_size, shuffle=True, num_workers=a.num_workers,
                            generator=torch.Generator().manual_seed(a.seed + epoch))
        total, n_batches, t0 = torch.zeros((), device=device), 0, time.perf_counter()
        opt.zero_grad(set_to_none=True)
        bar = tqdm(loader, desc=f"  epoch {epoch}", unit="batch", leave=False, dynamic_ncols=True, disable=not progress)
        for i, (tokens, _) in enumerate(bar):
            tokens = tokens.to(device)
            outputs = predict(model, tokens, latent_dim, a.predict_delta, norm)
            target = tokens[:, 1:, :latent_dim]
            loss = crit(outputs, target)                                    # latent units (reported)
            objective_loss = crit(outputs / norm["out_scale"], target / norm["out_scale"]) if norm is not None else loss
            (objective_loss / a.accum_steps).backward()
            total += loss.detach()
            n_batches += 1
            if (i + 1) % a.accum_steps == 0 or i + 1 == len(loader):
                for group in opt.param_groups:
                    group["lr"] = lr_at(step, total_steps, a)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
            if progress:
                bar.set_postfix(loss=f"{loss.item():.3e}", step=step)
        train_loss = (total / n_batches).item()
        train_time = time.perf_counter() - t0
        val_loss, m = validate(model, decoder, val_loader, latent_dim, device, progress, a.predict_delta, norm, linear_w,
                               centre_index)
        improved = val_loss < best
        if improved:
            best, best_epoch = val_loss, epoch
        ff, af = m["final_frame"], m["all_frames"]
        row = {"epoch": epoch, "step": step, "lr": opt.param_groups[0]["lr"], "train_loss": train_loss, "val_loss": val_loss,
               "train_windows_per_s": per_epoch / train_time, "elapsed_s": time.perf_counter() - run_start}
        for scope, mm in (("final", ff), ("all", af)):
            for name in ("transformer", "persistence", "latent_persistence", "linear", "reconstruction"):
                for k in METRIC_KEYS:
                    row[f"{scope}_{name}_{k}"] = mm[name][k]
        history.append(row)
        state = {"model_state_dict": model.state_dict(), "optimizer_state_dict": opt.state_dict(), "epoch": epoch, "step": step,
                 "best_val_loss": best, "best_epoch": best_epoch, "history": history, "config": cfg.as_dict(),
                 "predict_delta": a.predict_delta, "normalize": a.normalize, "reference": ref,
                 "args": {k: str(v) for k, v in vars(a).items()}}
        torch.save(state, out / "last.pt")
        if improved:
            torch.save(state, out / "best.pt")
        summary = {"epochs_completed": epoch, "best_epoch": best_epoch, "best_val_loss": best, "steps": step,
                   "device": str(device), "parameters": n_params, "model_config": cfg.as_dict(), "objective": objective,
                   "scaling": "normalized" if a.normalize else "raw",
                   "reference": {"windows": ref["windows"], "linear_history": ref["linear_history"],
                                 "token_mean": ref["in_mean"].tolist(), "token_std": ref["in_std"].tolist(),
                                 "temporal_change_std": ref["temporal_change_std"].tolist(),
                                 "spatial_change_std": ref["spatial_change_std"].tolist()},
                   "train_pool": len(train_pool), "windows_per_epoch": per_epoch, "val_windows": len(val_set),
                   "effective_batch": a.batch_size * a.accum_steps, "v1_protocol": V1_PROTOCOL, "start": init_info,
                   "field": {"dir": str(a.field_dir.resolve()), "encoder_sha256": manifest["encoder_sha256"]},
                   "latest_validation_m_per_s": m,
                   "metric_definitions": "encoder_smaller_cube/metrics.py (performance_experiments/autoencoder_baseline.errors); "
                                         "teacher-forced next-token; persistence = true velocity, same x, previous frame; "
                                         "latent_persistence = decoded latent, same x, previous frame (same codec error as the "
                                         "transformer; headline criterion); "
                                         "linear = least-squares latent change from the last 3 same-x changes + the x-1 "
                                         "neighbour's current-frame change (teacher-forced, like the transformer); "
                                         "reconstruction = decoded true latent (encoder ceiling)",
                   "args": {k: str(v) for k, v in vars(a).items()}}
        write_outputs(out, history, summary)

        t_ff = ff["transformer"]["global_centroid_l2"]
        beats_latent = t_ff < ff["latent_persistence"]["global_centroid_l2"]
        beats_true = t_ff < ff["persistence"]["global_centroid_l2"]
        beats_linear = t_ff < ff["linear"]["global_centroid_l2"]
        epochs.set_postfix(val=f"{val_loss:.3e}", best=f"{best:.3e}@{best_epoch}")
        log.info(f"epoch {epoch:3d} | step {step} | train {train_loss:.3e} | val "
                 + paint(f"{val_loss:.3e}", GREEN if improved else YELLOW)
                 + f" | {per_epoch / train_time:.1f} win/s"
                 + (paint("  * new best", BOLD, GREEN) if improved else f"  (best {best_epoch})"))
        for scope, mm in (("final frame", ff), ("all frames ", af)):
            t, pz, lp, li, r = (mm[k] for k in ("transformer", "persistence", "latent_persistence", "linear", "reconstruction"))
            log.info(f"    {scope} m/s | transformer "
                     + paint(f"L2 {t['global_centroid_l2']:.3e} RMSE {t['component_rmse']:.3e} MAE {t['component_mae']:.3e}",
                             GREEN if t["global_centroid_l2"] < lp["global_centroid_l2"] else RED)
                     + f" | latent persistence L2 {lp['global_centroid_l2']:.3e} | true persistence L2 "
                     + paint(f"{pz['global_centroid_l2']:.3e}", GREEN if t["global_centroid_l2"] < pz["global_centroid_l2"] else YELLOW)
                     + " | linear L2 "
                     + paint(f"{li['global_centroid_l2']:.3e}", GREEN if t["global_centroid_l2"] < li["global_centroid_l2"] else YELLOW)
                     + " | ceiling "
                     + paint(f"L2 {r['global_centroid_l2']:.3e}", CYAN))
        gain = 100 * (1 - t_ff / ff["latent_persistence"]["global_centroid_l2"])
        log.info("    final frame: " + (paint(f"transformer BEATS latent persistence by {gain:.2f}% (adds skill over the codec)", BOLD, GREEN)
                                        if beats_latent else
                                        paint(f"transformer does not yet beat latent persistence ({-gain:.2f}% worse)", RED))
                 + " | " + (paint("also beats TRUE persistence", BOLD, GREEN) if beats_true
                            else paint("true persistence not yet beaten", YELLOW))
                 + " | " + (paint("beats the LINEAR baseline", BOLD, GREEN) if beats_linear
                            else paint("linear baseline not yet beaten", YELLOW)))
    epochs.close()
    log.info(paint("Done", BOLD, GREEN) + f" | best epoch {best_epoch} (val {best:.4e}) | outputs in {out}")
    log.info(rainbow({"resume": "RESUMED RUN COMPLETE", "warm_start": "WARM-STARTED RUN COMPLETE"}.get(
        (init_info or {}).get("mode"), "FROM-SCRATCH RUN COMPLETE")))


if __name__ == "__main__":
    main()
