#!/usr/bin/env python3
"""Read-only, matched-row physical-unit audit of an existing checkpoint."""

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import h5py
import torch

import train_production_transformer_deep_dive as T


def add_common_args(parser):
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", default=os.environ.get("PFD_DATA_DIR", "/data/ptv-092026"))
    parser.add_argument("--decoder", default=os.environ.get(
        "PFD_DECODER_PATH") or T.Config.DECODER_SCRIPTED_PATH)
    parser.add_argument("--device", default=T.pick_device())
    parser.add_argument("--rollout-seqs", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)


def sha256(filename):
    with open(filename, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_checkpoint_model(args):
    """Restore the saved architecture, weights and feature normalizers."""
    # Local, trusted training artifacts only: this is not a loader for
    # arbitrary downloaded pickle checkpoints.
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or not checkpoint.get("config"):
        raise ValueError("audit requires a state-dict checkpoint with its saved config")
    saved = checkpoint["config"]
    cfg = SimpleNamespace(**(T.config_dict() | saved))
    cfg.OUTPUT_NORMALIZED = saved.get("OUTPUT_NORMALIZED", False)
    cfg.DEVICE = args.device
    cfg.EVAL_BATCH_SIZE = args.batch_size
    cfg.VAL_ROLLOUT_SEQS = args.rollout_seqs
    cfg.DECODER_SCRIPTED_PATH = os.path.abspath(args.decoder)
    os.environ["PFD_DECODER_PATH"] = cfg.DECODER_SCRIPTED_PATH
    if cfg.LATENT_DIM != 47 or not 0 < cfg.VAL_CONTEXT_STEPS < cfg.NUM_TIME:
        raise ValueError("checkpoint has an incompatible latent width or context/horizon")
    if cfg.USE_TF32 and str(args.device).startswith("cuda"):
        torch.set_float32_matmul_precision("high")

    model = T.get_model(cfg).to(args.device).eval()
    state = {(k.removeprefix("_orig_mod.")): v
             for k, v in checkpoint["model_state_dict"].items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    # Missing learned weights or normalizers must never become random-init
    # predictions dressed up as checkpoint results.
    if set(missing) - {"ridge_A"} or set(unexpected) - {"causal_mask"}:
        raise ValueError(f"checkpoint state mismatch: missing={missing}, unexpected={unexpected}")
    std = model.feat_std
    latent_std = (std[:cfg.NUM_X * cfg.LATENT_DIM].reshape(cfg.NUM_X, cfg.LATENT_DIM)
                  if cfg.TOKENIZATION == "frame" else std[:cfg.LATENT_DIM])
    if not cfg.NORMALIZE_FEATURES:
        latent_std = None
    return checkpoint, cfg, model, latent_std


def load_audit_rows(data_dir, cfg, rollout_seqs):
    """The trainer's fixed stratified rollout rows from `val_80.h5`.

    Returns `(path, rows, labels, batch, on_disk, attrs)`: `batch` is the
    model-ready token tensor; `on_disk` is the untouched float32 array
    `(R, disk_time, NUM_X, INPUT_DIM)` (before any half-time subsampling).
    """
    path = Path(data_dir) / "val_80.h5"
    with h5py.File(path, "r") as f:
        data = f["data"]
        disk_time = cfg.NUM_TIME * (2 if cfg.HALF_TIME_MODE else 1)
        expected = (disk_time, cfg.NUM_X, cfg.INPUT_DIM)
        if tuple(data.shape[1:]) == expected:
            params = data[:, 0, 0, cfg.LATENT_DIM + 4]
        elif tuple(data.shape[1:]) == (disk_time * cfg.NUM_X, cfg.INPUT_DIM):
            params = data[:, 0, cfg.LATENT_DIM + 4]
        else:
            raise ValueError(f"{path}: shape {data.shape} disagrees with checkpoint {expected}")
        if len(params) == 0 or not torch.isfinite(torch.as_tensor(params)).all():
            raise ValueError("validation split is empty or has nonfinite experiment labels")
        # Reuse the trainer's exact fixed row-selection rule. Do not load all
        # validation latents just to score this small, balanced population.
        meta = torch.zeros(len(params), 1, cfg.INPUT_DIM)
        meta[:, 0, cfg.LATENT_DIM + 4] = torch.as_tensor(params)
        rows, labels = T.stratified_rollout_indices(meta, cfg, rollout_seqs)
        on_disk = data[rows.tolist()].reshape(len(rows), *expected)
        attrs = dict(f.attrs)
    batch = torch.from_numpy(on_disk).float()
    if cfg.HALF_TIME_MODE:
        batch = batch[:, ::2]
    batch = batch.reshape(len(rows), cfg.NUM_TIME * cfg.NUM_X, cfg.INPUT_DIM)
    if not torch.isfinite(batch).all():
        raise ValueError("selected validation rows contain nonfinite features")
    return path, rows, labels, batch, on_disk, attrs


@torch.no_grad()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    args = parser.parse_args(argv)
    if args.rollout_seqs < 1 or args.batch_size < 1:
        parser.error("--rollout-seqs and --batch-size must be positive")

    checkpoint, cfg, model, latent_std = load_checkpoint_model(args)
    path, rows, labels, batch, _, attrs = load_audit_rows(args.data_dir, cfg, args.rollout_seqs)
    with contextlib.redirect_stdout(sys.stderr):
        metrics = T.evaluate(
            model, batch, cfg, args.device, chunk=args.batch_size,
            amp_dtype=torch.bfloat16 if str(args.device).startswith("cuda") else None,
            roll_idx=torch.arange(len(rows)), roll_labels=labels, latent_std=latent_std)

    report = {
        "checkpoint": os.path.abspath(args.checkpoint),
        "checkpoint_sha256": sha256(args.checkpoint),
        "checkpoint_step": checkpoint.get("step"),
        "weights_source": checkpoint.get("weights_source", "legacy_unspecified"),
        "decoder": cfg.DECODER_SCRIPTED_PATH,
        "decoder_sha256": sha256(cfg.DECODER_SCRIPTED_PATH),
        "validation_file": str(path.resolve()),
        "split_version": str(attrs.get("split_version", "unrecorded")),
        "validation_rows": rows.tolist(),
        "reference": "decoded_target_latents_not_raw_velocity",
        "velocity_metric_units": "m/s (MSE: (m/s)^2)",
        "training_loss_units": "ae_normalized",
        "tokenization": cfg.TOKENIZATION,
        "use_meta_cols": cfg.USE_META_COLS,
        "context_frames": cfg.VAL_CONTEXT_STEPS,
        "horizon_frames": cfg.NUM_TIME - cfg.VAL_CONTEXT_STEPS,
        "half_time_mode": cfg.HALF_TIME_MODE,
        "teacher_forced_scope": "selected_validation_rows_only",
        "raw_velocity_oracle": "see compare_raw_velocity.py (needs the upstream source tree)",
        "metrics": metrics,
    }
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
