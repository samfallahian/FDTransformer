"""Autoregressive v1 rollout versus fixed persistence on 80-frame evaluation windows.

All forecast horizons are scored against stored physical centroid velocities.
Load only trusted PyTorch checkpoints.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from helpers.TransformLatent import FloatConverter
from transformer.compare_v1_baselines import (
    INPUT_DIM, LATENT_DIM, NUM_X, decode, load_transformer, metrics, sample_indices,
    validate_layout,
)

CONTEXT = 60
HORIZONS = 20
FRAMES = 80
METHODS = ("autoregressive_v1", "fixed_persistence")
SCORED_METHODS = METHODS + ("decoded_target",)


def rollout(model, context, horizons=20, max_tokens=None):
    """Generate flattened tokens; metadata comes exclusively from observed context.

    max_tokens permits a partial-frame model smoke test; normal runs generate
    all 26 tokens per horizon. Relative time follows the dataset's 0..79 grid.
    """
    if context.ndim != 4 or context.shape[2:] != (NUM_X, INPUT_DIM):
        raise ValueError("Expected context shape (N,context_frames,26,52)")
    context_frames = context.shape[1]
    if not 1 <= context_frames < FRAMES or not 1 <= horizons <= FRAMES - context_frames or context.shape[0] == 0:
        raise ValueError("Invalid rollout horizon or empty batch")
    if not torch.isfinite(context).all().item():
        raise ValueError("Non-finite context")
    times = torch.arange(context_frames, device=context.device, dtype=context.dtype)
    if not torch.allclose(context[:, :, :, 50], times[None, :, None].expand(context.shape[0], -1, NUM_X)):
        raise ValueError("Context relative time must follow the window grid starting at 0")
    fixed = context[:, -1, :, LATENT_DIM:].clone()
    if not torch.allclose(context[:, :, :, 47:50], context[:, -1:, :, 47:50].expand(-1, context_frames, -1, -1)) or not torch.allclose(context[:, :, :, 51], context[:, -1:, :, 51].expand(-1, context_frames, -1)):
        raise ValueError("Context coordinates and parameter must be fixed across frames")
    count = horizons * NUM_X if max_tokens is None else max_tokens
    if not 1 <= count <= horizons * NUM_X:
        raise ValueError("Invalid token count")
    seq = context.reshape(context.shape[0], -1, INPUT_DIM).clone()
    predicted = []
    for i in range(count):
        output = model(seq)
        if output.shape != (seq.shape[0], seq.shape[1], LATENT_DIM):
            raise ValueError("Unexpected v1 output shape")
        latent = output[:, -1, :]
        if not torch.isfinite(latent).all().item():
            raise ValueError("Non-finite predicted latent")
        metadata = fixed[:, i % NUM_X, :].clone()
        metadata[:, 3] = context_frames + i // NUM_X
        seq = torch.cat((seq, torch.cat((latent, metadata), dim=-1).unsqueeze(1)), dim=1)
        predicted.append(latent)
    return torch.stack(predicted, dim=1)


def output_paths(directory, inputs):
    paths = [directory / x for x in ("per_sequence.csv", "summary.json", "horizon_metrics.png")]
    for path in paths:
        for source in inputs:
            if path.resolve() == source.resolve() or (path.exists() and source.exists() and path.samefile(source)):
                raise ValueError(f"Output would overwrite input: {path}")
        if path.exists():
            raise FileExistsError(path)
    return paths


def plot_results(path, aggregate):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, key, title in zip(axes, ("global_centroid_l2", "global_rmse", "global_mae"),
                              ("Centroid L2 (RMS vector)", "Component RMSE", "Component MAE")):
        for method in SCORED_METHODS:
            ax.plot(range(1, len(aggregate) + 1), [row[method][key] for row in aggregate], label=method)
        ax.set(title=title, xlabel="Forecast horizon (frames)", ylabel="m/s vs physical centroid")
        ax.legend()
    fig.suptitle("Autoregressive rollout vs fixed last-observed persistence")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-h5", type=Path, required=True)
    parser.add_argument("--transformer-checkpoint", type=Path, default=ROOT / "transformer/best_ordered_transformer_v1.pt")
    parser.add_argument("--decoder", type=Path, default=ROOT / "transformer/Model_GEN3_05_AttentionSE_absolute_best_scripted.pt")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--context-frames", type=int, default=CONTEXT, help="Observed frames (1..79; default 60)")
    parser.add_argument("--horizons", type=int, default=HORIZONS, help="Forecast frames (default 20); context plus horizons must fit 80 frames")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or not 1 <= args.context_frames < FRAMES or not 1 <= args.horizons <= FRAMES - args.context_frames:
        raise ValueError("batch-size must be positive; context and horizons must be positive and fit 80 frames")
    inputs = [args.eval_h5, args.transformer_checkpoint, args.decoder]
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)
    paths = output_paths(args.output_dir, inputs)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    pred, persistence, target, originals = [], [], [], []
    with h5py.File(args.eval_h5, "r") as f:
        if "data" not in f or "originals" not in f:
            raise ValueError("H5 must contain data and final-frame originals")
        total, frames = validate_layout(f["data"].shape, f["originals"].shape)
        if frames != 80:
            raise ValueError("Expected exactly 80 frames")
        if "originals_all_frames" not in f:
            raise ValueError("H5 lacks originals_all_frames; regenerate evaluation data from source")
        if f["originals_all_frames"].shape != (total, frames, NUM_X, 3):
            raise ValueError("Invalid originals_all_frames shape")
        indices = sample_indices(total, args.samples, args.seed)
        model = load_transformer(args.transformer_checkpoint, args.device)
        ae = torch.jit.load(str(args.decoder), map_location=args.device).eval()
        converter = FloatConverter()
        with torch.inference_mode():
            for start in tqdm(range(0, len(indices), args.batch_size), desc="Rollout batches"):
                selected = indices[start:start + args.batch_size]
                data = np.asarray(f["data"][selected], dtype=np.float32).reshape(-1, 80, NUM_X, INPUT_DIM)
                all_orig = np.asarray(f["originals_all_frames"][selected], dtype=np.float32)
                final_orig = np.asarray(f["originals"][selected], dtype=np.float32)
                if not np.array_equal(all_orig[:, -1], final_orig):
                    raise ValueError("Final-frame originals disagree with originals_all_frames")
                orig = all_orig[:, args.context_frames:args.context_frames + args.horizons]
                if not np.isfinite(data).all() or not np.isfinite(orig).all():
                    raise ValueError(f"Non-finite data in rows {selected.tolist()}")
                batch = torch.from_numpy(data).to(args.device)
                latent = rollout(model, batch[:, :args.context_frames], args.horizons)
                b = len(selected)
                pred.append(decode(ae, latent.reshape(b * args.horizons, NUM_X, LATENT_DIM), converter).reshape(b, args.horizons, NUM_X, 3))
                target.append(decode(ae, batch[:, args.context_frames:args.context_frames + args.horizons, :, :LATENT_DIM].reshape(b * args.horizons, NUM_X, LATENT_DIM), converter).reshape(b, args.horizons, NUM_X, 3))
                persistence.append(decode(ae, batch[:, args.context_frames - 1, :, :LATENT_DIM], converter))
                originals.append(orig)
    pred, target, persistence, originals = map(np.concatenate, (pred, target, persistence, originals))
    aggregate, rows = [], []
    for h in range(args.horizons):
        summary, per = {}, {}
        for name, value in zip(SCORED_METHODS, (pred[:, h], persistence, target[:, h])):
            summary[name], per[name] = metrics(value, originals[:, h])
        aggregate.append(summary)
        for i, index in enumerate(indices):
            row = {"sample_index": int(index), "horizon": h + 1}
            for name in SCORED_METHODS:
                row.update({f"{name}_{k}": float(v[i]) for k, v in per[name].items()})
            rows.append(row)
    metadata = {"sample_indices": indices.tolist(), "seed": args.seed, "samples": args.samples,
                "inputs": {"eval_h5": str(args.eval_h5.resolve()), "checkpoint": str(args.transformer_checkpoint.resolve()), "decoder": str(args.decoder.resolve())},
                "device": args.device, "batch_size": args.batch_size, "context_frames": args.context_frames, "horizons": args.horizons,
                "reference": "Physical original centroid velocities for each forecast frame.",
                "forecast_metadata": f"Observed fixed per-coordinate xyz and parameter; relative time {args.context_frames}..{args.context_frames + args.horizons - 1}; no future features used.",
                "metric_definitions": {"global_centroid_l2": "sqrt(mean over samples and coordinates of sum of squared component errors)", "global_rmse": "sqrt(mean squared component error)", "global_mae": "mean absolute component error", "mean_vector_l2": "per-sequence mean coordinate vector L2"},
                "per_horizon_vs_physical_original": aggregate}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with paths[0].open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with paths[1].open("x") as handle:
        json.dump(metadata, handle, indent=2, allow_nan=False)
    plot_results(paths[2], aggregate)


if __name__ == "__main__":
    main()