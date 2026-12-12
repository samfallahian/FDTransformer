"""Compare last-frame v1 predictions and baselines against physical originals.

Example: python transformer/compare_v1_baselines.py --eval-h5 evaluation.h5
    --output-dir comparison --samples 2 --device cpu

Only load trusted checkpoints: the v1 checkpoint contains pickled Python objects.
"""
import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from helpers.TransformLatent import FloatConverter
from transformer.transformer_model_v1 import OrderedTransformerV1

NUM_X = 26
LATENT_DIM = 47
INPUT_DIM = 52
TRIPLET = 62
METHODS = ("teacher_forced_v1", "previous_frame_persistence", "target_ae_reconstruction")
EXTERNAL = {"global_centroid_l2": 0.053673, "global_rmse": 0.030988, "global_mae": 0.020258}


def sample_indices(total, count, seed):
    if total < 1 or count < 1 or count > total or seed < 0:
        raise ValueError("Require total >= count >= 1 and a nonnegative seed")
    return np.sort(np.random.default_rng(seed).choice(total, count, replace=False))


def validate_layout(data_shape, originals_shape):
    if len(data_shape) == 4 and data_shape[2:] == (NUM_X, INPUT_DIM):
        n, t = data_shape[:2]
    elif len(data_shape) == 3 and data_shape[-1] == INPUT_DIM and data_shape[1] % NUM_X == 0:
        n, t = data_shape[0], data_shape[1] // NUM_X
    else:
        raise ValueError(f"Invalid data shape {data_shape}; expected (N,T,26,52) or (N,T*26,52)")
    if n < 1 or t < 2 or originals_shape != (n, NUM_X, 3):
        raise ValueError(f"Need at least two frames and originals shape ({n},26,3); got {originals_shape}")
    return n, t


def aligned_latents(batch, output):
    """Return evaluator-aligned predictions, previous-frame and target latents."""
    if batch.ndim != 3 or batch.shape[2] != INPUT_DIM or batch.shape[1] < 2 * NUM_X or batch.shape[1] % NUM_X:
        raise ValueError("Invalid flattened input shape")
    if tuple(output.shape) != (batch.shape[0], batch.shape[1] - 1, LATENT_DIM):
        raise ValueError("Transformer output shape does not match next-token alignment")
    start = batch.shape[1] - NUM_X
    return (output[:, start - 1:batch.shape[1] - 1],
            batch[:, start - NUM_X:start, :LATENT_DIM],
            batch[:, start:, :LATENT_DIM])


def metrics(prediction, truth):
    prediction = np.asarray(prediction, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    if prediction.shape != truth.shape or prediction.ndim != 3 or prediction.shape[0] == 0 or prediction.shape[1] == 0 or prediction.shape[2] != 3:
        raise ValueError("Predictions and originals must have matching nonempty (N,X,3) shapes")
    if not np.isfinite(prediction).all() or not np.isfinite(truth).all():
        raise ValueError("Predictions and originals must be finite")
    err = prediction - truth
    vector_l2 = np.linalg.norm(err, axis=2)
    per = {"mean_vector_l2": vector_l2.mean(axis=1),
           "rmse": np.sqrt(np.mean(err ** 2, axis=(1, 2))),
           "mae": np.mean(np.abs(err), axis=(1, 2))}
    glob = {"global_centroid_l2": float(np.sqrt(np.mean(np.sum(err ** 2, axis=2)))),
            "global_rmse": float(np.sqrt(np.mean(err ** 2))),
            "global_mae": float(np.mean(np.abs(err)))}
    if not all(np.isfinite(v).all() for v in per.values()) or not np.isfinite(list(glob.values())).all():
        raise ValueError("Non-finite error metrics")
    return glob, per


def load_transformer(path, device):
    # Older checkpoints refer to the training module by its script name.
    import transformer.transformer_model_v1 as model_module
    sys.modules.setdefault("transformer_model_v1", model_module)
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected v1 checkpoint dictionary")
    if "model" in checkpoint:
        model = checkpoint["model"]
        model = getattr(model, "_orig_mod", getattr(model, "module", model))
    elif "config" in checkpoint and "model_state_dict" in checkpoint:
        model = OrderedTransformerV1(SimpleNamespace(**checkpoint["config"]))
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        raise ValueError("Checkpoint lacks model or config and model_state_dict")
    return model.to(device).eval()


def decode(ae, latents, converter):
    b, x, d = latents.shape
    if d != LATENT_DIM:
        raise ValueError("Invalid latent dimension")
    decoded = ae.decode(latents.reshape(-1, d))
    if tuple(decoded.shape) != (b * x, 375):
        raise ValueError(f"Decoder must return (N,375), got {tuple(decoded.shape)}")
    result = (decoded.reshape(b, x, 125, 3)[:, :, TRIPLET, :] - converter.shift) / converter.scale
    result = result.float().cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Decoder returned non-finite physical velocities")
    return result


def check_outputs(output_dir, inputs):
    paths = [output_dir / name for name in ("per_sequence.csv", "summary.json", "global_metrics.png", "sequence_distributions.png")]
    for path in paths:
        for source in inputs:
            if path.resolve() == source.resolve() or (path.exists() and source.exists() and path.samefile(source)):
                raise ValueError(f"Output would overwrite input: {path}")
        if path.exists():
            raise FileExistsError(f"Output already exists: {path}")
    return paths


def plot_results(paths, aggregates, per_method):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["v1 teacher-forced", "Persistence\n(previous frame)", "AE target\nreconstruction"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    for ax, key, title in zip(axes, EXTERNAL, ("Global centroid L2", "Global component RMSE", "Global component MAE")):
        ax.bar(labels, [aggregates[m]["global"][key] for m in METHODS])
        ax.axhline(EXTERNAL[key], color="red", linestyle="--", label="Results.MD AE, separate cohort")
        ax.set_title(title)
        ax.set_ylabel("m/s")
        ax.tick_params(axis="x", labelrotation=15)
        ax.legend(fontsize="small")
    fig.suptitle("Last frame: v1 teacher-forced (observed earlier target-frame tokens)")
    fig.tight_layout()
    fig.savefig(paths[2], dpi=600)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    for ax, key, title in zip(axes, ("mean_vector_l2", "rmse", "mae"), ("Mean coordinate vector L2", "Component RMSE", "Component MAE")):
        ax.boxplot([per_method[m][key] for m in METHODS], tick_labels=labels, showfliers=False)
        ax.set_title(title + " per sequence")
        ax.set_ylabel("m/s")
        ax.tick_params(axis="x", labelrotation=15)
    fig.suptitle("Last frame: v1 teacher-forced, not a free rollout")
    fig.tight_layout()
    fig.savefig(paths[3], dpi=600)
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
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    inputs = [args.eval_h5, args.transformer_checkpoint, args.decoder]
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(f"Input file not found: {path}")
    outputs = check_outputs(args.output_dir, inputs)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    with h5py.File(args.eval_h5, "r") as f:
        if "data" not in f or "originals" not in f:
            raise ValueError("Evaluation H5 must contain data and physical originals; no decoded-truth fallback")
        total, num_time = validate_layout(f["data"].shape, f["originals"].shape)
        indices = sample_indices(total, args.samples, args.seed)
        model = load_transformer(args.transformer_checkpoint, args.device)
        ae = torch.jit.load(str(args.decoder), map_location=args.device).eval()
        converter = FloatConverter()
        predictions = {name: [] for name in METHODS}
        truths = []
        with torch.inference_mode():
            for start in tqdm(range(0, len(indices), args.batch_size), desc="Evaluating batches", unit="batch"):
                chosen = indices[start:start + args.batch_size]
                data = np.asarray(f["data"][chosen], dtype=np.float32).reshape(len(chosen), -1, INPUT_DIM)
                truth = np.asarray(f["originals"][chosen], dtype=np.float32)
                if not np.isfinite(data).all() or not np.isfinite(truth).all():
                    raise ValueError(f"Non-finite data or originals in rows {chosen.tolist()}")
                batch = torch.from_numpy(data).to(args.device)
                output = model(batch[:, :-1, :])
                for name, latents in zip(METHODS, aligned_latents(batch, output)):
                    if not torch.isfinite(latents).all().item():
                        raise ValueError(f"Non-finite latents for {name}")
                    predictions[name].append(decode(ae, latents, converter))
                truths.append(truth)
    truth = np.concatenate(truths)
    aggregate, per_method = {}, {}
    for name in METHODS:
        glob, per = metrics(np.concatenate(predictions[name]), truth)
        per_method[name] = per
        aggregate[name] = {"global": glob, "per_sequence": {key: {"mean": float(v.mean()), **{f"p{p}": float(np.percentile(v, p)) for p in (25, 50, 75, 95, 99)}} for key, v in per.items()}}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with outputs[0].open("x", newline="") as handle:
        fields = ["sample_index"] + [f"{m}_{k}" for m in METHODS for k in ("mean_vector_l2", "rmse", "mae")]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for i, index in enumerate(indices):
            writer.writerow({"sample_index": int(index), **{f"{m}_{k}": float(v[i]) for m in METHODS for k, v in per_method[m].items()}})
    metadata = {"inputs": {"evaluation_h5": str(args.eval_h5.resolve()), "transformer_checkpoint": str(args.transformer_checkpoint.resolve()), "decoder": str(args.decoder.resolve())},
                "seed": args.seed, "sample_count": len(indices), "population_rows": total, "sample_indices": indices.tolist(), "num_time": num_time, "num_x": NUM_X, "batch_size": args.batch_size, "device": args.device, "torch_version": torch.__version__, "numpy_version": np.__version__, "units": "m/s", "decoder_triplet_index": TRIPLET,
                "normalization": {"scale": converter.scale, "shift": converter.shift},
                "teacher_forcing": "Output j-1 predicts target j; earlier observed final-frame tokens are inputs. Not a free rollout.",
                "persistence": "Decoded previous frame at the same X; one-step special case, not the published multi-horizon experiment.",
                "metric_definitions": {"global_centroid_l2": "sqrt(mean over sequences and X of sum of squared component errors)", "global_rmse": "sqrt(mean squared component error over sequences, X and components)", "global_mae": "mean absolute component error over sequences, X and components", "mean_vector_l2": "per sequence mean over X of Euclidean component error", "rmse": "per sequence root mean squared component error over X and components", "mae": "per sequence mean absolute component error over X and components"},
                "external_baseline": {"source": "documentation/Results.MD centroid encoder baseline; separate cohort, not paired", "global": EXTERNAL}, "methods": aggregate}
    with outputs[1].open("x") as handle:
        json.dump(metadata, handle, indent=2, allow_nan=False)
    plot_results(outputs, aggregate, per_method)
    print(f"Saved comparison to {args.output_dir}")


if __name__ == "__main__":
    main()