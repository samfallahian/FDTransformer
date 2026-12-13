#!/usr/bin/env python3
"""Free-running (autoregressive) rollout of the small-cube transformer over long horizons.

Same protocol as v1's ``transformer/compare_v1_rollout.py``: the windows of
``evaluation_all_frames_1000.h5`` (picked with v1's ``sample_indices``, seed 42),
``--context-frames`` observed frames, then ``--horizons`` frames generated token by
token (26 per frame) from the model's own predictions. Every horizon is scored
against the stored physical centroid velocities (``originals_all_frames``) with
v1's rollout metrics (``compare_v1_baselines.metrics``).

Methods scored at every horizon:
  transformer         free-running, using the checkpoint's own objective/scaling
                      (delta and --normalize are read from the checkpoint)
  linear              free-running least-squares baseline from the checkpoint's
                      reference fit (last 3 same-x changes + x-1 neighbour's change
                      into the frame being generated, which is now its own guess)
  latent_persistence  decoded last observed latent, held fixed (v1's "fixed_persistence")
  true_persistence    last observed physical velocity, held fixed
  ceiling             decoded true latent of each target frame (encoder limit)

Paired bootstrap (resampling windows) gives 95% intervals on the transformer's
error ratio to each baseline at every horizon. If v1's rollout summary for the
same setting is found, its numbers are reported alongside, with a check that
the window indices match.

Generation uses a key/value cache built from the model's own weights (identical
to the full forward pass; see the unit test), so long rollouts stay fast.
Metadata of generated tokens comes from the observed context (x, y, z, parameter)
plus relative time from the window grid; no future values are used.
Load only trusted checkpoints.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT, PROJECT_ROOT / "transformer"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from encoder_smaller_cube.console import BOLD, CYAN, GREEN, MAGENTA, RED, YELLOW, get_logger, paint, rainbow  # noqa: E402
from encoder_smaller_cube.cube_columns import CENTER_INDEX  # noqa: E402
from encoder_smaller_cube.metrics import to_ms  # noqa: E402
from transformer.compare_v1_baselines import metrics, sample_indices  # noqa: E402
from transformer_model_v1 import OrderedTransformerV1  # noqa: E402
from transformer_smaller_cube.common import META_DIM, NUM_TIME, NUM_X, LatentField, load_manifest  # noqa: E402
from transformer_smaller_cube.train import LINEAR_HISTORY, ModelConfig, make_norm  # noqa: E402

log = get_logger("transformer_smaller_cube.rollout")
METHODS = ("transformer", "linear", "latent_persistence", "true_persistence", "ceiling")
BASELINES = ("linear", "latent_persistence", "true_persistence")
V1_REFERENCE = {(60, 20): "performance_experiments/v1_rollout_physical_1000/summary.json",
                (1, 79): "performance_experiments/v1_rollout_physical_79_100/summary.json"}
REPORT_HORIZONS = (1, 2, 5, 10, 20, 40, 60, 79)


class CachedRunner:
    """Incremental forward pass of OrderedTransformerV1 with a key/value cache (eval mode only).

    Re-implements ``nn.TransformerEncoderLayer`` (norm_first, GELU) with the module's own weights.
    """

    def __init__(self, model):
        if model.training:
            raise ValueError("CachedRunner requires model.eval()")
        self.m = model
        self.heads = model.config.N_HEADS
        self.cache = None
        self.pos = 0

    def _layer(self, layer, x, i, causal):
        sa = layer.self_attn
        b, t, e = x.shape
        dh = e // self.heads
        h = layer.norm1(x)
        q, k, v = F.linear(h, sa.in_proj_weight, sa.in_proj_bias).chunk(3, dim=-1)
        q, k, v = (z.reshape(b, t, self.heads, dh).transpose(1, 2) for z in (q, k, v))
        if self.cache[i] is not None:
            k = torch.cat([self.cache[i][0], k], dim=2)
            v = torch.cat([self.cache[i][1], v], dim=2)
        self.cache[i] = (k, v)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        x = x + sa.out_proj(a.transpose(1, 2).reshape(b, t, e))
        return x + layer.linear2(layer.activation(layer.linear1(layer.norm2(x))))

    def _run(self, x, causal):
        t = x.shape[1]
        ids = slice(self.pos, self.pos + t)
        x = self.m.input_projection(x) + self.m.time_embeddings(self.m.time_ids[ids]) + self.m.space_embeddings(self.m.space_ids[ids])
        for i, blk in enumerate(self.m.blocks):
            x = self._layer(blk.layer, x, i, causal)
        self.pos += t
        return self.m.output_head(self.m.ln_f(x))

    def prefill(self, x):
        """Run the observed context (B, T, D); returns outputs for every position (B, T, L)."""
        self.cache, self.pos = [None] * len(self.m.blocks), 0
        return self._run(x, causal=True)

    def step(self, x):
        """Append one token (B, 1, D); returns its output (B, 1, L)."""
        return self._run(x, causal=False)


def build_meta(context, context_frames, horizons):
    """Metadata for generated tokens: per-x coordinates and parameter from the last observed frame,
    relative time from the window grid. Returns (B, horizons, 26, META_DIM)."""
    meta = context[:, -1, :, -META_DIM:].clone()                        # (B, 26, 5)
    out = meta[:, None].repeat(1, horizons, 1, 1)
    out[..., 3] = torch.arange(context_frames, context_frames + horizons, device=context.device,
                               dtype=context.dtype)[None, :, None]
    return out


@torch.no_grad()
def transformer_rollout(model, tokens, context_frames, horizons, latent_dim, delta, norm):
    """Free-running generation. tokens: (B, 80, 26, D) raw (only the context is read). Returns (B, H, 26, L)."""
    b = len(tokens)
    ctx = tokens[:, :context_frames]
    meta = build_meta(ctx, context_frames, horizons)
    lat = torch.cat([ctx[..., :latent_dim], ctx.new_zeros(b, horizons, NUM_X, latent_dim)], 1)   # filled as generated
    scale = shift = None
    if norm is not None:
        scale, shift = norm["out_scale"], norm["out_shift"]

    def standardise(x):
        return (x - norm["in_mean"]) / norm["in_std"] if norm is not None else x

    runner = CachedRunner(model)
    out = runner.prefill(standardise(ctx.reshape(b, -1, ctx.shape[-1])))[:, -1]
    for i in range(horizons * NUM_X):
        frame, x = context_frames + i // NUM_X, i % NUM_X
        pos = frame * NUM_X + x                                          # index of the token being predicted
        o = out * scale[pos - 1] + shift if norm is not None else out
        z = lat[:, frame - 1, x] + o if delta else o
        lat[:, frame, x] = z
        if i + 1 < horizons * NUM_X:
            tok = torch.cat([z, meta[:, frame - context_frames, x]], -1)[:, None]
            out = runner.step(standardise(tok))[:, -1]
    return lat[:, context_frames:]


@torch.no_grad()
def linear_rollout(latents, weights, context_frames, horizons):
    """Free-running linear baseline. latents: (B, 80, 26, L) (only the context is read). Returns (B, H, 26, L)."""
    b, _, nx, l = latents.shape
    z = torch.cat([latents[:, :context_frames], latents.new_zeros(b, horizons, nx, l)], 1)
    for t in range(context_frames, context_frames + horizons):
        hist = [(z[:, t - 1 - i] - z[:, t - 2 - i]) if t - 2 - i >= 0 else z.new_zeros(b, nx, l)
                for i in range(LINEAR_HISTORY)]
        for x in range(nx):
            nb = z[:, t, x - 1] - z[:, t - 1, x - 1] if x > 0 else z.new_zeros(b, l)
            feat = torch.cat([h[:, x] for h in hist] + [nb, z.new_ones(b, 1)], -1)
            z[:, t, x] = z[:, t - 1, x] + feat @ weights
    return z[:, context_frames:]


def load_checkpoint(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)            # trusted checkpoints only
    cfg = ModelConfig(int(ck["config"]["LATENT_DIM"]))
    if cfg.as_dict() != ck["config"]:
        raise ValueError(f"Checkpoint config {ck['config']} differs from ModelConfig {cfg.as_dict()}")
    model = OrderedTransformerV1(cfg)
    model.load_state_dict(ck["model_state_dict"])
    ref = ck.get("reference")
    if ref is None:
        raise ValueError("Checkpoint has no reference statistics / linear baseline (trained before they were added)")
    ref = {k: v.cpu() if torch.is_tensor(v) else v for k, v in ref.items()}
    return model.to(device).eval(), ck, ref


def bootstrap_ratio(sse_a, sse_b, n_boot, rng):
    """95% interval of sqrt(sum sse_a / sum sse_b) over windows resampled with replacement."""
    idx = rng.integers(0, len(sse_a), size=(n_boot, len(sse_a)))
    r = np.sqrt(sse_a[idx].sum(1) / sse_b[idx].sum(1))
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def plot(path, per_h, v1, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hs = np.arange(1, len(per_h) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, key, name in zip(axes, ("global_centroid_l2", "global_rmse", "global_mae"),
                             ("Centroid L2 (RMS vector)", "Component RMSE", "Component MAE")):
        for m in METHODS:
            ax.plot(hs, [r[m][key] for r in per_h], label=m, lw=2 if m == "transformer" else 1.2)
        if v1 is not None:
            ax.plot(hs[:len(v1)], [r["autoregressive_v1"][key] for r in v1][:len(hs)], "k--", lw=1, label="v1 (5x5x5) rollout")
        ax.set(title=name, xlabel="forecast horizon (frames)", ylabel="m/s vs physical centroid")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--field-dir", type=Path, required=True)
    p.add_argument("--eval-index", type=Path, required=True, help="index_v1_windows.py output for the evaluation h5")
    p.add_argument("--eval-h5", type=Path, required=True, help="evaluation_all_frames_1000.h5 (physical originals)")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--context-frames", type=int, default=60)
    p.add_argument("--horizons", type=int, default=20)
    p.add_argument("--samples", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--v1-reference", type=Path, help="v1 rollout summary.json for the same setting (default: auto)")
    p.add_argument("--device", default="mps", choices=("cpu", "cuda", "mps"))
    p.add_argument("--no-progress", action="store_true")
    a = p.parse_args(argv)
    if not 1 <= a.context_frames < NUM_TIME or not 1 <= a.horizons <= NUM_TIME - a.context_frames:
        raise ValueError("context and horizons must be positive and fit 80 frames")
    if min(a.samples, a.batch_size, a.bootstrap) < 1:
        raise ValueError("samples, batch-size and bootstrap must be positive")
    paths = {k: a.output_dir / n for k, n in (("summary", "summary.json"), ("per_horizon", "per_horizon.csv"),
                                              ("per_sequence", "per_sequence.csv"), ("plot", "horizon_metrics.png"))}
    for path in paths.values():
        if path.exists():
            raise FileExistsError(f"{path} exists; choose a new --output-dir")

    device = torch.device(a.device)
    progress = not a.no_progress
    model, ck, ref = load_checkpoint(a.checkpoint, device)
    latent_dim = model.config.LATENT_DIM
    delta, normalize = bool(ck.get("predict_delta", False)), bool(ck.get("normalize", False))
    norm = make_norm(ref, latent_dim, delta, device) if normalize else None
    weights = ref["linear_weights"].to(device)
    manifest = load_manifest(a.field_dir)
    if int(manifest["latent_dim"]) != latent_dim:
        raise ValueError("Field latent_dim differs from the checkpoint")
    decoder = torch.jit.load(manifest["encoder"], map_location=device).eval()
    centre_index = int(manifest.get("centre_index", CENTER_INDEX))
    large = manifest.get("latent_source") == "stored"
    size_label = "Large 5x5x5 control" if large else "Small-cube"
    field = LatentField(a.field_dir)

    log.info(rainbow("=" * 78))
    log.info(rainbow(f"FREE-RUNNING ROLLOUT  {a.context_frames} observed -> {a.horizons} generated frames"))
    log.info(rainbow(f"checkpoint {a.checkpoint} (epoch {ck.get('epoch', '?')})"))
    log.info(rainbow("=" * 78))
    log.info(rainbow(f"INPUT SIZE: {'LARGE 5x5x5 CONTROL (stored v1 latents)' if large else 'SMALL 3x3x3 (v2 encoder latents)'}"))
    log.info(paint(f"objective {'DELTA' if delta else 'ABSOLUTE'} | scaling {'NORMALIZED' if normalize else 'RAW'}", BOLD, CYAN)
             + f" | device {device} | batch {a.batch_size} | bootstrap {a.bootstrap}")

    with np.load(a.eval_index, allow_pickle=False) as f:
        cases = [str(c) for c in f["cases"]]
        idx = {k: f[k] for k in ("row", "case", "yi", "zi", "start")}
    row_pos = {int(r): i for i, r in enumerate(idx["row"])}
    with h5py.File(a.eval_h5, "r") as h:
        total = h["originals_all_frames"].shape[0]
        indices = sample_indices(total, a.samples, a.seed)
        missing = [int(r) for r in indices if int(r) not in row_pos]
        if missing:
            raise ValueError(f"{len(missing)} sampled rows are not in the evaluation index, e.g. {missing[:5]}")
        originals = np.asarray(h["originals_all_frames"][np.sort(indices)], dtype=np.float64)   # (N, 80, 26, 3) m/s
    log.info(f"{len(indices):,} windows (v1 sample_indices, seed {a.seed}) of {total:,} | context {a.context_frames} | "
             f"horizons {a.horizons}")

    def decode_ms(lat):                                                   # (..., 26, L) -> (..., 26, 3) m/s
        flat = lat.reshape(-1, latent_dim)
        c = decoder.decode(flat)[:, centre_index:centre_index + 3]
        return to_ms(c.detach().cpu().numpy()).reshape(*lat.shape[:-1], 3)

    hs = slice(a.context_frames, a.context_frames + a.horizons)
    store = {m: [] for m in METHODS}
    t0 = time.perf_counter()
    for s in tqdm(range(0, len(indices), a.batch_size), desc="rollout batches", unit="batch", dynamic_ncols=True,
                  disable=not progress):
        rows = indices[s:s + a.batch_size]
        win = []
        for r in rows:
            j = row_pos[int(r)]
            tok, centre = field.window(cases[idx["case"][j]], int(idx["yi"][j]), int(idx["zi"][j]), int(idx["start"][j]))
            win.append(tok)
        tokens = torch.from_numpy(np.stack(win)).to(device)
        lat_true = tokens[..., :latent_dim]
        store["transformer"].append(decode_ms(transformer_rollout(model, tokens, a.context_frames, a.horizons, latent_dim, delta, norm)))
        store["linear"].append(decode_ms(linear_rollout(lat_true, weights, a.context_frames, a.horizons)))
        store["latent_persistence"].append(np.repeat(decode_ms(lat_true[:, a.context_frames - 1])[:, None], a.horizons, 1))
        store["ceiling"].append(decode_ms(lat_true[:, hs]))
    elapsed = time.perf_counter() - t0
    pred = {m: np.concatenate(v) for m, v in store.items() if v}
    truth = originals[:, hs]                                              # (N, H, 26, 3)
    pred["true_persistence"] = np.repeat(originals[:, a.context_frames - 1][:, None], a.horizons, 1)

    rng = np.random.default_rng(a.seed)
    per_h, seq_rows, csv_rows = [], [], []
    for h in range(a.horizons):
        entry, sse = {}, {}
        for m in METHODS:
            glob, per = metrics(pred[m][:, h], truth[:, h])
            entry[m] = glob
            sse[m] = np.sum((pred[m][:, h] - truth[:, h]) ** 2, axis=(1, 2))
            for i, r in enumerate(np.sort(indices)):
                seq_rows.append({"sample_index": int(r), "horizon": h + 1, "method": m,
                                 **{k: float(v[i]) for k, v in per.items()}})
        entry["transformer_ratio"] = {}
        for bl in BASELINES:
            lo, hi = bootstrap_ratio(sse["transformer"], sse[bl], a.bootstrap, rng)
            entry["transformer_ratio"][bl] = {"ratio": entry["transformer"]["global_centroid_l2"] / entry[bl]["global_centroid_l2"],
                                              "ci95": [lo, hi]}
        per_h.append(entry)
        csv_rows.append({"horizon": h + 1, **{f"{m}_{k}": entry[m][k] for m in METHODS for k in entry[m]},
                         **{f"ratio_vs_{bl}": entry["transformer_ratio"][bl]["ratio"] for bl in BASELINES},
                         **{f"ratio_vs_{bl}_ci_lo": entry["transformer_ratio"][bl]["ci95"][0] for bl in BASELINES},
                         **{f"ratio_vs_{bl}_ci_hi": entry["transformer_ratio"][bl]["ci95"][1] for bl in BASELINES}})

    v1, v1_info = None, None
    v1_path = a.v1_reference or (PROJECT_ROOT / V1_REFERENCE[(a.context_frames, a.horizons)]
                                 if (a.context_frames, a.horizons) in V1_REFERENCE else None)
    if v1_path is not None and Path(v1_path).is_file():
        v1s = json.loads(Path(v1_path).read_text())
        if v1s.get("context_frames") == a.context_frames:
            v1 = v1s["per_horizon_vs_physical_original"][:a.horizons]
            v1_info = {"path": str(v1_path), "samples": v1s.get("samples"),
                       "same_windows": sorted(v1s.get("sample_indices", [])) == sorted(int(i) for i in indices)}

    hdr = f"{'h':>3} | {'transformer':>11} | {'linear':>9} | {'latent pers':>11} | {'true pers':>9} | {'ceiling':>9}" + (f" | {'v1 5x5x5':>9}" if v1 else "") + " | ratio vs linear [95% CI]"
    log.info(paint("free-running centroid L2 (m/s) vs physical originals", BOLD, MAGENTA))
    log.info(hdr)
    for hh in [h for h in REPORT_HORIZONS if h <= a.horizons] + ([a.horizons] if a.horizons not in REPORT_HORIZONS else []):
        e = per_h[hh - 1]
        l2 = {m: e[m]["global_centroid_l2"] for m in METHODS}
        r = e["transformer_ratio"]["linear"]
        colour = GREEN if r["ci95"][1] < 1 else RED if r["ci95"][0] > 1 else YELLOW
        t_col = GREEN if l2["transformer"] < min(l2["linear"], l2["latent_persistence"], l2["true_persistence"]) else YELLOW
        log.info(f"{hh:>3} | " + paint(f"{l2['transformer']:11.4e}", t_col) + f" | {l2['linear']:9.3e} | {l2['latent_persistence']:11.3e} | "
                 f"{l2['true_persistence']:9.3e} | {l2['ceiling']:9.3e}"
                 + (f" | {v1[hh - 1]['autoregressive_v1']['global_centroid_l2']:9.3e}" if v1 and hh <= len(v1) else "")
                 + " | " + paint(f"{r['ratio']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]", colour))
    log.info("ratio < 1 = transformer better; green = whole 95% interval below 1, red = above 1, yellow = not resolved")

    a.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {"checkpoint": str(a.checkpoint.resolve()), "checkpoint_epoch": ck.get("epoch"), "objective": "delta" if delta else "absolute",
               "scaling": "normalized" if normalize else "raw", "field": str(a.field_dir.resolve()),
               "latent_source": manifest.get("latent_source", "encode"), "centre_index": centre_index,
               "encoder_sha256": manifest.get("encoder_sha256"), "eval_h5": str(a.eval_h5.resolve()),
               "context_frames": a.context_frames, "horizons": a.horizons, "samples": len(indices), "seed": a.seed,
               "sample_indices": [int(i) for i in np.sort(indices)], "bootstrap": a.bootstrap, "device": str(device),
               "batch_size": a.batch_size, "seconds": elapsed, "linear_history": LINEAR_HISTORY,
               "reference": "physical original centroid velocities (originals_all_frames) for each forecast frame",
               "metric_definitions": "transformer/compare_v1_baselines.metrics (as v1's compare_v1_rollout.py)",
               "methods": {"transformer": "free-running, checkpoint objective and scaling",
                           "linear": "free-running least squares (checkpoint reference fit)",
                           "latent_persistence": "decoded last observed small-cube latent, fixed (v1's fixed_persistence analogue)",
                           "true_persistence": "last observed physical velocity, fixed",
                           "ceiling": "decoded true small-cube latent of each target frame"},
               "v1_reference": v1_info, "v1_per_horizon": v1, "per_horizon": per_h}
    paths["summary"].write_text(json.dumps(summary, indent=2, allow_nan=False))
    for key, rows_ in (("per_horizon", csv_rows), ("per_sequence", seq_rows)):
        with paths[key].open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows_[0]))
            w.writeheader()
            w.writerows(rows_)
    plot(paths["plot"], per_h, v1, f"{size_label} free-running rollout, {a.context_frames} -> {a.horizons} frames, "
                                   f"{len(indices)} windows")
    log.info(paint("Done", BOLD, GREEN) + f" in {elapsed / 60:.1f} min | outputs in {a.output_dir}"
             + (f" | v1 windows identical: {v1_info['same_windows']}" if v1_info else ""))
    log.info(rainbow("ROLLOUT EVALUATION COMPLETE"))


if __name__ == "__main__":
    main()
