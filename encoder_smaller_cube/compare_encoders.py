#!/usr/bin/env python3
"""Head-to-head reconstruction error: v1 encoder (5x5x5 -> 47) vs v2 (3x3x3 -> latent).

Both encoders are scored on the **same centroids**: the v2 validation rows from
build_dataset.py, traced back to their source frame files through ``file_id`` and
``row``. For each centroid, the script reads the 375-column cube, the stored v1
latents (``latent_1..47``, the exact inputs the v1 transformer used) and the
physical ``original_v{x,y,z}``.

- v1: decode the stored latents -> 375 values (as in transformer/compare_v1_baselines.decode)
- v2: encode -> decode the 81 inner values with the v2 TorchScript model

Metrics (``metrics.py`` = performance_experiments/autoencoder_baseline.errors), in m/s:
- centre vs physical ``original_v*`` (as in the v1 autoencoder baseline)
- all 27 inner points vs unconverted cube values (both models reconstruct these)
plus RMSE in scaled units over the 81 inner values (both) and over 375 values (v1).

v1's encoder was trained on 2M rows drawn from the same source files without a
file-level hold-out, so these frames may have been in its training data. v2 has
never seen them, so the comparison is biased in v1's favour.

    python encoder_smaller_cube/compare_encoders.py \
        --data-dir /Users/kkreth/PycharmProjects/data/encoder_smaller_cube \
        --source-root /Users/kkreth/PycharmProjects/data/Final_Cubed_OG_Data_wLatent \
        --v2-model encoder_smaller_cube/runs/latent10_seed42/best_scripted.pt \
        --output-dir encoder_smaller_cube/comparisons/latent10_seed42
"""
import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from encoder_smaller_cube.console import BOLD, CYAN, GREEN, MAGENTA, get_logger, paint  # noqa: E402
from encoder_smaller_cube.cube_columns import (CENTER_INDEX, FULL_CUBE_COLUMNS, INNER_IN_FULL,  # noqa: E402
                                               SMALL_CUBE_COLUMNS)
from encoder_smaller_cube.metrics import METRIC_KEYS, errors, point_metrics, to_ms  # noqa: E402

log = get_logger("encoder_smaller_cube.compare")
V1_LATENT = tuple(f"latent_{i}" for i in range(1, 48))
ORIGINAL = ("original_vx", "original_vy", "original_vz")


def read_rows(args):
    path, rows = args
    df = pd.read_pickle(path, compression="gzip").iloc[rows]
    return (df[list(FULL_CUBE_COLUMNS)].to_numpy(np.float32), df[list(V1_LATENT)].to_numpy(np.float32),
            df[list(ORIGINAL)].to_numpy(np.float64))


@torch.no_grad()
def run_model(fn, x, device, batch=8192):
    return np.concatenate([fn(torch.from_numpy(x[i:i + batch]).to(device)).cpu().numpy() for i in range(0, len(x), batch)])


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True, help="build_dataset.py output (uses val_small_cube.npz)")
    p.add_argument("--source-root", type=Path, required=True, help="Final_Cubed_OG_Data_wLatent")
    p.add_argument("--v2-model", type=Path, required=True, help="v2 best_scripted.pt")
    p.add_argument("--v1-model", type=Path, default=PROJECT_ROOT / "transformer/Model_GEN3_05_AttentionSE_absolute_best_scripted.pt")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--samples", type=int, help="Use a seeded random subset of validation rows (default: all)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    a = p.parse_args(argv)
    out = a.output_dir / "summary.json"
    if out.exists():
        raise FileExistsError(f"{out} exists; choose a new --output-dir")

    with np.load(a.data_dir / "val_small_cube.npz", allow_pickle=False) as f:
        if tuple(f["columns"].tolist()) != SMALL_CUBE_COLUMNS:
            raise ValueError("Validation column order differs from SMALL_CUBE_COLUMNS")
        cubes81, file_id, rows, files = f["cubes"], f["file_id"], f["row"], f["source_files"]
    idx = np.arange(len(cubes81))
    if a.samples is not None:
        if not 1 <= a.samples <= len(idx):
            raise ValueError(f"--samples must be 1..{len(idx)}")
        idx = np.sort(np.random.default_rng(a.seed).choice(len(idx), a.samples, replace=False))
    order = idx[np.lexsort((rows[idx], file_id[idx]))]
    groups = [(str(a.source_root / files[fid]), rows[order[file_id[order] == fid]]) for fid in np.unique(file_id[order])]
    log.info(paint("Encoder comparison: v1 (375 -> 47) vs v2 (81 -> latent)", BOLD, MAGENTA))
    log.info(f"{len(order):,} validation centroids from {len(groups)} source files")
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        parts = list(tqdm(pool.map(read_rows, groups), total=len(groups), desc="  reading sources", unit="file", dynamic_ncols=True))
    full = np.concatenate([q[0] for q in parts])
    v1_latent = np.concatenate([q[1] for q in parts])
    original = np.concatenate([q[2] for q in parts])
    inner = full[:, INNER_IN_FULL]
    if not np.array_equal(inner, cubes81[order]):
        raise ValueError("Source rows do not match the stored v2 validation cubes (provenance mismatch)")

    device = torch.device(a.device)
    v1 = torch.jit.load(str(a.v1_model), map_location=device).eval()
    v2 = torch.jit.load(str(a.v2_model), map_location=device).eval()
    v1_full = run_model(v1.decode, v1_latent, device)
    v2_inner = run_model(lambda x: v2.decode(v2.encode(x)), inner, device)
    v1_inner = v1_full[:, INNER_IN_FULL]
    c = slice(CENTER_INDEX, CENTER_INDEX + 3)
    centre_gap = float(np.abs(to_ms(inner[:, c]) - original).max())

    def rmse(pred, truth):
        return float(np.sqrt(np.mean((pred.astype(np.float64) - truth) ** 2)))

    results = {}
    for name, pred_inner, extra in (("v1_5x5x5_latent47", v1_inner, {"rmse_scaled_all_375": rmse(v1_full, full)}),
                                    ("v2_3x3x3_latent%d" % v2.latent_dim, v2_inner, {})):
        results[name] = {"centre_vs_physical_original_m_per_s": errors(to_ms(pred_inner[:, c]), original),
                         "inner_27_points_m_per_s": point_metrics(pred_inner, inner),
                         "rmse_scaled_inner_81": rmse(pred_inner, inner), **extra}
    names = list(results)
    ratio = {k: results[names[1]]["centre_vs_physical_original_m_per_s"][k] / results[names[0]]["centre_vs_physical_original_m_per_s"][k]
             for k in METRIC_KEYS}
    summary = {"samples": len(order), "source_files": len(groups), "seed": a.seed,
               "population": "v2 validation rows (frame files disjoint from v2 training; may be in v1 training)",
               "v1_model": str(a.v1_model.resolve()), "v1_sha256": sha256(a.v1_model),
               "v2_model": str(a.v2_model.resolve()), "v2_sha256": sha256(a.v2_model),
               "v1_input": "stored latent_1..47 decoded (what the v1 transformer consumed)",
               "max_abs_unconverted_centre_minus_original_m_per_s": centre_gap,
               "results": results, "v2_over_v1_centre_ratio": ratio,
               "metric_definitions": "performance_experiments/autoencoder_baseline.errors; m/s via FloatConverter"}
    a.output_dir.mkdir(parents=True, exist_ok=True)
    with out.open("x") as h:
        json.dump(summary, h, indent=2, allow_nan=False)

    log.info(f"{'metric (m/s)':<34}{'v1 5x5x5->47':>16}{'v2 3x3x3->' + str(v2.latent_dim):>16}{'v2/v1':>9}")
    for group in ("centre_vs_physical_original_m_per_s", "inner_27_points_m_per_s"):
        log.info(paint(group, BOLD))
        for k in METRIC_KEYS:
            x1, x2 = results[names[0]][group][k], results[names[1]][group][k]
            log.info(f"  {k:<32}{x1:>16.3e}{paint(format(x2, '>16.3e'), CYAN)}{x2 / x1:>9.1f}")
    log.info(f"  {'rmse scaled, inner 81':<32}{results[names[0]]['rmse_scaled_inner_81']:>16.3e}"
             f"{paint(format(results[names[1]]['rmse_scaled_inner_81'], '>16.3e'), CYAN)}")
    log.info(paint("wrote ", GREEN) + str(out))


if __name__ == "__main__":
    main()
