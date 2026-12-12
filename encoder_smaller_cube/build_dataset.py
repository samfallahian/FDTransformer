#!/usr/bin/env python3
"""Build train/validation sets of 3x3x3 velocity cubes from existing 5x5x5 cube files.

Randomly selects source frame files (one ``.pkl.gz`` per flow-speed/time step),
assigns each selected file to exactly one split (so train and validation never
share a frame file), samples rows (centroids) from each file, and keeps only the
81 inner-cube velocity columns. Each split is written as a compressed ``.npz``:

- ``cubes``   float32 (N, 81) -- scaled velocities, order in ``columns``
- ``xyz``     int32   (N, 3)  -- centroid grid coordinates
- ``time``    float32 (N,)    -- simulation time column
- ``file_id`` int32   (N,)    -- index into ``source_files``
- ``row``     int64   (N,)    -- row index inside that source file
- ``columns``, ``source_files`` (strings)

A ``manifest.json`` records arguments, seed, counts and per-split speed coverage.
Example:

    python encoder_smaller_cube/build_dataset.py \
        --source-root /Users/kkreth/PycharmProjects/data/Final_Cubed_OG_Data_wLatent \
        --output-dir  /Users/kkreth/PycharmProjects/data/encoder_smaller_cube
"""
import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from encoder_smaller_cube.console import BOLD, GREEN, MAGENTA, get_logger, paint  # noqa: E402
from encoder_smaller_cube.cube_columns import SMALL_CUBE_COLUMNS  # noqa: E402

log = get_logger("encoder_smaller_cube.build")

META_COLUMNS = ("x", "y", "z", "time")


def list_source_files(root):
    files = sorted(p for p in Path(root).rglob("*.pkl.gz") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No .pkl.gz files under {root}")
    return files


def plan_files(files, n_train, n_val, rows_per_file, seed):
    """Pick disjoint file sets for each split. Returns (train_files, val_files)."""
    need = -(-n_train // rows_per_file) + -(-n_val // rows_per_file)
    if need > len(files):
        raise ValueError(f"Need {need} files at {rows_per_file} rows/file but only {len(files)} exist; "
                         "increase --rows-per-file")
    rng = np.random.default_rng(seed)
    chosen = [files[i] for i in rng.permutation(len(files))[:need]]
    k = -(-n_train // rows_per_file)
    return chosen[:k], chosen[k:]


def sample_file(args):
    path, n_rows, seed = args
    df = pd.read_pickle(path, compression="gzip")
    missing = [c for c in SMALL_CUBE_COLUMNS + META_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns, e.g. {missing[:3]}")
    if len(df) < n_rows:
        raise ValueError(f"{path} has {len(df)} rows; need {n_rows}")
    rows = np.sort(np.random.default_rng(seed).choice(len(df), n_rows, replace=False))
    sub = df.iloc[rows]
    cubes = sub[list(SMALL_CUBE_COLUMNS)].to_numpy(np.float32)
    if not np.isfinite(cubes).all():
        raise ValueError(f"Non-finite velocities in {path}")
    return cubes, sub[["x", "y", "z"]].to_numpy().astype(np.int32), sub["time"].to_numpy(np.float32), rows


def build_split(files, n_rows, rows_per_file, seed, workers, offset, desc="files", progress=True):
    counts = [rows_per_file] * len(files)
    counts[-1] = n_rows - rows_per_file * (len(files) - 1)
    tasks = [(str(f), c, seed + offset + i) for i, (f, c) in enumerate(zip(files, counts))]
    bar = dict(total=len(tasks), desc=desc, unit="file", dynamic_ncols=True, disable=not progress)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parts = list(tqdm(pool.map(sample_file, tasks), **bar))
    else:
        parts = list(tqdm(map(sample_file, tasks), **bar))
    file_id = np.concatenate([np.full(len(p[3]), i, np.int32) for i, p in enumerate(parts)])
    return {
        "cubes": np.concatenate([p[0] for p in parts]),
        "xyz": np.concatenate([p[1] for p in parts]),
        "time": np.concatenate([p[2] for p in parts]),
        "file_id": file_id,
        "row": np.concatenate([p[3] for p in parts]).astype(np.int64),
    }


def speed_of(path, root):
    return Path(path).relative_to(root).parts[0]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source-root", type=Path, required=True, help="Directory of existing 5x5x5 cube .pkl.gz files")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--train-rows", type=int, default=100_000)
    p.add_argument("--val-rows", type=int, default=100_000)
    p.add_argument("--rows-per-file", type=int, default=100, help="Centroids sampled per selected frame file")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars")
    a = p.parse_args(argv)
    if min(a.train_rows, a.val_rows, a.rows_per_file, a.workers) < 1:
        raise ValueError("Row counts, rows-per-file and workers must be positive")
    out_train, out_val = a.output_dir / "train_small_cube.npz", a.output_dir / "val_small_cube.npz"
    for f in (out_train, out_val):
        if f.exists():
            raise FileExistsError(f"{f} exists; choose a new --output-dir")
    root = a.source_root.resolve()
    train_files, val_files = plan_files(list_source_files(root), a.train_rows, a.val_rows, a.rows_per_file, a.seed)
    log.info(paint("Small-cube dataset build", BOLD, MAGENTA))
    log.info(f"source {root} | output {a.output_dir} | seed {a.seed} | {a.rows_per_file} rows/file | {a.workers} workers")
    a.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"args": {k: str(v) for k, v in vars(a).items()}, "columns": list(SMALL_CUBE_COLUMNS),
                "split_rule": "Frame files are disjoint between train and validation; rows sampled without replacement per file."}
    for name, files, n, offset, out in (("train", train_files, a.train_rows, 0, out_train),
                                         ("validation", val_files, a.val_rows, 10_000_000, out_val)):
        log.info(f"Sampling {paint(f'{n:,}', BOLD)} {name} rows from {len(files)} files")
        data = build_split(files, n, a.rows_per_file, a.seed, a.workers, offset, f"  {name}", not a.no_progress)
        rel = [str(Path(f).relative_to(root)) for f in files]
        np.savez_compressed(out, **data, columns=np.array(SMALL_CUBE_COLUMNS), source_files=np.array(rel))
        manifest[name] = {"rows": int(len(data["cubes"])), "files": len(files),
                          "speeds": dict(Counter(speed_of(f, root) for f in files)),
                          "mean": float(data["cubes"].mean()), "std": float(data["cubes"].std()),
                          "path": str(out.resolve())}
        speeds = ", ".join(f"{k}:{v}" for k, v in sorted(manifest[name]["speeds"].items()))
        log.info(f"{paint('wrote', GREEN)} {out} {data['cubes'].shape} | speeds {speeds}")
    (a.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log.info(paint("Done", BOLD, GREEN) + f" | manifest {a.output_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
