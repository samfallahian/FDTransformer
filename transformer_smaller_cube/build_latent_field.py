#!/usr/bin/env python3
"""Encode every transformer grid point of every source frame with the small-cube encoder.

Reads each ``<case>/<NNNN>.pkl.gz`` under ``--source-root`` once, keeps the rows
on the v1 transformer grid (26 x × 38 y × 12 z), encodes their 81 inner-cube
values to latents with the v2 encoder (TorchScript, CPU), and writes the latent
field described in ``common.py``. It also stores the scaled centre velocity
(truth for metrics) and the stored v1 ``latent_1``, which ``index_v1_windows.py``
uses to recover which source frames each v1 window came from.

    python transformer_smaller_cube/build_latent_field.py \
        --source-root /Users/kkreth/PycharmProjects/data/Final_Cubed_OG_Data_wLatent \
        --encoder encoder_smaller_cube/runs/latent10_seed42_ft1/best_scripted.pt \
        --output-dir /Users/kkreth/PycharmProjects/data/transformer_smaller_cube/field_latent10_ft1
"""
import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from encoder_smaller_cube.console import BOLD, GREEN, MAGENTA, get_logger, paint, rainbow  # noqa: E402
from encoder_smaller_cube.cube_columns import CENTER_COLUMNS, SMALL_CUBE_COLUMNS  # noqa: E402
from transformer_smaller_cube.common import NUM_X, NUM_Y, NUM_Z, X_COORDS, Y_COORDS, Z_COORDS  # noqa: E402

log = get_logger("transformer_smaller_cube.field")
_MODEL = None
X_INDEX = {v: i for i, v in enumerate(X_COORDS)}
Y_INDEX = {v: i for i, v in enumerate(Y_COORDS)}
Z_INDEX = {v: i for i, v in enumerate(Z_COORDS)}


def _init(encoder_path):
    global _MODEL
    import torch
    torch.set_num_threads(1)
    _MODEL = torch.jit.load(encoder_path, map_location="cpu").eval()


def encode_file(task):
    import torch
    case, t, path = task
    df = pd.read_pickle(path, compression="gzip")
    df = df[df["x"].isin(X_COORDS) & df["y"].isin(Y_COORDS) & df["z"].isin(Z_COORDS)]
    cubes = df[list(SMALL_CUBE_COLUMNS)].to_numpy(np.float32)
    if not np.isfinite(cubes).all():
        raise ValueError(f"Non-finite cube values in {path}")
    with torch.no_grad():
        z = _MODEL.encode(torch.from_numpy(cubes)).numpy()
    idx = np.stack([df["y"].map(Y_INDEX).to_numpy(), df["z"].map(Z_INDEX).to_numpy(), df["x"].map(X_INDEX).to_numpy()], 1)
    return case, t, idx.astype(np.int16), z, df[list(CENTER_COLUMNS)].to_numpy(np.float32), df["latent_1"].to_numpy(np.float32)


def list_tasks(root, cases):
    tasks = []
    for case in cases:
        files = sorted((root / case).glob("*.pkl.gz"))
        if not files:
            raise FileNotFoundError(f"No frames in {root / case}")
        numbers = [int(f.name.split(".")[0]) for f in files]
        if numbers != list(range(1, len(numbers) + 1)):
            raise ValueError(f"{case}: frame files are not numbered 1..{len(numbers)} without gaps")
        tasks += [(case, n, str(f)) for n, f in zip(numbers, files)]
    return tasks


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source-root", type=Path, required=True, help="Final_Cubed_OG_Data_wLatent")
    p.add_argument("--encoder", type=Path, required=True, help="Small-cube encoder best_scripted.pt (trusted)")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--cases", nargs="*", help="Case directories to include (default: all)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--no-progress", action="store_true")
    a = p.parse_args(argv)
    if (a.output_dir / "manifest.json").exists():
        raise FileExistsError(f"{a.output_dir} already holds a field; choose a new --output-dir")
    import torch
    latent_dim = int(torch.jit.load(str(a.encoder), map_location="cpu").latent_dim)
    root = a.source_root.resolve()
    cases = a.cases or sorted(d.name for d in root.iterdir() if d.is_dir() and any(d.glob("*.pkl.gz")))
    tasks = list_tasks(root, cases)
    frames = {c: sum(1 for t in tasks if t[0] == c) for c in cases}
    log.info(paint("Small-cube latent field build", BOLD, MAGENTA))
    log.info(rainbow(f"ENCODER {a.encoder}"))
    log.info(f"{len(cases)} cases, {len(tasks):,} frames, grid {NUM_X}x{NUM_Y}x{NUM_Z}, latent {latent_dim} | output {a.output_dir}")
    out = {}
    for c in cases:
        d = a.output_dir / c
        d.mkdir(parents=True, exist_ok=True)
        shape = (frames[c], NUM_Y, NUM_Z, NUM_X)
        mm = np.lib.format.open_memmap
        out[c] = {"latents": mm(d / "latents.npy", "w+", np.float32, shape + (latent_dim,)),
                  "centre": mm(d / "centre.npy", "w+", np.float32, shape + (3,)),
                  "v1_latent1": mm(d / "v1_latent1.npy", "w+", np.float32, shape),
                  "count": np.zeros((frames[c], NUM_Y, NUM_Z), np.int16)}
    start = time.perf_counter()
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(str(a.encoder),)) as pool:
        for case, t, idx, z, centre, l1 in tqdm(pool.map(encode_file, tasks, chunksize=4), total=len(tasks),
                                                desc="  encoding frames", unit="file", dynamic_ncols=True, disable=a.no_progress):
            o, ti = out[case], t - 1
            yi, zi, xi = idx[:, 0], idx[:, 1], idx[:, 2]
            o["latents"][ti, yi, zi, xi] = z
            o["centre"][ti, yi, zi, xi] = centre
            o["v1_latent1"][ti, yi, zi, xi] = l1
            np.add.at(o["count"][ti], (yi, zi), 1)
    missing = 0
    for c in cases:
        present = out[c].pop("count") == NUM_X
        np.save(a.output_dir / c / "present.npy", present)
        missing += int((~present).sum())
        for arr in out[c].values():
            arr.flush()
    manifest = {"cases": cases, "frames": frames, "latent_dim": latent_dim,
                "grid": {"x": list(X_COORDS), "y": list(Y_COORDS), "z": list(Z_COORDS)},
                "encoder": str(a.encoder.resolve()), "encoder_sha256": hashlib.sha256(a.encoder.read_bytes()).hexdigest(),
                "source_root": str(root), "missing_lines": missing, "build_seconds": time.perf_counter() - start,
                "units": "latents: encoder output; centre: scaled cube units (m/s via FloatConverter)"}
    (a.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log.info(paint("Done", BOLD, GREEN) + f" in {manifest['build_seconds'] / 60:.1f} min | lines with missing x-positions: {missing}")


if __name__ == "__main__":
    main()
