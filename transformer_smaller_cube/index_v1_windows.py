#!/usr/bin/env python3
"""Recover which source frames each v1 transformer window came from.

The v1 HDF5 files (``training_data.h5`` / ``validation_data.h5``) store each
window's x/y/z, relative time and parameter, but not its start frame. For each
selected window this script reads the case (from the parameter) and the y/z
line, then finds the start frame whose stored v1 ``latent_1`` values match the
window's first frame across all 26 x-positions. It then **verifies all 80
frames** (latent_1, coordinates, relative time, parameter). Only verified
windows are kept, so the small-cube transformer trains on exactly the windows
v1 used, re-encoded.

Output ``<output>.npz``: ``row`` (index into the v1 file), ``case`` (index into
``cases``), ``yi``, ``zi``, ``start`` (1-based first frame), ``cases``; and
``<output>.json`` with counts per status.

    python transformer_smaller_cube/index_v1_windows.py \
        --v1-h5 /Users/kkreth/PycharmProjects/data/transformer_input/training_data.h5 \
        --field-dir /Users/kkreth/PycharmProjects/data/transformer_smaller_cube/field_latent10_ft1 \
        --windows 20000 --output /Users/kkreth/PycharmProjects/data/transformer_smaller_cube/train_windows
"""
import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from encoder_smaller_cube.console import BOLD, GREEN, MAGENTA, YELLOW, get_logger, paint  # noqa: E402
from transformer_smaller_cube.common import (NUM_TIME, NUM_X, X_COORDS, Y_COORDS, Z_COORDS,  # noqa: E402
                                             case_name, load_manifest)

log = get_logger("transformer_smaller_cube.index")
_STATE = {}
TOL = 1e-6


def _init(h5_path, field_dir, cases):
    _STATE["h5"] = h5py.File(h5_path, "r")
    _STATE["l1"] = {c: np.load(Path(field_dir) / c / "v1_latent1.npy", mmap_mode="r") for c in cases}
    _STATE["present"] = {c: np.load(Path(field_dir) / c / "present.npy") for c in cases}


def match_window(data, l1_field, present):
    """Return (status, case, yi, zi, start) for one (80, 26, 52) v1 window."""
    if not np.array_equal(data[:, :, 47], np.broadcast_to(np.asarray(X_COORDS, np.float32), (NUM_TIME, NUM_X))):
        return "bad_x", None, -1, -1, -1
    if not np.array_equal(data[:, :, 50], np.broadcast_to(np.arange(NUM_TIME, dtype=np.float32)[:, None], (NUM_TIME, NUM_X))):
        return "bad_time", None, -1, -1, -1
    y, z, param = data[0, 0, 48], data[0, 0, 49], data[0, 0, 51]
    if not (np.all(data[:, :, 48] == y) and np.all(data[:, :, 49] == z) and np.all(data[:, :, 51] == param)):
        return "inconsistent_metadata", None, -1, -1, -1
    case = case_name(param)
    if case not in l1_field or int(y) not in Y_COORDS or int(z) not in Z_COORDS:
        return "unknown_case_or_line", None, -1, -1, -1
    yi, zi = Y_COORDS.index(int(y)), Z_COORDS.index(int(z))
    line = np.asarray(l1_field[case][:, yi, zi, :])
    hits = np.flatnonzero(np.abs(line[: len(line) - NUM_TIME + 1] - data[0, :, 0]).max(axis=1) <= TOL)
    if len(hits) != 1:
        return ("no_match" if len(hits) == 0 else "ambiguous"), case, yi, zi, -1
    s = int(hits[0])
    if np.abs(line[s:s + NUM_TIME] - data[:, :, 0]).max() > TOL:
        return "frames_mismatch", case, yi, zi, s + 1
    if not present[case][s:s + NUM_TIME, yi, zi].all():
        return "missing_rows", case, yi, zi, s + 1
    return "ok", case, yi, zi, s + 1


def process(rows):
    out = []
    for r in rows:
        data = np.asarray(_STATE["h5"]["data"][r], dtype=np.float32)
        out.append((int(r),) + match_window(data, _STATE["l1"], _STATE["present"]))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--v1-h5", type=Path, required=True)
    p.add_argument("--field-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="Output path without extension")
    p.add_argument("--windows", type=int, help="Seeded random subset of v1 rows (default: all)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--no-progress", action="store_true")
    a = p.parse_args(argv)
    npz, js = a.output.with_suffix(".npz"), a.output.with_suffix(".json")
    if npz.exists() or js.exists():
        raise FileExistsError(f"{npz} or {js} exists; choose a new --output")
    manifest = load_manifest(a.field_dir)
    cases = manifest["cases"]
    with h5py.File(a.v1_h5, "r") as f:
        shape = f["data"].shape
    if shape[1:] != (NUM_TIME, NUM_X, 52):
        raise ValueError(f"Unexpected v1 layout {shape}")
    rows = np.arange(shape[0])
    if a.windows is not None:
        if not 1 <= a.windows <= shape[0]:
            raise ValueError(f"--windows must be 1..{shape[0]}")
        rows = np.sort(np.random.default_rng(a.seed).choice(shape[0], a.windows, replace=False))
    log.info(paint("Index v1 windows against the latent field", BOLD, MAGENTA))
    log.info(f"{a.v1_h5} | {len(rows):,} of {shape[0]:,} windows | field {a.field_dir}")
    chunks = np.array_split(rows, max(1, len(rows) // 64))
    results = []
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(str(a.v1_h5), str(a.field_dir), cases)) as pool:
        with tqdm(total=len(rows), desc="  matching windows", unit="win", dynamic_ncols=True, disable=a.no_progress) as bar:
            for part in pool.map(process, chunks):
                results += part
                bar.update(len(part))
    status = Counter(r[1] for r in results)
    ok = [r for r in results if r[1] == "ok"]
    if not ok:
        raise RuntimeError(f"No windows matched: {dict(status)}")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npz, row=np.array([r[0] for r in ok]), case=np.array([cases.index(r[2]) for r in ok], np.int16),
             yi=np.array([r[3] for r in ok], np.int16), zi=np.array([r[4] for r in ok], np.int16),
             start=np.array([r[5] for r in ok], np.int32), cases=np.array(cases))
    summary = {"v1_h5": str(a.v1_h5.resolve()), "field_dir": str(a.field_dir.resolve()), "seed": a.seed,
               "requested": len(rows), "verified": len(ok), "status": dict(status),
               "per_case": dict(Counter(r[2] for r in ok)), "tolerance": TOL,
               "check": "start frame found from frame-0 latent_1 over 26 x; all 80 frames, x, y, z, time, parameter verified"}
    js.write_text(json.dumps(summary, indent=2))
    colour = GREEN if len(ok) == len(rows) else YELLOW
    log.info(paint(f"verified {len(ok):,}/{len(rows):,}", BOLD, colour) + f" | status {dict(status)} | wrote {npz}")


if __name__ == "__main__":
    main()
