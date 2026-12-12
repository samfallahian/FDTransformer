"""Read-only structural checks for OG data preparation outputs."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


LABELS = ("m2", "m1", "0", "p1", "p2")
VELOCITY_COLUMNS = [
    f"velocity_dx_{x}_dy_{y}_dz_{z}_{axis}"
    for x, y, z in product(LABELS, repeat=3)
    for axis in "xyz"
]
LATENT_COLUMNS = [f"latent_{i}" for i in range(1, 48)]
METADATA_COLUMNS = ["x", "y", "z", "time", "vx", "vy", "vz",
                    "original_vx", "original_vy", "original_vz"]


def output_files(root):
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"Output directory does not exist: {root}")
    files = sorted(root.rglob("*.pkl.gz"))
    if not files:
        raise ValueError(f"No .pkl.gz files found in {root}")
    return files


def coverage_errors(root, files, source_root=None):
    root = Path(root)
    relative = {file.relative_to(root) for file in files}
    errors = []
    if source_root and Path(source_root).is_dir():
        sources = {p.relative_to(source_root) for p in Path(source_root).rglob("*.pkl.gz")}
        missing = sources - relative
        if missing:
            errors.append(f"{len(missing)} source files have no output; examples: {sorted(missing)[:5]}")
    cases = {p.parent for p in relative}
    for case in sorted(cases):
        expected = {case / f"{t:04d}.pkl.gz" for t in range(1, 1201)}
        missing = expected - relative
        unexpected = {p for p in relative if p.parent == case} - expected
        if missing:
            errors.append(f"{case}: missing {len(missing)} time steps; examples: {sorted(missing)[:5]}")
        if unexpected:
            errors.append(f"{case}: unexpected file names: {sorted(unexpected)[:5]}")
    return errors


def validate_frame(df, path, require_latent=False):
    errors = []
    if not isinstance(df, pd.DataFrame):
        return ["not a pandas DataFrame"]
    if df.empty:
        return ["empty DataFrame"]
    if not df.columns.is_unique:
        return ["duplicate column names"]
    expected = METADATA_COLUMNS + VELOCITY_COLUMNS + (LATENT_COLUMNS if require_latent else [])
    missing = [c for c in expected if c not in df.columns]
    if missing:
        errors.append(f"missing {len(missing)} required columns: {missing[:5]}")
    for prefix, columns in (("velocity_", VELOCITY_COLUMNS), ("latent_", LATENT_COLUMNS)):
        actual = [c for c in df.columns if isinstance(c, str) and c.startswith(prefix)]
        if (prefix == "velocity_" or require_latent) and actual != columns:
            errors.append(f"{prefix} columns do not match the expected names and order")
    present = [c for c in expected if c in df.columns]
    non_numeric = [c for c in present if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        errors.append(f"non-numeric columns: {non_numeric[:5]}")
    numeric = [c for c in present if c not in non_numeric]
    if numeric and not np.isfinite(df[numeric].to_numpy(dtype=float, na_value=np.nan)).all():
        errors.append("required columns contain NaN or infinite values")
    name = Path(path).name
    if len(name) == 11 and name[:4].isdigit() and "time" in df and "time" not in non_numeric:
        if not df["time"].eq(int(name[:4])).all():
            errors.append(f"time column does not match filename {name}")
    if all(c in df for c in ("x", "y", "z")) and df.duplicated(["x", "y", "z"]).any():
        errors.append("duplicate centroid coordinates")
    return errors

DEFAULT_SAMPLE = 30
DEFAULT_SEED = 20261212


def sample_files(files, root, environ=None):
    """Files to scan: a seeded sample stratified by case (default), or all of them with OG_DATA_FULL=1.

    Per case, the first and last frame are always included, then the rest of the budget is drawn at
    random, so every case and both ends of its time range are checked. Environment:
    OG_DATA_FULL=1 (scan everything), OG_DATA_SAMPLE (total files, default 30), OG_DATA_SEED.
    Returns (selected files, description of the mode).
    """
    import os
    import random
    env = os.environ if environ is None else environ
    files = sorted(files)
    if env.get("OG_DATA_FULL", "") not in ("", "0"):
        return files, f"full scan of all {len(files)} files"
    budget = int(env.get("OG_DATA_SAMPLE", DEFAULT_SAMPLE))
    seed = int(env.get("OG_DATA_SEED", DEFAULT_SEED))
    if budget < 1:
        raise ValueError("OG_DATA_SAMPLE must be >= 1")
    if budget >= len(files):
        return files, f"all {len(files)} files (sample size {budget} >= file count)"
    root = Path(root)
    cases = {}
    for f in files:
        cases.setdefault(f.relative_to(root).parent, []).append(f)
    rng = random.Random(seed)
    chosen = set()
    for case_files in cases.values():
        chosen.update({case_files[0], case_files[-1]})
    chosen = set(sorted(chosen)[:budget]) if len(chosen) > budget else chosen
    rest = [f for f in files if f not in chosen]
    chosen.update(rng.sample(rest, budget - len(chosen)))
    return sorted(chosen), (f"seeded sample of {len(chosen)} of {len(files)} files across {len(cases)} cases "
                            f"(seed {seed}; first + last frame of each case; OG_DATA_FULL=1 scans all)")
