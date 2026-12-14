"""Shared grid, paths and window assembly for the small-cube transformer.

The grid (26 x-positions, 38 y, 12 z, 80-frame windows) is imported from
``transformer/Ordered_010_Prepare_Dataset.py`` so it cannot drift from v1.

Latent field layout (one directory per flow-speed case, e.g. ``field/7p8/``):

- ``latents.npy``    float32 (T, NY, NZ, NX, 10) small-cube latents
- ``centre.npy``     float32 (T, NY, NZ, NX, 3)  scaled centre velocity (truth)
- ``v1_latent1.npy`` float32 (T, NY, NZ, NX)     stored v1 ``latent_1`` (for window matching)
- ``present.npy``    bool    (T, NY, NZ)         all 26 x-positions present for that line

``T`` index 0 is source file ``0001.pkl.gz``. A window is (case, yi, zi, start)
with ``start`` the 1-based number of its first source file, as in v1.
"""
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT, PROJECT_ROOT / "transformer"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from Ordered_010_Prepare_Dataset import NUM_TIME, X_COORDS, Y_COORDS, Z_COORDS, parse_param  # noqa: E402

NUM_X, NUM_Y, NUM_Z = len(X_COORDS), len(Y_COORDS), len(Z_COORDS)
SEQ_LEN = NUM_TIME * NUM_X
META_DIM = 5  # x, y, z, relative time, parameter (v1 order and raw units)
FIELD_FILES = ("latents.npy", "centre.npy", "v1_latent1.npy", "present.npy")


def case_name(param_value):
    """7.8 -> '7p8' (inverse of v1's parse_param)."""
    text = f"{float(param_value):.1f}".rstrip("0").rstrip(".")
    return text.replace(".", "p")


# Input sizes of the three-size study. The field manifest says which one a field holds
# (``input_size``); older fields predate the key and are told apart by ``latent_source``.
INPUT_SIZES = {
    "large": {"banner": "LARGE 5x5x5 (RETRAINED; stored v1 latents, v2 pipeline)", "title": "Large 5×5×5 (retrained)"},
    "small": {"banner": "SMALL 3x3x3 (v2 encoder latents)", "title": "Small-cube"},
    "singleton": {"banner": "SINGLETON 1x1x1 (centre velocity, no encoder)", "title": "Singleton (centre only)"},
}


def input_size(manifest):
    """'large', 'small' or 'singleton' for a field manifest."""
    size = manifest.get("input_size") or ("large" if manifest.get("latent_source") == "stored" else "small")
    if size not in INPUT_SIZES:
        raise ValueError(f"Unknown input_size {size!r} in field manifest")
    return size


def load_manifest(field_dir):
    path = Path(field_dir) / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing; run transformer_smaller_cube/build_latent_field.py first")
    return json.loads(path.read_text())


class LatentField:
    """Memory-mapped latent field for all cases; assembles (80, 26, latent+5) windows."""

    def __init__(self, field_dir):
        self.dir = Path(field_dir)
        self.manifest = load_manifest(field_dir)
        self.cases = list(self.manifest["cases"])
        self.latent_dim = int(self.manifest["latent_dim"])
        self.arrays = {c: {n[:-4]: np.load(self.dir / c / n, mmap_mode="r") for n in FIELD_FILES} for c in self.cases}
        x = np.asarray(X_COORDS, np.float32)
        self._meta_x = np.broadcast_to(x, (NUM_TIME, NUM_X))
        self._meta_t = np.broadcast_to(np.arange(NUM_TIME, dtype=np.float32)[:, None], (NUM_TIME, NUM_X))

    def window(self, case, yi, zi, start):
        """Return (tokens (80, 26, latent+5), centre truth (80, 26, 3)) as float32."""
        a = self.arrays[case]
        s = int(start) - 1
        if s < 0 or s + NUM_TIME > a["latents"].shape[0]:
            raise IndexError(f"Window start {start} out of range for {case}")
        if not np.asarray(a["present"][s:s + NUM_TIME, yi, zi]).all():
            raise ValueError(f"Missing rows in window {case} y={Y_COORDS[yi]} z={Z_COORDS[zi]} start={start}")
        lat = np.asarray(a["latents"][s:s + NUM_TIME, yi, zi], dtype=np.float32)
        meta = np.stack([self._meta_x,
                         np.full((NUM_TIME, NUM_X), Y_COORDS[yi], np.float32),
                         np.full((NUM_TIME, NUM_X), Z_COORDS[zi], np.float32),
                         self._meta_t,
                         np.full((NUM_TIME, NUM_X), parse_param(case), np.float32)], axis=-1)
        centre = np.asarray(a["centre"][s:s + NUM_TIME, yi, zi], dtype=np.float32)
        return np.concatenate([lat, meta], axis=-1), centre
