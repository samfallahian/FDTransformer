#!/usr/bin/env python3
"""Build the singleton (centre-only) field from an existing small-cube latent field.

The singleton input is the scaled centre velocity (u, v, w) of each grid point, with
no encoder. Every small-cube field already stores exactly that as ``centre.npy`` (the
truth used for metrics), on the same grid and frames, with the same ``present.npy``
and ``v1_latent1.npy``. So no new pass over the source data is needed: this script
lays out a field in the format of ``transformer_smaller_cube/common.py`` whose
"latents" are the centre velocity itself:

    <output>/<case>/latents.npy     -> source centre.npy   (the input: u, v, w)
    <output>/<case>/centre.npy      -> source centre.npy   (the truth: identical)
    <output>/<case>/v1_latent1.npy  -> source v1_latent1.npy
    <output>/<case>/present.npy     -> source present.npy

Files are hard-linked (same inode, no extra disk, seconds to build); if the output is
on another filesystem they are copied instead. The manifest points at the identity
decoder (``identity_decoder.py``), so ``transformer_smaller_cube/train.py`` and
``rollout.py`` run on this field unchanged, with the same windows, settings and
metrics as the small and large sizes. Window index files from
``transformer_smaller_cube/index_v1_windows.py`` apply as they are: the grid, frames
and presence are identical.

    python transformer_singleton/build_field.py \\
        --source-field /Users/kkreth/PycharmProjects/data/transformer_smaller_cube/field_latent10_ft1 \\
        --verify-field /Users/kkreth/PycharmProjects/data/transformer_smaller_cube/field_v1_latent47 \\
        --output-dir   /Users/kkreth/PycharmProjects/data/transformer_singleton/field_centre3

Checks: the source centre is finite with 3 components; the decoder is an exact
identity; decoding 2,000 random grid points reproduces the stored centre exactly
(the "ceiling" is 0); and every ``--verify-field`` has a bit-identical ``centre.npy``
and ``present.npy`` (so all three sizes are scored against the same truth).
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from encoder_smaller_cube.console import BOLD, CYAN, GREEN, MAGENTA, RED, YELLOW, get_logger, paint, rainbow  # noqa: E402
from transformer_singleton.identity_decoder import DEFAULT_PATH, LATENT_DIM, check_identity  # noqa: E402
from transformer_smaller_cube.common import NUM_X, NUM_Y, NUM_Z, load_manifest  # noqa: E402

log = get_logger("transformer_singleton.field")
# output file name -> source file name
LAYOUT = {"latents.npy": "centre.npy", "centre.npy": "centre.npy",
          "v1_latent1.npy": "v1_latent1.npy", "present.npy": "present.npy"}


def place(src, dst):
    """Hard-link src to dst, or copy if linking is not possible. Returns 'hardlink' or 'copy'."""
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def check_source_case(src_dir, frames):
    """Validate one case of the source field; returns the centre array (memory-mapped)."""
    centre = np.load(src_dir / "centre.npy", mmap_mode="r")
    present = np.load(src_dir / "present.npy", mmap_mode="r")
    expect = (frames, NUM_Y, NUM_Z, NUM_X, 3)
    if centre.shape != expect or centre.dtype != np.float32:
        raise ValueError(f"{src_dir}/centre.npy: {centre.dtype} {centre.shape}, expected float32 {expect}")
    if present.shape != expect[:3]:
        raise ValueError(f"{src_dir}/present.npy: shape {present.shape}, expected {expect[:3]}")
    if not np.isfinite(centre[np.asarray(present)]).all():
        raise ValueError(f"{src_dir}/centre.npy has non-finite values on present lines")
    return centre


def same_truth(a_dir, b_dir):
    """True if centre.npy and present.npy are bit-identical in two case directories."""
    for name in ("centre.npy", "present.npy"):
        a = np.load(a_dir / name, mmap_mode="r")
        b = np.load(b_dir / name, mmap_mode="r")
        if a.shape != b.shape or not np.array_equal(a, b):
            return False
    return True


def decoder_check(decoder_path, out_dir, cases, n=2000, seed=0):
    """Decode n random grid points' latents and compare with the stored centre. Returns max abs difference."""
    import torch
    rng = np.random.default_rng(seed)
    dec = torch.jit.load(str(decoder_path), map_location="cpu").eval()
    lat, cen = [], []
    arrays = {c: (np.load(out_dir / c / "latents.npy", mmap_mode="r"), np.load(out_dir / c / "centre.npy", mmap_mode="r"))
              for c in cases}
    for _ in range(n):
        lt, ce = arrays[cases[rng.integers(len(cases))]]
        i = tuple(rng.integers(s) for s in lt.shape[:4])
        lat.append(np.asarray(lt[i]))
        cen.append(np.asarray(ce[i]))
    with torch.no_grad():
        d = dec.decode(torch.from_numpy(np.stack(lat))).numpy()
    return float(np.abs(d - np.stack(cen)).max())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source-field", type=Path, required=True, help="An existing small-cube (or large) latent field")
    p.add_argument("--decoder", type=Path, default=DEFAULT_PATH, help="Identity decoder TorchScript (identity_decoder.py)")
    p.add_argument("--verify-field", type=Path, action="append", default=[],
                   help="Other field(s) whose centre.npy / present.npy must be bit-identical (repeatable)")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--no-progress", action="store_true")
    a = p.parse_args(argv)
    if (a.output_dir / "manifest.json").exists():
        raise FileExistsError(f"{a.output_dir} already holds a field; choose a new --output-dir")
    start = time.perf_counter()
    src_manifest = load_manifest(a.source_field)
    cases, frames = list(src_manifest["cases"]), dict(src_manifest["frames"])

    log.info(rainbow("=" * 78))
    log.info(rainbow("SINGLETON FIELD BUILD  |  input = centre velocity (u, v, w), no encoder"))
    log.info(rainbow("=" * 78))
    log.info(paint("source field ", BOLD, CYAN) + f"{a.source_field} ({src_manifest.get('latent_dim')} latents, "
             f"{len(cases)} cases, {sum(frames.values()):,} frames)")
    log.info(paint("decoder      ", BOLD, CYAN) + f"{a.decoder} (identity)")
    log.info(paint("output       ", BOLD, CYAN) + str(a.output_dir))

    check_identity(a.decoder)
    log.info(paint("identity decoder check passed", GREEN) + " (decode(x) == x exactly, latent_dim 3)")

    modes = {}
    for c in tqdm(cases, desc="  linking cases", unit="case", dynamic_ncols=True, disable=a.no_progress):
        src = a.source_field / c
        check_source_case(src, int(frames[c]))
        dst = a.output_dir / c
        dst.mkdir(parents=True, exist_ok=True)
        for out_name, src_name in LAYOUT.items():
            modes[place(src / src_name, dst / out_name)] = True
    link_mode = "hardlink" if set(modes) == {"hardlink"} else ("copy" if set(modes) == {"copy"} else "mixed")
    log.info(f"field files placed by {paint(link_mode, BOLD, GREEN if link_mode == 'hardlink' else YELLOW)}"
             + ("" if link_mode == "hardlink" else " (different filesystem; uses extra disk)"))

    verified = []
    for vf in a.verify_field:
        vm = load_manifest(vf)
        if list(vm["cases"]) != cases:
            raise ValueError(f"{vf}: cases {vm['cases']} differ from the source field's {cases}")
        bad = [c for c in tqdm(cases, desc=f"  verifying truth vs {vf.name}", unit="case", dynamic_ncols=True,
                               disable=a.no_progress) if not same_truth(a.output_dir / c, vf / c)]
        if bad:
            log.info(paint(f"TRUTH MISMATCH vs {vf}: {bad}", BOLD, RED))
            raise ValueError(f"centre.npy / present.npy differ from {vf} in cases {bad}")
        log.info(paint(f"truth bit-identical to {vf.name}", GREEN) + " (centre.npy and present.npy, all cases)")
        verified.append(str(vf.resolve()))

    check = decoder_check(a.decoder, a.output_dir, cases)
    log.info("decoder check (2,000 random grid points): max |decoded - stored centre| "
             + paint(f"{check:.1e}", BOLD, GREEN if check == 0 else RED) + " (must be exactly 0: no codec, no ceiling)")
    if check != 0.0:
        raise ValueError("Decoded latents do not reproduce the stored centre exactly")

    manifest = {"cases": cases, "frames": frames, "latent_dim": LATENT_DIM, "input_size": "singleton",
                "latent_source": "centre", "centre_index": 0, "decoder_check_max_abs": check,
                "grid": src_manifest.get("grid"), "encoder": str(a.decoder.resolve()),
                "encoder_sha256": hashlib.sha256(a.decoder.read_bytes()).hexdigest(),
                "source_field": str(a.source_field.resolve()), "source_latent_dim": src_manifest.get("latent_dim"),
                "truth_verified_against": verified, "link_mode": link_mode,
                "missing_lines": src_manifest.get("missing_lines"), "build_seconds": time.perf_counter() - start,
                "units": "latents = centre = scaled centre velocity (cube units; m/s via FloatConverter)"}
    (a.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log.info(paint("Done", BOLD, GREEN) + f" in {manifest['build_seconds']:.1f} s | {len(cases)} cases | "
             f"latent_dim {LATENT_DIM} | input_size singleton")
    log.info(rainbow("SINGLETON FIELD READY"))
    log.info(paint("next: transformer_smaller_cube/train.py --field-dir " + str(a.output_dir), MAGENTA))


if __name__ == "__main__":
    main()
