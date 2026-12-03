#!/usr/bin/env python3
"""Read-only forecast comparison against RAW (unencoded) centroid velocity.

For the exact rows `evaluate_checkpoint.py` audits, this recovers each H5
window's upstream source frames, reruns the same deterministic rollout and
scores, in physical m/s on one common token support:

  model_vs_raw                  D(pred_z)      - u    (forecast vs raw truth)
  persistence_raw_vs_raw        u[last ctx]    - u    (last RAW observation)
  persistence_decoded_vs_raw    D(z[last ctx]) - u    (last DECODED observation)
  ae_reconstruction_vs_raw      D(z)           - u    (AE reference)
  model_vs_decoded_target       D(pred_z)      - D(z) (the trainer's metric)

with the exact decomposition model_vs_raw = f + a,
mse(f + a) = mse(f) + mse(a) + 2 mean(f a), f = D(pred_z) - D(z), a = D(z) - u.

Recovery is exact, never inferred from t_idx or row order: an H5 row is
`prepare_data.process_set()`'s assembly of (experiment, y, z, start_step)
with start_step on the fixed window grid. Each grid start is replayed
through the builder's extraction rule and must reproduce all T x 10 x 47
float32 latents bit-for-bit for exactly one start; otherwise the row is
rejected and excluded. Raw velocities never enter the model.
"""

import argparse
import contextlib
from dataclasses import dataclass
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

import evaluate_checkpoint as E
import train_production_transformer_deep_dive as T
from ae_contract import velocity_to_mps

# Copied from data_prep/prepare_data.py (importing it creates directories);
# tests assert bit-exact agreement with its extract_from_file().
X_COORDS = np.array([-18, -14, -10, -6, -2, 1, 5, 9, 13, 17], dtype="float32")
LATENT_DIM = 47
CENTER = slice(186, 189)
UNIT_TOL_MPS = 1e-6


class SourceContractError(ValueError):
    """A source pickle violates the documented upstream schema/units."""


@dataclass
class SourceFrame:
    latent: np.ndarray        # (10, 47) float32, as prepare_data extracted it
    velocity_mps: np.ndarray  # (10, 3) float64 raw centroid velocity, NaN if absent
    present: np.ndarray       # (10,) bool: station row exists in the source
    truth_source: str


def read_source_frame(path, step, yz_set):
    """`{(y, z): SourceFrame | None}` for one `<exp>/<step:04d>.pkl.gz`."""
    import pandas as pd
    df = pd.read_pickle(path, compression="gzip")
    lat_cols = [c for c in df.columns if "latent" in c.lower()]   # builder rule
    if len(lat_cols) != LATENT_DIM:
        raise SourceContractError(f"latent: {path} has {len(lat_cols)} latent columns")
    missing = {"x", "y", "z", "vx", "vy", "vz"} - set(df.columns)
    if missing:
        raise SourceContractError(f"columns: {path} lacks {sorted(missing)}")
    if "time" in df.columns and not (df["time"] == step).all():
        raise SourceContractError(f"time: {path} has time values "
                                  f"{sorted(set(df['time'].tolist()))[:5]} != step {step}")
    ys = [y for y, _ in yz_set]
    zs = [z for _, z in yz_set]
    sub = df[df["y"].isin(ys) & df["z"].isin(zs)]
    if sub.duplicated(["x", "y", "z"]).any():
        raise SourceContractError(f"duplicate: {path} repeats (x, y, z) rows")

    scaled = sub[["vx", "vy", "vz"]].to_numpy(np.float64)
    physical = velocity_to_mps(scaled)
    orig = next(([f"{p}{c}{s}" for c in ("vx", "vy", "vz")]
                 for p, s in (("original_", ""), ("", "_original"))
                 if {f"{p}{c}{s}" for c in ("vx", "vy", "vz")} <= set(df.columns)), None)
    truth_source = "inverse_scaled_vx_vy_vz"
    if orig is not None:
        raw = sub[orig].to_numpy(np.float64)
        err = np.abs(raw - physical)
        if len(err) and np.nanmax(err) > UNIT_TOL_MPS:
            raise SourceContractError(
                f"units: {path} {orig} differ from inverse-scaled vx/vy/vz by "
                f"{np.nanmax(err):.3g} m/s (> {UNIT_TOL_MPS})")
        physical, truth_source = raw, "original_vx_vy_vz"
    cube = [c for c in df.columns if c.startswith("velocity_")]
    if cube and len(cube) != 375:
        raise SourceContractError(f"cube_center: {path} has {len(cube)} cube columns")
    if cube and not np.array_equal(sub[cube[CENTER]].to_numpy(np.float32),
                                   sub[["vx", "vy", "vz"]].to_numpy(np.float32)):
        raise SourceContractError(
            f"cube_center: {path} cube triplet 62 is not the row's own vx/vy/vz")

    sub = sub.assign(_vx=physical[:, 0], _vy=physical[:, 1], _vz=physical[:, 2])
    out = {}
    for y, z in yz_set:
        rows = sub[(sub["y"] == y) & (sub["z"] == z)]
        if rows.empty:
            out[(y, z)] = None
            continue
        rows = rows.set_index("x").reindex(X_COORDS).reset_index()
        out[(y, z)] = SourceFrame(
            latent=np.nan_to_num(rows[lat_cols].values).astype("float32"),
            velocity_mps=rows[["_vx", "_vy", "_vz"]].to_numpy(np.float64),
            present=rows["vx"].notna().to_numpy(),
            truth_source=truth_source)
    return out


def _read_task(task):
    path, step, yz = task
    if not os.path.exists(path):
        return None
    return read_source_frame(path, step, yz)


def _fetch(requests, source_root, frames, workers):
    todo = [(k, yz) for k, yz in requests.items() if k not in frames]
    tasks = [(os.path.join(source_root, code, f"{step:04d}.pkl.gz"), step, yz)
             for (code, step), yz in todo]
    if workers > 0 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_read_task, tasks, chunksize=4))
    else:
        results = [_read_task(t) for t in tasks]
    for (key, _), res in zip(todo, results):
        frames[key] = res


def _row_meta(row):
    """`(code, y, z)` or a rejection reason for one H5 window `(T, 10, 52)`."""
    n = row.shape[0]
    L = LATENT_DIM
    if not np.array_equal(row[:, :, L], np.broadcast_to(X_COORDS, row[:, :, L].shape)):
        return "h5_metadata_inconsistent:x"
    if not np.array_equal(row[:, :, L + 3], np.broadcast_to(
            np.arange(n, dtype=np.float32)[:, None], row[:, :, L + 3].shape)):
        return "h5_metadata_inconsistent:t_idx"
    y, z, p = row[0, 0, L + 1], row[0, 0, L + 2], row[0, 0, L + 4]
    for col, val in ((L + 1, y), (L + 2, z), (L + 4, p)):
        if not (row[:, :, col] == val).all():
            return "h5_metadata_inconsistent:y_z_param"
    code = T.param_label(p)
    if code.startswith("U") or y != round(y) or z != round(z):
        return "h5_metadata_inconsistent:y_z_param"
    return code, int(y), int(z)


def recover_windows(rows, source_root, total_timestamps, workers=0):
    """Exact (experiment, y, z, start_step) for each H5 window.

    Returns `(recoveries, frames)`; `frames[(code, step)]` caches the parsed
    source frames (None when the file is absent).
    """
    n = rows.shape[1]
    starts = [w * n + 1 for w in range(total_timestamps // n)]   # builder grid
    found, frames = [], {}
    metas = [_row_meta(r) for r in rows]

    def latent(code, step, yz):
        fr = frames.get((code, step))
        return None if fr is None or fr.get(yz) is None else fr[yz].latent

    req = {}
    for m in metas:
        if isinstance(m, tuple):
            for s in starts:
                req.setdefault((m[0], s), set()).add(m[1:])
    _fetch(req, source_root, frames, workers)

    cands = []
    for r, m in enumerate(metas):
        c = [] if not isinstance(m, tuple) else [
            s for s in starts
            if (lat := latent(m[0], s, m[1:])) is not None
            and np.array_equal(lat, rows[r, 0, :, :LATENT_DIM])]
        cands.append(c)
    req = {}
    for m, c in zip(metas, cands):
        for s in c:
            for step in range(s, s + n):
                req.setdefault((m[0], step), set()).add(m[1:])
    for key in req:                      # extend cached frames with new (y, z)
        if key in frames and frames[key] is not None and not req[key] <= frames[key].keys():
            del frames[key]
    _fetch(req, source_root, frames, workers)

    for r, (m, c) in enumerate(zip(metas, cands)):
        rec = {"h5_index": r}
        if not isinstance(m, tuple):
            found.append(rec | {"status": "rejected", "reason": m})
            continue
        code, y, z = m
        rec |= {"experiment": code, "y": y, "z": z}
        match = [s for s in c if all(
            (lat := latent(code, s + t, (y, z))) is not None
            and np.array_equal(lat, rows[r, t, :, :LATENT_DIM]) for t in range(n))]
        if len(match) == 1:
            s = match[0]
            found.append(rec | {
                "status": "recovered", "start_step": s, "end_step": s + n - 1,
                "source_files": [os.path.join(source_root, code, f"{s + t:04d}.pkl.gz")
                                 for t in range(n)]})
        else:
            reason = ("no_exact_source_window" if not match
                      else f"ambiguous_source_windows:{match}")
            found.append(rec | {"status": "rejected", "reason": reason})
    return found, frames


def assemble_raw(found, frames, n_frames):
    """Raw velocity `(R, n, 10, 3)` (NaN = missing) and presence `(R, n, 10)`."""
    raw = np.full((len(found), n_frames, len(X_COORDS), 3), np.nan)
    present = np.zeros(raw.shape[:3], bool)
    for r, rec in enumerate(found):
        if rec["status"] != "recovered":
            continue
        for t in range(n_frames):
            fr = frames[(rec["experiment"], rec["start_step"] + t)][(rec["y"], rec["z"])]
            raw[r, t] = fr.velocity_mps
            present[r, t] = fr.present
    return raw, present


def _stats(err, mask):
    e = err[mask]
    if not len(e):
        return {"mse": None, "rmse": None, "mae": None, "mean_l2": None}
    mse = float(np.mean(e ** 2))
    return {"mse": mse, "rmse": mse ** 0.5, "mae": float(np.mean(np.abs(e))),
            "mean_l2": float(np.mean(np.linalg.norm(e, axis=-1)))}


def score(pred, tgt, pers_dec, raw, raw_last, present, labels):
    """Physical centroid errors on the common support of all comparisons.

    Arrays are `(R, H, X, 3)` m/s except `raw_last (R, X, 3)` and
    `present (R, H, X)`. A token is scored only if its raw future truth and
    the same station's raw last-context value both exist.
    """
    pers_raw = np.broadcast_to(raw_last[:, None], raw.shape)
    mask = (present & np.isfinite(raw).all(-1)
            & np.isfinite(raw_last).all(-1)[:, None, :])
    errs = {
        "model_vs_raw": pred - raw,
        "persistence_raw_vs_raw": pers_raw - raw,
        "persistence_decoded_vs_raw": pers_dec - raw,
        "ae_reconstruction_vs_raw": tgt - raw,
        "model_vs_decoded_target": pred - tgt,
        "persistence_decoded_vs_decoded_target": pers_dec - tgt,
    }
    f, a = pred - tgt, tgt - raw

    def section(sel):
        m = mask & sel
        out = {k: _stats(v, m) for k, v in errs.items()}
        out["scored_tokens"] = int(m.sum())
        out["masked_tokens"] = int((~m & sel).sum())
        if m.any():
            mf, ma = out["model_vs_decoded_target"]["mse"], out["ae_reconstruction_vs_raw"]["mse"]
            cross = float(2 * np.mean((f * a)[m]))
            out["decomposition"] = {
                "forecast_mse_f": mf, "ae_mse_a": ma, "cross_term": cross,
                "identity_residual": out["model_vs_raw"]["mse"] - (mf + ma + cross)}
            for ref in ("persistence_raw_vs_raw", "persistence_decoded_vs_raw"):
                p = out[ref]["mse"]
                out[f"improvement_pct_vs_{ref}"] = (p - out["model_vs_raw"]["mse"]) / p * 100 if p else None
        return out

    frame = np.broadcast_to(np.arange(raw.shape[1])[None, :, None], mask.shape)
    lab = np.broadcast_to(np.asarray(labels)[:, None, None], mask.shape)
    report = {"overall": section(np.ones_like(mask)), "frame_1": section(frame == 0),
              "per_experiment": {c: section(lab == c) for c in dict.fromkeys(labels)}}
    per_frame = {f"{k}_mse": [] for k in errs}
    per_frame |= {"cross_term": [], "scored_tokens": []}
    for t in range(raw.shape[1]):
        m = mask[:, t]
        for k, v in errs.items():
            per_frame[f"{k}_mse"].append(_stats(v[:, t], m)["mse"])
        per_frame["cross_term"].append(float(2 * np.mean((f * a)[:, t][m])) if m.any() else None)
        per_frame["scored_tokens"].append(int(m.sum()))
    report["per_frame"] = per_frame
    return report


@torch.no_grad()
def rollout_decoded(model, batch, cfg, device, chunk):
    """Decoded physical `(pred, target, persistence)` exactly as `evaluate()`."""
    NX, LD, ctx = cfg.NUM_X, cfg.LATENT_DIM, cfg.VAL_CONTEXT_STEPS
    n = cfg.NUM_TIME - ctx
    amp = str(device).startswith("cuda")
    outs = []
    for start in range(0, batch.shape[0], chunk):
        b = batch[start:start + chunk].to(device)
        B = b.shape[0]
        true_f = b[:, ctx * NX:, :LD].reshape(B, n, NX, LD).float()
        last_f = b[:, (ctx - 1) * NX:ctx * NX, :LD].float()
        with (torch.autocast(device_type="cuda", dtype=torch.bfloat16) if amp
              else contextlib.nullcontext()):
            pred_f = T._run_with_oom_backoff(
                lambda bb: T.rollout_frames(model, bb, cfg), b, device)
        if pred_f.shape[1] != n:
            raise RuntimeError(f"rollout produced {pred_f.shape[1]} of {n} frames")
        outs.append([T.decode_centroid(x.float(), cfg).cpu().double().numpy() for x in (
            pred_f, true_f, last_f.unsqueeze(1).expand(-1, n, -1, -1))])
    return [np.concatenate(z) for z in zip(*outs)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    E.add_common_args(parser)
    parser.add_argument("--source-root", default=None,
                        help="upstream Final_Cubed_OG_Data_wLatent tree; default: "
                             "val_80.h5's recorded source_root attribute")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1),
                        help="parallel pickle readers (0 = serial)")
    parser.add_argument("--output", default=None,
                        help="also write the JSON report here (never overwritten)")
    args = parser.parse_args(argv)
    if args.rollout_seqs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("--rollout-seqs/--batch-size must be positive, --workers >= 0")
    if args.output and os.path.exists(args.output):
        parser.error(f"--output {args.output} already exists; refusing to overwrite")

    checkpoint, cfg, model, _ = E.load_checkpoint_model(args)
    if cfg.HALF_TIME_MODE:
        parser.error("HALF_TIME_MODE checkpoints are not supported by this comparison")
    path, rows, labels, batch, on_disk, attrs = E.load_audit_rows(
        args.data_dir, cfg, args.rollout_seqs)
    source_root = args.source_root or str(attrs.get("source_root", ""))
    if not source_root or not os.path.isdir(source_root):
        parser.error(f"upstream source tree {source_root!r} not found: pass --source-root "
                     "<.../Final_Cubed_OG_Data_wLatent> (the tree val_80.h5 was built from)")
    total = int(attrs.get("total_timestamps", 1200))

    log = lambda msg: print(msg, file=sys.stderr, flush=True)
    log(f"[raw-compare] recovering {len(rows)} audit windows from {source_root}")
    found, frames = recover_windows(on_disk, source_root, total, args.workers)
    keep = [r for r, rec in enumerate(found) if rec["status"] == "recovered"]
    log(f"[raw-compare] recovered {len(keep)}/{len(found)} windows")
    if not keep:
        raise SystemExit("no window could be recovered exactly; nothing to score "
                         f"(reasons: {sorted({f['reason'] for f in found})})")
    truth_sources = sorted({fr.truth_source for d in frames.values() if d
                            for fr in d.values() if fr is not None})
    raw, present = assemble_raw(found, frames, cfg.NUM_TIME)
    ctx = cfg.VAL_CONTEXT_STEPS
    with contextlib.redirect_stdout(sys.stderr):
        pred, tgt, pers = rollout_decoded(model, batch[keep], cfg, args.device, args.batch_size)
    kept_labels = [labels[r] for r in keep]
    raw_last = np.where(present[keep, ctx - 1][..., None], raw[keep, ctx - 1], np.nan)
    scores = score(pred, tgt, pers, raw[keep, ctx:], raw_last,
                   present[keep, ctx:], kept_labels)

    report = {
        "cohort": "r500_audit_rows_exact_source_recovery",
        "checkpoint": os.path.abspath(args.checkpoint),
        "checkpoint_sha256": E.sha256(args.checkpoint),
        "checkpoint_step": checkpoint.get("step"),
        "weights_source": checkpoint.get("weights_source", "legacy_unspecified"),
        "decoder": cfg.DECODER_SCRIPTED_PATH,
        "decoder_sha256": E.sha256(cfg.DECODER_SCRIPTED_PATH),
        "validation_file": str(path.resolve()),
        "split_version": str(attrs.get("split_version", "unrecorded")),
        "source_root": source_root,
        "raw_truth": truth_sources,
        "units": "m/s (MSE: (m/s)^2); centroid vx, vy, vz; component-mean",
        "context_frames": ctx,
        "horizon_frames": cfg.NUM_TIME - ctx,
        "total_timestamps": total,
        "recovery": {"selected": len(found), "recovered": len(keep),
                     "rejected": len(found) - len(keep),
                     "rejection_reasons": sorted({f["reason"] for f in found
                                                  if f["status"] != "recovered"})},
        "reconciliation": {
            "model_vs_decoded_target_mse_all_recovered_tokens":
                float(np.mean((pred - tgt) ** 2)),
            "note": "equals evaluate_checkpoint rollout_mse when no row is rejected"},
        "rows": [{"validation_row": int(rows[r]), "label": labels[r],
                  **{k: v for k, v in rec.items() if k not in ("h5_index", "source_files")},
                  **({"first_source_file": rec["source_files"][0],
                      "last_source_file": rec["source_files"][-1]}
                     if rec["status"] == "recovered" else {})}
                 for r, rec in enumerate(found)],
        "scores": scores,
    }
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        with open(args.output, "x") as fh:
            fh.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
