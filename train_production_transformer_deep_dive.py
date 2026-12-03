"""
Deep-dive transformer trainer for the NeurIPS latent fluid-dynamics sequences.

v2.0 PINNING NOTE (NUM_TIME=80)
===============================
This trainer is intentionally pinned to the 80-frame (v2.0) target. There is
NO 40/80 switch, NO --num-time flag, and NO 40-frame fallback. The v1.0
40-frame model remains fully reproducible from its frozen inputs and outputs:

  * data:       transformer_neurIPS/data/train_40.h5 / val_40.h5 (unchanged)
  * checkpoint: transformer_neurIPS/saved_models/r1_a3b_delta_ar_rollout_best.pt
  * results:    transformer_neurIPS/tests/reports/*.md

v2.0 is a distinct, forward-only pinned target: `train_80.h5` / `val_80.h5`,
positional-embedding capacity `NUM_TIME * NUM_X = 80 * 10 = 800` tokens
(v3.1 restricted NUM_X from 26 to 10; see OVERVIEW.md §12.1).
See transformer_neurIPS/OVERVIEW.md for the full v1.0 -> v2.0 rationale.

This is the ARM-DRIVEN rewrite. One process trains exactly one "arm" (a named
set of config overrides); `sweep_deep_dive.py` runs several arms concurrently on
one box and aggregates the results into a single uploadable report.

    # zero-arg default (Mac/MPS friendly): launches the v1.0 winner arm
    # `a3b_delta_ar` with the default warm-start from
    # `saved_models/r1_a3b_delta_ar_rollout_best.pt` and the auto-detected
    # device regime (rainbow micro-batch on MPS/CPU, H200-defaults on CUDA).
    python train_production_transformer_deep_dive.py

    # explicit overrides (all optional):
    python train_production_transformer_deep_dive.py --arm a0_control --max-steps 6000
    python train_production_transformer_deep_dive.py --diagnostics-only
    python train_production_transformer_deep_dive.py --smoke-test
    python train_production_transformer_deep_dive.py --list-arms

WHAT CHANGED VS THE PREVIOUS VERSION, AND WHY
=============================================
Bugs, all of which capped rollout quality independently of architecture:

1. CAUSALITY. Fixed in model_variants.py (see its docstring). Every run now
   PROVES causality at startup via `probe_causality()` and refuses to train if
   the model can see the future (override with --allow-leak).

2. THE HEADLINE METRIC COMPARED DIFFERENT POPULATIONS. Persistence MSE was
   computed over the whole validation batch (512 sequences) while the model
   rollout was computed over `[:8]`. `persistence_improvement_pct` was therefore
   512 baseline sequences against 8 model sequences. `evaluate()` now scores
   both on the identical, fixed, unshuffled row set.

3. `OneCycleLR` NEVER ANNEALED. With `EPOCHS=100000` and `pct_start=0.1` the
   warmup spanned the first 10,000 epochs, so the LR was still ramping and the
   cosine decay that breaks plateaus was 90,000 epochs away. Replaced with an
   explicit warmup + cosine schedule over the ACTUAL step budget.

4. THE AR AUXILIARY LOSS TRAINED THE WRONG THING. `ar_context_len=128` is
   `4*26 + 24`, i.e. mid-frame, and `AR_ROLLOUT_STEPS=5` stayed inside that one
   time frame -- so it trained spatial continuation, not temporal dynamics. The
   AR loss is now FRAME-ALIGNED: context is a whole number of frames and the
   horizon is a whole number of frames.

5. NO GRADIENT CLIPPING, and fp16+GradScaler on hardware with bf16.

6. UNNORMALIZED INPUT FEATURES. prepare_data.py writes columns 47:52 as raw
   magnitudes (x in [-29,69], y/z in +-80, t in [0,39], param in [5.6,17.8])
   next to latents in ~[0,1], all through one nn.Linear -- a ~200x
   input-variance mismatch. `NORMALIZE_FEATURES` standardises per column using
   statistics measured from the training split and stored in the checkpoint.

7. WALL-CLOCK BUDGETS BIAS A CONCURRENT SWEEP. Arms sharing a GPU slow each
   other down unequally, so a time budget silently gives some arms more
   gradient steps than others. The clock is now OPTIMIZER STEPS, with wall time
   only as a safety net.

Also: `TRAIN_SUBSET_RATIO` was 0.5 (half the data unused) and validation ran
every epoch (~29 optimizer steps at full data), which spent most of the run
inside a 728-step sequential rollout. Both are now explicit and step-based.

FREE DIAGNOSTICS (`--diagnostics-only`)
=======================================
Two questions get answered before any training, because a wrong answer to
either makes the whole sweep meaningless:

* Is attention actually causal, under this exact torch build? Probed, both for
  the fixed implementation and for the old `nn.MultiheadAttention` + is_causal
  hint call, so the historical leak is measured rather than assumed.

* Is there ANY learnable temporal structure beyond persistence? A ridge-fit
  linear frame-to-frame map is rolled out under the identical protocol. If a
  linear map beats persistence by a lot and the transformer does not, the
  transformer is broken. If the linear map also gets ~0%, persistence is simply
  a strong baseline at this sampling rate and the framing needs to change, not
  the architecture.

IF YOU ARE RUNNING THIS ON CUDA
===============================
The trainer detects the device once at startup via `pick_device()` and picks a
`TrainRegime` accordingly. The CUDA branch is the fast-path; MPS/CPU is the
laptop-debug path. What the CUDA branch flips vs. MPS, and why:

  * physical micro-batch bumps from 1 to 32 (or 64 if the device name contains
    "H200") and gradient accumulation collapses to 1. On MPS the caching
    allocator cannot reuse blocks across the changing shapes of an
    autoregressive rollout, so peak memory scales with the batch inside ONE
    rollout call -- a batch of 32 blows past a Mac's MPS ceiling on the very
    first batch. CUDA has no such fragmentation problem, so we run the full
    batch physically and drop the accumulation loop entirely.
  * autocast to bf16 turns on (Ampere+/H200); GradScaler is NOT used because
    bf16 does not underflow the way fp16 does.
  * `torch.compile(model)` is attempted in a try/except (never fatal): a 15-30%
    step-time win on H200, but MPS Inductor is not production-ready.
  * `torch.backends.cudnn.benchmark = True` and
    `torch.set_float32_matmul_precision('high')` are set so the residual fp32
    ops (LayerNorm, softmax reductions) run on TF32 cores.

The banner printed at startup shows a small CUDA-vs-MPS diff table so the
regime is obvious in every log; set `PFD_NO_COLOR=1` (or `NO_COLOR=1`, or pipe
stdout to a file) to strip the ANSI colouring.

H200 PERMUTATIONS (intended, NOT executed by this agent)
========================================================
Three runs are meant to be launched on an H200 host once the repo lands there.
The code is already H200-ready: dropping the tree onto a CUDA box and invoking
this trainer picks up all the CUDA-branch defaults automatically. No code edits
are required on the CUDA host.

  (a) WARM-START FROM v1.0 (promoted path):
        python train_production_transformer_deep_dive.py --arm a3b_delta_ar
      Uses the default `--warm-start saved_models/r1_a3b_delta_ar_rollout_best.pt`
      so 99.57% of the 4.79 M params transfer from the 40-frame winner and only
      `time_embeddings.weight` reinitialises for the new 80-frame horizon.

  (b) COLD-START FROM SCRATCH (comparison run):
        python train_production_transformer_deep_dive.py --arm a3b_delta_ar --no-warm-start
      Same arm, no v1.0 weights. Answers "how much of v2.0 quality is the extra
      horizon vs. the pre-training".

  (c) STAGED 40->80 CURRICULUM (optional):
      Reserved for the case where (a) plateaus. Fine-tune (a) at frozen
      transformer body and only re-train the time embedding + output head for a
      short window, then unfreeze. Not implemented here -- the code path is
      just (a) with a manual LR schedule / param-group override.

PROMOTION GATE (H200)
=====================
An 80-frame checkpoint is promotable only if BOTH of the following hold:

  * `probe_causality(...)['causal'] is True` on the FINAL weights, not just at
    startup. The trainer already refuses to save otherwise.
  * val-loss at the shared 1..28-frame horizon is not WORSE than the frozen
    v1.0 numbers in `tests/reports/r1_a3b_delta_ar_deep_dive.md`
    (single-step centroid MAE 2.47e-4, 28-frame rollout MAE 9.96e-4,
    latent MSE 4.11e-5). This is exactly the shared window `persistence_formal_documentation.py`
    reports; a v2.0 regression at those horizons means the extension to 68 frames
    is being paid for by short-horizon quality, which we do not want.

CHECKPOINT NAMING (compatible with persistence_formal_documentation.py)
=======================================================================
Every saved checkpoint follows the `r{SWEEP_ROUND}_{ARM}_{kind}.pt` pattern
(kinds: `best`, `rollout_best`, `train_best`, `latest`). This is exactly the
pattern `persistence_formal_documentation.py`'s `PFD_RUN` / `PFD_KIND` env-vars
key off, so a promoted H200 checkpoint drops straight into that harness with
no rename step.

SCRIPTED MODEL SAVES
====================
`Config.SAVE_SCRIPTED_MODELS = True` (default) makes every call to
`save_checkpoint(...)` also emit a self-contained TorchScript companion at
`<path>_scripted.pt`. Unlike the plain state-dict `.pt`, the scripted file
does NOT need `model_variants.py` / `Config` on the reload side: the whole
computation graph and every parameter/buffer are baked into the artifact,
so `torch.jit.load(path)` works standalone.

For every kind of checkpoint the trainer produces, the paired files are:

    r{SWEEP_ROUND}_{ARM}_{kind}.pt           # state dict (existing)
    r{SWEEP_ROUND}_{ARM}_{kind}_scripted.pt  # TorchScript companion (new)

Guardrails around the scripted save (see `save_scripted_model()` for the
implementation of each one):

  * `torch.compile(model)` is unwrapped via `getattr(model, "_orig_mod",
    model)` BEFORE scripting -- TorchScript cannot script an
    `OptimizedModule`.
  * `torch.jit.script` is attempted first (preserves control flow such as
    the `PREDICT_DELTA` branch), then `torch.jit.trace` on a
    representative synthetic input as a fallback.
  * `feat_mean` / `feat_std` are asserted to be registered buffers on
    both `BaseTransformer` and `FrameTransformer` before saving, because
    a plain attribute would not ride along in the scripted artifact and
    the eval side would silently see uninitialised statistics.
  * `frame_native` (class attribute) is honoured to size the
    representative example correctly for `FrameTransformer` vs. the
    token-native variants.
  * After writing, the file is reloaded with `torch.jit.load` and one
    forward is executed on a CPU synthetic input; a failed roundtrip is
    logged in yellow but does not abort training -- the state-dict `.pt`
    is authoritative.
  * Every completed write (state-dict AND scripted) is logged with the
    full absolute path in RAINBOW colouring via `_log_write()`, so
    scrollback answers 'where did that go?' without re-deriving
    `Config.CHECKPOINT_DIR`. Honours `PFD_NO_COLOR` / `NO_COLOR` /
    non-tty stdout.

Unit-tested end-to-end in `tests/test_scripted_save.py` (compile-unwrap,
buffer-requirement failure mode, frame-native and token-native variants,
`torch.jit.load` roundtrip on CPU, rainbow-log absolute-path emission).

DECODED-CENTROID TRAINING LOSS
==============================
The training / evaluation error metric is no longer computed in the 47-dim
autoencoder latent space. Latent-L2 is not a physical quantity: its
per-dimension scale is arbitrary, its rotation/basis is set by the encoder
training seed, and L2 in latent space is not comparable across runs,
checkpoints, arms, or encoder retrainings. Instead, both the prediction and
the target are decoded through the frozen scripted GEN3 AttentionSE decoder
(`encoder/autoencoderGEN3/saved_models_production/`
`Model_GEN3_05_AttentionSE_absolute_best_scripted.pt`) and scored on the
central velocity triplet `(vx, vy, vz)` at index 62 of 125 spatial points
(slice `[186:189]` of the 375-dim reconstruction). Gradients flow through
the decoder into the transformer -- the decoder's parameters are frozen
(`requires_grad=False`) so nothing in the encoder is trained by this loss.

Units correction (2026-12-03): the AE output is normalized velocity.
Training losses retain that historical scale; physical reporting applies
FloatConverter's inverse, u = 0.461344 * decoded - 0.197745. Targets remain
decoded latents, NOT raw simulation velocities. See
docs/FDTRANSFORMER_METRICS_INVESTIGATION.md before comparing to AE errors.

The retirement is intentionally auditable: every latent-space error metric
that was replaced carries a comment block beginning with the sentinel
`# LATENT-SPACE ERROR RETIRED`. Grep for that string to find every disabled
call site. The informational latent floor from `null_baselines()` and the
`linear_frame_baseline()` diagnostic still use `l2_loss` / `mse_loss` /
`F.huber_loss` -- they are LATENT-space sanity anchors, not the training
target (`null_baselines()` also reports a `centroid_l2` key per candidate,
which IS in the training's metric space and is what `train()` actually
gates its floor/anchor checks on). See `transformer_neurIPS/OVERVIEW.md`
§10.9.7 for the rationale, centroid-index derivation, and the console/wandb
schema changes.
"""

import argparse
import atexit
import concurrent.futures
import copy
import shutil
import socket
import warnings
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from ae_contract import VELOCITY_RANGE_MPS, velocity_to_mps

try:
    from model_variants import get_model, seq_to_frames, FRAME_META_COLS, moe_aux_loss
except ImportError:
    from transformer_neurIPS.model_variants import (
        get_model, seq_to_frames, FRAME_META_COLS, moe_aux_loss)


# --------------------------------------------------------------------------- #
# Console color (ANSI) + device-adaptive training regime
# --------------------------------------------------------------------------- #
# Copied verbatim from persistence_formal_documentation.py to avoid taking a
# hard dependency on that module (it does file I/O and reads env vars at
# import time). Step 6 of the migration plan owns that file; if the helpers
# diverge, sync them back there.
_COLOR_ON = (
    os.environ.get("PFD_NO_COLOR") is None
    and os.environ.get("NO_COLOR") is None
    and (sys.stdout.isatty() or os.environ.get("PFD_FORCE_COLOR") is not None)
)

_ANSI = {
    "reset": "\033[0m", "bold": "\033[1m", "dim": "\033[2m",
    "red": "\033[91m", "green": "\033[92m", "yellow": "\033[93m",
    "blue": "\033[94m", "magenta": "\033[95m", "cyan": "\033[96m",
}
_RAINBOW = ["red", "yellow", "green", "cyan", "blue", "magenta"]


def _c(text, color):
    if not _COLOR_ON:
        return text
    return f"{_ANSI[color]}{text}{_ANSI['reset']}"


def _bold(text, color=None):
    if not _COLOR_ON:
        return text
    prefix = _ANSI["bold"] + (_ANSI[color] if color else "")
    return f"{prefix}{text}{_ANSI['reset']}"


def _rainbow(text):
    """Cycle non-whitespace characters through the rainbow palette."""
    if not _COLOR_ON:
        return text
    out, i = [], 0
    for ch in text:
        if ch.strip():
            out.append(f"{_ANSI[_RAINBOW[i % len(_RAINBOW)]]}{ch}")
            i += 1
        else:
            out.append(ch)
    out.append(_ANSI["reset"])
    return "".join(out)


def _banner(title):
    line = "=" * (len(title) + 4)
    print(_c(line, "cyan"))
    print(_bold(f"  {title}", "cyan"))
    print(_c(line, "cyan"))


# --------------------------------------------------------------------------- #
# Checkpoint-status banner (v6.0) -- resume vs. cold-start must be
# impossible to miss scrolling through a long log. Deliberately louder
# than the CUDA/MPS regime banner above: wider, boxed on all four sides,
# padded with blank lines on both sides, and colour-coded on the actual
# risk (green = resumed real progress, red = training is starting over
# from step 0 with nothing loaded) rather than on device type. This is a
# direct response to a real incident (OVERVIEW.md v6.0) where a cold
# restart silently discarded 12 hours of progress and nothing in the
# console output called it out.
# --------------------------------------------------------------------------- #
def _print_checkpoint_status_banner(resumed, cross_version, warm_started,
                                     step, latest_path, warm_start_path,
                                     log=print):
    if resumed and not cross_version:
        headline = f"RESUMING FROM CHECKPOINT -- STEP {step}"
        detail = f"loaded: {os.path.abspath(latest_path)}"
        color = "green"
    elif resumed and cross_version:
        headline = "STARTING OVER -- CROSS-VERSION CHECKPOINT, STEP RESET TO 0"
        detail = f"shape-compatible weights only from: {os.path.abspath(latest_path)}"
        color = "yellow"
    elif warm_started:
        headline = "STARTING OVER -- WARM-STARTED WEIGHTS ONLY, STEP 0"
        detail = f"warm-start weights from: {os.path.abspath(warm_start_path)}"
        color = "yellow"
    else:
        headline = "STARTING COMPLETELY FRESH -- STEP 0, RANDOM INIT, NOTHING LOADED"
        detail = "no resume checkpoint and no --warm-start weights were loaded"
        color = "red"

    width = max(len(headline), len(detail)) + 8
    bar = "#" * width
    blank = "#" + " " * (width - 2) + "#"

    # "several carriage returns" before, per explicit request -- make the
    # banner impossible to mistake for scrollback from the previous section.
    log("\n" * 4)
    log(_bold(bar, color))
    log(_bold(blank, color))
    log(_bold("#" + headline.center(width - 2) + "#", color))
    log(_bold("#" + detail.center(width - 2) + "#", color))
    log(_bold(blank, color))
    log(_bold(bar, color))
    # "about 5 more carriage returns" after.
    log("\n" * 5)


# --------------------------------------------------------------------------- #
# Single-process-per-arm lock (v6.0) -- makes a second, overlapping launch
# of the SAME arm (same CHECKPOINT_DIR/run_name) refuse to start instead of
# silently training in parallel against the same wandb run id and the same
# checkpoint files. Deliberately simple (a JSON file + mtime staleness
# check, no flock/fcntl) since the failure mode this guards against is a
# human or a launcher script re-running the same command, not a tight race.
#
# release_run_lock() is atexit-registered, so it fires on a normal exit or
# an uncaught Python exception -- but NOT on SIGKILL, which is exactly what
# a CUDA OOM under real memory pressure can trigger indirectly (the Linux
# OOM-killer reaping a process outright, not the Python-level
# torch.OutOfMemoryError unwinding normally) -- confirmed happening for
# real (OVERVIEW.md v7.11): a 3-way concurrent OOM left orphaned lock
# files, and the OLD 1800s (30 min) threshold here meant every relaunch
# attempt within that half hour kept refusing to start, with no live
# process left to blame it on and no way to check across a brand-new pod
# (different host/pid namespace) whether the recorded owner is really
# dead. The staleness check is the ONLY recovery path for that case by
# design (see release_run_lock()'s own docstring) -- so it needs a
# threshold that's actually proportional to how often a truly-alive
# process re-touches the lock (touch_run_lock() fires every
# RUN_LOCK_TOUCH_EVERY_STEPS=25 steps, ~20-30s apart under normal CUDA
# throughput -- confirmed against this session's own real run logs;
# deliberately kept on this fast, fixed cadence and NOT tied to
# CHECKPOINT_EVERY_STEPS, which was raised separately to stop the actual
# checkpoint WRITE from firing every ~19s on fast hardware -- see both
# constants' own comments in Config), not a blanket "comfortably long"
# guess that was ~60-90x looser than needed.
# 300s is still a healthy 10-15x margin over that real cadence (covers a
# slow eval, a slow network-volume checkpoint write, or general GPU
# contention) while cutting a crash's real recovery wait from 30 minutes
# to 5. Overridable via PFD_LOCK_STALE_SECONDS for a regime that's
# genuinely slower than this (e.g. an MPS run with a much longer
# per-checkpoint-cycle wall-clock) without needing a code change.
LOCK_STALE_SECONDS = int(os.environ.get("PFD_LOCK_STALE_SECONDS", "300"))


def acquire_run_lock(cfg, run_name, log=print):
    """Create `{run_name}.lock` under CHECKPOINT_DIR, or raise SystemExit if
    a live (non-stale) lock for this run already exists. Returns the lock
    path; caller is responsible for keeping it fresh (`touch_run_lock`) and
    removing it (`release_run_lock`, best done via `atexit.register`).
    """
    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    lock_path = os.path.join(cfg.CHECKPOINT_DIR, f"{run_name}.lock")
    if os.path.exists(lock_path):
        age = time.time() - os.path.getmtime(lock_path)
        if age < LOCK_STALE_SECONDS:
            try:
                prev = json.load(open(lock_path))
            except Exception:
                prev = {}
            remaining = LOCK_STALE_SECONDS - age
            raise SystemExit(_bold(
                f"REFUSING TO START: another process appears to already be "
                f"training arm '{run_name}' -- lock at {lock_path} was last "
                f"touched {age:.0f}s ago by host={prev.get('host', '?')} "
                f"pid={prev.get('pid', '?')} (started {prev.get('started', '?')}). "
                f"This is exactly the failure mode that produced two "
                f"overlapping wandb histories in the same run (OVERVIEW.md "
                f"v6.0) -- refusing rather than risking it again. If that "
                f"process is actually dead (e.g. it crashed/OOM'd and never "
                f"got to clean up its own lock -- SIGKILL skips that, see "
                f"release_run_lock()'s docstring), you have two options: "
                f"wait {remaining:.0f}s for this lock to age past "
                f"LOCK_STALE_SECONDS={LOCK_STALE_SECONDS}s and auto-reclaim on "
                f"the next launch attempt, or delete {lock_path} yourself "
                f"right now and relaunch immediately.",
                "red"))
        log(_c(f"  [lock] reclaiming stale lock at {lock_path} "
               f"(age {age:.0f}s > {LOCK_STALE_SECONDS}s -- previous process "
               f"likely crashed or was killed without cleaning up)", "yellow"))
    info = {"host": socket.gethostname(), "pid": os.getpid(),
             "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    tmp = lock_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(info, f)
    os.replace(tmp, lock_path)
    atexit.register(release_run_lock, lock_path)
    return lock_path


def touch_run_lock(lock_path):
    """Heartbeat: bump the lock file's mtime so a slow-but-alive process is
    never mistaken for a dead one by another launch's staleness check.
    Best-effort -- never raises into the training loop.
    """
    try:
        os.utime(lock_path, None)
    except Exception:
        pass


def release_run_lock(lock_path):
    """Best-effort cleanup, registered with atexit so it fires on normal
    exit and most exception paths (not on SIGKILL -- the staleness check
    in `acquire_run_lock` is what covers that case on the NEXT launch).
    """
    try:
        os.remove(lock_path)
    except Exception:
        pass


def pick_device():
    """Prefer cuda > mps > cpu. Returns a torch.device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def print_device_detection_banner(requested=None):
    """Print, as the FIRST thing this script does on any invocation path
    (train / --smoke-test / --diagnostics-only / --list-arms), which compute
    device this run resolved to. `resolve_train_regime()`'s banner (printed
    later, only on the train/smoke paths) covers the detailed micro-batch
    regime; this one line exists so a run's device is never a mystery you
    have to scroll for.
    """
    device = torch.device(requested) if requested else pick_device()
    if device.type == "cuda":
        try:
            name = torch.cuda.get_device_name(0)
        except Exception:
            name = "unknown GPU"
        print(_bold(f"[DEVICE DETECTED] CUDA — {name}", "green"), flush=True)
    elif device.type == "mps":
        print(_rainbow("[DEVICE DETECTED] MPS (Apple Silicon)"), flush=True)
    else:
        print(_bold("[DEVICE DETECTED] CPU (no CUDA/MPS available)", "yellow"),
              flush=True)
    return device


@dataclass
class TrainRegime:
    device: str
    micro_batch: int
    virtual_batch: int
    eval_micro_batch: int
    aux_micro_batch: int
    disable_ar: bool
    use_amp: bool
    amp_dtype: Any
    compile_model: bool
    cudnn_benchmark: bool
    banner: str


def _regime_banner_mps_cpu(micro_batch, eval_micro_batch=1):
    header = _rainbow(f"🌈 MICRO-BATCH MODE (micro_batch={micro_batch}, "
                      f"eval_micro_batch={eval_micro_batch})")
    why = ("WHY (train micro_batch=1): on MPS/CPU the caching allocator "
           "cannot reuse blocks across the changing shapes of an "
           "autoregressive TRAINING rollout (backward graph retained per "
           "step), so peak memory scales with the batch inside ONE rollout "
           "call and blows past the device ceiling on the very first batch. "
           "micro_batch=1 keeps each forward within budget (same rationale "
           "documented in persistence_formal_documentation.py).")
    why_eval = ("WHY eval_micro_batch stays 1 by default (but CAN be raised "
                "via PFD_MPS_EVAL_BATCH=N): evaluate()'s teacher-forced pass "
                "and rollout run under @torch.no_grad(), so the TRAINING "
                "backward-graph argument above doesn't apply -- confirmed "
                "live the real bottleneck is MPS's per-op dispatch overhead "
                "(25,410 individual batch=1 forwards cost ~55min/eval for "
                "the teacher-forced pass alone). But raising the batch is "
                "its OWN real memory risk, for a DIFFERENT reason, also "
                "confirmed live (two crashes, not a guess): "
                "rollout_frames()'s context grows every one of its ~680 "
                "iterations, so the caching allocator sees a new shape "
                "almost every step and can't reuse blocks -- the same "
                "'changing shapes' pathology as the training case above, "
                "just via accumulation instead of backward-graph retention "
                "-- compounding with whatever ELSE is using this machine's "
                "shared Metal memory pool at that moment. Safe on a box "
                "with headroom to spare (CUDA already runs the identical "
                "code path at eval_micro_batch=32-64 safely); NOT a safe "
                "default across machines/moments, so it stays opt-in.")
    what = ("WHAT CHANGES ON CUDA: micro_batch bumps to 32 (64 on H200), "
            "gradient accumulation collapses to 1, AMP bf16 turns on, "
            "torch.compile is attempted, cudnn.benchmark is enabled.")
    return "\n".join([header, why, why_eval, what])


def _regime_banner_cuda(micro_batch, virtual_batch, compile_model):
    header = _bold("[CUDA DETECTED — H200 DEFAULTS ACTIVE]", "green")
    diff = [
        ("batch size",         str(micro_batch),  "1"),
        ("eval batch",         str(micro_batch),  "1"),
        ("AR/aux batch",       str(micro_batch),  "1"),
        ("AR aux loss",        "enabled",          "DISABLED"),
        ("AMP dtype",          "bfloat16",         "off"),
        # Was a hardcoded "on" regardless of the actual flag (OVERVIEW.md
        # v7.19 follow-up) -- misleading the moment compile_model's CUDA
        # default flipped to off, since this banner is printed before
        # torch.compile is ever attempted and has no other way to reflect
        # a PFD_COMPILE_MODEL=1 override either. Now reads the real value.
        ("torch.compile",      "on" if compile_model else "off", "off"),
        ("cudnn.benchmark",    "on",               "off"),
        ("grad accumulation",  str(max(1, virtual_batch // micro_batch)), "32"),
    ]
    lines = [header, "  {:<22}  {:<20}  {:<20}".format(
        "setting", _bold("CUDA", "green"), _c("MPS/CPU", "dim"))]
    for label, cuda_val, mps_val in diff:
        lines.append("  {:<22}  {:<20}  {:<20}".format(
            label, _bold(cuda_val, "green"), _c(mps_val, "dim")))
    return "\n".join(lines)


def resolve_train_regime(device):
    """Return the device-adaptive `TrainRegime` and apply the CUDA-only
    matmul-precision / cudnn.benchmark side effects when applicable.
    """
    dev_str = device.type if hasattr(device, "type") else str(device)
    dev_str = dev_str.split(":")[0]

    if dev_str == "cuda":
        try:
            name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
        except Exception:
            name = ""
        # OVERVIEW.md v10.6: live GPU-utilization check on a solo H200 run
        # (round 320) found the default batch=64 leaves most of the card
        # idle -- 17% memory used (24.5/143.8 GB), power draw 18-27% of
        # the 700W cap, GPU-util oscillating 0-67% with SM clock already
        # pinned at its max (P0, not thermally/power-limited) -- i.e.
        # kernel-launch-overhead-bound, not compute-bound, with ample
        # headroom to go wider. PFD_CUDA_MICRO_BATCH is an opt-in override
        # (unset preserves the exact hardcoded 64/32 default byte-for-
        # byte) rather than a blanket default change, since a larger
        # batch changes gradient-noise characteristics (see AR_SCHED_MIX_P
        # discussion) and hasn't been validated as safe for every existing
        # arm/regime yet -- deliberately a single knob to test in
        # isolation on the next run, not a silent default flip.
        _cuda_batch_override = os.environ.get("PFD_CUDA_MICRO_BATCH", "")
        if _cuda_batch_override:
            micro = int(_cuda_batch_override)
        else:
            micro = 64 if "H200" in name.upper() else 32
        virtual = micro                       # accumulation off
        # CUDA-only side effects, guarded so this stays safe under a mocked
        # torch.cuda.is_available() in the tests.
        try:
            torch.set_float32_matmul_precision('high')
        except Exception:
            pass
        try:
            if torch.cuda.is_available():
                torch.backends.cudnn.benchmark = True
        except Exception:
            pass
        # torch.compile disabled by default (OVERVIEW.md v7.19): diagnosed
        # live on branch Q's launch -- 3 concurrent training processes each
        # spawn their OWN torch._inductor compile_worker pool sized to the
        # host's full core count (`--workers=64` per process observed on a
        # 192-vCPU pod), so N-way concurrent launches oversubscribe the box
        # N times over before a single real training step runs (confirmed:
        # nvidia-smi showed 0% GPU util with ~195 compile_worker processes
        # alive and no training-step log lines yet). The 15-30% steady-state
        # speedup torch.compile buys isn't worth minutes of dead compile
        # time against a ~1-2500-step, ≤1h budget, especially at 3x
        # concurrency. Override with PFD_COMPILE_MODEL=1 to re-enable (e.g.
        # for a single long solo run where the steady-state win amortizes).
        compile_model = os.environ.get("PFD_COMPILE_MODEL", "0") == "1"
        banner = _regime_banner_cuda(micro, virtual, compile_model)
        return TrainRegime(
            device="cuda", micro_batch=micro, virtual_batch=virtual,
            eval_micro_batch=micro, aux_micro_batch=micro,
            disable_ar=False,
            use_amp=True, amp_dtype=torch.bfloat16,
            compile_model=compile_model, cudnn_benchmark=True, banner=banner)

    # MPS / CPU training rollout: the AR training loop's batch=1 clamp
    # predates the v3.1 NUM_X cut (26->10, see OVERVIEW.md §12.1) and was
    # sized for the original L=2080 worst case under a RETAINED BACKWARD
    # GRAPH (see _regime_banner_mps_cpu's "why" above) -- still the safe
    # conservative choice at L=800 for TRAINING, so this stays 1.
    #
    # eval_micro_batch is a SEPARATE knob (OVERVIEW.md §8/§66 MoE-startup-
    # cost follow-up), default kept at 1 -- NOT raised, after live testing
    # on this exact machine, twice, at eval_micro_batch=16 AND 32, both
    # hit real `RuntimeError: MPS backend out of memory`. The real
    # bottleneck for eval wall-clock IS confirmed to be MPS's per-op
    # dispatch overhead, not the STATIC byte math (attn_bytes below stays
    # GiB-scale even at batch=32) -- the full 25,410-row teacher-forced
    # pass at batch=1 measured ~55min/eval by itself. But raising the
    # batch is riskier than that byte math alone suggests, for a SECOND,
    # separate reason found live: rollout_frames()'s context grows by one
    # token on every one of its ~680 iterations, so MPS's allocator sees a
    # new shape almost every step and cannot reuse blocks -- the same
    # "changing shapes defeat the caching allocator" mechanism
    # `_regime_banner_mps_cpu`'s original training-side "why" describes,
    # just via accumulation instead of backward-graph retention, so it
    # was wrong to assume eval's @torch.no_grad() made it exempt. That
    # compounds with whatever ELSE is using this machine's shared Metal
    # memory pool at the time (confirmed live: 66->78 GiB "other
    # allocations" over a few minutes, from unrelated GPU-using processes
    # -- browser tabs, the IDE, WindowServer -- not this process at all).
    # PFD_MPS_EVAL_BATCH=N is an OPT-IN override for a specific box/moment
    # with real headroom to spare; _run_with_oom_backoff() (see evaluate())
    # keeps any chosen value self-correcting rather than a hard crash, but
    # is not a substitute for picking a value the machine can actually
    # sustain for a whole run.
    mps_eval_batch = max(1, int(os.environ.get("PFD_MPS_EVAL_BATCH", "1")))
    banner = _regime_banner_mps_cpu(micro_batch=1, eval_micro_batch=mps_eval_batch)
    # AR / scheduled-sampling losses also clamp to singleton on MPS/CPU: the AR
    # loop is sequential and each intermediate forward keeps its full activation
    # graph for backward, so peak memory scales linearly with AR_SEQS. This
    # clamp predates the v3.1 NUM_X cut (26->10) and was sized against the
    # original L=2080 worst case; it is disabled outright below rather than
    # re-tuned for the smaller L=800, since the OOM this guards against was
    # only ever observed/characterized at the old shape.
    # AR aux loss is DISABLED on MPS/CPU. Even at AR_SEQS=1 the sequential
    # AR loop does `AR_FRAMES * NUM_X` forwards under token tokenization
    # (4*10 = 40 at the default arm's AR_FRAMES=2, post-v3.1 NUM_X=10; was
    # 4*26=104 pre-v3.1), each retaining its full activation graph for
    # backward through `preds` (the `.detach()` only truncates the fed-back
    # token, not the graph of the forward itself). The primary next-token
    # loss still trains the model on MPS; the AR loss is a
    # rollout-stabilization aux and is CUDA-only in v2.0 (kept on CUDA at the
    # arm-specified AR_SEQS).
    return TrainRegime(
        device=dev_str, micro_batch=1, virtual_batch=32,
        eval_micro_batch=mps_eval_batch, aux_micro_batch=1,
        disable_ar=True,
        use_amp=False, amp_dtype=None,
        compile_model=False, cudnn_benchmark=False, banner=banner)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# Decoded-centroid loss constants
# --------------------------------------------------------------------------- #
# The frozen GEN3 AttentionSE decoder reconstructs a 375-dim vector laid out as
# [vx_0, vy_0, vz_0, vx_1, vy_1, vz_1, ..., vx_124, vy_124, vz_124]. The
# central triplet (vx_62, vy_62, vz_62) at slice [186:189] is the physical
# quantity the training loss is scored on. See OVERVIEW.md §10.9.7.
DECODED_DIM = 375
N_TRIPLETS = 125
CENTROID_TRIPLET_IDX = 62            # 0-based, middle of 125
CENTROID_SLICE = slice(186, 189)     # inclusive/exclusive; gives vx, vy, vz
V_LABELS = ("vx", "vy", "vz")

# Index of the (dx,dy,dz) triplet within the flat 125-point cube, matching
# `og_data_prep/Ordered_005_AllPossibleCombos.py`'s own generation order
# EXACTLY (`offsets = [-2,-1,0,1,2]`, nested `for dx: for dy: for dz:`) --
# confirmed by reading that script directly, not just inferred from
# CENTROID_TRIPLET_IDX=62 being 125//2 (which would be true of the middle
# index under ANY ordering, so doesn't by itself prove the 3-D layout).
def _cube_idx(dx, dy, dz):
    return (dx + 2) * 25 + (dy + 2) * 5 + (dz + 2)


assert _cube_idx(0, 0, 0) == CENTROID_TRIPLET_IDX, (
    "_cube_idx(0,0,0) should reproduce the existing, already-verified "
    "CENTROID_TRIPLET_IDX -- if this ever fires, the offset-ordering "
    "assumption above no longer matches og_data_prep's generator.")

# The 6 face-adjacent neighbors of the centroid (dx,dy,dz each +-1 along
# exactly one axis, the other two held at 0) -- NOT the 26-neighbor full
# Moore neighborhood, and NOT diagonal. Used by CENTROID_LOSS_POINTS=
# 'center_plus_6' (see centroid_velocity_loss()).
CENTROID_NEIGHBOR_TRIPLET_IDXS = (
    _cube_idx(-1, 0, 0), _cube_idx(1, 0, 0),
    _cube_idx(0, -1, 0), _cube_idx(0, 1, 0),
    _cube_idx(0, 0, -1), _cube_idx(0, 0, 1),
)

# Euclidean grid distance (in cube-cell units) of every one of the 125
# points from the centroid, indexed 0-124 -- used by CENTROID_LOSS_POINTS=
# 'distance_weighted' for a smooth falloff instead of center_plus_6's
# hard 7-point cutoff or all125's binary center/non-center split.
_CUBE_OFFSETS = [-2, -1, 0, 1, 2]
CENTROID_DISTANCES = tuple(
    (dx * dx + dy * dy + dz * dz) ** 0.5
    for dx in _CUBE_OFFSETS for dy in _CUBE_OFFSETS for dz in _CUBE_OFFSETS
)
assert len(CENTROID_DISTANCES) == 125 and CENTROID_DISTANCES[CENTROID_TRIPLET_IDX] == 0.0


class Config:
    """Defaults for a single run. Arms (below) override fields on this class.

    NOTE: `Config.LOSS` is now IGNORED at training time -- the training loss is
    fixed to the decoded-centroid L2 via `centroid_velocity_loss`. The field is
    kept because several arms (e.g. `a2_mse`, `d4_delta_mse`) still setattr it
    and their overrides must not raise; those overrides simply have no effect
    on the training objective any more. See OVERVIEW.md §10.9.7.
    """

    # -- data ---------------------------------------------------------------
    # v2.0 pinning: hard-coded 80-frame FILE NAMES. See top-of-file docstring.
    # The DIRECTORY they live in can be pointed elsewhere with the env var
    # PFD_DATA_DIR (e.g. PFD_DATA_DIR=/data/ptv-092026, set by run_train.sh);
    # unset keeps the original `<this folder>/data/` location. The file names
    # stay pinned and TRAIN_H5/VAL_H5 remain non-overridable via --set.
    _DATA_DIR = os.environ.get("PFD_DATA_DIR") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data")
    TRAIN_H5 = os.path.join(_DATA_DIR, "train_80.h5")
    VAL_H5 = os.path.join(_DATA_DIR, "val_80.h5")
    CHECKPOINT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_models")

    LATENT_DIM = 47      # latent features per (t, x) location
    # v3.1 (prepare_data.py OVERVIEW.md §12.1): x-sweep restricted to
    # |x| <= 20 (10 samples), down from the full 26-sample sensor line.
    # train_80.h5 / val_80.h5 are written at this width -- keep in sync
    # with prepare_data.py's NUM_X/X_COORDS or TransformerDataset's
    # reshape will hard-crash on shape mismatch.
    NUM_X = 10           # x-locations per time frame (v3.1: was 26)
    NUM_TIME = 80        # time frames per sequence (v2.0 pinned; v1.0 was 40)
    SEQ_LEN = NUM_X * NUM_TIME              # 800 tokens (pre-v3.1: 2080; v1.0: 1040)
    # Column layout written by prepare_data.py:
    #   0:47 latents | 47 x | 48 y | 49 z | 50 t_index | 51 param
    INPUT_DIM = 52

    TRAIN_SUBSET_RATIO = 1.0   # was 0.5; half the data was going unused
    # "Half mode" (OVERVIEW.md v8.0): keep only EVEN time-step indices
    # (0, 2, 4, ...) from every sequence, halving NUM_TIME/SEQ_LEN and the
    # resident data volume -- for faster iteration while exploring the
    # v8.0 strategy menu, not a claimed quality improvement on its own.
    # NOT in PINNED_CONFIG_FIELDS (unlike NUM_TIME/SEQ_LEN themselves,
    # which this derives) -- the sanctioned way to change effective
    # temporal resolution is this switch, not setting NUM_TIME directly.
    # False (default) is a no-op -- every existing arm's exact NUM_TIME=80
    # behavior, unchanged. See resolve_derived_config_fields() (halving
    # happens there, once, right after arm/--set overrides are applied)
    # and TransformerDataset.__init__ (the actual even-index subsampling).
    HALF_TIME_MODE = False

    # -- architecture -------------------------------------------------------
    EMBED_SIZE = 256
    N_HEADS = 8
    N_LAYERS = 6
    DROPOUT = 0.01
    BIAS = True
    VARIANT = 'base'           # base | swiglu | mqa | conv
    USE_SWIGLU = False         # set implicitly by VARIANT='swiglu'
    TOKENIZATION = 'token'     # token (NUM_TIME*NUM_X tokens) | frame (NUM_TIME tokens)
    # Token-mode target (docs/ROLLOUT_FIX_2026-12.md): 'next_token' (legacy:
    # token t predicts token t+1, so teacher forcing sees the TRUE earlier
    # stations of the frame being predicted) | 'next_frame' (block-causal over
    # whole frames; token (f, x) predicts (f+1, x) -- teacher forcing and
    # rollout condition identically, and a rollout is one forward per frame).
    TOKEN_TARGET = 'next_token'
    ATTN_IMPL = 'sdpa'         # sdpa (causal by construction) | mha_hint (old, leaky)
    USE_ROPE = False
    PREDICT_DELTA = False
    # 'persistence' (default): the network's residual anchor is the previous
    # frame's same-x value, i.e. _delta_anchor(). 'ridge': the anchor is the
    # fitted ridge frame-map's prediction instead (see linear_frame_baseline()
    # and BaseTransformer._ridge_anchor()) -- a strictly stronger baseline
    # (+69% vs persistence in the same decoded-velocity space, OVERVIEW.md
    # v4.5), tested on the theory that predicting the residual on top of an
    # already-good linear predictor needs less capacity than rediscovering it
    # from scratch. Only takes effect when PREDICT_DELTA is also True.
    DELTA_ANCHOR = 'persistence'
    # Unit of the PREDICT_DELTA head: 'feat' (legacy) = population latent std
    # (feat_std); 'delta' = std of the one-frame latent change on the training
    # split (compute_delta_stats), stored as the model's `delta_std` buffer.
    # See docs/ROLLOUT_FIX_2026-12.md.
    DELTA_SCALE = 'feat'
    RIDGE_MAP_PATH = os.path.join(CHECKPOINT_DIR, "ridge_frame_map.pt")
    NORMALIZE_FEATURES = True
    USE_META_COLS = True       # False zeroes the (x, y, z, t, param) input columns

    # -- optimisation -------------------------------------------------------
    DEVICE = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    BATCH_SIZE = 64            # physical micro-batch
    ACCUMULATION_STEPS = 8     # effective batch = 512
    EVAL_BATCH_SIZE = 128      # forward-only; kept modest so 5 arms can share a GPU
    LEARNING_RATE = 1e-3       # peak LR
    WARMUP_FRAC = 0.03         # fraction of the step budget spent warming up
    LR_FINAL_FRAC = 0.02       # cosine floor, as a fraction of peak
    # -- v8.0 strategy #2 (OVERVIEW.md v8.1) -- alternate LR schedules,
    # selected via LR_SCHEDULE. 'cosine' (default) is BYTE-FOR-BYTE the
    # single warmup+cosine-decay shape every arm before this has always
    # used -- a no-op for every existing arm/checkpoint. 'wsd' (Warmup-
    # Stable-Decay, MiniCPM/DeepSeek-style) holds LR at its peak between
    # warmup and a final decay window, instead of annealing toward zero
    # for the entire post-warmup budget -- targets the repeatedly-observed
    # "peaks early, then declines" shape (§39/46/48/57/59): today's cosine
    # schedule anneals LR toward its floor exactly as that decline starts,
    # freezing the model into it rather than leaving room to recover.
    # 'cosine_restarts' (SGDR-style) repeats N equal-length cosine cycles
    # over the post-warmup budget, resetting back to peak LR at the start
    # of each -- a different way of giving the optimizer room to escape a
    # local rut instead of decaying into one permanently.
    LR_SCHEDULE = 'cosine'     # 'cosine' | 'wsd' | 'cosine_restarts'
    WSD_DECAY_FRAC = 0.1       # fraction of TOTAL steps spent in the final decay window (wsd only)
    LR_NUM_RESTARTS = 1        # additional cosine cycles after the first, e.g. 1 = two total cycles (cosine_restarts only)
    WEIGHT_DECAY = 0.01
    GRAD_CLIP = 1.0
    ADAM_BETAS = (0.9, 0.95)
    # Optimizer family (branch P, OVERVIEW.md v7.9) -- 'adamw' (default,
    # every arm before branch P used exactly this, unconditionally) |
    # 'lion' | 'sophia'. AdamW's own LEARNING_RATE/WEIGHT_DECAY/ADAM_BETAS
    # above are untouched by this -- Lion/Sophia use their OWN LR/WD
    # (still Config.LEARNING_RATE/WEIGHT_DECAY, just at different arm-
    # specified values per their own tuning guidance, see branch P's
    # arm descs) and their own beta/rho fields below, since Lion's and
    # Sophia's own paper-recommended betas differ from AdamW's.
    OPTIMIZER = 'adamw'
    LION_BETAS = (0.9, 0.99)          # lucidrains/lion-pytorch's own default
    SOPHIA_BETAS = (0.965, 0.99)      # Liuhong99/Sophia's own default
    SOPHIA_RHO = 0.04
    SOPHIA_WEIGHT_DECAY = 0.1         # Sophia's own default -- separate
                                      # from WEIGHT_DECAY above so AdamW
                                      # arms are never affected by it
    # Steps between SophiaG diagonal-Hessian refreshes (the paper's own
    # `k`). Refresh reuses the SAME gradient already computed for that
    # step's ordinary update (sophia_opt's own update_hessian() just
    # EMAs the squared gradient already sitting in `.grad` -- no
    # synthetic/sampled loss needed, unlike the original repo's LM
    # training script convention of resampling a categorical label for
    # its own reasons; that's a training-script choice, not something
    # update_hessian() itself requires).
    SOPHIA_HESSIAN_UPDATE_EVERY = 10
    # -- Phase 2 "think bigger" menu (OVERVIEW.md v7.18) -- each 0/1.0
    # default preserves every existing arm's exact behavior; only
    # branch Q's q1/q2/q3 arms override these.
    EMA_DECAY = 0.0            # 0.0 disables EMA-of-weights entirely (q1_sophia_ema)
    TF_LOSS_WEIGHT = 1.0       # multiplier on the primary teacher-forced loss (q3_sophia_rollout_dominant)
    AUX_HEAD_FRAMES = 0        # >0 constructs FrameTransformer.aux_head (q2_sophia_auxhead); 0 = no extra params, no extra loss term
    AUX_HEAD_LOSS_WEIGHT = 1.0
    # -- Branch R (OVERVIEW.md v7.20, §32.2 item 5) -- soft spatial-
    # consistency penalty. NOT real PINN: no governing equation (Navier-
    # Stokes/divergence-free) is ever written down or checked, and there's
    # no differentiable spatial/temporal coordinate input for a real PDE-
    # residual to be computed against in the first place -- this is a
    # plain smoothness/TV-style prior on the network's OWN predicted
    # per-x-station output, purely self-referential (no ground truth
    # involved). See spatial_smoothness_loss()'s own docstring. 0.0 is a
    # no-op, preserving every existing arm's exact behavior.
    SPATIAL_SMOOTH_WEIGHT = 0.0
    SPATIAL_SMOOTH_WARMUP_FRAC = 0.05
    # -- Strategy #6 (OVERVIEW.md v8.0 §63.4/§64.3, built v8.3) --
    # Mixture-of-Experts FFN. MOE_NUM_EXPERTS=0 (default) is byte-for-byte
    # today's single dense FFN per block -- every existing arm/checkpoint
    # unaffected (model_variants.py's `_build_ffn()` only builds
    # `MoEFeedForward` when this is >0). MOE_LOAD_BALANCE_WEIGHT gates the
    # auxiliary load-balancing loss the training loop adds when MoE is
    # active -- without it, MoE training collapses onto using only 1-2
    # experts regardless of MOE_NUM_EXPERTS (see MoEFeedForward's own
    # docstring). NOT weight-compatible with any existing checkpoint: a
    # different Block.mlp structure, random-init/--fresh only.
    MOE_NUM_EXPERTS = 0
    MOE_TOP_K = 2
    MOE_LOAD_BALANCE_WEIGHT = 0.01
    LOSS = 'l2norm'            # l2norm | mse | huber
    HUBER_DELTA = 0.01
    MAX_STEPS = 600_000           # OPTIMIZER steps -- the primary clock
    MAX_HOURS = 1200.0           # wall-clock safety net only

    # -- rollout-stability techniques --------------------------------------
    NOISE_STD = 5e-4           # gaussian noise on fed-in latents
    AR_MODE = 'none'           # none | frame_ar | sched
    AR_LOSS_WEIGHT = 0.0
    AR_WEIGHT_WARMUP_FRAC = 0.2   # ramp AR weight 0 -> AR_LOSS_WEIGHT over this fraction
    AR_FRAMES = 2              # horizon in whole TIME FRAMES (10 tokens each, v3.1) -- the FINAL/target horizon; stays the ceiling even under a curriculum (see AR_FRAMES_START)
    # Rollout-horizon curriculum (OVERVIEW.md v6.3, menu item 1). None
    # (default) disables the curriculum entirely -- AR_FRAMES is used
    # flat from step 1, exactly today's behavior. When set to an int
    # < AR_FRAMES, the AR loss horizon ramps AR_FRAMES_START -> AR_FRAMES
    # linearly over AR_FRAMES_WARMUP_FRAC*MAX_STEPS steps, so the network
    # isn't asked to correct a long rollout before it can reliably do a
    # short one. AR_FRAMES itself is deliberately left as the ceiling
    # (not overwritten by the curriculum's current value) so the
    # memory-expectation printout below -- which reads AR_FRAMES once at
    # startup -- still reports the true worst-case peak, not a
    # curriculum-deflated early estimate.
    AR_FRAMES_START = None
    AR_FRAMES_WARMUP_FRAC = 0.3   # separate ramp length from AR_WEIGHT_WARMUP_FRAC -- horizon and loss-weight curricula are independent knobs
    AR_SEQS = 4                # sequences used for the sequential AR loop
    AR_EVERY_N_STEPS = 4
    AR_DETACH_FEEDBACK = True  # truncate gradient through the fed-back token
    SCHED_SAMPLING_P = 0.25    # replacement probability when AR_MODE='sched'
    # Gaussian noise added to the model's OWN fed-back prediction before it's
    # used as a future input -- in frame_ar's sequential loop, and on the
    # replaced positions in sched's mix. Distinct from NOISE_STD, which
    # perturbs GROUND-TRUTH inputs during ordinary teacher-forced training;
    # this instead simulates "the thing you're about to condition on is
    # already slightly wrong", closer to the actual rollout failure mode.
    # 0.0 (off) preserves existing arm behavior exactly.
    AR_FEEDBACK_NOISE_STD = 0.0
    # -- Branch S (OVERVIEW.md v7.21, §32.2 item 7) -- AROpt-style accept/
    # reject rollout stabilization, adapted from DeepSeek-V3's accept/reject
    # sampling mechanism to continuous-valued AR forecasting. Per-sequence:
    # compute the model's own prediction error against ground truth, convert
    # to an acceptance probability (worse predictions rejected more often),
    # then either feed the model's own prediction through (accept) or
    # substitute ground truth instead (reject) -- ground truth is
    # non-expansive under repeated feedback by construction, the same
    # safety property h10_ridge_residual's own anchor violated (§26.2).
    # 0.0 (default) disables this entirely -- every existing arm's AR
    # feedback stays byte-for-byte unchanged (always accepts, exactly
    # today's `_feed(nxt)` behavior).
    AROPT_TEMPERATURE = 0.0
    # Classic scheduled sampling (Bengio 2015) layered on top of the
    # AR_FRAMES_START rollout-horizon curriculum above -- see
    # frame_ar_loss()'s `_feed_final` for the full mechanism (OVERVIEW.md
    # v10.5). 0.0 (default) preserves every existing frame_ar arm's
    # behavior byte-for-byte.
    AR_SCHED_MIX_P = 0.0

    # Ridge-map DISTILLATION loss (v6.1, OVERVIEW.md Appendix A/B) -- the
    # safe reformulation of the abandoned h10_ridge_residual idea. Pulls
    # the network's own one-step prediction toward the fitted ridge map's
    # prediction (see linear_frame_baseline(), which saves the fitted
    # matrix to RIDGE_MAP_PATH) as an EXTRA loss term computed once per
    # step from ground truth. Unlike DELTA_ANCHOR='ridge' (model_variants.py
    # BaseTransformer._ridge_anchor(), wired into forward() and re-fed on
    # every AR rollout step -- the mechanism behind h10's catastrophic
    # feedback blowup), the ridge prediction here NEVER re-enters itself or
    # the model's own recursive chain; it is a pure supervisory target,
    # structurally incapable of that failure mode. 0.0 (off) preserves
    # existing arm behavior exactly.
    RIDGE_DISTILL_WEIGHT = 0.0
    RIDGE_DISTILL_WARMUP_FRAC = 0.2   # same ramp convention as AR_WEIGHT_WARMUP_FRAC

    # -- latent-consistency loss (docs/CHANGES_2026-11-05.md, fix 1) --------
    # Every other loss term scores only the 3 decoded centroid velocities,
    # i.e. a rank-3 projection of the 47-dim latent: 44 latent directions got
    # no gradient at all, the model's predicted latents drifted ~80 sigma off
    # the data manifold (val latent MSE 2.31 vs ~1e-5 for persistence), and
    # those off-manifold latents are what the rollout feeds back as input.
    # This adds  LATENT_LOSS_WEIGHT * mean(((pred - tgt) / latent_std)^2)
    # to the teacher-forced loss AND to the frame_ar rollout loss, with
    # latent_std = the model's own per-dim feature std (training split), so
    # every latent direction is pinned to the data. 0.0 = the old objective.
    LATENT_LOSS_WEIGHT = 1.0
    # Output projection in fp32 under bf16 autocast (model_variants.py
    # BaseTransformer._head). False = old bf16-output behaviour.
    FP32_OUTPUT_HEAD = True
    # The output head predicts the latent in STANDARDISED units and the model
    # de-normalises it with its own feat_mean/feat_std (fix 7). Before this
    # the head emitted raw latents (per-dim std 0.01-0.04) from unit-scale
    # features, so one AdamW step at LR 1e-3 moved the prediction by many
    # latent standard deviations -- in the 2026-11-05 log the pre-clip grad
    # norm sat at 8-25x GRAD_CLIP for the whole run and the raw model's
    # rollout score jumped between +1.8% and +44.8% from one eval to the
    # next. Old checkpoints are converted EXACTLY on load (warm start and
    # resume), see convert_head_to_normalized(). False = old raw-output head.
    OUTPUT_NORMALIZED = True

    # -- evaluation ---------------------------------------------------------
    VAL_CONTEXT_STEPS = 12                      # frames fed as context
    VAL_ROLLOUT_STEPS = NUM_X * (NUM_TIME - VAL_CONTEXT_STEPS)   # 1768 tokens (v1.0: 728)
    # Rollout sequences per eval, drawn STRATIFIED by the `param` column
    # (equal count per validation experiment, first rows of each in file
    # order -- the HDF5 rows are shuffled at assembly) and fixed for the
    # whole run. Was 64 (launcher: 16) first-rows-unstratified; 16 is ~5
    # sequences per val experiment, far too few to separate 2-point effects.
    VAL_ROLLOUT_SEQS = 256
    # What `_rollout_best.pt` promotion (and therefore early stopping) is
    # decided on:
    #   'improvement_param_mean' (default) -- the UNWEIGHTED mean over val
    #       experiments of each experiment's own improvement_pct vs
    #       persistence (OVERVIEW.md §11.3's reporting convention). Without
    #       this the pooled MSE is dominated by the fastest case (11p4).
    #   'rollout_mse' -- the old rule: lowest pooled rollout MSE.
    # Either way a promotion also requires beating persistence.
    PROMOTE_METRIC = 'improvement_param_mean'
    VAL_EVERY_STEPS = 25
    LOG_EVERY_STEPS = 25
    # Real, MEASURED cadence on H100/H200 this session: 25 steps took
    # ~19s (100 steps, step_0000875 -> step_0000975, 14:43:43 -> 14:44:58
    # on a live pod) -- i.e. CHECKPOINT_EVERY_STEPS=25 was firing the
    # ~76+19 MB `_latest.pt`+scripted write roughly every 19 SECONDS, not
    # the "up to 10 minutes" CHECKPOINT_EVERY_SECONDS below was supposed
    # to bound this to. The step-based trigger was always going to win
    # that race on fast hardware -- it fires first almost every time,
    # so CHECKPOINT_EVERY_SECONDS never got a chance to actually govern
    # anything. Raised so CHECKPOINT_EVERY_SECONDS is the real, sole
    # governor on any hardware this project has actually measured
    # (fastest: ~0.19s/step dense H100/H200 => 5000 steps ~= 950s, still
    # comfortably above 600s; slowest relevant: MoE at ~3.4s/step => 5000
    # steps ~= 4.7 HOURS, so the 600s time-based trigger is what actually
    # fires there too) -- it remains a real backstop, just no longer the
    # dominant one everywhere.
    CHECKPOINT_EVERY_STEPS = 5000
    # Wall-clock floor on the same `_latest.pt` save, independent of step
    # count -- fires whichever of CHECKPOINT_EVERY_STEPS / this comes first.
    # 600s (10 min) caps how much progress an unattended run can lose to a
    # crash regardless of how step-time varies across GPU types.
    CHECKPOINT_EVERY_SECONDS = 600
    # touch_run_lock()'s own heartbeat cadence -- DELIBERATELY SEPARATE
    # from CHECKPOINT_EVERY_STEPS above. The stale-lock detector's 300s
    # threshold (see acquire_run_lock()'s own comment) was calibrated
    # against a heartbeat every ~20-30s, a 10-15x margin. If the lock
    # touch were tied to the (now much rarer) checkpoint-write cadence
    # instead, a perfectly healthy run would go up to CHECKPOINT_EVERY_
    # SECONDS=600s between touches -- LONGER than the 300s staleness
    # window -- and get its own lock reclaimed as "dead" out from under
    # it. Touching a lock file is nearly free (unlike writing a 76+19 MB
    # checkpoint), so it stays on the original fast, fixed cadence,
    # independent of however rarely a full checkpoint actually gets
    # written.
    RUN_LOCK_TOUCH_EVERY_STEPS = 25
    # `_latest.pt` is overwritten in place every CHECKPOINT_EVERY_STEPS -- on
    # its own that means a run which quietly regresses for hours (see the
    # rollout-divergence case this Config.MAX_SANE_ROLLOUT_RMSE_MPS gate was
    # added for) leaves no way to recover an earlier state short of whatever
    # _best.pt/_rollout_best.pt happened to catch. Archive the last N
    # `_latest.pt` snapshots (tagged by step) under
    # `{CHECKPOINT_DIR}/{run_name}_archive/` instead, pruned to this count.
    # 5 * ~57 MB is trivial disk cost for real rollback insurance.
    LATEST_ARCHIVE_KEEP = 5
    # `None` (default) disables early stopping entirely -- existing behavior,
    # unchanged, for any caller that doesn't opt in. When set to an int N,
    # training stops once N STEPS (not evals -- deliberately step-denominated,
    # like MAX_STEPS/CHECKPOINT_EVERY_STEPS/VAL_EVERY_STEPS, so the patience
    # budget means the same thing regardless of --val-every) pass with no NEW
    # PROMOTED rollout checkpoint (i.e. no eval both beats persistence AND
    # clears the sane-RMS gate AND improves on the best-ever promoted
    # rollout_mse -- the exact condition `_rollout_best.pt` is saved under,
    # not just any self-relative low and not val_tf_mse, which `_best.pt`
    # tracks instead and which several arms this session kept improving on
    # even while the actual rollout-vs-persistence metric was getting
    # steadily worse). An eval only happens every VAL_EVERY_STEPS, so the
    # granularity of when this can actually fire is bounded by that -- e.g.
    # PATIENCE_STEPS=500 with VAL_EVERY_STEPS=500 stops on the very next
    # non-promoting eval after the last promotion, effectively a
    # one-eval-of-slack patience; PATIENCE_STEPS smaller than VAL_EVERY_STEPS
    # has no additional effect beyond that same one-eval floor.
    # Added after three independent production-scale runs (s7_h9_scaled,
    # h11_ridge_distill, s8_h9_moreseqs_scaled -- OVERVIEW.md v6.9/v7.0) all
    # showed the identical pattern: peak somewhere around step 2000-4000,
    # then decline for thousands of further steps while train_loss kept
    # improving -- real pod-hours spent re-discovering the same peak instead
    # of a lever that actually helps. This does not fix that underlying
    # problem; it stops paying for it automatically.
    EARLY_STOP_PATIENCE_STEPS = None
    # Early stopping is never allowed to fire before this step. None (default)
    # = auto: the step at which every warm-up ramp in effect has finished
    # (AR loss weight, AR horizon curriculum, ridge-distill weight, LR
    # warmup). A run that is stopped while its curricula are still ramping
    # has not yet trained on the objective it is being judged on -- the
    # 2026-11-05 warm-start run early-stopped at step 1750, before the AR
    # horizon (1800-step ramp) had even reached its target. 0 disables the
    # floor.
    EARLY_STOP_MIN_STEPS = None

    # -- runtime ------------------------------------------------------------
    USE_TF32 = True
    USE_CUDNN_BENCHMARK = True
    AMP = True
    # TorchScript companion saves. When True, every call to `save_checkpoint`
    # writes a self-contained `<name>_scripted.pt` alongside the plain
    # state-dict `<name>.pt`. See `save_scripted_model()` and the SCRIPTED
    # MODEL SAVES section of this module's docstring for the full contract
    # (torch.compile `_orig_mod` unwrap, script->trace fallback, buffer
    # verification, roundtrip check).
    SAVE_SCRIPTED_MODELS = True

    # -- decoded-centroid training loss (see OVERVIEW.md §10.9.7) -----------
    # Frozen scripted GEN3 AttentionSE decoder used to map the transformer's
    # 47-dim latent output to a 375-dim reconstruction, of which the central
    # triplet (vx_62, vy_62, vz_62) is the training target. The env var
    # PFD_DECODER_PATH overrides this at load time (mirrors PFD_NO_COLOR).
    # Default lives INSIDE this repo under assets/ (it used to point one level
    # ABOVE the repo, at ../encoder/autoencoderGEN3/saved_models_production/).
    DECODER_SCRIPTED_PATH = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "assets",
        "Model_GEN3_05_AttentionSE_absolute_best_scripted.pt")
    CENTROID_WEIGHTS = (1.0, 1.0, 1.0)   # (w_vx, w_vy, w_vz); future emphasis knob
    CENTROID_LOSS = 'l2'                  # 'l2' = mean of vector-L2-norms;
                                          # 'mse' = mean of squared components
    # Which of the 125-point cube's velocities the TRAINING LOSS is scored
    # on -- 'center' (default, current/historical behavior, UNCHANGED) =
    # just CENTROID_TRIPLET_IDX=62, exactly as every existing arm/result
    # (r36, trial 112, etc.) was trained and reported. 'center_plus_6' =
    # mean over the centroid plus its 6 face-adjacent neighbors (7 points,
    # CENTROID_WEIGHTS still applied per-axis, uniformly across all 7).
    # 'all125' = mean over the full cube, with the centroid up-weighted by
    # CENTROID_LOSS_CENTER_WEIGHT relative to the other 124 (each at 1.0).
    # Deliberately does NOT touch decode_centroid() or any EVAL/rollout/
    # persistence code path (all of which call decode_centroid() directly,
    # not centroid_velocity_loss()) -- changing what the model is TRAINED
    # on must not change what "improvement_pct"/"rollout_mse" MEAN, or
    # every historical result stops being comparable to new ones.
    CENTROID_LOSS_POINTS = 'center'      # 'center' | 'center_plus_6' | 'all125' | 'distance_weighted'
    CENTROID_LOSS_CENTER_WEIGHT = 10.0   # used by 'all125' (flat) and 'distance_weighted' (falloff scale)
    # _rollout_best.pt promotion gate: a rollout MSE that merely improves on
    # this run's own history is NOT sufficient -- it must also beat the
    # persistence baseline (see train()'s rollout-best block). This is a
    # belt-and-suspenders absolute ceiling on top of that: reject promotion
    # outright if the implied RMS centroid velocity is nonsense regardless of
    # what persistence happens to score, since a badly diverged rollout can
    # in principle still edge out an equally-bad persistence measurement on a
    # tiny/unlucky eval sample. Corpus training speeds top out at 17.8 m/s
    # (param 11p4); centroid wake velocities observed in practice are a small
    # fraction of that (~1 m/s, see tests/test_centroid_availability.py).
    # 3x the fastest training free-stream speed is generous headroom while
    # still catching genuine divergence (observed case: ~9.75 m/s RMS).
    MAX_SANE_ROLLOUT_RMSE_MPS = 3.0 * 17.8
    SEED = 1337
    ARM = 'a0_control'
    SWEEP_ROUND = 1
    # Renamed from "NI_Review_v8" (OVERVIEW.md v9.1) -- a deliberate
    # rebrand, not a version bump: every prior run under "NI_Review_*"
    # is left alone in wandb, new runs land under this name/project
    # going forward. This RETIRES the old OVERVIEW.md-v4.1 convention
    # ("_vN" tracks OVERVIEW.md's latest documented major version) --
    # "_v1" here is this NEW project name's own independent version 1,
    # not tied to OVERVIEW.md's version at all anymore. See
    # tests/test_version_sync.py, which no longer enforces the
    # old equality check for exactly this reason.
    WANDB_PROJECT = "Persistence_Linear_v1"
    # Set to a short label (e.g. "v5_stability") to have wandb group several
    # concurrently-launched runs together in its UI (native multi-run
    # comparison view) -- see OVERVIEW.md v5.0. None (default) omits the
    # `group` kwarg entirely, unchanged single-run behaviour.
    WANDB_GROUP = None


# These fields define the v2.0 data/model shape and are deliberately not
# configurable through an arm or the generic --set escape hatch.
PINNED_CONFIG_FIELDS = frozenset({
    "LATENT_DIM", "NUM_X", "NUM_TIME", "SEQ_LEN", "INPUT_DIM",
    "TRAIN_H5", "VAL_H5", "VAL_ROLLOUT_STEPS",
})


# --------------------------------------------------------------------------- #
# Arms
# --------------------------------------------------------------------------- #
# Round 1 is a DIAGNOSTIC round, not a performance round. Each arm changes ONE
# thing relative to a0_control so the result pattern identifies the binding
# constraint. Sweeping EMBED_SIZE/N_LAYERS/VARIANT (the old SEARCH_SPACE) varies
# the axis least likely to be binding: at ~4.8M parameters on ~15k sequences the
# model is far more likely to be over- than under-parameterised, and the control
# arm's own train-vs-val gap answers that for free without spending an arm on it.
ROUND1_ARMS = {
    "a0_control": {
        "desc": "All bug fixes, otherwise the original hyperparameters.",
        "hypothesis": "The causality leak was the whole story; nothing else needs to change.",
        "reads_as": "Reference point. Every other arm is judged against this.",
        "overrides": {},
    },
    "a1_nonorm": {
        "desc": "Control with NORMALIZE_FEATURES turned OFF.",
        "hypothesis": "The input-scale mismatch was the binding constraint. Columns "
                      "47:52 (x, y, z, t, param) have std up to ~49 while the latents "
                      "have std ~0.012 -- a ~4000x variance ratio through one "
                      "nn.Linear, which makes the latent signal numerically invisible.",
        "reads_as": "This is the BEFORE picture. control >> a1_nonorm means the scale "
                    "bug was the whole story and the measured gap is its price.",
        "overrides": {"NORMALIZE_FEATURES": False},
    },
    "a2_mse": {
        "desc": "Control with an MSE objective instead of the mean-of-L2-norms, and "
                "LR raised to suit the smaller gradients.",
        "hypothesis": "`l2_loss = mean(norm(diff, dim=-1))` is a different geometry "
                      "from the MSE the model is evaluated on: it weights every token "
                      "by its error MAGNITUDE rather than its square, so a few "
                      "large-error tokens dominate.",
        "reads_as": "Beats control => train the metric you report.",
        "overrides": {"LOSS": "mse", "LEARNING_RATE": 2e-3},
    },
    "a3_delta": {
        "desc": "Control + delta parameterisation (predict the change from the same "
                "x-location one frame earlier; output head zero-initialised).",
        "hypothesis": "The network is burning capacity relearning the identity map. "
                      "Making persistence the zero-output starts the run AT the "
                      "baseline instead of at random.",
        "reads_as": "Beats control by a lot => the problem was parameterisation, and "
                    "every later arm should inherit PREDICT_DELTA.",
        "overrides": {"PREDICT_DELTA": True},
    },
    "a4_frame": {
        "desc": "Frame-level tokenisation: NUM_TIME tokens of 26x47 features instead of "
                "NUM_TIME*NUM_X tokens of 47.",
        "hypothesis": "Token-level flattening makes the objective mostly SPATIAL "
                      "(only every 26th token crosses a time boundary), so capacity "
                      "goes to within-frame continuation rather than the temporal "
                      "dynamics the baseline is scored on.",
        "reads_as": "Beats control => the sequence framing was wrong, which is the "
                    "single largest available win and also makes rollout 26x cheaper.",
        "overrides": {"TOKENIZATION": "frame"},
    },
}

# Round 2 catalogues, one per decision-tree branch. `sweep_deep_dive.py`
# classifies Round 1 and prints the matching set; the reasoning behind each
# branch is in Documentation/deep_dive_decision_tree.md.
ROUND2_ARMS = {
    # ---------------------------------------------------------------- branch S
    "S": {
        "title": "Control already works -- scale and refine",
        "arms": {
            "s1_capacity_xl": {"desc": "E768/L12 at the winning settings.",
                               "overrides": {"EMBED_SIZE": 768, "N_LAYERS": 12, "N_HEADS": 12}},
            "s2_steps_3x": {"desc": "Same model, 3x the step budget, lower cosine floor.",
                            "overrides": {"MAX_STEPS": 18000, "LR_FINAL_FRAC": 0.005}},
            "s3_swiglu": {"desc": "SwiGLU feed-forward at the winning settings.",
                          "overrides": {"VARIANT": "swiglu"}},
            "s4_lr_low": {"desc": "Half the peak LR, longer warmup -- plateau escape by annealing.",
                          "overrides": {"LEARNING_RATE": 5e-4, "WARMUP_FRAC": 0.08}},
            "s5_bigbatch": {"desc": "Effective batch 2048 with LR scaled up.",
                            "overrides": {"ACCUMULATION_STEPS": 32, "LEARNING_RATE": 2e-3}},
            "s6_e3_scaled": {"desc": "e3_ar_long's EXACT winning config (OVERVIEW.md v4.2's "
                                     "H200 shallow sweep, +30.77% vs persistence, the first "
                                     "arm in this whole investigation to post a positive "
                                     "average improvement) at a production-scale step budget "
                                     "instead of the shallow sweep's 2000. NOT one of the "
                                     "generic s1-s5 scaling knobs -- those apply to the "
                                     "CONTROL config's settings, not to the AR mechanism that "
                                     "actually won this round, so running them as suggested "
                                     "would scale the wrong starting point. MAX_STEPS baked in "
                                     "here (matches s2_steps_3x's convention) but a launcher's "
                                     "--max-steps still wins if passed, per apply_arm()'s "
                                     "'CLI beats the arm' rule.",
                             "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 1.0,
                                           "AR_FRAMES": 8, "AR_SEQS": 2,
                                           "AR_EVERY_N_STEPS": 8, "MAX_STEPS": 12000}},
            "s7_h9_scaled": {"desc": "h9_ar_freq1's EXACT winning config (OVERVIEW.md v4.6, "
                                     "+43.78% vs persistence at 400 steps, beating both "
                                     "e3_ar_long and s6_e3_scaled) at a longer step budget. "
                                     "h9 is h1_ar_freq2's config (AR horizon 8, AR_SEQS 2) with "
                                     "AR-loss applied on EVERY step (AR_EVERY_N_STEPS=1) -- the "
                                     "most expensive AR frequency tried, so unlike s6_e3_scaled "
                                     "no MAX_STEPS is baked in here: the right budget depends on "
                                     "how much wall-clock is actually available on the box "
                                     "running it, so run_sweep_h300_scale_h9.sh's own default "
                                     "(sized for a real time budget, not a fixed convention) "
                                     "controls it -- a launcher's --max-steps always wins over "
                                     "an arm's own value regardless, per apply_arm()'s 'CLI "
                                     "beats the arm' rule.",
                            "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 1.0,
                                          "AR_FRAMES": 8, "AR_SEQS": 2,
                                          "AR_EVERY_N_STEPS": 1}},
            "s8_h9_moreseqs_scaled": {"desc": "v3_h9_moreseqs's EXACT config (OVERVIEW.md v5.5, "
                                              "+46.49% vs persistence at ~300 steps in the v5.0 "
                                              "stability round) at production scale. Of the four "
                                              "independent stability perturbations tested against "
                                              "h9_ar_freq1 (weight decay, gradient clip, AR_SEQS, "
                                              "LR), all four held within a ~5-point band of h9's "
                                              "own +43.78% -- this one not only held but edged out "
                                              "h9 itself, so it is the production candidate, not "
                                              "h9's own unmodified config. Like s7_h9_scaled, no "
                                              "MAX_STEPS is baked in here -- the run_sweep_*.sh "
                                              "launcher's own --max-steps controls it, sized from "
                                              "this exact config's own measured steady-state "
                                              "throughput for whatever wall-clock budget is "
                                              "actually available.",
                                     "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 1.0,
                                                   "AR_FRAMES": 8, "AR_SEQS": 4,
                                                   "AR_EVERY_N_STEPS": 1}},
        },
    },
    # ---------------------------------------------------------------- branch D
    "D": {
        "title": "Delta parameterisation won -- push on it",
        "arms": {
            "d1_delta_noise": {"desc": "Delta + large input noise.",
                               "overrides": {"PREDICT_DELTA": True, "NOISE_STD": 2e-2}},
            "d2_delta_ar": {"desc": "Delta + frame-aligned AR loss.",
                            "overrides": {"PREDICT_DELTA": True, "AR_MODE": "frame_ar",
                                          "AR_LOSS_WEIGHT": 0.5, "AR_FRAMES": 2}},
            "d3_delta_frame": {"desc": "Delta + frame tokenisation (the two most likely wins together).",
                               "overrides": {"PREDICT_DELTA": True, "TOKENIZATION": "frame"}},
            "d4_delta_mse": {"desc": "Delta with an MSE objective, matching the eval metric.",
                             "overrides": {"PREDICT_DELTA": True, "LOSS": "mse",
                                           "LEARNING_RATE": 2e-3}},
            "d5_delta_big": {"desc": "Delta at E512/L10 -- capacity now buys dynamics, not identity.",
                             "overrides": {"PREDICT_DELTA": True, "EMBED_SIZE": 512,
                                           "N_LAYERS": 10}},
        },
    },
    # ---------------------------------------------------------------- branch E
    "E": {
        "title": "Exposure bias dominates -- attack error accumulation",
        "arms": {
            "e1_noise_big": {"desc": "Noise 1e-1: deliberately past the useful point, to bracket it.",
                             "overrides": {"NOISE_STD": 1e-1}},
            "e2_sched": {"desc": "Scheduled sampling: feed the model its own predictions, 2 forwards, no sequential loop.",
                         "overrides": {"AR_MODE": "sched", "AR_LOSS_WEIGHT": 1.0,
                                       "SCHED_SAMPLING_P": 0.25}},
            "e3_ar_long": {"desc": "AR horizon 8 frames, weight 1.0.",
                           "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 1.0,
                                         "AR_FRAMES": 8, "AR_SEQS": 2,
                                         "AR_EVERY_N_STEPS": 8}},
            "e4_noise_plus_ar": {"desc": "Noise and AR loss together.",
                                 "overrides": {"NOISE_STD": 2e-2, "AR_MODE": "frame_ar",
                                               "AR_LOSS_WEIGHT": 0.5, "AR_FRAMES": 4}},
            "e5_delta_noise": {"desc": "Delta parameterisation + noise: shrink the thing that accumulates.",
                               "overrides": {"PREDICT_DELTA": True, "NOISE_STD": 2e-2}},
            "e6_sched_noise": {"desc": "Scheduled sampling + noise on the fed-back "
                                       "prediction itself (not ground truth): simulates "
                                       "'the thing you're about to condition on is "
                                       "already wrong', not just generic input noise. "
                                       "sched's 2-forward cost (no sequential chain) "
                                       "makes this the only AR-family arm that runs on "
                                       "MPS/CPU unmodified -- see resolve_train_regime().",
                               "overrides": {"AR_MODE": "sched", "AR_LOSS_WEIGHT": 1.0,
                                             "SCHED_SAMPLING_P": 0.25,
                                             "AR_FEEDBACK_NOISE_STD": 5e-3}},
        },
    },
    # ---------------------------------------------------------------- branch F
    "F": {
        "title": "Frame tokenisation won -- rebuild around NUM_TIME-token sequences",
        "arms": {
            "f1_frame_delta": {"desc": "Frame + delta.",
                               "overrides": {"TOKENIZATION": "frame", "PREDICT_DELTA": True}},
            "f2_frame_deep": {"desc": "Frame + E512/L12 (NUM_TIME tokens is cheap, so spend it on depth).",
                              "overrides": {"TOKENIZATION": "frame", "EMBED_SIZE": 512,
                                            "N_LAYERS": 12}},
            "f3_frame_noise": {"desc": "Frame + noise.",
                               "overrides": {"TOKENIZATION": "frame", "NOISE_STD": 2e-2}},
            "f4_frame_ar": {"desc": "Frame + AR loss over 8 frames (cheap here: 8 forwards).",
                            "overrides": {"TOKENIZATION": "frame", "AR_MODE": "frame_ar",
                                          "AR_LOSS_WEIGHT": 1.0, "AR_FRAMES": 8,
                                          "AR_SEQS": 16}},
            "f5_frame_rope": {"desc": "Frame + RoPE instead of learned absolute time embeddings.",
                              "overrides": {"TOKENIZATION": "frame", "USE_ROPE": True}},
        },
    },
    # ---------------------------------------------------------------- branch A
    "A": {
        "title": "Single-step is good, long horizon collapses -- stabilise the rollout",
        "arms": {
            "a1b_noise_sweep_lo": {"desc": "Noise 5e-3.", "overrides": {"NOISE_STD": 5e-3}},
            "a2b_noise_sweep_hi": {"desc": "Noise 5e-2.", "overrides": {"NOISE_STD": 5e-2}},
            "a3b_delta_ar": {"desc": "Delta + AR loss: shrink per-step error AND train on accumulation.",
                             "overrides": {"PREDICT_DELTA": True, "AR_MODE": "frame_ar",
                                           "AR_LOSS_WEIGHT": 0.5, "AR_FRAMES": 4}},
            "a4b_ar_very_long": {"desc": "AR horizon 14 frames -- half the eval horizon.",
                                 "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 1.0,
                                               "AR_FRAMES": 14, "AR_SEQS": 2,
                                               "AR_EVERY_N_STEPS": 16}},
            "a5b_wd_heavy": {"desc": "Weight decay 0.1 + dropout 0.1: damp the amplifying modes.",
                             "overrides": {"WEIGHT_DECAY": 0.1, "DROPOUT": 0.1}},
            "a6b_ar_feedback_noise": {"desc": "a4b's long AR horizon (14 frames) PLUS noise "
                                              "on the fed-back prediction at each AR step -- "
                                              "tests whether widening the horizon alone is "
                                              "enough, or whether the model also needs to "
                                              "practice on a noisy version of its own errors.",
                                     "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 1.0,
                                                   "AR_FRAMES": 14, "AR_SEQS": 2,
                                                   "AR_EVERY_N_STEPS": 16,
                                                   "AR_FEEDBACK_NOISE_STD": 5e-3}},
        },
    },
    # ---------------------------------------------------------------- branch H
    "H": {
        "title": "AR-mode is the only mechanism that has ever won -- search around it wide, in parallel",
        "arms": {
            # e3_ar_long (AR_FRAMES=8, AR_SEQS=2, AR_EVERY_N_STEPS=8) is the
            # only arm in this whole investigation to post a positive rollout
            # improvement, and it beat the longer-horizon a4b_ar_very_long
            # (14 frames) at a shallow 2000-step budget purely because it got
            # AR-loss applied twice as often (every 8 steps vs every 16) --
            # see OVERVIEW.md 23.2. Every arm here is a variation ON e3's
            # config, not a fresh hypothesis -- this is a wide, one-shot,
            # highly parallel search around the one mechanism that has
            # actually worked, meant to run in a single sweep invocation on
            # a fast box (H100/H200/B200/H300-class) rather than one arm at
            # a time.
            "h1_ar_freq2": {"desc": "e3's 8-frame horizon at 4x its AR-loss frequency (every 2 steps).",
                            "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 1.0,
                                          "AR_FRAMES": 8, "AR_SEQS": 2,
                                          "AR_EVERY_N_STEPS": 2}},
            "h2_ar_freq4": {"desc": "e3's 8-frame horizon at 2x its AR-loss frequency (every 4 steps).",
                            "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 1.0,
                                          "AR_FRAMES": 8, "AR_SEQS": 2,
                                          "AR_EVERY_N_STEPS": 4}},
            "h3_ar_short_freq4": {"desc": "Shorter horizon (4 frames) at high frequency (every 4 steps) -- "
                                          "brackets e3 from below.",
                                  "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 1.0,
                                                "AR_FRAMES": 4, "AR_SEQS": 2,
                                                "AR_EVERY_N_STEPS": 4}},
            "h4_ar_long_freq4": {"desc": "a4b_ar_very_long's 14-frame horizon, but at e3's proven-better "
                                         "frequency band instead of a4b's every-16-steps -- tests "
                                         "whether a4b only lost because it was under-applied, per "
                                         "OVERVIEW.md 23.2's explanation, not because 14 frames is worse.",
                                  "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 1.0,
                                                "AR_FRAMES": 14, "AR_SEQS": 2,
                                                "AR_EVERY_N_STEPS": 4}},
            "h5_ar_moreseqs": {"desc": "e3's config with AR_SEQS=8 instead of 2 -- less gradient noise per "
                                       "AR-loss application, same horizon/frequency.",
                               "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 1.0,
                                             "AR_FRAMES": 8, "AR_SEQS": 8,
                                             "AR_EVERY_N_STEPS": 8}},
            "h6_ar_fbnoise": {"desc": "e3's config plus noise on the fed-back prediction during the AR loop "
                                      "-- practice on a noisy version of its own errors, not just the "
                                      "clean rollout.",
                              "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 1.0,
                                            "AR_FRAMES": 8, "AR_SEQS": 2,
                                            "AR_EVERY_N_STEPS": 8,
                                            "AR_FEEDBACK_NOISE_STD": 5e-3}},
            "h7_ar_wd": {"desc": "e3's config plus heavier regularisation (weight decay 0.1, dropout "
                                 "0.05) -- damp amplifying modes on top of AR training instead of "
                                 "instead of it.",
                         "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 1.0,
                                       "AR_FRAMES": 8, "AR_SEQS": 2,
                                       "AR_EVERY_N_STEPS": 8,
                                       "WEIGHT_DECAY": 0.1, "DROPOUT": 0.05}},
            "h8_ar_lrlow": {"desc": "e3's config at half the peak LR -- r4_lr_sweep (Branch R) showed "
                                    "aggressive LR causes catastrophic rollout divergence WITHOUT AR "
                                    "training; checks whether AR training is more or less LR-sensitive.",
                            "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 1.0,
                                          "AR_FRAMES": 8, "AR_SEQS": 2,
                                          "AR_EVERY_N_STEPS": 8,
                                          "LEARNING_RATE": 5e-4}},
            # h1_ar_freq2 (AR_EVERY_N_STEPS=2) beat every other arm in this
            # branch outright (+41.90% at only 400 steps, still climbing) --
            # frequency was the single dominant lever across the whole grid,
            # monotonically: freq8 arms all negative, freq4 arms near
            # breakeven, freq2 the clear winner. h9 is the direct
            # extrapolation of that trend to its limit (AR loss every step);
            # h10 tests an orthogonal idea on top of h1's exact config: the
            # ridge regression beats persistence by +69% (OVERVIEW.md v4.5) in
            # the same units the model is scored in, so predicting the
            # RESIDUAL on top of that map instead of on top of raw
            # persistence should need less capacity spent re-deriving
            # something already solved in closed form. Needs diagnostics to
            # have run first in this sweep invocation (writes
            # Config.RIDGE_MAP_PATH) -- do not pass --skip-diagnostics on a
            # run that includes h10.
            "h9_ar_freq1": {"desc": "h1_ar_freq2's winning config (AR horizon 8, AR_SEQS 2) taken to "
                                    "AR-loss EVERY step -- the direct extrapolation of the "
                                    "freq8->freq4->freq2 trend, all of which favoured more frequent "
                                    "application.",
                            "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 1.0,
                                          "AR_FRAMES": 8, "AR_SEQS": 2,
                                          "AR_EVERY_N_STEPS": 1}},
            "h10_ridge_residual": {"desc": "h1_ar_freq2's exact config plus PREDICT_DELTA with "
                                           "DELTA_ANCHOR='ridge': the network predicts the residual on "
                                           "top of the fitted ridge frame-map's prediction instead of on "
                                           "top of raw persistence -- an architectural change, not a "
                                           "hyperparameter tweak. Requires this sweep's diagnostics step "
                                           "to have run (fits and saves the ridge map to "
                                           "Config.RIDGE_MAP_PATH before any arm trains).",
                                   "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 1.0,
                                                 "AR_FRAMES": 8, "AR_SEQS": 2,
                                                 "AR_EVERY_N_STEPS": 2,
                                                 "PREDICT_DELTA": True, "DELTA_ANCHOR": "ridge"}},
            "h11_ridge_distill": {"desc": "h9_ar_freq1's config, upgraded in place (OVERVIEW.md "
                                          "v6.3, corrected in v6.5) with TWO acceleration ideas "
                                          "against the ridge/linear ceiling (+69%, v6.2): "
                                          "(1) AR_FRAMES_START=2 curriculum, ramping the AR-loss "
                                          "horizon up to AR_FRAMES=8 rather than asking the network "
                                          "to correct a full 8-frame rollout from step 1; "
                                          "(2) RIDGE_DISTILL_WEIGHT distills BOTH the one-step "
                                          "prediction and the AR rollout itself toward the ridge "
                                          "map's own independent multi-frame rollout "
                                          "(ridge_rollout_targets()). PREDICT_DELTA=True/"
                                          "DELTA_ANCHOR='ridge' (v6.3's third idea) was REMOVED in "
                                          "v6.5: a real CUDA run's rollout eval was ~594x worse than "
                                          "persistence, and it was NOT h10_ridge_residual's bug "
                                          "recurring (force_persistence_anchor WAS correctly wired "
                                          "at every recursive call site) -- it was a different, new "
                                          "bug in the same idea: the one-step teacher-forced loss "
                                          "(the dominant training signal by call frequency) trained "
                                          "the delta head against the ridge anchor, while every "
                                          "recursive/eval call forces the persistence anchor instead "
                                          "-- same weights, two different anchors, so the learned "
                                          "delta is systematically off by (persistence - ridge) at "
                                          "every position, compounding through the AR chain (see "
                                          "OVERVIEW.md v6.5, reproduced in isolation on a tiny "
                                          "trainable model: ~5700x MSE regression from the anchor "
                                          "swap alone). Ridge's influence on this arm is now purely "
                                          "through the (safe, anchor-agnostic) distillation LOSS "
                                          "terms, matching v6.1's original, simpler design. Requires "
                                          "this sweep's diagnostics step to have run (fits and saves "
                                          "the ridge map to Config.RIDGE_MAP_PATH before any arm "
                                          "trains) -- do not pass --skip-diagnostics on a run that "
                                          "includes h11.",
                                  "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 1.0,
                                                "AR_FRAMES": 8, "AR_FRAMES_START": 2,
                                                "AR_SEQS": 2, "AR_EVERY_N_STEPS": 1,
                                                "RIDGE_DISTILL_WEIGHT": 0.5}},
            "h12_delta_rollout": {"desc": "2026-12 fix of r500's audited failure modes "
                                          "(docs/ROLLOUT_FIX_2026-12.md): (1) persistence-anchored "
                                          "delta head (PREDICT_DELTA, DELTA_ANCHOR='persistence'), "
                                          "unit = one-frame latent change (DELTA_SCALE='delta'), so "
                                          "the model starts exactly at persistence instead of losing "
                                          "28.7% to it at frame 1; (2) no ridge distillation -- the "
                                          "teacher is weaker than the model (worse than persistence "
                                          "on 3p6); (3) AR training horizon 8->16 frames on 8 "
                                          "sequences instead of 2, against the 68-frame drift.",
                                  "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 1.0,
                                                "AR_FRAMES": 16, "AR_FRAMES_START": 2,
                                                "AR_SEQS": 8, "AR_EVERY_N_STEPS": 1,
                                                "RIDGE_DISTILL_WEIGHT": 0.0,
                                                "PREDICT_DELTA": True,
                                                "DELTA_ANCHOR": "persistence",
                                                "DELTA_SCALE": "delta"}},
            "h13_next_frame": {"desc": "2026-12 recommended recipe (docs/ROLLOUT_FIX_2026-12.md): "
                                       "h12's persistence-delta head + TOKEN_TARGET='next_frame' "
                                       "(block-causal attention over whole frames; token (f, x) "
                                       "predicts (f+1, x)). Teacher forcing no longer sees the true "
                                       "earlier stations of the frame it predicts, so training and "
                                       "rollout condition identically, and a rollout costs one "
                                       "forward per frame -- which pays for AR training on 16 "
                                       "sequences x 16 frames. No ridge distillation. Cold start.",
                               "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 1.0,
                                             "AR_FRAMES": 16, "AR_FRAMES_START": 2,
                                             "AR_SEQS": 16, "AR_EVERY_N_STEPS": 1,
                                             "RIDGE_DISTILL_WEIGHT": 0.0,
                                             "PREDICT_DELTA": True,
                                             "DELTA_ANCHOR": "persistence",
                                             "DELTA_SCALE": "delta",
                                             "TOKEN_TARGET": "next_frame"}},
        },
    },
    # ---------------------------------------------------------------- branch M
    "M": {
        "title": "Objective mismatch: teacher-forced-dominant training vs "
                 "full-AR-rollout scoring (OVERVIEW.md v7.3, §40.2)",
        "arms": {
            # §40.2 names this explicitly as the next real research question,
            # NOT a --set sweep on the current recipe: every arm through h11
            # trains mostly teacher-forced, with the AR rollout loss as a
            # light additive augmentation, then gets scored on a full AR
            # rollout it was never directly, heavily optimized against.
            # Scoping this corrected an assumption along the way: on CUDA,
            # accum_steps == virtual_batch // micro_batch == 1 (CUDA sets
            # virtual_batch == micro_batch), so the `micro == 0`-only AR gate
            # in the training loop is a no-op wherever AR actually runs --
            # it only matters on MPS/CPU, where frame_ar is disabled anyway.
            # The real "AR is a light touch" mechanism on CUDA is AR_SEQS
            # (only 2 of a 64-row batch get the sequential AR rollout) plus
            # AR always being purely additive on top of a fixed-weight
            # teacher-forced loss. Each arm below changes exactly one of
            # those axes against h9_ar_freq1's exact config (same
            # one-variable-at-a-time discipline as branch V), so a result
            # pattern identifies which axis actually matters, before m3
            # combines all three into the real hypothesis test.
            "m1_ar_weight": {"desc": "h9_ar_freq1's exact config with AR_LOSS_WEIGHT 1.0 -> 3.0 "
                                     "-- isolates whether simply weighting the existing AR loss "
                                     "term more heavily (same horizon, same AR_SEQS, same "
                                     "warmup fraction) moves the needle at all.",
                             "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 3.0,
                                           "AR_FRAMES": 8, "AR_SEQS": 2,
                                           "AR_EVERY_N_STEPS": 1}},
            "m2_ar_curriculum": {"desc": "h9_ar_freq1's exact config with a faster, earlier "
                                         "rollout-horizon curriculum than h11's "
                                         "(AR_FRAMES_START 2->1, AR_FRAMES_WARMUP_FRAC 0.3->0.1) "
                                         "-- reaches the full 8-frame horizon sooner and spends "
                                         "more of the run training against it, weight left at "
                                         "h9's 1.0 so this isolates the curriculum-timing axis "
                                         "on its own.",
                                 "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 1.0,
                                               "AR_FRAMES": 8, "AR_FRAMES_START": 1,
                                               "AR_FRAMES_WARMUP_FRAC": 0.1,
                                               "AR_SEQS": 2, "AR_EVERY_N_STEPS": 1}},
            "m3_ar_combined": {"desc": "The actual §40.2 hypothesis test: m1 + m2 combined, "
                                       "plus a much larger AR_SEQS (6-8x h9/h11's 2) so more of "
                                       "the batch is scored under a real rollout each step, with "
                                       "a correspondingly faster AR_WEIGHT_WARMUP_FRAC 0.2->0.05 "
                                       "so the heavier weight also arrives earlier -- a "
                                       "combination never tried before. h5_ar_moreseqs (branch "
                                       "H) and v3_h9_moreseqs (branch V) only pushed AR_SEQS to "
                                       "8, at AR_EVERY_N_STEPS=8 and 1 respectively, with no "
                                       "curriculum and no extra weight. A pre-launch memory "
                                       "ESTIMATE (single calibration point, linearly "
                                       "extrapolated) put AR_SEQS=16 at ~162GB (over an H200's "
                                       "141GB), so this arm briefly shipped at AR_SEQS=12 "
                                       "instead. A real cold-start run on H200 (2026-09-16, "
                                       "WANDB_GROUP=Storage, completed all 2500 steps) then "
                                       "MEASURED steady-state usage at only 63.6GB/143.8GB (44%) "
                                       "-- AT AR_SEQS=12, confirmed directly from that run's own "
                                       "dumped Config, NOT 16 as an earlier pass of this file's "
                                       "desc/OVERVIEW.md briefly and incorrectly reported (the "
                                       "code had already been edited back to 16 locally by the "
                                       "time that run's result came back, and the two got "
                                       "conflated). AR_SEQS=16 has NEVER actually been run -- "
                                       "current value here reflects that still-UNCONFIRMED bet, "
                                       "not a repeat of the confirmed-safe 12. Even the more "
                                       "cautious 12-estimate (~126GB) overshot the real 63.6GB by "
                                       "~2x, so 16 likely fits too, but that's still extrapolation "
                                       "on top of a correction, not evidence -- see OVERVIEW.md "
                                       "v7.6. That same confirmed run peaked at +34.4% (step 500) "
                                       "and declined to +19.0% by step 2500 -- a 4th confirmed "
                                       "instance of §39's overfitting/rollout-drift pattern, "
                                       "notably earlier (20% into budget vs. 33-67% for s7/h11/ "
                                       "s8) than any prior case. If AR_SEQS=16 OOMs, 12 "
                                       "(confirmed real, produced that result) or 8 "
                                       "(h5_ar_moreseqs's own proven ceiling) are the fallbacks.",
                               "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 3.0,
                                             "AR_WEIGHT_WARMUP_FRAC": 0.05,
                                             "AR_FRAMES": 8, "AR_FRAMES_START": 1,
                                             "AR_FRAMES_WARMUP_FRAC": 0.1,
                                             "AR_SEQS": 16, "AR_EVERY_N_STEPS": 1}},
            "m4_ar_combined_dropout": {"desc": "m3_ar_combined's exact config with DROPOUT "
                                               "0.01->0.1 (default->10x, matching branch G's "
                                               "g1_dropout value) -- isolates dropout alone as "
                                               "the regularizer, not the combined WD+dropout=0.05 "
                                               "bump §39.1 already tested on h11/s8. m3's own "
                                               "first real run (OVERVIEW.md §46) is a 4th "
                                               "confirmed instance of §39's overfitting/rollout-"
                                               "drift pattern (peak +34.4% at step 500 of 2500, "
                                               "declined to +19.0% by the end, at the standard "
                                               "DROPOUT=0.01/WEIGHT_DECAY=0.01) -- §39.1 already "
                                               "showed regularization measurably slows (not yet "
                                               "reverses) that decline on h11/s8, so this is the "
                                               "already-proven next lever, not a new idea.",
                                       "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 3.0,
                                                     "AR_WEIGHT_WARMUP_FRAC": 0.05,
                                                     "AR_FRAMES": 8, "AR_FRAMES_START": 1,
                                                     "AR_FRAMES_WARMUP_FRAC": 0.1,
                                                     "AR_SEQS": 16, "AR_EVERY_N_STEPS": 1,
                                                     "DROPOUT": 0.1}},
            "m5_ar_combined_dropout03": {"desc": "m3_ar_combined's exact config with DROPOUT "
                                                 "0.01->0.03 (gentler than m4's 0.1, which "
                                                 "measured -137.4% and never promoted at all -- "
                                                 "OVERVIEW.md §47). ALSO bumps "
                                                 "EARLY_STOP_PATIENCE_STEPS 500->1500 (3 eval "
                                                 "windows instead of 1): m4's own result is "
                                                 "confounded by patience=500 (tuned around m3's "
                                                 "OWN fast-promoting behavior) killing it after "
                                                 "exactly ONE eval, before a slower-to-converge "
                                                 "regularized variant could plausibly promote at "
                                                 "all -- dropout is EXPECTED to slow early "
                                                 "convergence as the tradeoff for a slower later "
                                                 "decline (§39.1's own framing), so judging it on "
                                                 "a single eval window isn't a fair test regardless "
                                                 "of DROPOUT's value. IMPORTANT: this override only "
                                                 "takes effect when the trainer is invoked WITHOUT "
                                                 "an explicit --early-stop-patience-steps flag (CLI "
                                                 "beats the arm) -- singleshot/provision_and_run.sh "
                                                 "now ALWAYS passes that flag (defaulting to 500, "
                                                 "OVERVIEW.md §46), which would silently clobber "
                                                 "this 1500 back down to 500. Launching this arm "
                                                 "through that script REQUIRES also setting "
                                                 "EARLY_STOP_PATIENCE_STEPS=1500 as an env var on "
                                                 "the launch command itself, or this whole fix is a "
                                                 "no-op.",
                                         "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 3.0,
                                                       "AR_WEIGHT_WARMUP_FRAC": 0.05,
                                                       "AR_FRAMES": 8, "AR_FRAMES_START": 1,
                                                       "AR_FRAMES_WARMUP_FRAC": 0.1,
                                                       "AR_SEQS": 16, "AR_EVERY_N_STEPS": 1,
                                                       "DROPOUT": 0.03,
                                                       "EARLY_STOP_PATIENCE_STEPS": 1500}},
        },
    },
    # ---------------------------------------------------------------- branch P
    "P": {
        "title": "Does the optimizer family itself matter, or is AdamW fine "
                 "(OVERVIEW.md v7.9, §40.2 follow-up)",
        "arms": {
            # AdamW has been the ONLY optimizer used across every arm in this
            # entire investigation (45+ arms) -- never questioned, never
            # compared against an alternative. m5_ar_combined_dropout03's
            # exact AR/dropout recipe is the best-known result so far (peak
            # +38.6% at step 500, OVERVIEW.md §48) -- these three arms hold
            # that recipe fixed and vary ONLY the optimizer, each control's
            # own LR/WD set per that optimizer's own published tuning
            # guidance (see each arm's desc), not just re-using AdamW's
            # values under a different optimizer name.
            #
            # AR_SEQS=6 here, NOT m5's own 16 -- OVERVIEW.md v7.10/v7.13:
            # the first real 3-way concurrent launch at AR_SEQS=16 OOM'd
            # (all three co-located on one H200, per provision_and_run.sh's
            # own "multiple experiments concurrently" feature); dropping to
            # AR_SEQS=8 reduced but did NOT confirm-fix the risk, and
            # p2_bestyet_lion's second real 3-way launch crashed cleanly
            # (an absent, not stale, run lock -- a caught
            # torch.OutOfMemoryError, not the OOM-killer) around step
            # 250-275 while p1/p3 were also running; a solo/2-way repro of
            # the same arm ran past that point with no error, pointing at
            # 3-way memory contention rather than a Lion-specific bug
            # (§v7.13, evidence is circumstantial, not proven -- the
            # traceback itself was never recovered). AR_SEQS=6 is lower
            # than the still-open AR_SEQS=8 risk and further from the one
            # real solo measurement that exists (AR_SEQS=12 ->
            # 63.6GB/143.8GB, §48) -- still not a confirmed-safe number for
            # 3-way concurrency (nobody has measured 3x AR_SEQS=6
            # co-located), just a further reduction in the same direction.
            # If it OOMs/crashes again, the fallback is separate pods per
            # arm (no code change needed -- three separate
            # provision_and_run.sh invocations instead of one 3-slot
            # concurrent one), not another guess at a smaller AR_SEQS.
            # provision_and_run.sh's launch_training() now also tees each
            # arm's full output to sweep_logs/r{round}_{arm}.log on the pod
            # (§v7.13), so a future crash's actual traceback survives the
            # pod's termination instead of being lost like this one was.
            #
            # EARLY_STOP_PATIENCE_STEPS=1500 on every arm below -- m5 itself
            # already discovered and fixed this exact trap (see m5's own
            # "desc" above) but these three arms were copied from m5's AR/
            # dropout recipe WITHOUT carrying that override forward, so they
            # silently fell back to provision_and_run.sh's own default of
            # 500. With --val-every 500, patience=500 means "if the very
            # FIRST evaluation doesn't promote, stop immediately" -- exactly
            # what happened to p1_bestyet_adamw's first real launch (§v7.13
            # follow-up): early-stopped at step 500 with improvement_pct
            # -21.5%, never getting a second eval window. 1500 (3 eval
            # windows) matches m5's own fix. SAME CAVEAT AS M5'S, still not
            # sidestepped by putting it in the arm dict: apply_arm() runs
            # BEFORE main()'s CLI-args loop, and "CLI beats the arm" is
            # enforced unconditionally there (`if value is not None:
            # setattr(...)`) -- provision_and_run.sh ALWAYS passes
            # --early-stop-patience-steps (defaulting to 500), so this 1500
            # gets silently clobbered back down to 500 unless the LAUNCH
            # COMMAND ITSELF also sets EARLY_STOP_PATIENCE_STEPS=1500 as an
            # env var. Baking it into the arm dict here still helps (covers
            # a direct/manual invocation that skips provision_and_run.sh
            # entirely), but launching branch P through that script
            # REQUIRES the env var too, exactly like m5.
            "p1_bestyet_adamw": {"desc": "m5_ar_combined_dropout03's exact recipe again, under "
                                        "a new arm name so all three optimizer arms land as "
                                        "siblings in wandb/saved_models/ for a clean 3-way "
                                        "comparison rather than reusing m5's own history. The "
                                        "control: no optimizer/LR/WD change from m5 (AR_SEQS "
                                        "6, not m5's 16 -- see branch comment above).",
                                 "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 3.0,
                                               "AR_WEIGHT_WARMUP_FRAC": 0.05,
                                               "AR_FRAMES": 8, "AR_FRAMES_START": 1,
                                               "AR_FRAMES_WARMUP_FRAC": 0.1,
                                               "AR_SEQS": 6, "AR_EVERY_N_STEPS": 1,
                                               "DROPOUT": 0.03, "OPTIMIZER": "adamw",
                                               "EARLY_STOP_PATIENCE_STEPS": 1500}},
            "p2_bestyet_lion": {"desc": "m5's exact AR/dropout recipe (AR_SEQS 6, not m5's 16 "
                                       "-- see branch comment above), OPTIMIZER='lion' "
                                       "(lucidrains/lion-pytorch). Per Lion's own README "
                                       "tuning guidance: LR should be 3-10x smaller than the "
                                       "AdamW LR it replaces, WD correspondingly 3-10x larger "
                                       "(effective decay is lr*wd) -- picked the middle of "
                                       "that range: LEARNING_RATE 1e-3->2e-4 (5x smaller), "
                                       "WEIGHT_DECAY 0.01->0.05 (5x larger). Lion's own "
                                       "recommended betas (0.9, 0.99) differ from AdamW's "
                                       "(0.9, 0.95) here -- see Config.LION_BETAS.",
                                "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 3.0,
                                              "AR_WEIGHT_WARMUP_FRAC": 0.05,
                                              "AR_FRAMES": 8, "AR_FRAMES_START": 1,
                                              "AR_FRAMES_WARMUP_FRAC": 0.1,
                                              "AR_SEQS": 6, "AR_EVERY_N_STEPS": 1,
                                              "DROPOUT": 0.03, "OPTIMIZER": "lion",
                                              "LEARNING_RATE": 2e-4, "WEIGHT_DECAY": 0.05,
                                              "EARLY_STOP_PATIENCE_STEPS": 1500}},
            "p3_bestyet_sophia": {"desc": "m5's exact AR/dropout recipe (AR_SEQS 6, not m5's "
                                         "16 -- see branch comment above), OPTIMIZER='sophia' "
                                         "(the sophia-opt package, a packaged fork of the "
                                         "official Liuhong99/Sophia reference implementation). "
                                         "Per Sophia's own README: LR slightly smaller than the "
                                         "AdamW LR it replaces -- LEARNING_RATE 1e-3->8e-4. "
                                         "Sophia's own betas/rho/weight_decay defaults (0.965, "
                                         "0.99 / 0.04 / 0.1) are used via the dedicated "
                                         "Config.SOPHIA_* fields, not AdamW's WEIGHT_DECAY. "
                                         "NOTE on the Hessian estimate: sophia_opt's own "
                                         "update_hessian() just EMAs the squared gradient "
                                         "already sitting in .grad -- it does NOT require the "
                                         "original repo's LM-training-script convention of "
                                         "resampling a synthetic categorical label (that's a "
                                         "training-script choice for cross-entropy heads, not "
                                         "something the optimizer primitive itself needs), so "
                                         "this arm's periodic refresh (every "
                                         "SOPHIA_HESSIAN_UPDATE_EVERY=10 steps) reuses the SAME "
                                         "real regression-loss gradient the ordinary update "
                                         "already computed -- a standard, not an ad hoc, use of "
                                         "the exposed primitive.",
                                  "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 3.0,
                                               "AR_WEIGHT_WARMUP_FRAC": 0.05,
                                               "AR_FRAMES": 8, "AR_FRAMES_START": 1,
                                               "AR_FRAMES_WARMUP_FRAC": 0.1,
                                               "AR_SEQS": 6, "AR_EVERY_N_STEPS": 1,
                                               "DROPOUT": 0.03, "OPTIMIZER": "sophia",
                                               "LEARNING_RATE": 8e-4,
                                               "EARLY_STOP_PATIENCE_STEPS": 1500}},
        },
    },
    # ---------------------------------------------------------------- branch Q
    "Q": {
        "title": "Phase 2 'bigger lever' menu (OVERVIEW.md v7.9 §49.2, v7.18) -- "
                 "three ways to attack the peak-early/decay exposure-bias shape, "
                 "each layered on p3_bestyet_sophia (the surviving best-so-far "
                 "config, +38.5% and still promoting when cut off, §57)",
        "arms": {
            # All three below share p3_bestyet_sophia's exact base recipe
            # (AR_MODE/AR_LOSS_WEIGHT/AR_WEIGHT_WARMUP_FRAC/AR_FRAMES*/AR_SEQS/
            # AR_EVERY_N_STEPS/DROPOUT/OPTIMIZER=sophia/LEARNING_RATE/
            # EARLY_STOP_PATIENCE_STEPS -- see branch P's own comment above for
            # why AR_SEQS=6 and why EARLY_STOP_PATIENCE_STEPS must ALSO be
            # passed as a launch-time env var, since apply_arm() runs before
            # main()'s CLI-args loop and provision_and_run.sh always passes
            # --early-stop-patience-steps itself), varying ONLY the one new
            # Phase-2 axis each arm is named for -- same one-variable-at-a-time
            # discipline as every other branch here.
            "q1_sophia_ema": {"desc": "Phase 2 menu item 1: EMA of weights on top of "
                                      "p3_bestyet_sophia. Lowest cost of the three (no "
                                      "architecture/loss change) and the most direct match "
                                      "for the 'peaks early, drifts after' shape this "
                                      "investigation keeps finding (§39/§46/§48) -- EMA'd "
                                      "weights are evaluated as the primary rollout metric "
                                      "each eval (raw non-EMA numbers kept as raw_* for "
                                      "comparison only, see q1_sophia_ema's own runtime "
                                      "comments). EMA_DECAY corrected 0.999->0.98 after this "
                                      "arm's first real launch (OVERVIEW.md v7.19): 0.999's "
                                      "~693-step half-life never caught up to the raw "
                                      "trajectory within the run's own 1500-step early-stop "
                                      "(EMA-gated improvement_pct=-182.7%, never promoted once, "
                                      "vs. the SAME checkpoint's raw_improvement_pct=+41.9% -- "
                                      "the best number of the whole session), and because the "
                                      "EMA metric gates promotion/early-stop, the run stopped "
                                      "itself on a shadow that was still catching up, not a "
                                      "genuine plateau. 0.98 is a ~34-step half-life -- long "
                                      "enough to smooth over noise between the AR curriculum's "
                                      "own 250-step ramp-up, short enough to have converged well "
                                      "before the first --val-every 500 eval.",
                              "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 3.0,
                                            "AR_WEIGHT_WARMUP_FRAC": 0.05,
                                            "AR_FRAMES": 8, "AR_FRAMES_START": 1,
                                            "AR_FRAMES_WARMUP_FRAC": 0.1,
                                            "AR_SEQS": 6, "AR_EVERY_N_STEPS": 1,
                                            "DROPOUT": 0.03, "OPTIMIZER": "sophia",
                                            "LEARNING_RATE": 8e-4,
                                            "EARLY_STOP_PATIENCE_STEPS": 1500,
                                            "EMA_DECAY": 0.98}},
            "q2_sophia_auxhead": {"desc": "Phase 2 menu item 2: a non-autoregressive "
                                         "multi-horizon auxiliary head on top of "
                                         "p3_bestyet_sophia -- 'the way to bypass error "
                                         "compounding entirely rather than manage it' "
                                         "(§32.2 item 4, never built before this branch). "
                                         "AUX_HEAD_FRAMES=8 matches AR_FRAMES's own horizon "
                                         "so the auxiliary loss and the AR rollout loss "
                                         "supervise the same look-ahead distance. "
                                         "AUX_HEAD_LOSS_WEIGHT=1.0 (default, additive "
                                         "alongside TF and AR losses, not a replacement for "
                                         "either) -- see aux_horizon_loss()'s own docstring "
                                         "for why this has none of h10_ridge_residual's "
                                         "expansive-anchor-in-a-loop risk (no feedback loop "
                                         "at all, single forward pass). TOKENIZATION='frame' "
                                         "added after this arm's first real launch crashed at "
                                         "step 0 (OVERVIEW.md v7.19): aux_horizon_loss() only "
                                         "supports frame-native models, but AR_MODE='frame_ar' "
                                         "alone does NOT imply frame tokenization -- p1/p2/p3/ "
                                         "q1/q3 all ran AR_MODE='frame_ar' on the default "
                                         "TOKENIZATION='token' successfully, so this arm's own "
                                         "desc wrongly assumed the base recipe was already "
                                         "frame-native. Genuinely a second simultaneous change "
                                         "(tokenization AND aux head), not a pure isolation of "
                                         "the aux-head axis alone -- unavoidable, since the aux "
                                         "head has no token-native code path at all.",
                                  "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 3.0,
                                                "AR_WEIGHT_WARMUP_FRAC": 0.05,
                                                "AR_FRAMES": 8, "AR_FRAMES_START": 1,
                                                "AR_FRAMES_WARMUP_FRAC": 0.1,
                                                "AR_SEQS": 6, "AR_EVERY_N_STEPS": 1,
                                                "DROPOUT": 0.03, "OPTIMIZER": "sophia",
                                                "LEARNING_RATE": 8e-4,
                                                "EARLY_STOP_PATIENCE_STEPS": 1500,
                                                "TOKENIZATION": "frame",
                                                "AUX_HEAD_FRAMES": 8,
                                                "AUX_HEAD_LOSS_WEIGHT": 1.0}},
            "q3_sophia_rollout_dominant": {"desc": "Phase 2 menu item 3: make the loss "
                                                   "ACTUALLY rollout-dominant rather than "
                                                   "teacher-forced-dominant-plus-AR-add-on -- "
                                                   "the still-unbuilt second half of §40.2's "
                                                   "original hypothesis (branch M only ever "
                                                   "ADDED AR loss on top of a fixed-weight TF "
                                                   "loss, never actually flipped the balance). "
                                                   "TF_LOSS_WEIGHT 1.0->0.3 against "
                                                   "AR_LOSS_WEIGHT's already-elevated 3.0 -- a "
                                                   "10x tilt toward the rollout term, not a "
                                                   "full replacement (TF_LOSS_WEIGHT=0 would "
                                                   "remove the one loss component that has no "
                                                   "feedback-loop exposure at all, which isn't "
                                                   "this arm's intent).",
                                            "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 3.0,
                                                          "AR_WEIGHT_WARMUP_FRAC": 0.05,
                                                          "AR_FRAMES": 8, "AR_FRAMES_START": 1,
                                                          "AR_FRAMES_WARMUP_FRAC": 0.1,
                                                          "AR_SEQS": 6, "AR_EVERY_N_STEPS": 1,
                                                          "DROPOUT": 0.03, "OPTIMIZER": "sophia",
                                                          "LEARNING_RATE": 8e-4,
                                                          "EARLY_STOP_PATIENCE_STEPS": 1500,
                                                          "TF_LOSS_WEIGHT": 0.3}},
        },
    },
    # ---------------------------------------------------------------- branch R
    # NOTE: named "U" not "R" -- branch letter "R" was already taken (an
    # earlier, unrelated branch below, "A linear map beats the transformer").
    # A first attempt at this branch silently shadowed that one (later dict
    # literal key wins), which made resolve_arm('r1_spatial_smooth') return
    # the WRONG branch's arms until tests/test_branch_r_arms.py's collision
    # check caught it (OVERVIEW.md v7.20 follow-up).
    "U": {
        "title": "Soft spatial-consistency penalty (OVERVIEW.md v7.20, §32.2 "
                 "item 5) on top of p3_bestyet_sophia -- NOT real PINN, see "
                 "spatial_smoothness_loss()'s own docstring for the contrast",
        "arms": {
            "r1_spatial_smooth": {"desc": "First real test of branch U's new "
                                          "spatial_smoothness_loss() -- a self-referential "
                                          "TV-style penalty between neighboring x-stations' "
                                          "predicted centroid triplets, no ground truth "
                                          "involved. Layered on p3_bestyet_sophia's exact base "
                                          "recipe (the surviving best-so-far config, §57/59) "
                                          "plus TOKENIZATION='frame' (required -- "
                                          "spatial_smoothness_loss() has no per-x-station axis "
                                          "to compare under token tokenization, same scoping "
                                          "as q2_sophia_auxhead). SPATIAL_SMOOTH_WEIGHT=0.1 "
                                          "with a 5%% warmup (mirrors AR_WEIGHT_WARMUP_FRAC's "
                                          "own convention) -- a modest starting weight since "
                                          "this term's real scale against the primary loss has "
                                          "never been measured on a trained (non-random-init) "
                                          "model; OVERVIEW.md v7.20's own MPS smoke test only "
                                          "confirmed the mechanism produces a finite, "
                                          "differentiable loss (~2.37 at random init), not what "
                                          "a well-tuned weight looks like once the model has "
                                          "actually learned anything.",
                                  "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 3.0,
                                                "AR_WEIGHT_WARMUP_FRAC": 0.05,
                                                "AR_FRAMES": 8, "AR_FRAMES_START": 1,
                                                "AR_FRAMES_WARMUP_FRAC": 0.1,
                                                "AR_SEQS": 6, "AR_EVERY_N_STEPS": 1,
                                                "DROPOUT": 0.03, "OPTIMIZER": "sophia",
                                                "LEARNING_RATE": 8e-4,
                                                "EARLY_STOP_PATIENCE_STEPS": 1500,
                                                "TOKENIZATION": "frame",
                                                "SPATIAL_SMOOTH_WEIGHT": 0.1,
                                                "SPATIAL_SMOOTH_WARMUP_FRAC": 0.05}},
            "u2_frame_control": {"desc": "OVERVIEW.md v7.21: isolates frame tokenization's "
                                         "own effect from r1_spatial_smooth's new loss term -- "
                                         "r1 and q2_sophia_auxhead both switched "
                                         "TOKENIZATION='frame' AT THE SAME TIME as introducing "
                                         "their own new mechanism, so there was never a clean "
                                         "'p3_bestyet_sophia + frame tokenization, nothing else "
                                         "new' control. Identical to p3_bestyet_sophia except "
                                         "TOKENIZATION='frame' -- SPATIAL_SMOOTH_WEIGHT and "
                                         "AUX_HEAD_FRAMES both left at their 0.0 defaults.",
                                  "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 3.0,
                                                "AR_WEIGHT_WARMUP_FRAC": 0.05,
                                                "AR_FRAMES": 8, "AR_FRAMES_START": 1,
                                                "AR_FRAMES_WARMUP_FRAC": 0.1,
                                                "AR_SEQS": 6, "AR_EVERY_N_STEPS": 1,
                                                "DROPOUT": 0.03, "OPTIMIZER": "sophia",
                                                "LEARNING_RATE": 8e-4,
                                                "EARLY_STOP_PATIENCE_STEPS": 1500,
                                                "TOKENIZATION": "frame"}},
            "u3_frame_rollout_dominant": {"desc": "OVERVIEW.md v7.21: q3_sophia_"
                                                  "rollout_dominant's own TF_LOSS_WEIGHT=0.3 "
                                                  "rollout-dominant loss balance, combined with "
                                                  "TOKENIZATION='frame' for the first time -- "
                                                  "q3 itself ran token-native only. Directly "
                                                  "comparable to u2_frame_control (isolates "
                                                  "TF_LOSS_WEIGHT's own effect once frame "
                                                  "tokenization is already the base) and to the "
                                                  "original token-native q3 (isolates "
                                                  "tokenization's effect on the same loss "
                                                  "balance). Cheap to add: no new code, just "
                                                  "combining two already-tested axes.",
                                          "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 3.0,
                                                        "AR_WEIGHT_WARMUP_FRAC": 0.05,
                                                        "AR_FRAMES": 8, "AR_FRAMES_START": 1,
                                                        "AR_FRAMES_WARMUP_FRAC": 0.1,
                                                        "AR_SEQS": 6, "AR_EVERY_N_STEPS": 1,
                                                        "DROPOUT": 0.03, "OPTIMIZER": "sophia",
                                                        "LEARNING_RATE": 8e-4,
                                                        "EARLY_STOP_PATIENCE_STEPS": 1500,
                                                        "TOKENIZATION": "frame",
                                                        "TF_LOSS_WEIGHT": 0.3}},
        },
    },
    # NOTE: named "W" not "S" -- branch letter "S" was already taken (an
    # earlier, unrelated branch), same collision-avoidance reasoning as
    # branch U's own note above.
    # ---------------------------------------------------------------- branch W
    "W": {
        "title": "AROpt-style accept/reject rollout stabilization (OVERVIEW.md "
                 "v7.21, §32.2 item 7) on top of p3_bestyet_sophia + "
                 "TOKENIZATION='frame' -- targets exposure bias directly instead "
                 "of tuning around it",
        "arms": {
            "s1_aropt_frame": {"desc": "First real test of branch W's new AROpt-style "
                                       "accept/reject feedback (Config.AROPT_TEMPERATURE). "
                                       "Layered on the same p3_bestyet_sophia + "
                                       "TOKENIZATION='frame' base as u2_frame_control -- "
                                       "identical except AROPT_TEMPERATURE=0.1, so this is "
                                       "directly comparable to u2_frame_control (isolates "
                                       "the accept/reject mechanism's own effect) and to "
                                       "r1_spatial_smooth (a different new axis on the same "
                                       "base). 0.1 is a first-attempt value, not tuned -- "
                                       "picked to be roughly the same order of magnitude as "
                                       "this recipe's OWN per-step loss once past early "
                                       "training (see OVERVIEW.md v7.21's own MPS smoke-test "
                                       "note: at random init this temperature makes rejection "
                                       "(ground-truth substitution) frequent, converging "
                                       "toward mostly-accept as the model's own predictions "
                                       "improve -- a plausible but unverified curriculum "
                                       "effect, not a claimed result.",
                              "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 3.0,
                                            "AR_WEIGHT_WARMUP_FRAC": 0.05,
                                            "AR_FRAMES": 8, "AR_FRAMES_START": 1,
                                            "AR_FRAMES_WARMUP_FRAC": 0.1,
                                            "AR_SEQS": 6, "AR_EVERY_N_STEPS": 1,
                                            "DROPOUT": 0.03, "OPTIMIZER": "sophia",
                                            "LEARNING_RATE": 8e-4,
                                            "EARLY_STOP_PATIENCE_STEPS": 1500,
                                            "TOKENIZATION": "frame",
                                            "AROPT_TEMPERATURE": 0.1}},
        },
    },
    # ---------------------------------------------------------------- branch V
    "V": {
        "title": "v5.0: is our best hope (h9_ar_freq1) actually stable, not just lucky",
        "arms": {
            # h9_ar_freq1 (h1_ar_freq2's config with AR-loss on EVERY step)
            # is the best result in this whole investigation (+43.78% at
            # 400 steps). Before scaling it further, each arm here changes
            # exactly ONE stability-relevant knob against its exact config,
            # so a failure pattern identifies WHICH axis is fragile, the
            # same one-variable-at-a-time discipline as ROUND1_ARMS.
            #
            # NOTE ON SEED: a per-arm SEED override was deliberately NOT
            # used here. `apply_arm()` runs before sweep_deep_dive.py's own
            # CLI-args loop, which unconditionally does
            # `setattr(Config, "SEED", args.seed)` whenever `--seed` is
            # passed (always, for every sweep launch) -- so a SEED baked
            # into an arm's `overrides` dict is silently clobbered back to
            # the launcher's shared `--seed` value every time. A real seed-
            # robustness check needs its own separate `--seed` launcher
            # invocation, not a same-invocation arm override.
            "v1_h9_wd": {"desc": "h9's exact config with weight decay 0.01 -> 0.05 -- an independent "
                                 "regularisation axis from gradient clipping (v2), testing whether "
                                 "damping weight growth improves consistency under AR-loss-every-step.",
                         "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 1.0,
                                       "AR_FRAMES": 8, "AR_SEQS": 2,
                                       "AR_EVERY_N_STEPS": 1, "WEIGHT_DECAY": 0.05}},
            "v2_h9_clip": {"desc": "h9's exact config with tighter gradient clipping (0.5 vs the "
                                   "default 1.0) -- AR-loss every step means far more frequent "
                                   "backprop through the AR loop than any prior arm; checks whether "
                                   "a tighter clip damps any resulting instability without costing "
                                   "the improvement.",
                           "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 1.0,
                                         "AR_FRAMES": 8, "AR_SEQS": 2,
                                         "AR_EVERY_N_STEPS": 1, "GRAD_CLIP": 0.5}},
            "v3_h9_moreseqs": {"desc": "h9's exact config with AR_SEQS 2->4 -- less gradient noise "
                                       "per AR-loss application, same horizon/frequency. h5_ar_moreseqs "
                                       "tested this at freq=8 without a clear benefit; worth "
                                       "re-checking at freq=1 where AR gradient variance matters more.",
                              "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 1.0,
                                            "AR_FRAMES": 8, "AR_SEQS": 4,
                                            "AR_EVERY_N_STEPS": 1}},
            "v4_h9_lrlow": {"desc": "h9's exact config at half the peak LR (5e-4 vs 1e-3) -- gentler "
                                    "optimisation under the most AR-gradient-dense regime tried yet; "
                                    "checks whether consistency improves at the cost of some peak "
                                    "improvement, the classic stability/speed tradeoff.",
                            "overrides": {"AR_MODE": "frame_ar", "AR_LOSS_WEIGHT": 1.0,
                                          "AR_FRAMES": 8, "AR_SEQS": 2,
                                          "AR_EVERY_N_STEPS": 1, "LEARNING_RATE": 5e-4}},
        },
    },
    # ---------------------------------------------------------------- branch R
    "R": {
        "title": "A linear map beats the transformer -- the model or the framing is broken",
        "arms": {
            "r1_frame": {"desc": "Frame tokenisation: match the linear baseline's own factorisation.",
                         "overrides": {"TOKENIZATION": "frame"}},
            "r2_frame_delta_mse": {"desc": "Frame + delta + MSE -- as close to the linear baseline as a net gets.",
                                   "overrides": {"TOKENIZATION": "frame", "PREDICT_DELTA": True,
                                                 "LOSS": "mse", "LEARNING_RATE": 2e-3}},
            "r3_tiny": {"desc": "Deliberately tiny (E128/L2): if small beats large, this is an optimisation failure.",
                        "overrides": {"EMBED_SIZE": 128, "N_LAYERS": 2, "N_HEADS": 4}},
            "r4_lr_sweep": {"desc": "Peak LR 3e-3 with a long warmup.",
                            "overrides": {"LEARNING_RATE": 3e-3, "WARMUP_FRAC": 0.10}},
            "r5_mse_nonorm": {"desc": "MSE objective, feature normalisation OFF -- isolates the normalisation change.",
                              "overrides": {"LOSS": "mse", "NORMALIZE_FEATURES": False}},
        },
    },
    # ---------------------------------------------------------------- branch T
    "T": {
        "title": "Persistence is near-optimal at this sampling rate -- change the problem",
        "arms": {
            "t1_frame_delta": {"desc": "Frame + delta at maximum sensitivity to small changes.",
                               "overrides": {"TOKENIZATION": "frame", "PREDICT_DELTA": True,
                                             "LOSS": "mse", "LEARNING_RATE": 2e-3}},
            "t2_long_context": {"desc": "Context 4 frames instead of 12: forces a real 36-frame extrapolation "
                                        "and makes persistence a much weaker baseline.",
                                "overrides": {"VAL_CONTEXT_STEPS": 4}},
            "t3_short_context": {"desc": "Context 24 frames: if improvement appears here, the model needs "
                                         "more history than 12 frames.",
                                 "overrides": {"VAL_CONTEXT_STEPS": 24}},
            "t4_mse": {"desc": "Train the exact eval metric.",
                       "overrides": {"LOSS": "mse", "LEARNING_RATE": 2e-3}},
            "t5_huber": {"desc": "Huber: latents may have heavy-tailed outliers that L2 chases.",
                         "overrides": {"LOSS": "huber", "HUBER_DELTA": 0.01}},
        },
    },
    # ---------------------------------------------------------------- branch O
    "O": {
        "title": "No structural arm separated -- grind the optimiser",
        "arms": {
            "o1_lr_low": {"desc": "Peak LR 3e-4.", "overrides": {"LEARNING_RATE": 3e-4}},
            "o2_lr_high": {"desc": "Peak LR 3e-3, long warmup.",
                           "overrides": {"LEARNING_RATE": 3e-3, "WARMUP_FRAC": 0.10}},
            "o3_mse": {"desc": "MSE objective (matches the eval metric; l2norm is a different geometry).",
                       "overrides": {"LOSS": "mse", "LEARNING_RATE": 2e-3}},
            "o4_bigbatch": {"desc": "Effective batch 2048.",
                            "overrides": {"ACCUMULATION_STEPS": 32, "LEARNING_RATE": 2e-3}},
            "o5_long": {"desc": "3x steps at the control settings -- rule out 'not trained long enough'.",
                        "overrides": {"MAX_STEPS": 18000, "LR_FINAL_FRAC": 0.005}},
        },
    },
    # ---------------------------------------------------------------- branch G
    "G": {
        "title": "Overfitting: train loss far below val loss",
        "arms": {
            "g1_dropout": {"desc": "Dropout 0.1.", "overrides": {"DROPOUT": 0.1}},
            "g2_wd": {"desc": "Weight decay 0.1.", "overrides": {"WEIGHT_DECAY": 0.1}},
            "g3_small": {"desc": "E128/L4 -- fewer parameters for ~15k sequences.",
                         "overrides": {"EMBED_SIZE": 128, "N_LAYERS": 4, "N_HEADS": 4}},
            "g4_noise_reg": {"desc": "Noise as a regulariser (2e-2) + dropout 0.05.",
                             "overrides": {"NOISE_STD": 2e-2, "DROPOUT": 0.05}},
            "g5_frame": {"desc": "Frame tokenisation: 26x fewer, harder tokens is itself a capacity cut.",
                         "overrides": {"TOKENIZATION": "frame"}},
        },
    },
    # ---------------------------------------------------------------- branch N
    "N": {
        "title": "Models are far below a trivial baseline -- fix conditioning before anything else",
        "arms": {
            "n1_delta_mse": {"desc": "Delta + MSE + LR 2e-3: the combination that removes both "
                                     "the output-scale and the objective-geometry problems.",
                             "overrides": {"PREDICT_DELTA": True, "LOSS": "mse",
                                           "LEARNING_RATE": 2e-3}},
            "n2_meta_off": {"desc": "Zero the (x, y, z, t, param) input columns entirely -- "
                                    "position still arrives via the embeddings.",
                            "overrides": {"USE_META_COLS": False, "PREDICT_DELTA": True,
                                          "LOSS": "mse"}},
            "n3_lr_low": {"desc": "LR 1e-4: rule out silent divergence at 1e-3.",
                          "overrides": {"LEARNING_RATE": 1e-4, "PREDICT_DELTA": True}},
            "n4_frame_delta": {"desc": "Frame tokenisation + delta + MSE: the smallest, most "
                                       "directly supervised version of the problem.",
                               "overrides": {"TOKENIZATION": "frame", "PREDICT_DELTA": True,
                                             "LOSS": "mse", "LEARNING_RATE": 2e-3}},
            "n5_tiny": {"desc": "E128/L2 + delta + MSE: if a tiny model works and a big one "
                                "does not, this is an optimisation failure, not capacity.",
                        "overrides": {"EMBED_SIZE": 128, "N_LAYERS": 2, "N_HEADS": 4,
                                      "PREDICT_DELTA": True, "LOSS": "mse",
                                      "LEARNING_RATE": 2e-3}},
        },
    },
    # ---------------------------------------------------------------- branch L
    "L": {
        "title": "Causality probe FAILED -- do not interpret any metric until this is fixed",
        "arms": {},
    },
}


def all_arms(round_no):
    if int(round_no) == 1:
        return ROUND1_ARMS
    merged = {}
    for branch in ROUND2_ARMS.values():
        for name, spec in branch["arms"].items():
            merged[name] = spec
    return merged


def resolve_arm(name):
    """Find an arm spec by name across every round/branch."""
    if name in ROUND1_ARMS:
        return ROUND1_ARMS[name]
    for branch in ROUND2_ARMS.values():
        if name in branch["arms"]:
            return branch["arms"][name]
    raise KeyError(name)


def apply_arm(name):
    spec = resolve_arm(name)
    for k, v in spec.get("overrides", {}).items():
        if not hasattr(Config, k):
            raise AttributeError(
                f"arm {name!r} overrides unknown Config field {k!r} -- typo?")
        if k in PINNED_CONFIG_FIELDS:
            raise ValueError(
                f"arm {name!r} cannot override pinned v2.0 Config field {k!r}")
        setattr(Config, k, v)
    Config.ARM = name
    return spec


def resolve_derived_config_fields():
    """Recompute NUM_TIME/SEQ_LEN/VAL_ROLLOUT_STEPS after every override --
    called once in main(), after arm/--set overrides are fully applied and
    before anything (model construction, data loading) reads them.

    HALF_TIME_MODE's halving MUST happen first, not after: SEQ_LEN and
    VAL_ROLLOUT_STEPS both derive from NUM_TIME, so computing them before
    the halving would leave them silently stale at the full-resolution
    values (OVERVIEW.md v8.0).
    """
    if Config.HALF_TIME_MODE:
        Config.NUM_TIME = Config.NUM_TIME // 2
    Config.SEQ_LEN = Config.NUM_X * Config.NUM_TIME
    Config.VAL_ROLLOUT_STEPS = Config.NUM_X * (Config.NUM_TIME - Config.VAL_CONTEXT_STEPS)


# --------------------------------------------------------------------------- #
# Losses
# --------------------------------------------------------------------------- #
def mse_loss(pred, target):
    """LATENT-space mean-squared-error. Retained for `null_baselines()` and
    the linear-baseline diagnostic ONLY -- no longer used as a training loss.
    See OVERVIEW.md §10.9.7."""
    return torch.mean((pred - target) ** 2)


def l2_loss(pred, target):
    """LATENT-space mean vector-L2 norm. Retained for `null_baselines()` and
    the linear-baseline diagnostic ONLY -- no longer used as a training loss.
    See OVERVIEW.md §10.9.7."""
    return torch.mean(torch.norm(pred - target, dim=-1))


# --------------------------------------------------------------------------- #
# Decoded-centroid training loss
# --------------------------------------------------------------------------- #
# The 47-dim autoencoder latent is not a physical quantity; the training /
# evaluation error is computed in decoded velocity space instead. Both the
# prediction and the target are decoded through the FROZEN scripted GEN3
# AttentionSE decoder, then scored on the central triplet (vx, vy, vz) at
# CENTROID_TRIPLET_IDX=62 of 125 spatial points. See OVERVIEW.md §10.9.7.
_DECODER_CACHE: dict = {}


def _load_decoder(device, cfg=Config, log=print):
    """Load, cache and freeze the scripted GEN3 AttentionSE decoder.

    Returns a callable `decode_fn(z_47) -> velocity_375` that (a) runs on
    `device`, (b) has `requires_grad=False` on all its parameters, and (c) is
    in `eval()` mode. The callable accepts inputs of any leading shape ending
    in `LATENT_DIM=47`, flattens the leading dims for the decoder forward,
    and reshapes the 375-dim reconstruction back to the original leading
    shape. Rainbow-logged with `[start-from:decoder] <abs path>` on the first
    load per (path, device) key so scrollback pinpoints which decoder file
    the run was scored against.

    IMPORTANT: the callable is intentionally NOT wrapped in `torch.no_grad`
    -- the training loss needs gradient flow through the decoder into the
    transformer. Only the decoder's own parameters are frozen.
    """
    path = os.environ.get("PFD_DECODER_PATH") or cfg.DECODER_SCRIPTED_PATH
    key = (path, str(device))
    entry = _DECODER_CACHE.get(key)
    if entry is None:
        abs_path = os.path.abspath(path)
        if not os.path.exists(abs_path):
            raise FileNotFoundError(
                f"scripted decoder not found: {abs_path} "
                f"(set PFD_DECODER_PATH or Config.DECODER_SCRIPTED_PATH)")
        mod = torch.jit.load(abs_path, map_location=device).eval()
        # Freeze: gradients still FLOW through the decoder for backprop into
        # the transformer, but the decoder's own weights never update.
        for p in mod.parameters():
            p.requires_grad_(False)
        try:
            log(_rainbow(f"[start-from:decoder] {abs_path}"))
        except Exception:
            # `_rainbow` should always work, but never let logging block a load.
            print(f"[start-from:decoder] {abs_path}", flush=True)

        def _decode(z):
            # Flatten leading dims so the scripted decoder sees (N, 47), then
            # restore the leading shape with a trailing DECODED_DIM=375.
            orig_shape = z.shape
            z_flat = z.reshape(-1, orig_shape[-1])
            try:
                out = mod.decode(z_flat)
            except AttributeError:
                # Very unlikely: some scripted archives only expose forward().
                # For the GEN3 AttentionSE BaseAE, forward expects the 375-dim
                # input, so this branch is a diagnostic fallback only.
                out = mod(z_flat)
            return out.reshape(*orig_shape[:-1], DECODED_DIM)

        entry = _decode
        _DECODER_CACHE[key] = entry
    return entry


def _decode_raw(latent, cfg=Config):
    """`(..., 47) -> (..., 375)` in AE-normalized velocity units, UNSLICED.

    Factored out of `decode_centroid()` so `centroid_velocity_loss()`'s
    wider CENTROID_LOSS_POINTS modes ('center_plus_6'/'all125') can pull
    additional triplets out of the SAME single decode call rather than
    re-invoking the decoder once per point. Physical
    EVAL/rollout/persistence call sites go through
    `decode_centroid()`, never this function directly, so none of them
    are affected by anything CENTROID_LOSS_POINTS selects for training.

    Forces float32 and disables CUDA autocast so the small decoded
    prediction/target differences retain precision.
    """
    dec = _load_decoder(latent.device, cfg)
    with torch.autocast(device_type='cuda', enabled=False):
        return dec(latent.float())                        # (..., 375)


def decode_centroid(latent, cfg=Config):
    """`(..., 47) -> (..., 3)` physical m/s, sliced at CENTROID_SLICE.

    Preserves all leading dimensions (batch, time, etc.) and returns the
    central velocity triplet `(vx, vy, vz)` at index 62 of 125 spatial
    points. Used by every EVAL/rollout/persistence-baseline call site in
    this file -- deliberately UNAFFECTED by CENTROID_LOSS_POINTS (see
    `centroid_velocity_loss()`), so "improvement_pct"/"rollout_mse" mean
    the exact same thing regardless of what a given arm's TRAINING loss
    was scored on. Pre-2026-12-03 absolute errors need the documented unit
    conversion before comparison; percentage improvements are unchanged.
    """
    return velocity_to_mps(_decode_raw(latent, cfg)[..., CENTROID_SLICE])


def to_per_token_latent(t, cfg=Config):
    """Reshape a possibly frame-flattened latent tensor to trailing
    dim=LATENT_DIM before it hits `decode_centroid`.

    `cfg.TOKENIZATION == 'frame'` models produce/consume tensors with a
    trailing NUM_X*LATENT_DIM axis (one frame per position); the decoder
    always expects a trailing LATENT_DIM=47 axis. No-op for 'token'
    tokenization, where the trailing axis is already LATENT_DIM.
    """
    if getattr(cfg, 'TOKENIZATION', 'token') == 'frame':
        return t.reshape(*t.shape[:-1], cfg.NUM_X, cfg.LATENT_DIM)
    return t


def _gather_triplets(decoded_375, idxs, cfg=Config):
    """`(..., 375) -> (..., len(idxs), 3)` -- pull out an arbitrary set of
    (vx,vy,vz) triplets by their 0-124 cube index. Shared by
    `centroid_velocity_loss()`'s 'center_plus_6'/'all125' modes."""
    idx_t = torch.as_tensor(idxs, device=decoded_375.device, dtype=torch.long)
    starts = idx_t * 3
    # (..., len(idxs), 3): gather each triplet's 3 contiguous channels.
    offsets = torch.arange(3, device=decoded_375.device)
    gather_idx = (starts.unsqueeze(-1) + offsets).reshape(-1)   # (len(idxs)*3,)
    flat = decoded_375.index_select(-1, gather_idx)
    return flat.reshape(*decoded_375.shape[:-1], len(idxs), 3)


def centroid_velocity_loss(pred_latent, tgt_latent, cfg=Config):
    """Consistent L2-in-AE-normalized-velocity-space training loss.

    Intentionally retains the historical training scale, including relative
    weighting against latent consistency and ridge distillation. Physical
    reporting uses decode_centroid(); changing reporting units must not
    silently retune the objective or invalidate optimizer states.

    Decodes both latents through the frozen GEN3 AttentionSE decoder,
    applies the per-dim weights from `cfg.CENTROID_WEIGHTS`, and returns
    the mean of the per-token L2 norm (or MSE, per `cfg.CENTROID_LOSS`) of
    the weighted velocity error. Gradients flow through the decoder (whose
    weights are frozen).

    `cfg.CENTROID_LOSS_POINTS` selects WHICH of the 125 spatial points
    this is scored on (default 'center' = exactly the historical
    behavior, just the central triplet at CENTROID_TRIPLET_IDX=62):
      - 'center'        : unchanged original behavior (see above).
      - 'center_plus_6' : mean over the centroid + its 6 face-adjacent
                          neighbors (CENTROID_NEIGHBOR_TRIPLET_IDXS),
                          uniformly weighted.
      - 'all125'        : mean over the full cube, with the centroid
                          up-weighted by `cfg.CENTROID_LOSS_CENTER_WEIGHT`
                          relative to the other 124 (each at weight 1.0).
      - 'distance_weighted' : mean over the full cube, weight per point =
                          `cfg.CENTROID_LOSS_CENTER_WEIGHT / (1 + dist)`
                          where `dist` is the point's Euclidean grid
                          distance from the centroid (CENTROID_DISTANCES).
                          A smooth falloff instead of 'center_plus_6's
                          hard 7-point cutoff or 'all125's binary
                          center/non-center split.
    Deliberately does NOT affect `decode_centroid()` or anything that
    calls it (every eval/rollout/persistence-baseline site) -- only this
    training-loss function's own point selection changes. See
    OVERVIEW.md §10.9.7 (original) and §73 (this extension).
    """
    points_mode = getattr(cfg, 'CENTROID_LOSS_POINTS', 'center')
    w = None  # set per-branch below; per-axis (vx,vy,vz) weights, applied uniformly across whichever points are selected

    if points_mode == 'center':
        pv = _decode_raw(pred_latent, cfg)[..., CENTROID_SLICE]
        tv = _decode_raw(tgt_latent, cfg)[..., CENTROID_SLICE]
        w = torch.tensor(getattr(cfg, 'CENTROID_WEIGHTS', (1.0, 1.0, 1.0)),
                         device=pv.device, dtype=pv.dtype)
        err = (pv - tv) * w                                   # (..., 3)
        if getattr(cfg, 'CENTROID_LOSS', 'l2') == 'mse':
            return err.pow(2).mean()
        return torch.linalg.vector_norm(err, dim=-1).mean()

    if points_mode == 'center_plus_6':
        idxs = (CENTROID_TRIPLET_IDX,) + CENTROID_NEIGHBOR_TRIPLET_IDXS   # 7 points
        point_weights = None   # uniform across all 7 -- plain mean
    elif points_mode == 'all125':
        idxs = tuple(range(N_TRIPLETS))
        center_w = float(getattr(cfg, 'CENTROID_LOSS_CENTER_WEIGHT', 10.0))
        point_weights = [center_w if i == CENTROID_TRIPLET_IDX else 1.0 for i in idxs]
    elif points_mode == 'distance_weighted':
        idxs = tuple(range(N_TRIPLETS))
        center_w = float(getattr(cfg, 'CENTROID_LOSS_CENTER_WEIGHT', 10.0))
        point_weights = [center_w / (1.0 + CENTROID_DISTANCES[i]) for i in idxs]
    else:
        raise ValueError(f"unknown CENTROID_LOSS_POINTS={points_mode!r} "
                         f"(expected 'center', 'center_plus_6', 'all125', "
                         f"or 'distance_weighted')")

    pred_full = _decode_raw(pred_latent, cfg)             # (..., 375)
    tgt_full = _decode_raw(tgt_latent, cfg)
    pv = _gather_triplets(pred_full, idxs, cfg)           # (..., P, 3)
    tv = _gather_triplets(tgt_full, idxs, cfg)
    axis_w = torch.tensor(getattr(cfg, 'CENTROID_WEIGHTS', (1.0, 1.0, 1.0)),
                          device=pv.device, dtype=pv.dtype)
    err = (pv - tv) * axis_w                              # (..., P, 3)
    if getattr(cfg, 'CENTROID_LOSS', 'l2') == 'mse':
        per_point = err.pow(2).mean(dim=-1)               # (..., P)
    else:
        per_point = torch.linalg.vector_norm(err, dim=-1)  # (..., P)

    if point_weights is None:
        return per_point.mean()
    pw = torch.tensor(point_weights, device=per_point.device, dtype=per_point.dtype)
    # Weighted mean across the P axis (the last one here), NOT a plain
    # mean -- the centroid's error counts CENTROID_LOSS_CENTER_WEIGHT
    # times as much as any single one of the other 124 points'. `.mean()`
    # (no args) at the end collapses every remaining leading dim (batch,
    # time, ...) to the single scalar a loss must be -- matching the
    # 'center' branch's own final `.mean()` above, which does the same
    # collapse in one step since it has no separate points axis to
    # reduce first.
    return ((per_point * pw).sum(dim=-1) / pw.sum()).mean()


def ridge_distill_targets(ground_truth_lat, ridge_A, cfg):
    """Ridge map's next-token prediction from GROUND TRUTH latents, for
    every position with a complete source frame -- a supervisory
    DISTILLATION target for `Config.RIDGE_DISTILL_WEIGHT`, not an anchor.

    Deliberately NOT a method on the model, unlike `model_variants.py`'s
    `BaseTransformer._ridge_anchor()`, which is wired into `forward()`'s
    own output and therefore re-enters the autoregressive feedback loop on
    every AR rollout step -- exactly the mechanism behind
    `h10_ridge_residual`'s catastrophic blowup (OVERVIEW.md v4.6 §26.2):
    persistence is non-expansive under repeated feedback, the ridge map is
    not, and any eigendirection with gain > 1 compounds multiplicatively
    over a 68-step rollout. This function is pure and is called ONCE per
    training step on the batch's ground-truth latents; its output never
    feeds back into itself, into the model, or into any later call of
    this same function -- there is no recursive chain here for a bad
    eigendirection to compound over. Structurally incapable of `h10`'s
    failure mode, not just empirically safer.

    Same alignment convention as `_ridge_anchor()` (target token t+1 <-
    the complete source frame ending at t, falling back to persistence --
    same-x-location, previous frame -- wherever no complete source frame
    is available yet). The math is intentionally DUPLICATED rather than
    shared with `_ridge_anchor()` so a future edit to that method (which
    IS meant to sit in the AR feedback path for `DELTA_ANCHOR='ridge'`
    models) can never accidentally change this distillation-only path's
    behavior, or vice versa.

    Token-tokenization only, matching every AR-mode arm and
    `_ridge_anchor()`'s own scoping -- callers must not invoke this under
    `Config.TOKENIZATION == 'frame'`.
    """
    NX = cfg.NUM_X
    B, T, LD = ground_truth_lat.shape
    k_eff = min(NX - 1, T)
    fallback = torch.cat(
        [ground_truth_lat[:, :k_eff], ground_truth_lat[:, :T - k_eff]], dim=1)
    n_complete = T // NX
    if n_complete < 1:
        return fallback
    D = NX * LD
    frames = ground_truth_lat[:, :n_complete * NX, :].reshape(B, n_complete, D)
    ones = torch.ones(B, n_complete, 1, dtype=frames.dtype, device=frames.device)
    src1 = torch.cat([frames, ones], dim=-1)
    with torch.autocast(device_type='cuda', enabled=False):
        pred = src1.float() @ ridge_A.float()      # (B, n_complete, D)
    pred = pred.to(ground_truth_lat.dtype).reshape(B, n_complete * NX, LD)
    start = NX - 1
    end = min(T, start + pred.shape[1])
    out = fallback.clone()
    out[:, start:end, :] = pred[:, :end - start, :]
    return out


def ridge_rollout_targets(last_frame_lat, ridge_A, cfg, n_frames):
    """Ridge map's OWN independent MULTI-FRAME rollout -- a supervisory
    target for `frame_ar_loss`'s AR rollout (OVERVIEW.md v6.3, menu item
    2), not a one-step target like `ridge_distill_targets()` above.

    Reuses the exact recursion `linear_frame_baseline()` already uses for
    its own diagnostic rollout (see that function's validation loop):
    starting from the single frame immediately preceding the horizon,
    repeatedly appends a bias column and multiplies by `ridge_A` to
    predict the next frame, feeding EACH STEP'S OWN OUTPUT back into
    itself for `n_frames` steps. Critically, this recursion is entirely
    self-contained -- it never touches the network, and its result is
    only ever used as a fixed comparison target for the network's
    separately-computed rollout, never substituted into the network's
    own feedback chain. Same safety property as `ridge_distill_targets()`:
    structurally incapable of `h10_ridge_residual`'s feedback-compounding
    failure (OVERVIEW.md v4.6 section 26.2), because nothing here is
    IN the network's loop to compound through.

    `last_frame_lat`: (B, NX*LD) -- the flattened frame immediately
    before the rollout horizon (token tokenization only, matching
    `_ridge_anchor()`/`ridge_distill_targets()`'s own scoping).
    Returns (B, n_frames*NX, LD), matching `frame_ar_loss`'s own
    `torch.cat(preds, 1)` shape exactly, ready for direct comparison via
    `centroid_velocity_loss()`.
    """
    NX, LD = cfg.NUM_X, cfg.LATENT_DIM
    B = last_frame_lat.shape[0]
    cur = last_frame_lat
    ones = torch.ones(B, 1, dtype=torch.float32, device=cur.device)
    preds = []
    with torch.autocast(device_type='cuda', enabled=False):
        cur = cur.float()
        for _ in range(n_frames):
            cur = torch.cat([cur, ones], dim=1) @ ridge_A.float()
            preds.append(cur.unsqueeze(1))
    out = torch.cat(preds, dim=1).to(last_frame_lat.dtype)   # (B, n_frames, D)
    return out.reshape(B, n_frames * NX, LD)


def centroid_per_dim_errors(pred_latent, tgt_latent, cfg=Config):
    """Per-dim MAE / RMSE and combined L2 on the decoded centroid.

    Returns a plain dict with keys `mae_vx`, `mae_vy`, `mae_vz`, `rmse_vx`,
    `rmse_vy`, `rmse_vz`, `l2_centroid`. All values are Python floats. Used
    for the console breakdown at every LOG_EVERY_STEPS tick and for the
    per-epoch persistence report.
    """
    pv = decode_centroid(pred_latent, cfg)
    tv = decode_centroid(tgt_latent, cfg)
    d = pv - tv                                           # (..., 3)
    out = {}
    for i, lbl in enumerate(V_LABELS):
        di = d[..., i]
        out[f"mae_{lbl}"] = float(di.abs().mean())
        out[f"rmse_{lbl}"] = float(di.pow(2).mean().sqrt())
    out["l2_centroid"] = float(torch.linalg.vector_norm(d, dim=-1).mean())
    return out


def latent_consistency_loss(pred_latent, tgt_latent, latent_std):
    """Mean squared error in per-dim STANDARDISED latent units.

    `latent_std` broadcasts against the trailing latent axes: shape
    `(LATENT_DIM,)` for token models, `(NUM_X, LATENT_DIM)` for frame models
    (after `to_per_token_latent()`). Computed in fp32 regardless of autocast.

    Why this exists (docs/CHANGES_2026-11-05.md, fix 1): the decoded-centroid
    loss only sees a rank-3 projection of the 47-dim latent, so without this
    term the model is free to emit latents far off the data manifold, which
    the autoregressive rollout then feeds back as its own input.
    """
    with torch.autocast(device_type='cuda', enabled=False):
        d = (pred_latent.float() - tgt_latent.float()) / latent_std.float()
        return d.pow(2).mean()


# parse_param()'s table in data_prep/prepare_data.py, inverted: the `param`
# column stores the physical inlet speed, logs/wandb use the folder code.
PARAM_CODE_BY_VALUE = {5.6: "3p6", 6.9: "4p4", 7.2: "4p6", 8.1: "5p2", 10.0: "6p4",
                       10.3: "6p6", 11.3: "7p2", 12.2: "7p8", 13.1: "8p4",
                       16.3: "10p4", 17.8: "11p4"}


def param_label(value):
    """`10.0 -> '6p4'`; unknown values fall back to `'U<value>'`."""
    v = float(value)
    for k, name in PARAM_CODE_BY_VALUE.items():
        if abs(v - k) < 1e-3:
            return name
    return f"U{v:g}"


def stratified_rollout_indices(val_data, cfg, n_total):
    """Fixed, param-stratified row selection for the rollout eval.

    Returns `(idx, labels)`: a LongTensor of row indices (on `val_data`'s
    device) with `max(1, n_total // n_params)` rows per distinct `param`
    value -- the FIRST such rows in file order (the HDF5 rows are shuffled at
    assembly, see prepare_data.py) -- and the matching per-row param labels.
    Deterministic, so every eval of a run (and every run on the same data)
    scores exactly the same sequences.
    """
    pcol = cfg.LATENT_DIM + 4                       # [lat | x y z t param]
    pvals = val_data[:, 0, pcol].detach().float().cpu()
    uniq = torch.unique(pvals)
    per = max(1, int(n_total) // max(1, len(uniq)))
    chosen = []
    for u in uniq.tolist():
        rows = torch.nonzero(torch.isclose(pvals, torch.tensor(u)), as_tuple=False).flatten()
        chosen.append(rows[:per])
    idx = torch.cat(chosen).sort().values
    labels = [param_label(v) for v in pvals[idx].tolist()]
    return idx.to(val_data.device), labels


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def _read_h5_dataset_threaded(h5_path, dataset_key, length, n_threads=8, log=print):
    """Read `f[dataset_key][:length]` via `n_threads` concurrent read-only
    HDF5 file handles instead of one single-threaded sequential read
    (OVERVIEW.md v7.20 follow-up -- diagnosed live: the data-load "warm-up"
    at the start of every run was one CPU core, slowly, reading ~10-14 GiB
    off the network volume).

    `train_80.h5`/`val_80.h5` are chunked ONE ROW PER CHUNK (`chunks=(1,
    NUM_TIME, NUM_X, INPUT_DIM)`, confirmed via `h5py.Dataset.chunks`) --
    concurrent threads reading disjoint, chunk-aligned row ranges never
    contend on a partial chunk. Each thread opens its OWN read-only file
    handle rather than sharing one `h5py.File`/`Dataset` across threads
    (not guaranteed thread-safe without a special libhdf5 build) --
    multiple independent read-only handles to the same file are safe.
    Overlapping I/O latency across threads is the same rationale
    `scp_data_files.sh`'s own `LANES` already exploits for the network-
    volume TRANSFER itself (confirmed ~268 MB/s at 10 lanes vs. far less
    single-threaded, `singleshot/README.md`) -- this applies the same idea
    to the READ side once the file has already landed on the pod.

    Falls back to a single sequential read on `n_threads<=1` or any
    exception, so this can only ever be as reliable as the old behavior,
    never less.
    """
    t0 = time.time()
    n_bytes_est = None
    with h5py.File(h5_path, 'r') as f:
        shape = f[dataset_key].shape
        dtype = f[dataset_key].dtype
    row_bytes = int(np.prod(shape[1:])) * np.dtype(dtype).itemsize
    n_bytes_est = row_bytes * length
    log(f"  [data]   reading {os.path.basename(h5_path)} rows[0:{length}] "
        f"({n_bytes_est / 1e9:.2f} GB) from disk, n_threads={n_threads} ...")
    if n_threads <= 1:
        with h5py.File(h5_path, 'r') as f:
            out = f[dataset_key][:length]
        log(f"  [data]   {os.path.basename(h5_path)} read done in "
            f"{time.time() - t0:.1f}s ({n_bytes_est / 1e9 / max(time.time() - t0, 1e-6):.2f} GB/s, single-threaded)")
        return out
    out = np.empty((length,) + shape[1:], dtype=dtype)
    bounds = np.linspace(0, length, n_threads + 1, dtype=int)
    ranges = [(int(bounds[i]), int(bounds[i + 1])) for i in range(n_threads)]
    ranges = [(lo, hi) for lo, hi in ranges if hi > lo]

    def _read_chunk(lo, hi):
        with h5py.File(h5_path, 'r') as f:
            out[lo:hi] = f[dataset_key][lo:hi]

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(ranges)) as ex:
            for fut in [ex.submit(_read_chunk, lo, hi) for lo, hi in ranges]:
                fut.result()
    except Exception as e:
        log(f"  [data] threaded read failed ({type(e).__name__}: {e}) -- "
            f"falling back to a single sequential read")
        with h5py.File(h5_path, 'r') as f:
            out[:] = f[dataset_key][:length]
    elapsed = time.time() - t0
    log(f"  [data]   {os.path.basename(h5_path)} read done in {elapsed:.1f}s "
        f"({n_bytes_est / 1e9 / max(elapsed, 1e-6):.2f} GB/s across {len(ranges)} threads)")
    return out


def raw_binary_sibling_paths(h5_path):
    """Path convention for a flat raw-binary mirror of an HDF5 dataset file:
    `foo.h5` -> `foo.raw` (the bytes) + `foo.raw.json` (shape/dtype sidecar,
    since a flat binary blob carries no header of its own).
    """
    base = h5_path[:-3] if h5_path.endswith(".h5") else h5_path
    return base + ".raw", base + ".raw.json"


def convert_h5_to_raw(h5_path, dataset_key="data", batch_rows=512, log=print):
    """One-off: stream `h5_path`'s dataset out to a flat, C-contiguous raw
    binary file + a small JSON sidecar recording shape/dtype, then verify
    byte-for-byte before returning.

    WHY this exists (see also `_read_h5_dataset_threaded`'s own docstring):
    `train_80.h5`/`val_80.h5` are chunked ONE ROW PER CHUNK. Reading that
    shape requires one HDF5 chunk-index lookup + read PER ROW (59,280 of
    them for train_80.h5) -- fine on a fast local disk with a warm page
    cache (confirmed locally: 9.86GB in ~2s), but on a cold cache / network-
    backed volume each of those becomes its own I/O round-trip rather than
    one continuous stream, which is exactly the "one CPU core, slowly"
    warm-up OVERVIEW.md's v7.20 note already diagnosed. A flat raw binary
    file has no chunk structure at all -- reading it is a SINGLE sequential
    stream from byte 0 to EOF, the fastest access pattern any storage layer
    (local disk or network volume) supports, and needs no HDF5 machinery
    (chunk B-tree, per-chunk filter pipeline, per-call Python/Cython
    overhead) to get there.

    Streams row-by-row like `decompress_h5.py` so memory stays bounded
    regardless of file size, and only replaces/creates the final `.raw`
    after a full row-batched byte-for-byte comparison against the source
    passes -- same safety convention as `decompress_h5.py`.
    """
    raw_path, meta_path = raw_binary_sibling_paths(h5_path)
    tmp_path = raw_path + ".tmp"
    with h5py.File(h5_path, "r") as f:
        dset = f[dataset_key]
        shape = tuple(int(s) for s in dset.shape)
        dtype = dset.dtype
        n = shape[0]
        log(f"  [raw-convert] {os.path.basename(h5_path)}: {shape} {dtype} "
            f"-> {os.path.basename(raw_path)}")
        with open(tmp_path, "wb") as out:
            for start in range(0, n, batch_rows):
                end = min(start + batch_rows, n)
                out.write(np.ascontiguousarray(dset[start:end]).tobytes())

    # Verify: read the raw file back via mmap and compare batch-by-batch
    # against the source, same convention as decompress_h5.py.
    row_elems = int(np.prod(shape[1:]))
    mm = np.memmap(tmp_path, dtype=dtype, mode="r", shape=shape)
    with h5py.File(h5_path, "r") as f:
        dset = f[dataset_key]
        for start in range(0, n, batch_rows):
            end = min(start + batch_rows, n)
            if not np.array_equal(dset[start:end], mm[start:end]):
                del mm
                os.remove(tmp_path)
                raise RuntimeError(
                    f"convert_h5_to_raw: mismatch in rows [{start}:{end}) "
                    f"for {h5_path} -- refusing to keep a corrupt .raw file")
    del mm
    os.replace(tmp_path, raw_path)
    with open(meta_path, "w") as f:
        json.dump({"shape": list(shape), "dtype": str(dtype)}, f)
    log(f"  [raw-convert] {os.path.basename(raw_path)}: verified byte-for-byte, "
        f"{os.path.getsize(raw_path) / 1e9:.2f} GB, {row_elems * np.dtype(dtype).itemsize} "
        f"bytes/row")
    return raw_path, meta_path


def _read_raw_binary_to_tensor(raw_path, meta_path, length, log=print):
    """Memory-map `raw_path` straight into a torch tensor via
    `torch.from_file` -- no HDF5, no numpy array, no intermediate copy.
    `torch.from_file` reads the file as ONE flat, sequential mapping (the
    same access pattern that made the local-disk benchmark fast, see
    `convert_h5_to_raw`'s docstring), then a plain `.reshape()` (a view,
    not a copy) recovers the on-disk (N, T, X, F) shape.

    Only ever called when a `.raw`/`.raw.json` sibling pair already exists
    next to the `.h5` file (see `TransformerDataset.__init__`) -- falls
    back to the HDF5 threaded reader otherwise, so nothing breaks for data
    that hasn't been converted yet.
    """
    t0 = time.time()
    with open(meta_path) as f:
        meta = json.load(f)
    full_shape = tuple(int(s) for s in meta["shape"])
    if str(meta["dtype"]) != "float32":
        raise ValueError(
            f"_read_raw_binary_to_tensor only supports float32 raw files, "
            f"got dtype={meta['dtype']!r} for {raw_path}")
    row_elems = int(np.prod(full_shape[1:]))
    n_elems = row_elems * length
    n_bytes = n_elems * 4
    log(f"  [data]   mmapping {os.path.basename(raw_path)} rows[0:{length}] "
        f"({n_bytes / 1e9:.2f} GB) via torch.from_file (no HDF5, no numpy) ...")
    flat = torch.from_file(raw_path, shared=False, size=n_elems, dtype=torch.float32)
    tensor = flat.reshape((length,) + full_shape[1:])
    elapsed = time.time() - t0
    log(f"  [data]   {os.path.basename(raw_path)} mapped in {elapsed:.3f}s "
        f"(lazy -- pages fault in sequentially as the tensor is read)")
    return tensor


class TransformerDataset(torch.utils.data.Dataset):
    """The whole split, read from HDF5 once and held as one tensor.

    "Small" no longer describes this literally as of the v3.4 wake-atlas
    rebuild: train is ~59.3k x 800 x 52 float32 ~= 9.2 GiB, val ~25.4k x 800 x
    52 ~= 3.9 GiB (~13 GiB combined resident) -- up almost 10x from the v3
    estimate of ~3.7k sequences / ~1.6 GB, because the physics-derived atlas
    produces far more wake seeds than the old 24-tap list did (OVERVIEW.md
    §15), even though NUM_X shrank 26->10 over the same period. Confirm this
    still fits in RAM and (for CUDA) on the GPU before assuming the
    single-resident-tensor design is still free; there is no reason to
    re-open the HDF5 file per worker per epoch as long as it does.
    """

    def __init__(self, h5_path, subset_ratio=1.0, log=print):
        self.h5_path = h5_path
        if not os.path.exists(h5_path):
            raise FileNotFoundError(f"HDF5 file not found: {h5_path}")
        with h5py.File(self.h5_path, 'r') as f:
            total_length = f['data'].shape[0]
        self.length = max(1, int(total_length * subset_ratio)) if total_length else 0

        # Raw-binary fast path (see convert_h5_to_raw()'s docstring): if a
        # `.raw`/`.raw.json` sibling already exists next to this .h5 file
        # (produced once, offline, via `python h5_to_raw.py`), load through
        # that instead -- a single sequential torch.from_file() mmap, no
        # HDF5 per-row-chunk overhead and no numpy array at all. Falls back
        # to the HDF5 threaded reader untouched when no sibling exists, so
        # unconverted data (or a synthetic test .h5) behaves exactly as
        # before. PFD_USE_RAW_BINARY=0 forces the HDF5 path even if a
        # sibling is present, for A/B comparison.
        raw_path, meta_path = raw_binary_sibling_paths(h5_path)
        use_raw = (os.environ.get("PFD_USE_RAW_BINARY", "1") != "0"
                   and os.path.exists(raw_path) and os.path.exists(meta_path))
        if use_raw:
            raw = _read_raw_binary_to_tensor(raw_path, meta_path, self.length, log=log)
        else:
            # Threaded read (OVERVIEW.md v7.20 follow-up) -- see
            # _read_h5_dataset_threaded()'s own docstring for why this is
            # safe against train_80.h5/val_80.h5's one-row-per-chunk
            # layout. PFD_DATA_LOAD_THREADS=1 reverts to a single-threaded
            # read. This read (disk -> host RAM numpy array) was the
            # biggest silent gap in startup before this instrumentation
            # existed (confirmed live: a >1min pause with no explanation
            # on a pod where the .h5 files were already local, i.e. not a
            # network-transfer cost) -- run h5_to_raw.py once to convert
            # to the raw-binary path above instead of living with this.
            n_threads = int(os.environ.get("PFD_DATA_LOAD_THREADS", "8"))
            raw = _read_h5_dataset_threaded(h5_path, 'data', self.length,
                                            n_threads=n_threads, log=log)
        # Half mode (OVERVIEW.md v8.0): raw is still on-disk shape
        # (length, NUM_TIME_ON_DISK, NUM_X, INPUT_DIM) at this point -- keep
        # only EVEN time-step indices (0, 2, 4, ...), halving the time axis
        # BEFORE the reshape below collapses it into Config.SEQ_LEN (already
        # halved by resolve_derived_config_fields(), called in main() before
        # this dataset is ever constructed). Skipping this would make the
        # reshape below fail outright (raw's true element count wouldn't
        # match the halved Config.SEQ_LEN*INPUT_DIM target) rather than
        # silently corrupt the data -- a real, not just a "nicer," safety
        # property of doing the two halvings in the same commit. Works the
        # same whether `raw` is a numpy array (HDF5 path) or a torch tensor
        # (raw-binary path) -- both support this step-slicing syntax.
        if Config.HALF_TIME_MODE:
            raw = raw[:, ::2, :, :]
        self.total_available = total_length
        _t_reshape = time.time()
        if torch.is_tensor(raw):
            self.data = raw.float().reshape(self.length, Config.SEQ_LEN, Config.INPUT_DIM)
        else:
            self.data = torch.from_numpy(raw).float().reshape(
                self.length, Config.SEQ_LEN, Config.INPUT_DIM)
        log(f"  [data]   {os.path.basename(h5_path)} "
            f"float+reshape done in {time.time() - _t_reshape:.1f}s")

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        return self.data[idx]


class InMemoryBatcher:
    """Yield shuffled slices of one resident tensor. No workers, no copies.

    Going back through torch DataLoader for a tensor that is already on the
    training device costs a collate, a pin_memory staging buffer and a H2D copy
    per micro-batch, which measured as ~90% of epoch wall time.
    """

    def __init__(self, data, batch_size, shuffle, generator=None):
        self.data = data
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.n = int(data.shape[0])
        self.generator = generator

    def __len__(self):
        return (self.n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        if self.shuffle:
            idx = torch.randperm(self.n, device=self.data.device, generator=self.generator)
        else:
            idx = torch.arange(self.n, device=self.data.device)
        for start in range(0, self.n, self.batch_size):
            yield self.data.index_select(0, idx[start:start + self.batch_size])


def infinite_batches(batcher):
    """Micro-batch stream that never ends, so the step budget is the only clock."""
    while True:
        for b in batcher:
            yield b


def _preload_to_device(dataset, name, device, log=print):
    n_bytes = dataset.data.numel() * dataset.data.element_size()
    log(f"  [data] '{name}': {tuple(dataset.data.shape)} "
        f"({n_bytes / 1e9:.2f} GB float32) -> {device}")
    if device == "cpu":
        return dataset.data
    t0 = time.time()
    try:
        dataset.data = dataset.data.to(device, non_blocking=False)
        if device == "cuda":
            torch.cuda.synchronize()
        log(f"  [data]   resident on {device} after {time.time() - t0:.1f}s")
    except (RuntimeError, MemoryError) as e:
        log(f"  [data]   {device} preload FAILED ({type(e).__name__}: {e}); staying on CPU")
        if device == "cuda":
            torch.cuda.empty_cache()
    return dataset.data


def compute_feature_stats(data, cfg, frame_level, chunk=512, max_seqs=4096):
    """Per-feature mean/std of the training inputs, in float64.

    Measured on the TRAINING split only and stored in the checkpoint, so
    evaluation never has to recompute (or guess) them.

    Accumulated on the CPU in float64: the sums run over millions of rows, the
    x/y/z columns are O(50) while the latents are O(0.01), and MPS has no
    float64 at all. This is a one-time pass, so host-side is free.
    """
    n = min(data.shape[0], max_seqs)
    total = 0
    s1 = s2 = None
    for start in range(0, n, chunk):
        x = data[start:start + chunk]
        if frame_level:
            x = seq_to_frames(x, cfg.NUM_X, cfg.LATENT_DIM)
        x = x.reshape(-1, x.shape[-1]).cpu().double()
        if s1 is None:
            s1 = torch.zeros(x.shape[-1], dtype=torch.float64)
            s2 = torch.zeros_like(s1)
        s1 += x.sum(0)
        s2 += (x * x).sum(0)
        total += x.shape[0]
    mean = s1 / total
    var = (s2 / total - mean * mean).clamp_min(0.0)
    return mean.float(), var.sqrt().float()


def compute_delta_stats(data, cfg, chunk=512, max_seqs=4096):
    """Per-latent std of the one-frame change, latent[t] - latent[t - NUM_X].

    This is exactly the quantity a PREDICT_DELTA token model with the
    persistence anchor has to predict, so DELTA_SCALE='delta' uses it as the
    head's unit. Token layout, training split only, float64 on the CPU.
    """
    NX, LD = cfg.NUM_X, cfg.LATENT_DIM
    n = min(data.shape[0], max_seqs)
    total = 0
    s1 = torch.zeros(LD, dtype=torch.float64)
    s2 = torch.zeros_like(s1)
    for start in range(0, n, chunk):
        lat = data[start:start + chunk, :, :LD].cpu().double()
        d = (lat[:, NX:] - lat[:, :-NX]).reshape(-1, LD)
        s1 += d.sum(0)
        s2 += (d * d).sum(0)
        total += d.shape[0]
    mean = s1 / total
    return (s2 / total - mean * mean).clamp_min(0.0).sqrt().float()


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #
@torch.no_grad()
def probe_causality(model, cfg, device, tol_rel=1e-4, tol_abs=1e-5):
    """Prove the model cannot see the future.

    Perturb every input position at and after a cut, then check that outputs
    BEFORE the cut are bit-for-bit (up to fp32 noise) unchanged. This is the
    only trustworthy way to establish causality: `is_causal` means different
    things in the module and functional APIs, and one of them is a hint that can
    be silently dropped.
    """
    was_training = model.training
    model.eval()
    frame_native = bool(getattr(model, 'frame_native', False))

    if frame_native:
        n_pos, cut = 12, 6
        width = cfg.NUM_X * cfg.LATENT_DIM + FRAME_META_COLS
    else:
        n_pos, cut = 8 * cfg.NUM_X, 4 * cfg.NUM_X
        width = cfg.INPUT_DIM

    x = torch.randn(2, n_pos, width, device=device)
    a = model(x)
    x2 = x.clone()
    x2[:, cut:] = x2[:, cut:] + 7.0          # perturb ONLY the future
    b = model(x2)

    scale = a.abs().max().item()
    before = (a[:, :cut] - b[:, :cut]).abs().max().item()
    after = (a[:, cut:] - b[:, cut:]).abs().max().item()
    tol = max(tol_abs, tol_rel * scale)

    if was_training:
        model.train()
    return {
        "cut_position": cut,
        "positions": n_pos,
        "output_scale": scale,
        "max_change_before_cut": before,
        "max_change_after_cut": after,
        "tolerance": tol,
        "causal": bool(before <= tol),
        # A model whose future outputs did NOT move is a different failure: the
        # probe itself is not exercising the model.
        "probe_responsive": bool(after > tol),
    }


@torch.no_grad()
def probe_symmetric_conv_leak(device):
    """Quantify the OLD ConvBlock padding bug in isolation.

    `nn.Conv1d(kernel_size=3, padding=1)` centres the kernel, so output t sees
    t+1. Ten lines here turn 'this was a bug' into a logged number.
    """
    c = 4
    x = torch.randn(1, c, 16, device=device)
    x2 = x.clone()
    x2[:, :, 8:] += 5.0
    out = {}
    for label, pad_left, pad_right in (("symmetric_padding_1 (old)", 1, 1),
                                       ("left_padding_2 (fixed)", 2, 0)):
        conv = nn.Conv1d(c, c, kernel_size=3, padding=0, groups=c).to(device)
        a = conv(F.pad(x, (pad_left, pad_right)))
        b = conv(F.pad(x2, (pad_left, pad_right)))
        out[label] = (a[:, :, :8] - b[:, :, :8]).abs().max().item()
    return out


@torch.no_grad()
def probe_legacy_attention(cfg, device):
    """Was `nn.MultiheadAttention(attn_mask=None, is_causal=True)` actually causal?

    Answering this on the box removes the last blind spot: depending on the torch
    build it either raises, silently ignores the hint (leak), or honours it.
    """
    result = {"outcome": None}
    try:
        mha = nn.MultiheadAttention(32, 4, dropout=0.0, batch_first=True).to(device).train()
        x = torch.randn(1, 8, 32, device=device)
        a, _ = mha(x, x, x, attn_mask=None, is_causal=True, need_weights=False)
        x2 = x.clone()
        x2[:, 5:] += 10.0
        b, _ = mha(x2, x2, x2, attn_mask=None, is_causal=True, need_weights=False)
        delta = (a[:, :5] - b[:, :5]).abs().max().item()
        result.update({
            "outcome": "ran",
            "max_change_before_cut": delta,
            "causal": bool(delta <= 1e-5),
        })
    except Exception as e:
        result.update({"outcome": "raised", "error": f"{type(e).__name__}: {e}"})
    return result


@torch.no_grad()
def null_baselines(data, cfg, frame_level=False, max_seqs=256):
    """Sanity floor for trivial predictors, in BOTH latent and centroid space.

    `train()`'s primary loss is `centroid_velocity_loss` (decoded velocity
    L2), so `out[name]["centroid_l2"]` is the quantity `train_loss` should
    be compared against for the floor/anchor gates. The latent-space
    `l2norm`/`mse`/`huber` keys are kept alongside as an informational
    sanity check on data variance -- they are NOT the target the model is
    trained against, but the diagnostics-only `run_diagnostics` reporting
    still reads them.

    What trivial predictors score on the TEACHER-FORCED training objective.

    This is the sanity floor, and it is the check whose absence let a badly
    broken run look like a plateau. Measured on the exact quantity the trainer
    minimises, so `train_loss` can be compared against it directly:

        predict all zeros      -- the null model
        predict the mean       -- the best constant
        copy previous TOKEN    -- spatial persistence (tokens are x-minor, so
                                  consecutive tokens are usually x-neighbours)
        copy previous FRAME    -- temporal persistence at the same x; this is
                                  what PREDICT_DELTA makes the network's
                                  zero-output, and what the eval baseline uses

    A train loss ABOVE the zero-predictor means the model has learned nothing
    and the problem is conditioning or optimisation, not capacity, not exposure
    bias and not architecture.
    """
    n = min(data.shape[0], max_seqs)
    x = data[:n]
    if frame_level:
        f = seq_to_frames(x, cfg.NUM_X, cfg.LATENT_DIM)
        width = cfg.NUM_X * cfg.LATENT_DIM
        tgt = f[:, 1:, :width]
        cands = {"zeros": torch.zeros_like(tgt),
                 "mean": f[:, :, :width].mean(dim=(0, 1), keepdim=True).expand_as(tgt),
                 "previous frame": f[:, :-1, :width]}
    else:
        lat = x[..., :cfg.LATENT_DIM]
        tgt = lat[:, 1:, :]
        T = tgt.shape[1]
        k = cfg.NUM_X - 1
        cands = {"zeros": torch.zeros_like(tgt),
                 "mean": lat.mean(dim=(0, 1), keepdim=True).expand_as(tgt),
                 "previous token": lat[:, :-1, :],
                 "previous frame": torch.cat([lat[:, :k, :], lat[:, :T - k, :]], 1)}

    def _centroid_score(pred, tgt):
        # Deliberately NOT to_per_token_latent(pred, cfg) -- that reshapes
        # based on cfg.TOKENIZATION, but this function's `frame_level`
        # parameter is an independent, per-call argument (run_diagnostics()
        # calls this twice, once for each tokenization, without ever
        # mutating cfg.TOKENIZATION). Using the global config here silently
        # skipped the reshape on the frame_level=True pass and fed the
        # decoder a 470-wide "latent", producing a matmul shape error
        # (470 vs the decoder's expected 47) the first time run_diagnostics()
        # actually ran end-to-end.
        if frame_level:
            pred = pred.reshape(*pred.shape[:-1], cfg.NUM_X, cfg.LATENT_DIM)
            tgt = tgt.reshape(*tgt.shape[:-1], cfg.NUM_X, cfg.LATENT_DIM)
        with torch.no_grad():
            return float(centroid_velocity_loss(pred, tgt, cfg))

    out = {}
    for name, pred in cands.items():
        # All three latent-space objectives, informational only (see
        # docstring). `centroid_l2` is the one `train()` actually gates on.
        centroid_l2 = _centroid_score(pred, tgt)
        out[name] = {
            "l2norm": float(l2_loss(pred, tgt)),
            "mse": float(mse_loss(pred, tgt)),
            "huber": float(F.huber_loss(pred, tgt,
                                        delta=getattr(cfg, 'HUBER_DELTA', 0.01))),
            "centroid_l2": centroid_l2,
        }
    out["_target_std"] = float(tgt.std())
    out["_sequences"] = n
    return out


@torch.no_grad()
def linear_frame_baseline(train_data, val_data, cfg, device, ridge=1e-3,
                          max_train_seqs=4000, max_val_seqs=2500, chunk=128,
                          val_chunk=None, log=print):
    """Ridge-fit frame(t) -> frame(t+1) linear map, rolled out like the model.

    This is the anchor that tells you whether the TASK has learnable temporal
    structure beyond persistence:

      * linear >> persistence but transformer ~= persistence  -> the transformer
        is broken, not the problem.
      * linear ~= persistence too                             -> persistence is
        genuinely strong at this dt; the framing needs to change, not the model.

    Solved on the normal equations in float64. D = NX*LATENT_DIM = 10*47 = 470
    (post-v3.1; was 26*47=1222), so X'X is 471x471 -- trivial regardless of
    how many transitions are accumulated.

    Returns TWO improvement figures, and they are NOT the same comparison:

      * `improvement_pct` / `linear_mse` / `persistence_mse` -- raw LATENT
        space (470-dim), the space the ridge map is actually fit in. This is
        the number `run_diagnostics()` originally printed, and it is what a
        sweep arm's `IMPROV%`/`roll MSE`/`pers MSE` are NOT measured in --
        `evaluate()` decodes through the frozen GEN3 decoder into centroid
        VELOCITY space (m/s) before scoring (see its comment: "space (m/s),
        not raw latent space"). Comparing the two directly is apples-to-
        oranges: the decoder is a nonlinear map, so an improvement in raw
        latent error does not have to correspond to the same improvement (or
        even the same SIGN) in decoded velocity error.
      * `improvement_pct_centroid` / `linear_mse_centroid` /
        `persistence_mse_centroid` -- the SAME autoregressive rollout,
        additionally decoded through `decode_centroid()` exactly like
        `evaluate()` does, so this is the one that is actually comparable to
        an arm's `IMPROV%`. `sweep_deep_dive.py`'s Branch-R classifier uses
        this field, not the raw-latent one.

    `max_val_seqs` caps how many validation sequences the ROLLOUT (not the
    ridge fit) is scored against -- this is the dominant cost since the
    centroid decode above runs the frozen decoder 3x per chunk over the full
    rollout horizon. Scoring against all of val (25k+ sequences here) is
    overkill for a floor/anchor estimate: an arm's own `IMPROV%` is scored
    against only `cfg.VAL_ROLLOUT_SEQS` (64 by default) sequences, so 2500 is
    already ~40x more than that while still being ~1/10th of the full
    validation set's cost.

    `val_chunk` (default: `max_val_seqs`, i.e. one single batch) controls
    how the capped validation population is split for the rollout loop.
    The rollout's inner loop over `n_frames` (~68) is inherently sequential
    Python, so chunking here multiplies that loop's CPU-dispatch overhead
    by the chunk count for no benefit once the total population is already
    small -- with `max_val_seqs=2500` and the old default `chunk=128` this
    meant ~20 chunks x 68 sequential steps = ~1360 tiny GPU calls, which
    shows up as CPU pegged and GPU mostly idle (real GPU work, but each
    call too small to amortise its own dispatch cost). Defaulting to one
    big batch collapses that to a single chunk's worth of overhead. Pass a
    smaller `val_chunk` explicitly only if `max_val_seqs` is raised high
    enough to risk an out-of-memory error in one batch.
    """
    NX, LD, NT = cfg.NUM_X, cfg.LATENT_DIM, cfg.NUM_TIME
    D = NX * LD
    # MPS has no float64 at all, and accumulating a 1223x1223 Gram matrix over
    # ~500k rows in float32 loses enough precision to change the fit. Do the
    # whole least-squares problem in float64 on a device that supports it; it is
    # a one-time diagnostic, so the transfer cost is irrelevant.
    solve_device = 'cpu' if str(device).startswith('mps') else device
    XtX = torch.zeros(D + 1, D + 1, dtype=torch.float64, device=solve_device)
    XtY = torch.zeros(D + 1, D, dtype=torch.float64, device=solve_device)

    n_fit = min(train_data.shape[0], max_train_seqs)
    rows = 0
    for start in range(0, n_fit, chunk):
        b = train_data[start:start + chunk].to(solve_device, non_blocking=True)
        f = b[..., :LD].reshape(b.shape[0], NT, D)
        X = f[:, :-1].reshape(-1, D).double()
        Y = f[:, 1:].reshape(-1, D).double()
        X1 = torch.cat([X, torch.ones(X.shape[0], 1, dtype=torch.float64,
                                      device=solve_device)], 1)
        XtX += X1.T @ X1
        XtY += X1.T @ Y
        rows += X.shape[0]

    reg = torch.eye(D + 1, dtype=torch.float64, device=solve_device) * ridge * (rows / (D + 1))
    reg[-1, -1] = 0.0                          # never penalise the intercept
    A = torch.linalg.solve(XtX + reg, XtY)     # (D+1, D)
    log(f"  [linear] fit on {rows:,} frame transitions from {n_fit:,} sequences")

    save_path = getattr(cfg, 'RIDGE_MAP_PATH', None)
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save({"A": A.float().cpu(), "D": D, "NX": NX, "LD": LD,
                    "ridge": ridge, "fit_transitions": rows}, save_path)
        log(f"  [linear] ridge map saved -> {save_path} "
            f"(for DELTA_ANCHOR='ridge' arms)")

    ctx = cfg.VAL_CONTEXT_STEPS
    n_frames = NT - ctx
    se_lin = torch.zeros(n_frames, dtype=torch.float64)
    se_pers = torch.zeros(n_frames, dtype=torch.float64)
    se_lin_c = torch.zeros(n_frames, dtype=torch.float64)
    se_pers_c = torch.zeros(n_frames, dtype=torch.float64)
    count = 0
    n_val = min(val_data.shape[0], max_val_seqs)
    vchunk = n_val if val_chunk is None else val_chunk
    for start in range(0, n_val, vchunk):
        b = val_data[start:start + vchunk].to(solve_device, non_blocking=True)
        B = b.shape[0]
        f = b[..., :LD].reshape(B, NT, D).double()
        cur = f[:, ctx - 1]                                   # last context frame
        anchor = cur.clone()
        preds = []
        for _ in range(n_frames):
            cur = torch.cat([cur, torch.ones(B, 1, dtype=torch.float64,
                                             device=solve_device)], 1) @ A
            preds.append(cur.unsqueeze(1))
        preds = torch.cat(preds, 1)                           # (B, n_frames, D)
        true = f[:, ctx:]
        pers = anchor.unsqueeze(1).expand(-1, n_frames, -1)
        se_lin += ((preds - true) ** 2).mean(-1).sum(0).cpu()
        se_pers += ((pers - true) ** 2).mean(-1).sum(0).cpu()

        # Apples-to-apples with evaluate()'s rollout_mse/persistence_mse: decode
        # through the frozen GEN3 decoder into centroid velocity (m/s) space
        # before scoring, rather than comparing raw 470-dim latent MSE. See the
        # docstring -- these two metric spaces are not interchangeable.
        preds_v = decode_centroid(preds.reshape(B, n_frames, NX, LD).float(), cfg)
        true_v = decode_centroid(true.reshape(B, n_frames, NX, LD).float(), cfg)
        pers_v = decode_centroid(pers.reshape(B, n_frames, NX, LD).float(), cfg)
        se_lin_c += ((preds_v - true_v) ** 2).mean(dim=(2, 3)).sum(0).cpu().double()
        se_pers_c += ((pers_v - true_v) ** 2).mean(dim=(2, 3)).sum(0).cpu().double()
        count += B

    mse_lin = (se_lin / count)
    mse_pers = (se_pers / count)
    imp = ((mse_pers - mse_lin) / (mse_pers + 1e-12) * 100)

    mse_lin_c = (se_lin_c / count)
    mse_pers_c = (se_pers_c / count)
    imp_c = ((mse_pers_c - mse_lin_c) / (mse_pers_c + 1e-12) * 100)
    return {
        "fit_transitions": rows,
        "val_sequences": count,
        "linear_mse": float(mse_lin.mean()),
        "persistence_mse": float(mse_pers.mean()),
        "improvement_pct": float((mse_pers.mean() - mse_lin.mean()) / (mse_pers.mean() + 1e-12) * 100),
        "improvement_pct_frame1": float(imp[0]),
        "improvement_pct_per_frame": [round(float(v), 3) for v in imp],
        "linear_mse_centroid": float(mse_lin_c.mean()),
        "persistence_mse_centroid": float(mse_pers_c.mean()),
        "improvement_pct_centroid": float((mse_pers_c.mean() - mse_lin_c.mean())
                                           / (mse_pers_c.mean() + 1e-12) * 100),
        "improvement_pct_frame1_centroid": float(imp_c[0]),
        "improvement_pct_per_frame_centroid": [round(float(v), 3) for v in imp_c],
    }


# --------------------------------------------------------------------------- #
# Forward / rollout helpers
# --------------------------------------------------------------------------- #
def _add_latent_noise(x, std, width, generator=None):
    if std <= 0:
        return x
    x = x.clone()
    noise = torch.randn(x[..., :width].shape, device=x.device, dtype=x.dtype,
                        generator=generator) * std
    x[..., :width] = x[..., :width] + noise
    return x


def _next_frame(model):
    """True for a TOKEN_TARGET='next_frame' token model (also through
    torch.compile's wrapper)."""
    inner = getattr(model, '_orig_mod', model)
    return bool(getattr(inner, 'next_frame', False))


def check_token_target(cfg):
    """Reject training options whose alignment assumes next-token targets."""
    if str(getattr(cfg, 'TOKEN_TARGET', 'next_token')) != 'next_frame':
        return
    if getattr(cfg, 'TOKENIZATION', 'token') != 'token':
        raise ValueError("TOKEN_TARGET='next_frame' applies to TOKENIZATION='token' only")
    if float(getattr(cfg, 'RIDGE_DISTILL_WEIGHT', 0.0)) > 0:
        raise ValueError("TOKEN_TARGET='next_frame' does not support RIDGE_DISTILL_WEIGHT > 0 "
                         "(ridge_distill_targets() is next-token aligned)")
    if str(getattr(cfg, 'AR_MODE', 'none')) not in ('none', 'frame_ar'):
        raise ValueError("TOKEN_TARGET='next_frame' supports AR_MODE 'none' or 'frame_ar' only")


def teacher_forced(model, batch, cfg, noise_std=0.0, generator=None):
    """Returns (prediction, target) for the next-step objective.

    Token model: position t predicts token t+1's latents (TOKEN_TARGET=
    'next_token'), or token t+NUM_X -- the same x one frame later -- under
    TOKEN_TARGET='next_frame'.
    Frame model: position f predicts frame f+1's flattened latents.
    """
    if getattr(model, 'frame_native', False):
        frames = seq_to_frames(batch, cfg.NUM_X, cfg.LATENT_DIM)
        width = cfg.NUM_X * cfg.LATENT_DIM
        inp = _add_latent_noise(frames[:, :-1, :], noise_std, width, generator)
        return model(inp), frames[:, 1:, :width]
    s = cfg.NUM_X if _next_frame(model) else 1
    inp = _add_latent_noise(batch[:, :-s, :], noise_std, cfg.LATENT_DIM, generator)
    return model(inp), batch[:, s:, :cfg.LATENT_DIM]


def rollout_frames(model, batch, cfg, ctx_frames=None, n_frames=None):
    """Autoregressive rollout, returned as (B, n_frames, NUM_X, LATENT_DIM).

    Both tokenizations produce the same shape so `evaluate()` is shared. The
    non-latent columns of each fed-back step (x, y, z, t, param) are taken from
    ground truth, exactly as at inference time where they are known.
    """
    NX, LD = cfg.NUM_X, cfg.LATENT_DIM
    ctx_frames = cfg.VAL_CONTEXT_STEPS if ctx_frames is None else ctx_frames
    n_frames = (cfg.NUM_TIME - ctx_frames) if n_frames is None else n_frames
    B = batch.shape[0]

    if getattr(model, 'frame_native', False):
        frames = seq_to_frames(batch, NX, LD)
        width = NX * LD
        curr = frames[:, :ctx_frames, :]
        preds = []
        for _ in range(n_frames):
            # NOTE: FrameTransformer.forward() has no `force_persistence_
            # anchor` param (it never implemented a ridge-anchor option at
            # all -- see model_variants.py) -- do not pass it here.
            nxt = model(curr)[:, -1:, :]
            preds.append(nxt)
            gi = curr.shape[1]
            if gi >= frames.shape[1]:
                break
            nf = frames[:, gi:gi + 1, :].clone()
            nf[:, :, :width] = nxt
            curr = torch.cat([curr, nf], dim=1)
        out = torch.cat(preds, dim=1)                       # (B, n, width)
        return out.reshape(B, out.shape[1], NX, LD)

    ctx_len = ctx_frames * NX
    if _next_frame(model):
        # One forward per frame: the last frame's NX outputs ARE the next frame.
        curr = batch[:, :ctx_len, :]
        preds = []
        for _ in range(n_frames):
            nxt = model(curr)[:, -NX:, :]
            preds.append(nxt)
            gi = curr.shape[1]
            if gi >= batch.shape[1]:
                break
            nf = batch[:, gi:gi + NX, :].clone()
            nf[:, :, :LD] = nxt
            curr = torch.cat([curr, nf], dim=1)
        return torch.stack(preds, dim=1)                    # (B, n, NX, LD)

    horizon = n_frames * NX
    curr = batch[:, :ctx_len, :]
    preds = []
    for _ in range(horizon):
        nxt = model(curr, force_persistence_anchor=True)[:, -1:, :]
        preds.append(nxt)
        gi = curr.shape[1]
        if gi >= batch.shape[1]:
            break
        tok = batch[:, gi:gi + 1, :].clone()
        tok[:, :, :LD] = nxt
        curr = torch.cat([curr, tok], dim=1)
    out = torch.cat(preds, dim=1)                           # (B, horizon, LD)
    n_done = out.shape[1] // NX
    return out[:, :n_done * NX, :].reshape(B, n_done, NX, LD)


def frame_ar_loss(model, batch, cfg, generator=None, n_frames_override=None,
                  ridge_A=None, latent_std=None):
    """Frame-aligned multi-step autoregressive loss.

    The context is a whole number of frames and the horizon is a whole number of
    frames, so this trains TEMPORAL extrapolation. The previous version used
    `ar_context_len=128` (= 4*26 + 24, mid-frame) with a 5-token horizon, which
    never left the frame it started in.

    The starting frame is drawn at random each call so the model does not learn
    to extrapolate from one fixed anchor. Feedback is detached by default:
    gradients still flow through each individual prediction, but not through the
    whole chain, which keeps activation memory bounded at long horizons.

    `n_frames_override` (OVERVIEW.md v6.3, menu item 1): if given, use this
    AR horizon instead of `cfg.AR_FRAMES` -- lets the training loop drive a
    rollout-horizon curriculum without mutating shared Config state.
    `None` (default) is exactly today's behavior.

    `ridge_A` (OVERVIEW.md v6.3, menu item 2): if given (and not None),
    ALSO computes the ridge map's own independent multi-frame rollout
    (`ridge_rollout_targets()`) from the same starting context, and
    returns `(ground_truth_loss, ridge_rollout_loss)` instead of a single
    tensor. `None` (default) keeps today's scalar-tensor return exactly
    -- every other call site/test is unaffected.

    `latent_std` (docs/CHANGES_2026-11-05.md, fix 1): if given and
    `cfg.LATENT_LOSS_WEIGHT > 0`, the ground-truth term ALSO includes
    `LATENT_LOSS_WEIGHT * latent_consistency_loss(...)` over the rolled-out
    predictions -- these are exactly the latents that get fed back, so this
    is where staying on the data manifold matters most.
    """
    NX, LD, NT = cfg.NUM_X, cfg.LATENT_DIM, cfg.NUM_TIME
    lat_w = float(getattr(cfg, 'LATENT_LOSS_WEIGHT', 0.0)) if latent_std is not None else 0.0
    n_fr = int(n_frames_override) if n_frames_override is not None else int(cfg.AR_FRAMES)
    seqs = batch[:int(cfg.AR_SEQS)]
    if seqs.shape[0] == 0 or n_fr < 1:
        return None

    max_ctx = NT - n_fr
    if max_ctx < 2:
        return None
    lo = min(4, max_ctx)
    ctx_frames = int(torch.randint(lo, max_ctx + 1, (1,), generator=generator,
                                   device='cpu').item())
    detach = bool(getattr(cfg, 'AR_DETACH_FEEDBACK', True))

    fb_noise_std = float(getattr(cfg, 'AR_FEEDBACK_NOISE_STD', 0.0))

    def _feed(x):
        """The value written into `curr` for the next step: detach per
        AR_DETACH_FEEDBACK, then (optionally) perturb -- simulating "the
        thing you're about to condition on is already slightly wrong",
        distinct from NOISE_STD which perturbs ground-truth inputs. Applied
        AFTER detach, so the noise itself never receives gradient either;
        only the clean `nxt` used for the loss below does.
        """
        x = x.detach() if detach else x
        if fb_noise_std > 0:
            x = x + fb_noise_std * torch.randn_like(x)
        return x

    aropt_temp = float(getattr(cfg, 'AROPT_TEMPERATURE', 0.0))

    # OVERVIEW.md v10.5, hypothesis #1+#4 combined: classic scheduled
    # sampling (Bengio 2015 -- randomly substitute GROUND TRUTH for the
    # model's own fed-back prediction with fixed probability
    # AR_SCHED_MIX_P) layered on top of frame_ar_loss's ALREADY-EXISTING
    # rollout-horizon curriculum (AR_FRAMES_START/AR_FRAMES_WARMUP_FRAC,
    # v6.3). Distinct from AR_MODE='sched' (sched_sampling_loss): that is
    # a single-step, two-forward mix with no horizon/curriculum concept
    # at all (SCHED_SAMPLING_P governs sched_sampling_loss ONLY, never
    # this function). AR_SCHED_MIX_P applies PER STEP OF THE CHAIN, so as
    # AR_FRAMES_START ramps the chain longer, the model is trained on
    # progressively longer rollouts that are ALSO progressively more
    # exposed to its own errors (whatever fraction isn't replaced by
    # ground truth) -- attacking exposure bias on both axes at once
    # instead of picking one. 0.0 (default) preserves every existing
    # frame_ar arm's behavior byte-for-byte (falls straight through to
    # _feed_or_aropt below, unchanged).
    sched_mix_p = float(getattr(cfg, 'AR_SCHED_MIX_P', 0.0))

    def _feed_or_aropt(nxt, gt_slice):
        """Branch S (OVERVIEW.md v7.21, §32.2 item 7): AROpt-style
        accept/reject feedback. `gt_slice` MUST be read by the caller
        before it's overwritten (it's the ground-truth value already
        sitting in the cloned next-frame/next-token tensor). Disabled
        (`AROPT_TEMPERATURE<=0`) is byte-for-byte `_feed(nxt)` -- see
        Config.AROPT_TEMPERATURE's own comment for the full mechanism and
        the h10_ridge_residual safety argument (reject always falls back
        to ground truth, never a model-derived anchor).
        """
        if aropt_temp <= 0:
            return _feed(nxt)
        with torch.no_grad():
            err = (nxt.detach() - gt_slice).pow(2).mean(dim=tuple(range(1, nxt.dim())))
            accept_p = torch.exp(-err / aropt_temp).clamp(0.0, 1.0).to('cpu')
            accept = torch.bernoulli(accept_p, generator=generator).bool().to(nxt.device)
        fed = _feed(nxt)
        return torch.where(accept.view(-1, *([1] * (nxt.dim() - 1))), fed, gt_slice)

    def _feed_final(nxt, gt_slice):
        """Scheduled-sampling gate in front of `_feed_or_aropt`: with
        probability `sched_mix_p` (per sequence in the batch), force
        ground truth regardless of what `_feed_or_aropt` would have
        picked; otherwise defer to it entirely (AROpt accept/reject if
        AROPT_TEMPERATURE>0, else the plain `_feed(nxt)` used by every
        pre-existing frame_ar arm). sched_mix_p=0.0 makes this an exact
        passthrough to `_feed_or_aropt`."""
        if sched_mix_p <= 0:
            return _feed_or_aropt(nxt, gt_slice)
        keep_gt = (torch.rand(nxt.shape[0], device='cpu', generator=generator)
                   < sched_mix_p).to(nxt.device)
        fed = _feed_or_aropt(nxt, gt_slice)
        return torch.where(keep_gt.view(-1, *([1] * (nxt.dim() - 1))), gt_slice, fed)

    if getattr(model, 'frame_native', False):
        # NOTE: FrameTransformer.forward() has no `force_persistence_anchor`
        # param and no ridge-anchor option at all -- ridge_A is ignored on
        # this branch (scoped to token tokenization only, matching
        # `_ridge_anchor()`/`ridge_distill_targets()`'s own scoping).
        frames = seq_to_frames(seqs, NX, LD)
        width = NX * LD
        curr = frames[:, :ctx_frames, :]
        preds = []
        for i in range(n_fr):
            nxt = model(curr)[:, -1:, :]
            preds.append(nxt)
            nf = frames[:, ctx_frames + i:ctx_frames + i + 1, :].clone()
            nf[:, :, :width] = _feed_final(nxt, nf[:, :, :width])
            curr = torch.cat([curr, nf], dim=1)
        # LATENT-SPACE ERROR RETIRED -- the 47-dim autoencoder latent is NOT a
        # physical quantity: its per-dimension scale is arbitrary, its
        # rotation/basis is set by the encoder training seed, and L2 in
        # latent space is not comparable across runs, checkpoints, arms, or
        # encoder retrainings. We now decode both the prediction and the
        # target through the frozen GEN3 AttentionSE decoder and score on
        # the central triplet (vx, vy, vz) at index 62 of 125 spatial
        # points. See OVERVIEW.md §10.9.7 for the rationale and centroid-
        # index derivation.
        #
        # to_per_token_latent() is REQUIRED here (OVERVIEW.md v7.19): this
        # frame-native branch's `preds`/target frames carry a trailing
        # NX*LATENT_DIM=width axis (one frame per position), but
        # decode_centroid()'s frozen AE decoder always expects a trailing
        # LATENT_DIM=47 axis -- the same reshape the teacher-forced path
        # already applies (`pred_lat = to_per_token_latent(pred, Config)`
        # in the main training loop) before ever calling
        # centroid_velocity_loss(). This branch is only reachable when
        # `model.frame_native` is True (TOKENIZATION='frame'), which no
        # AR_MODE='frame_ar' arm had ever actually combined with frame
        # tokenization before q2_sophia_auxhead's first real launch --
        # every prior frame_ar arm (branches M/P/Q) ran token-native, so
        # this call went straight to decode_centroid() with the wrong
        # trailing width and crashed with a linear-layer shape mismatch
        # (confirmed: "mat1 and mat2 shapes cannot be multiplied (6x470
        # and 47x100)") on the very first training step.
        p_lat = to_per_token_latent(torch.cat(preds, 1), cfg)
        t_lat = to_per_token_latent(frames[:, ctx_frames:ctx_frames + n_fr, :width], cfg)
        loss = centroid_velocity_loss(p_lat, t_lat, cfg)
        if lat_w > 0:
            loss = loss + lat_w * latent_consistency_loss(p_lat, t_lat, latent_std)
        return loss

    ctx_len = ctx_frames * NX
    horizon = n_fr * NX
    curr = seqs[:, :ctx_len, :]
    preds = []
    if _next_frame(model):
        # Block-causal next-frame model: one forward per frame, exactly
        # rollout_frames()'s conditioning (ridge_A rejected by
        # check_token_target()).
        for i in range(n_fr):
            nxt = model(curr)[:, -NX:, :]
            preds.append(nxt)
            nf = seqs[:, ctx_len + i * NX:ctx_len + (i + 1) * NX, :].clone()
            nf[:, :, :LD] = _feed_final(nxt, nf[:, :, :LD])
            curr = torch.cat([curr, nf], dim=1)
        network_preds = torch.cat(preds, 1)
        gt_lat = seqs[:, ctx_len:ctx_len + horizon, :LD]
        gt_loss = centroid_velocity_loss(network_preds, gt_lat, cfg)
        if lat_w > 0:
            gt_loss = gt_loss + lat_w * latent_consistency_loss(network_preds, gt_lat, latent_std)
        return gt_loss
    for i in range(horizon):
        # force_persistence_anchor=True: this call is INSIDE the AR
        # feedback loop -- must never use DELTA_ANCHOR='ridge' here
        # regardless of Config (OVERVIEW.md v6.3 menu item 3 / the
        # h10_ridge_residual incident, v4.6 section 26.2).
        nxt = model(curr, force_persistence_anchor=True)[:, -1:, :]
        preds.append(nxt)
        tok = seqs[:, ctx_len + i:ctx_len + i + 1, :].clone()
        tok[:, :, :LD] = _feed_final(nxt, tok[:, :, :LD])
        curr = torch.cat([curr, tok], dim=1)
    # LATENT-SPACE ERROR RETIRED -- the 47-dim autoencoder latent is NOT a
    # physical quantity: its per-dimension scale is arbitrary, its
    # rotation/basis is set by the encoder training seed, and L2 in
    # latent space is not comparable across runs, checkpoints, arms, or
    # encoder retrainings. We now decode both the prediction and the
    # target through the frozen GEN3 AttentionSE decoder and score on
    # the central triplet (vx, vy, vz) at index 62 of 125 spatial
    # points. See OVERVIEW.md §10.9.7 for the rationale and centroid-
    # index derivation.
    network_preds = torch.cat(preds, 1)
    gt_lat = seqs[:, ctx_len:ctx_len + horizon, :LD]
    gt_loss = centroid_velocity_loss(network_preds, gt_lat, cfg)
    if lat_w > 0:
        gt_loss = gt_loss + lat_w * latent_consistency_loss(network_preds, gt_lat, latent_std)
    if ridge_A is None:
        return gt_loss
    # Menu item 2: the ridge map's OWN independent rollout from the same
    # starting context (last frame of `curr` before the loop began, i.e.
    # the last NX tokens of the context), never touching the network --
    # see ridge_rollout_targets()'s docstring for the safety argument.
    last_frame = seqs[:, ctx_len - NX:ctx_len, :LD].reshape(seqs.shape[0], NX * LD)
    ridge_rollout = ridge_rollout_targets(last_frame, ridge_A, cfg, n_fr)
    ridge_loss = centroid_velocity_loss(network_preds, ridge_rollout, cfg)
    return gt_loss, ridge_loss


def aux_horizon_loss(model, batch, cfg, generator=None):
    """Non-autoregressive multi-horizon auxiliary loss (OVERVIEW.md v7.18,
    Phase 2 menu item 2, `q2_sophia_auxhead`): predicts the next
    `cfg.AUX_HEAD_FRAMES` frames in ONE SHOT, from a single random-length
    context window, via `model.forward_aux()`. There is no feedback loop at
    all here (unlike `frame_ar_loss`'s sequential unroll), so none of
    `h10_ridge_residual`'s expansive-anchor-in-a-loop risk (§26.2) applies
    -- this is a plain teacher-forced-style MSE against ground truth, just
    predicting several frames ahead instead of one.

    Uses the FULL `batch` (not `batch[:AR_SEQS]`) -- AR_SEQS exists to bound
    `frame_ar_loss`'s expensive SEQUENTIAL unroll's memory footprint, which
    has no bearing here: this is a single forward pass, so it's cheap
    enough to run at the model's normal training batch size for a stronger
    gradient signal.

    Only supports frame-native models (`getattr(model, 'frame_native',
    False)`) -- `q2_sophia_auxhead`, this function's only caller so far,
    always uses `AR_MODE='frame_ar'`, which is frame-native. Returns `None`
    if `AUX_HEAD_FRAMES` isn't positive or there isn't room for a valid
    context+horizon split.
    """
    if not getattr(model, 'frame_native', False):
        raise RuntimeError(
            "aux_horizon_loss() only supports frame-native models "
            "(FrameTransformer) -- got a token-level model instead.")
    NX, LD, NT = cfg.NUM_X, cfg.LATENT_DIM, cfg.NUM_TIME
    k = int(cfg.AUX_HEAD_FRAMES)
    if batch.shape[0] == 0 or k < 1:
        return None
    max_ctx = NT - k
    if max_ctx < 2:
        return None
    lo = min(4, max_ctx)
    ctx_frames = int(torch.randint(lo, max_ctx + 1, (1,), generator=generator,
                                    device='cpu').item())
    width = NX * LD
    frames = seq_to_frames(batch, NX, LD)
    context = frames[:, :ctx_frames, :]
    _, aux_pred = model.forward_aux(context)
    target = frames[:, ctx_frames:ctx_frames + k, :width]
    # to_per_token_latent() is REQUIRED here (OVERVIEW.md v7.19 follow-up):
    # the sibling bug to frame_ar_loss()'s own fix above -- `aux_pred`/
    # `target` carry a trailing NX*LATENT_DIM=width axis, but
    # decode_centroid()'s frozen AE decoder always expects a trailing
    # LATENT_DIM=47 axis. Missed on the first fix because that pass only
    # exercised frame_ar_loss() directly; this is a DIFFERENT function
    # (aux_horizon_loss(), q2_sophia_auxhead's own new code path) with the
    # identical shape bug, confirmed by the identical crash signature
    # ("mat1 and mat2 shapes cannot be multiplied (512x470 and 47x100)")
    # on q2's second real launch, after the first bug's fix let it get
    # this far.
    return centroid_velocity_loss(
        to_per_token_latent(aux_pred, cfg), to_per_token_latent(target, cfg), cfg)


def spatial_smoothness_loss(pred_lat, cfg):
    """Self-referential spatial-consistency penalty across x-stations within
    each predicted frame (branch R, OVERVIEW.md v7.20, §32.2 item 5).

    NOT real PINN -- worth stating plainly since this is explicitly
    motivated by PINN literature without adopting its machinery. Real PINN
    work (e.g. the PSTNet divergence-free-layer paper cited in §32.2)
    requires continuous, differentiable spatial/temporal coordinates as
    network INPUTS so autograd can compute actual PDE-residual derivatives
    (`d v/d x`, `d v/d t`) against real governing equations (Navier-Stokes
    momentum/continuity, divergence-free constraints). This model has no
    such differentiable-coordinate input at all, and no governing equation
    is ever written down or checked here. This is a generic smoothness/
    TV-style prior on the network's OWN predicted output at neighboring
    x-stations, borrowing PINN literature's MOTIVATION ("physics-based
    penalties reduce the solution space") without its machinery.

    `pred_lat` is the model's prediction AFTER `to_per_token_latent()`'s
    reshape (i.e. `pred_lat = to_per_token_latent(pred, cfg)`, exactly as
    already computed for the primary teacher-forced loss) -- trailing shape
    `(..., NUM_X, LATENT_DIM)`. Purely self-referential: decodes every
    x-station's predicted centroid triplet through the frozen AE decoder,
    then penalizes the squared first-difference (a discrete
    total-variation-style term) between neighboring stations -- large jumps
    between adjacent x-stations get penalized, no ground truth involved at
    all, unlike every other loss term in this file.

    Only supports frame-native models (`cfg.TOKENIZATION == 'frame'`): a
    token-native model's teacher-forced prediction has no explicit
    per-x-station axis to compare (the off-by-one next-token shift breaks
    clean NUM_X-sized frame grouping) -- same scoping precedent as
    `aux_horizon_loss()`. Returns `None` if `NUM_X < 2` (nothing to
    compare against).
    """
    if getattr(cfg, 'TOKENIZATION', 'token') != 'frame':
        raise RuntimeError(
            "spatial_smoothness_loss() only supports frame-native models "
            "(TOKENIZATION='frame') -- pred_lat has no explicit "
            "per-x-station axis to compare under token tokenization.")
    if pred_lat.shape[-2] < 2:
        return None
    # Preserve the historical regularizer scale, like centroid_velocity_loss.
    v = _decode_raw(pred_lat, cfg)[..., CENTROID_SLICE]    # (..., NX, 3)
    diff = v[..., 1:, :] - v[..., :-1, :]                 # (..., NX-1, 3)
    return diff.pow(2).sum(dim=-1).mean()


def sched_sampling_loss(model, batch, cfg, p, generator=None):
    """Scheduled sampling in two parallel forwards -- no sequential loop.

    Pass 1 (no grad) gets the model's own one-step predictions; pass 2 replaces a
    random fraction `p` of input latents with them and takes the normal
    teacher-forced loss. Attacks exposure bias at full batch size, unlike the
    sequential AR loss which can only afford a handful of sequences.
    """
    if _next_frame(model):
        raise NotImplementedError("sched_sampling_loss() is next-token aligned; "
                                  "use AR_MODE='frame_ar' with TOKEN_TARGET='next_frame'")
    frame_native = bool(getattr(model, 'frame_native', False))
    if frame_native:
        frames = seq_to_frames(batch, cfg.NUM_X, cfg.LATENT_DIM)
        width = cfg.NUM_X * cfg.LATENT_DIM
        inp, tgt = frames[:, :-1, :], frames[:, 1:, :width]
    else:
        width = cfg.LATENT_DIM
        inp, tgt = batch[:, :-1, :], batch[:, 1:, :width]

    with torch.no_grad():
        # force_persistence_anchor=True (token models only -- FrameTransformer
        # has no such param / no ridge-anchor option): `own`'s output feeds
        # back into pass 2's input, so conservatively treat this the same
        # as any other feedback path (OVERVIEW.md v6.3 menu item 3), even
        # though a single substitution is lower-risk than frame_ar_loss's
        # full chained rollout.
        own = model(inp) if frame_native else model(inp, force_persistence_anchor=True)
    # own[t] is the prediction of position t+1, so the replacement for input
    # position t is own[t-1]. Position 0 has no predecessor; keep ground truth.
    repl = torch.cat([inp[:, :1, :width], own[:, :-1, :]], dim=1)
    # AR_FEEDBACK_NOISE_STD, same knob and same rationale as in frame_ar_loss:
    # perturb the model's OWN fed-back prediction (not the ground-truth
    # positions), so the replaced positions simulate "already slightly
    # wrong" rather than a clean one-step prediction.
    fb_noise_std = float(getattr(cfg, 'AR_FEEDBACK_NOISE_STD', 0.0))
    if fb_noise_std > 0:
        repl = repl + fb_noise_std * torch.randn_like(repl)
    keep = torch.rand(inp.shape[0], inp.shape[1], 1, device=inp.device,
                      generator=generator) >= p
    inp = inp.clone()
    inp[..., :width] = torch.where(keep, inp[..., :width], repl.to(inp.dtype))
    # LATENT-SPACE ERROR RETIRED -- the 47-dim autoencoder latent is NOT a
    # physical quantity: its per-dimension scale is arbitrary, its
    # rotation/basis is set by the encoder training seed, and L2 in latent
    # space is not comparable across runs, checkpoints, arms, or encoder
    # retrainings. We now decode both the prediction and the target through
    # the frozen GEN3 AttentionSE decoder and score on the central triplet
    # (vx, vy, vz) at index 62 of 125 spatial points. See OVERVIEW.md
    # §10.9.7 for the rationale and centroid-index derivation.
    return centroid_velocity_loss(model(inp), tgt, cfg)


def _is_oom_error(e):
    msg = str(e).lower()
    return "out of memory" in msg or "resource exhausted" in msg


def _run_with_oom_backoff(fn, batch, device, min_chunk=1):
    """Call `fn(batch)` (expected to return a tensor, or a tuple of
    tensors all sharing `batch`'s leading dim) as one shot; on an
    MPS/CUDA out-of-memory RuntimeError, free cached allocator memory,
    split `batch` in half, retry each half recursively, and concatenate
    the results back together.

    WHY this exists (OVERVIEW.md v8.3): raising `eval_micro_batch` above 1
    on MPS (see `resolve_train_regime`'s eval-batch note) is a real, large
    speedup -- confirmed by direct measurement -- but is a memory trade,
    and MPS's actual headroom at any given moment depends on what ELSE is
    resident (other allocations, allocator fragmentation from PRIOR
    `evaluate()` calls earlier in the same long training run -- the MPS
    caching allocator does not necessarily release blocks back between
    calls). A live test on this exact machine hit
    `RuntimeError: MPS backend out of memory` at `eval_micro_batch=16`
    with 69+ GiB already held by other allocations at that moment, even
    though the SAME batch size succeeds comfortably in a fresh process.
    Rather than pick one "safe" constant that's really just "safe on this
    machine, right now" (not a property that holds), this makes
    `eval_micro_batch` self-correcting: try the configured (optimistic)
    batch, and only pay the finer-grained/slower path on the rare chunk
    that actually doesn't fit *right now*, on this exact machine.

    IMPORTANT (confirmed live -- this was a real bug in an earlier version
    of this function, not a hypothetical): the cache-clear + retry must
    happen OUTSIDE the `except` block, not inside it. While still inside
    `except RuntimeError as e:`, the caught exception's traceback keeps
    the failed call's entire frame -- including whatever partial
    activation tensors it had allocated -- alive and reachable, so
    `torch.mps.empty_cache()` has nothing to actually free yet and the
    retry (even down to a single-element chunk that is independently
    known to fit) OOMs again with the exact same "stuck" byte count.
    Falling through to `pass` lets the `except` block exit normally first
    (Python then clears `e` and its traceback per the language spec),
    THEN `empty_cache()` runs against a heap that can truly release that
    memory. Reproduced and fixed live: without this, retries never
    succeeded no matter how small `min_chunk` was set.
    """
    try:
        return fn(batch)
    except RuntimeError as e:
        B = int(batch.shape[0])
        if not _is_oom_error(e) or B <= min_chunk:
            raise
    # Reached only after the `except` block above has exited normally --
    # `e`/its traceback are gone, so the failed attempt's tensors are now
    # actually collectible before we ask the allocator to free them.
    if device.split(':')[0] == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()
    elif device.split(':')[0] == "cuda":
        torch.cuda.empty_cache()
    mid = max(min_chunk, B // 2)
    first = _run_with_oom_backoff(fn, batch[:mid], device, min_chunk)
    second = _run_with_oom_backoff(fn, batch[mid:], device, min_chunk)
    if isinstance(first, tuple):
        return tuple(torch.cat([a, b], dim=0) for a, b in zip(first, second))
    return torch.cat([first, second], dim=0)


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(model, val_data, cfg, device, amp_dtype=None, chunk=32,
             tf_batch_size=None, roll_idx=None, roll_labels=None,
             ridge_A=None, latent_std=None):
    """Teacher-forced loss over all of val + rollout vs persistence.

    The rollout scores the model AND persistence on the SAME fixed rows:
    `roll_idx` (see `stratified_rollout_indices()`, equal rows per val
    experiment) when given, else the first `VAL_ROLLOUT_SEQS` rows (old
    behaviour). The previous version compared 512 persistence sequences
    against 8 model sequences, which made the headline improvement number
    partly an artefact of sample size.

    docs/CHANGES_2026-11-05.md additions:
      * `roll_labels` (per-row param code) -> per-experiment
        `improvement_pct/<code>` and their unweighted mean
        `improvement_pct_param_mean` (OVERVIEW.md §11.3).
      * `ridge_A` -> the ridge map's own rollout on the SAME rows
        (`ridge_improvement_pct[...]`, `ceiling_captured_pct`), so the real
        bar (+69% in the notebook) is measured on identical sequences.
      * `latent_std` -> `val_tf_latent_nmse`, the teacher-forced latent error
        in standardised units (~0.03 for persistence on this data; the old
        recipe's checkpoint sat at ~1e4) -- the off-manifold health signal.
    """
    model.eval()
    NX, LD = cfg.NUM_X, cfg.LATENT_DIM
    ctx = cfg.VAL_CONTEXT_STEPS
    n_frames = cfg.NUM_TIME - ctx

    def _autocast():
        if amp_dtype is None:
            return torch.autocast(device_type='cpu', enabled=False)
        return torch.autocast(device_type='cuda', dtype=amp_dtype)

    # -- teacher forced, whole validation split ----------------------------
    # On MPS the caller passes tf_batch_size=1 (via regime.eval_micro_batch)
    # because a 128-batch forward at SEQ_LEN-1=799 tokens (pre-v3.1: 2079)
    # costs proportionally large attention-score memory. On CUDA
    # cfg.EVAL_BATCH_SIZE (128) is used as-is.
    tf_bs = int(tf_batch_size) if tf_batch_size else int(cfg.EVAL_BATCH_SIZE)
    tf_loss = tf_mse = tf_nmse = 0.0
    tf_n = 0
    for start in range(0, val_data.shape[0], tf_bs):
        b = val_data[start:start + tf_bs]
        if b.device.type != device.split(':')[0]:
            b = b.to(device, non_blocking=True)
        with _autocast():
            pred, tgt = _run_with_oom_backoff(
                lambda bb: teacher_forced(model, bb, cfg), b, device)
        pred, tgt = pred.float(), tgt.float()
        # val_tf_loss is the same centroid_velocity_loss quantity train() is
        # minimised on; val_tf_mse is kept as an informational latent-space
        # sanity check (see null_baselines docstring), not a training target.
        p_lat, t_lat = to_per_token_latent(pred, cfg), to_per_token_latent(tgt, cfg)
        tf_loss += centroid_velocity_loss(p_lat, t_lat, cfg).item() * b.shape[0]
        tf_mse += mse_loss(pred, tgt).item() * b.shape[0]
        if latent_std is not None:
            tf_nmse += latent_consistency_loss(p_lat, t_lat, latent_std).item() * b.shape[0]
        tf_n += b.shape[0]

    # -- rollout vs persistence (vs ridge), matched populations -------------
    # All accumulated over the SAME rows and the SAME frames, so the
    # improvement percentages are like-for-like comparisons.
    if roll_idx is None:
        n_roll = min(int(cfg.VAL_ROLLOUT_SEQS), val_data.shape[0])
        roll_rows = torch.arange(n_roll, device=val_data.device)
    else:
        roll_rows = roll_idx
        n_roll = int(roll_rows.numel())
    labels = list(roll_labels) if roll_labels is not None else ["all"] * n_roll
    use_ridge = ridge_A is not None and not getattr(model, 'frame_native', False)

    def _zeros():
        return torch.zeros(n_frames, dtype=torch.float64)
    se_model, se_pers, se_ridge = _zeros(), _zeros(), _zeros()
    ae_model, l2_model = _zeros(), _zeros()
    per = {lab: {"m": _zeros(), "p": _zeros(), "r": _zeros(), "n": 0}
           for lab in dict.fromkeys(labels)}
    frames_scored = n_frames
    rolled = 0
    t0 = time.time()
    for start in range(0, n_roll, chunk):
        stop = min(start + chunk, n_roll)
        b = val_data.index_select(0, roll_rows[start:stop])
        if b.device.type != device.split(':')[0]:
            b = b.to(device, non_blocking=True)
        B = b.shape[0]
        true_f = b[:, ctx * NX:, :LD].reshape(B, n_frames, NX, LD).float()
        last_f = b[:, (ctx - 1) * NX:ctx * NX, :LD].float()
        pers_f = last_f.unsqueeze(1).expand(-1, n_frames, -1, -1)
        with _autocast():
            pred_f = _run_with_oom_backoff(
                lambda bb: rollout_frames(model, bb, cfg), b, device)
        pred_f = pred_f.float()
        k = pred_f.shape[1]
        frames_scored = min(frames_scored, k)
        # rollout_frames() already normalizes both tokenizations to trailing
        # (NUM_X, LATENT_DIM) -- no to_per_token_latent() reshape needed here,
        # unlike the teacher-forced section above. Score in decoded velocity
        # space (m/s), not raw latent space, so rollout_mse/persistence_mse
        # below are in the same units _rollout_best.pt is meant to select on.
        true_v = decode_centroid(true_f, cfg)
        pers_v = decode_centroid(pers_f, cfg)
        pred_v = decode_centroid(pred_f, cfg)
        # per-sequence, per-frame squared error, (B, n_frames)
        # .cpu() BEFORE .double(): MPS has no float64.
        e_m = torch.zeros(B, n_frames, dtype=torch.float64)
        diff = pred_v - true_v[:, :k]
        e_m[:, :k] = diff.square().mean(dim=(2, 3)).cpu().double()
        ae_model[:k] += diff.abs().mean(dim=(2, 3)).sum(0).cpu().double()
        l2_model[:k] += diff.norm(dim=-1).mean(dim=2).sum(0).cpu().double()
        e_p = ((pers_v - true_v) ** 2).mean(dim=(2, 3)).cpu().double()
        if use_ridge:
            ridge_f = ridge_rollout_targets(last_f.reshape(B, NX * LD), ridge_A, cfg,
                                            n_frames).reshape(B, n_frames, NX, LD)
            ridge_v = decode_centroid(ridge_f, cfg)
            e_r = ((ridge_v - true_v) ** 2).mean(dim=(2, 3)).cpu().double()
        else:
            e_r = torch.zeros_like(e_p)
        se_model += e_m.sum(0)
        se_pers += e_p.sum(0)
        se_ridge += e_r.sum(0)
        for j, lab in enumerate(labels[start:stop]):
            per[lab]["m"] += e_m[j]
            per[lab]["p"] += e_p[j]
            per[lab]["r"] += e_r[j]
            per[lab]["n"] += 1
        rolled += B
    roll_secs = time.time() - t0

    # Truncate both to the horizon actually produced, so a short rollout cannot
    # be flattered by comparing against a full-length persistence sum.
    mse_model_pf = (se_model / max(rolled, 1))[:frames_scored]
    mse_pers_pf = (se_pers / max(rolled, 1))[:frames_scored]
    imp_pf = (mse_pers_pf - mse_model_pf) / (mse_pers_pf + 1e-12) * 100
    m_all, p_all = float(mse_model_pf.mean()), float(mse_pers_pf.mean())

    def _imp(m_, p_):
        return (p_ - m_) / (p_ + 1e-12) * 100

    extra = {}
    per_imp, per_ridge = [], []
    for lab, acc in per.items():
        if acc["n"] == 0:
            continue
        pm = float((acc["m"] / acc["n"])[:frames_scored].mean())
        pp = float((acc["p"] / acc["n"])[:frames_scored].mean())
        extra[f"improvement_pct/{lab}"] = _imp(pm, pp)
        extra[f"rollout_mse/{lab}"] = pm
        extra[f"persistence_mse/{lab}"] = pp
        extra[f"rollout_sequences/{lab}"] = acc["n"]
        per_imp.append(extra[f"improvement_pct/{lab}"])
        if use_ridge:
            pr = float((acc["r"] / acc["n"])[:frames_scored].mean())
            extra[f"ridge_improvement_pct/{lab}"] = _imp(pr, pp)
            per_ridge.append(extra[f"ridge_improvement_pct/{lab}"])
    if per_imp:
        extra["improvement_pct_param_mean"] = sum(per_imp) / len(per_imp)
    if use_ridge:
        r_all = float((se_ridge / max(rolled, 1))[:frames_scored].mean())
        extra["ridge_rollout_mse"] = r_all
        extra["ridge_improvement_pct"] = _imp(r_all, p_all)
        if per_ridge:
            extra["ridge_improvement_pct_param_mean"] = sum(per_ridge) / len(per_ridge)
        # share of the persistence->ridge gap the model has closed
        extra["ceiling_captured_pct"] = (p_all - m_all) / (p_all - r_all + 1e-12) * 100
    if latent_std is not None:
        extra["val_tf_latent_nmse"] = tf_nmse / max(tf_n, 1)

    return {
        **extra,
        "val_tf_loss": tf_loss / max(tf_n, 1),
        "val_tf_mse": tf_mse / max(tf_n, 1),
        "val_sequences_tf": tf_n,
        "rollout_sequences": rolled,
        "frames_scored": frames_scored,
        "rollout_mse": m_all,
        "rollout_rmse_mps": math.sqrt(m_all),
        "rollout_mae_mps": float((ae_model / max(rolled, 1))[:frames_scored].mean()),
        "rollout_mean_l2_mps": float((l2_model / max(rolled, 1))[:frames_scored].mean()),
        "rollout_global_l2_mps": math.sqrt(3 * m_all),
        "persistence_mse": p_all,
        "improvement_pct": (p_all - m_all) / (p_all + 1e-12) * 100,
        "improvement_pct_frame1": float(imp_pf[0]),
        "improvement_pct_frame_half": float(imp_pf[len(imp_pf) // 2]),
        "improvement_pct_frame_last": float(imp_pf[-1]),
        "improvement_pct_per_frame": [round(float(v), 3) for v in imp_pf],
        "rollout_mse_per_frame": [float(v) for v in mse_model_pf],
        "rollout_seconds": roll_secs,
    }


# --------------------------------------------------------------------------- #
# wandb shim
# --------------------------------------------------------------------------- #
class _Telemetry:
    """wandb that cannot kill a 12-hour unattended run."""

    def __init__(self, enabled, log=print, **kwargs):
        self.wandb = None
        self.run = None
        if not enabled:
            return
        try:
            import wandb
            self.wandb = wandb
            self.run = wandb.init(**kwargs)
            url = None
            try:
                url = self.run.get_url()
            except Exception:
                pass
            if url:
                log(_bold(f"  [wandb] run: {url}", "cyan"))
            else:
                # Most commonly an offline run (WANDB_MODE=offline) or a
                # backend that hasn't assigned a URL yet -- not an error,
                # just nothing clickable to print.
                log("  [wandb] run started (no URL available -- offline mode?)")
        except Exception as e:
            print(f"  [wandb] disabled ({type(e).__name__}: {e})", flush=True)
            self.run = None

    def log(self, payload, **kwargs):
        if self.run is None:
            return
        try:
            self.wandb.log(payload, **kwargs)
        except Exception:
            pass

    def set_summary(self, key, value):
        if self.run is None:
            return
        try:
            self.run.summary[key] = value
        except Exception:
            pass

    def alert(self, title, text, level=None):
        """Push notification (email/Slack, per the user's wandb settings) --
        NOT the same as .log(), which only ever lands in the run's history
        and is invisible unless someone is actively watching. Used for
        events that matter even if nobody is looking at this run right now
        (e.g. an unattended multi-hour job). No-op, never fatal, if wandb is
        disabled or the call fails for any reason -- see class docstring.
        """
        if self.run is None:
            return
        try:
            lvl = level or self.wandb.AlertLevel.WARN
            self.run.alert(title=title, text=text, level=lvl)
        except Exception:
            pass

    def finish(self):
        if self.run is None:
            return
        try:
            self.wandb.finish()
        except Exception:
            pass

    def log_artifact(self, name, paths, artifact_type="model", metadata=None, log=print):
        """Best-effort upload of one or more local files as a versioned
        wandb Artifact. The LOCAL save (`save_checkpoint`'s `torch.save` /
        `save_scripted_model`) is always the authoritative one and has
        already completed by the time this is called -- this is purely
        additive. `wandb.Artifact.add_file` + `run.log_artifact` queues the
        upload asynchronously (the SDK uploads in the background / at run
        finish, not synchronously here), so this returns quickly regardless
        of upload size.

        Logging the same `name` repeatedly (e.g. every time `_latest.pt` is
        overwritten) creates a new VERSION each time -- a full checkpoint
        history in wandb for free, without any extra bookkeeping here.

        No-op if wandb is disabled; never raises, matching every other
        method on this class -- a failed/slow upload must never interrupt
        or crash an unattended training run.
        """
        if self.run is None:
            return
        existing = [p for p in paths if p and os.path.exists(p)]
        if not existing:
            return
        # wandb's own JSON encoder for Artifact metadata is stricter than
        # Python's `json` module: it rejects `inf`/`-inf`/`nan` outright
        # (`ValueError: Out of range float values are not JSON compliant`)
        # instead of encoding them as literal `Infinity`/`NaN` tokens.
        # Several real fields flow through here as those exact sentinels
        # before anything has ever been promoted yet (e.g.
        # `best['rollout_mse'] = float('inf')`, see `train()`'s init) --
        # sanitize rather than let every early checkpoint's upload fail.
        safe_metadata = {
            k: (None if isinstance(v, float) and not math.isfinite(v) else v)
            for k, v in (metadata or {}).items()
        }
        try:
            art = self.wandb.Artifact(name, type=artifact_type, metadata=safe_metadata)
            for p in existing:
                art.add_file(p)
            self.run.log_artifact(art)
            log(f"  [wandb] queued artifact upload: {name} "
                f"({len(existing)} file(s), v-next)")
        except Exception as e:
            log(f"  [wandb] artifact upload failed for {name} "
                f"({type(e).__name__}: {e}); local file(s) are unaffected.")


# --------------------------------------------------------------------------- #
# Scheduling
# --------------------------------------------------------------------------- #
def make_lr_lambda(cfg):
    """Warmup then one of three post-warmup shapes, over the ACTUAL step
    budget, selected by `cfg.LR_SCHEDULE` (OVERVIEW.md v8.1, strategy #2).

    The old `OneCycleLR(epochs=100000, pct_start=0.1)` put the end of warmup
    10,000 epochs out and the cosine floor 90,000 epochs out, so in practice the
    LR only ever ramped and never annealed.

    `LR_SCHEDULE='cosine'` (default) is BYTE-FOR-BYTE the original single
    warmup+cosine-decay shape -- every existing arm/checkpoint is
    unaffected. `'wsd'` (Warmup-Stable-Decay) holds LR at its peak
    (multiplier 1.0) between the end of warmup and a final decay window of
    length `WSD_DECAY_FRAC * MAX_STEPS`, only then cosine-decaying to
    `LR_FINAL_FRAC` -- unlike plain cosine, LR stays at its peak exactly
    through the region where this project's own history shows a model
    starting to decline (§39/46/48/57/59), instead of already being
    annealed toward zero there. `'cosine_restarts'` (SGDR-style) splits
    the post-warmup budget into `LR_NUM_RESTARTS + 1` equal-length cosine
    cycles, each identical in shape to the plain-cosine decay (peak ->
    `LR_FINAL_FRAC`), resetting back to peak at the start of every cycle.
    """
    total = max(1, int(cfg.MAX_STEPS))
    warmup = max(1, int(total * float(cfg.WARMUP_FRAC)))
    floor = float(cfg.LR_FINAL_FRAC)
    schedule = str(getattr(cfg, 'LR_SCHEDULE', 'cosine')).lower()

    def _cosine_decay(prog):
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * prog))

    if schedule == 'wsd':
        decay_steps = max(1, int(total * float(cfg.WSD_DECAY_FRAC)))
        decay_start = max(warmup, total - decay_steps)

        def fn(step):
            if step < warmup:
                return (step + 1) / warmup
            if step < decay_start:
                return 1.0
            prog = min(1.0, (step - decay_start) / max(1, total - decay_start))
            return _cosine_decay(prog)

        return fn

    if schedule == 'cosine_restarts':
        n_cycles = max(1, int(cfg.LR_NUM_RESTARTS) + 1)
        total_post = max(1, total - warmup)
        cycle_len = max(1, total_post // n_cycles)

        def fn(step):
            if step < warmup:
                return (step + 1) / warmup
            pos_in_cycle = (step - warmup) % cycle_len
            prog = min(1.0, pos_in_cycle / max(1, cycle_len))
            return _cosine_decay(prog)

        return fn

    if schedule != 'cosine':
        raise ValueError(
            f"Config.LR_SCHEDULE={schedule!r} not recognized -- expected "
            f"'cosine', 'wsd', or 'cosine_restarts'.")

    def fn(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = min(1.0, (step - warmup) / max(1, total - warmup))
        return _cosine_decay(prog)

    return fn


def build_optimizer(model, cfg):
    """Construct the optimizer named by `cfg.OPTIMIZER` (branch P,
    OVERVIEW.md v7.9) -- `'adamw'` (default, byte-for-byte the single
    hardcoded call every arm before branch P used), `'lion'`
    (lucidrains/lion-pytorch), or `'sophia'` (the `sophia-opt` package,
    a packaged fork of the official Liuhong99/Sophia reference
    implementation). Raises `ValueError` on anything else rather than
    silently falling back to AdamW -- a typo'd arm override should fail
    loudly, not quietly run the wrong optimizer.

    Lion/Sophia are imported HERE, not at module top, so a Mac dev
    session (or any environment) without either package installed can
    still import this module and run every AdamW-only arm/test
    untouched -- confirmed neither package is a hard runtime dependency
    for anything else in this file.
    """
    name = str(getattr(cfg, 'OPTIMIZER', 'adamw')).lower()
    if name == 'adamw':
        return torch.optim.AdamW(
            model.parameters(), lr=cfg.LEARNING_RATE,
            weight_decay=cfg.WEIGHT_DECAY, betas=tuple(cfg.ADAM_BETAS))
    if name == 'lion':
        from lion_pytorch import Lion
        return Lion(
            model.parameters(), lr=cfg.LEARNING_RATE,
            weight_decay=cfg.WEIGHT_DECAY, betas=tuple(cfg.LION_BETAS))
    if name == 'sophia':
        from sophia_opt import SophiaG
        return SophiaG(
            model.parameters(), lr=cfg.LEARNING_RATE,
            betas=tuple(cfg.SOPHIA_BETAS), rho=float(cfg.SOPHIA_RHO),
            weight_decay=float(cfg.SOPHIA_WEIGHT_DECAY))
    raise ValueError(
        f"Config.OPTIMIZER={name!r} not recognized -- expected "
        f"'adamw', 'lion', or 'sophia'.")


def ar_frames_for_step(step, cfg):
    """Rollout-horizon curriculum (OVERVIEW.md v6.3, menu item 1): the
    AR-loss horizon to use AT THIS STEP, ramping linearly from
    `cfg.AR_FRAMES_START` to `cfg.AR_FRAMES` (the ceiling -- see
    `AR_FRAMES`'s own comment for why it's never overwritten) over
    `cfg.MAX_STEPS * cfg.AR_FRAMES_WARMUP_FRAC` steps, rounded to the
    nearest whole frame and clamped to `[AR_FRAMES_START, AR_FRAMES]`.

    `cfg.AR_FRAMES_START is None` (the default for every arm that
    doesn't opt in) disables the curriculum entirely: returns
    `cfg.AR_FRAMES` flat, unconditionally, matching every existing arm's
    behavior exactly with zero change.
    """
    start = getattr(cfg, 'AR_FRAMES_START', None)
    target = int(cfg.AR_FRAMES)
    if start is None:
        return target
    start = int(start)
    if start >= target:
        return target
    warm = max(1, int(cfg.MAX_STEPS * float(getattr(cfg, 'AR_FRAMES_WARMUP_FRAC', 0.3))))
    frac = min(1.0, (step + 1) / warm)
    return int(round(start + frac * (target - start)))


def config_dict():
    return {k: getattr(Config, k) for k in dir(Config)
            if not k.startswith('_') and not callable(getattr(Config, k))}


def _log_write(path, log=print, kind="checkpoint"):
    """Rainbow-log a completed on-disk write.

    Uses the absolute path so remote logs (wandb / tmux scrollback) are
    unambiguous about where the artifact landed. The `_rainbow` helper
    already honours PFD_NO_COLOR / NO_COLOR / non-tty stdout, so this
    degrades to plain text automatically.
    """
    try:
        abs_path = os.path.abspath(path)
    except Exception:
        abs_path = str(path)
    size_hint = ""
    try:
        if os.path.exists(path):
            size_hint = f" ({os.path.getsize(path) / 1e6:.2f} MB)"
    except Exception:
        pass
    label = f"[write:{kind}]"
    log(_rainbow(f"{label} {abs_path}{size_hint}"))


def append_local_alert(cfg, run_name, record, log=print):
    """Append one JSON line to `{run_name}_alerts.jsonl` under CHECKPOINT_DIR.

    Independent of wandb -- `_Telemetry` can be disabled (`--no-wandb`) or
    can silently fail mid-run (see its class docstring), and a multi-hour
    unattended run's only record of "something needs attention" shouldn't
    live solely in a service that might not be there. One line per event,
    so a `tail -f` or a `cat | jq` afterward is enough to see the whole
    alert history without scrolling the full training log.
    """
    try:
        path = os.path.join(cfg.CHECKPOINT_DIR, f"{run_name}_alerts.jsonl")
        record = dict(record)
        record.setdefault("wall_time", time.strftime("%Y-%m-%dT%H:%M:%S"))
        with open(path, "a") as f:
            f.write(json.dumps(record, default=str) + "\n")
    except Exception as e:
        log(f"  [alert] failed to append local alert log ({type(e).__name__}: {e})")


def archive_latest_checkpoint(cfg, run_name, latest_path, step, log=print):
    """Copy the just-written `_latest.pt` (+ scripted twin, if present) into
    `{run_name}_archive/step_{step:07d}.pt` under CHECKPOINT_DIR, then prune
    that directory down to the `cfg.LATEST_ARCHIVE_KEEP` most recent steps.

    Cheap `shutil.copy2` of an already-serialized file, not a re-save --
    `save_checkpoint` has already done the expensive `torch.save`/scripting
    work by the time this runs. Never fatal: a failure here should not take
    down a training run over what is, at worst, lost rollback insurance.
    """
    try:
        archive_dir = os.path.join(cfg.CHECKPOINT_DIR, f"{run_name}_archive")
        os.makedirs(archive_dir, exist_ok=True)
        dest = os.path.join(archive_dir, f"step_{step:07d}.pt")
        shutil.copy2(latest_path, dest)
        script_src = latest_path[:-3] + "_scripted.pt" if latest_path.endswith(".pt") \
            else latest_path + "_scripted.pt"
        if os.path.exists(script_src):
            shutil.copy2(script_src, dest[:-3] + "_scripted.pt")

        # Prune to the most recent LATEST_ARCHIVE_KEEP steps, keyed off the
        # plain `.pt` files (the scripted twin for a pruned step is removed
        # alongside it, never orphaned).
        keep = max(1, int(getattr(cfg, "LATEST_ARCHIVE_KEEP", 5)))
        entries = sorted(
            (int(f[len("step_"):-3]), f)
            for f in os.listdir(archive_dir)
            if f.startswith("step_") and f.endswith(".pt") and not f.endswith("_scripted.pt")
        )
        for step_num, fname in entries[:-keep]:
            for suffix in (".pt", "_scripted.pt"):
                stale = os.path.join(archive_dir, f"step_{step_num:07d}{suffix}")
                if os.path.exists(stale):
                    os.remove(stale)
    except Exception as e:
        log(f"  [archive] failed to archive step {step} ({type(e).__name__}: {e})")


def write_status_json(cfg, run_name, step, train_loss, best, last_metrics,
                       t_start, log=print):
    """Small human-readable snapshot of run health, written atomically
    alongside every `_latest.pt` write.

    Exists so "how is this run doing" is a `cat`/`jq`, not a `torch.load` of
    a multi-hundred-MB checkpoint or a scroll through hours of console log --
    the same visibility gap `append_local_alert` closed for the FAILURE case
    (a checkpoint that regressed), generalised to "what's the current state"
    regardless of whether anything alert-worthy has happened.
    """
    try:
        elapsed_s = time.time() - t_start
        eta_hours = None
        if step > 0 and cfg.MAX_STEPS > step:
            eta_hours = (elapsed_s / step) * (cfg.MAX_STEPS - step) / 3600.0
        snapshot = {
            "run_name": run_name, "arm": cfg.ARM, "step": step,
            "max_steps": cfg.MAX_STEPS, "wall_seconds": elapsed_s,
            "eta_hours": eta_hours, "train_loss_centroid_l2": train_loss,
            "best": dict(best), "last_eval": {
                k: v for k, v in (last_metrics or {}).items()
                if not isinstance(v, list)
            },
            "wall_time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        path = os.path.join(cfg.CHECKPOINT_DIR, f"{run_name}_status.json")
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(snapshot, f, indent=2, default=str)
        os.replace(tmp, path)   # atomic, matches the checkpoint-write pattern
    except Exception as e:
        log(f"  [status] failed to write status.json ({type(e).__name__}: {e})")


def save_scripted_model(script_path, model, cfg=Config, device=None, log=print):
    """Save a self-contained TorchScript companion of `model` to `script_path`.

    This is the single guarded implementation used by `save_checkpoint` when
    `Config.SAVE_SCRIPTED_MODELS` is True. It closes every caveat listed in
    the module docstring's SCRIPTED MODEL SAVES section:

      1. `torch.compile` unwrap. If `model` was wrapped by `torch.compile`,
         its parameters are prefixed with `_orig_mod.` and it is not itself a
         plain `nn.Module` from TorchScript's point of view. We unwrap via
         `getattr(model, "_orig_mod", model)` before scripting.

      2. `torch.jit.script` first, `torch.jit.trace` fallback. Scripting
         preserves control flow (e.g. `if self.predict_delta:` branches)
         but requires TorchScript-clean source. Tracing bakes in whichever
         branch the example took but works on almost any eager module. If
         script fails, we fall back to trace on a representative synthetic
         input matching the arm's tokenization.

      3. Buffer sanity. `feat_mean` and `feat_std` MUST be registered as
         real buffers (they are on both `BaseTransformer` and
         `FrameTransformer`) so they ride along in the scripted artifact.
         We refuse to save otherwise -- a scripted module with a plain
         attribute `feat_mean` would evaluate uninitialised on the reload
         side and silently produce garbage.

      4. Frame-native vs. token-native shape. `frame_native` is a class
         attribute on the underlying module (True for `FrameTransformer`,
         False for the token variants); we read it AFTER the compile
         unwrap and size the representative example accordingly. The
         scripted artifact takes the same input shape that `evaluate()`
         and `rollout_frames()` already feed the eager model.

      5. Non-fatal training state preservation. Scripting toggles
         `model.eval()` and can move tensors; we restore `train()` on the
         underlying module before returning so the training loop is
         undisturbed.

      6. Roundtrip verification. We reload the just-written file with
         `torch.jit.load` and run one forward on a CPU-side synthetic
         input, so a broken scripted save is caught HERE, not on the H200
         evaluation box three hours from now. A failed roundtrip is
         logged loudly in yellow but does not abort training (the plain
         state-dict `.pt` is authoritative).

    Returns a small dict describing what happened (method, error strings,
    verification status) for callers that want to log/aggregate this.
    """
    inner = getattr(model, "_orig_mod", model)
    if device is None:
        try:
            device = next(inner.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    # Remember the eager module's original device BEFORE any scripting /
    # tracing happens. `torch.jit.trace` shares parameter storage with the
    # underlying eager module (unlike `torch.jit.script`, which copies), so
    # a later `scripted.to("cpu")` on a traced artifact silently migrates
    # the LIVE training model to CPU. The next optimizer step then dies
    # with `Expected all tensors to be on the same device, but got mat1 is
    # on cuda:0, different from other tensors on cpu`. We restore the
    # eager module to its original device after saving (whether we went
    # through script or trace) to close that leak. See the "SCRIPTED MODEL
    # SAVES" section of the module docstring for the full story.
    try:
        orig_device = next(inner.parameters()).device
    except StopIteration:
        orig_device = torch.device("cpu")

    # (3) buffer sanity -- must be REAL buffers so torch.jit picks them up.
    buffer_names = {n for n, _ in inner.named_buffers()}
    for req in ("feat_mean", "feat_std"):
        if req not in buffer_names:
            raise RuntimeError(
                f"[scripted] refusing to save: '{req}' is not a registered "
                f"buffer on {type(inner).__name__}; TorchScript would drop "
                "it and eval would run against an uninitialised normaliser.")

    # (4) shape the representative example for the arm's tokenization.
    frame_native = bool(getattr(inner, "frame_native", False))
    if frame_native:
        seq_len = int(cfg.NUM_TIME)
        width = int(cfg.NUM_X * cfg.LATENT_DIM + FRAME_META_COLS)
    else:
        seq_len = int(cfg.SEQ_LEN)
        width = int(cfg.INPUT_DIM)

    # (5) freeze training-state semantics for the caller.
    was_training = inner.training
    inner.eval()

    result = {"path": script_path, "method": None,
              "script_error": None, "trace_error": None,
              "roundtrip_ok": False}
    scripted = None
    # torch.jit.{script,trace,save,load} is a deprecated API across torch
    # versions generally -- confirmed empirically on TWO different
    # Python/torch combinations, each wording and categorizing it
    # differently (worth recording exactly, since the first fix here only
    # covered the first one and silently missed the second on a real H200
    # run -- see OVERVIEW.md):
    #   - Python 3.14.7 / torch 2.12.0.dev20260312 (this Mac): DeprecationWarning,
    #     "`torch.jit.X` is not supported in Python 3.14+ and may break.
    #     Please switch to torch.compile or torch.export."
    #   - Python 3.12 / torch 2.14.0+cu130 (H200 box): FutureWarning,
    #     "`torch.jit.X` is deprecated. Please switch to `torch.compile`
    #     or `torch.export`."
    # Both are the same underlying deprecation notice with different
    # wording AND different categories -- filtering on one specific
    # (category, message) pair misses the other entirely, which is
    # exactly what happened. The filter below matches on the message
    # alone (torch.jit.<name> + one of the two known phrasings) under the
    # base `Warning` class, so it catches either category without needing
    # to enumerate every wording torch has used or might use next. Also
    # filtered: a TracerWarning from tracing any data-shape-derived Python
    # control flow (unavoidable in general, since trace's whole model is
    # "record one concrete execution"), and dozens of repeated "`.grad`
    # attribute of a Tensor that is not a leaf Tensor" UserWarnings from
    # trace's own internal parameter handling -- NOT from any `.to()` call
    # in this function (verified: still fires with every `.to()` call in
    # this function guarded/removed). All are noise from a deprecated API,
    # not actionable signal, and were flooding multi-hour training logs on
    # every periodic scripted-checkpoint write. Scoped to just this block
    # so a genuinely new/unexpected warning elsewhere in the program is
    # never silently swallowed.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=Warning,
            message=r"^`torch\.jit\.\w+` (is not supported in Python 3\.\d+\+"
                    r"|is deprecated\.).*")
        warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
        warnings.filterwarnings(
            "ignore", category=UserWarning,
            message=r".*\.grad attribute of a Tensor that is not a leaf Tensor.*")
        try:
            try:
                scripted = torch.jit.script(inner)
                result["method"] = "script"
            except Exception as e:
                result["script_error"] = f"{type(e).__name__}: {e}"
                # (2) trace fallback on a representative synthetic input.
                ex = torch.zeros(1, seq_len, width, device=device)
                try:
                    scripted = torch.jit.trace(
                        inner, ex, strict=False, check_trace=False)
                    result["method"] = "trace"
                except Exception as e2:
                    result["trace_error"] = f"{type(e2).__name__}: {e2}"
                    log(_c(
                        f"  [scripted] BOTH script and trace failed for "
                        f"{type(inner).__name__}: script={result['script_error']}; "
                        f"trace={result['trace_error']}. Skipping "
                        f"{os.path.basename(script_path)}.", "red"))
                    return result

            # Convert to CPU before saving so the artifact is portable to a
            # host without a CUDA / MPS device.
            #
            # CRITICAL: `torch.jit.trace` returns a ScriptModule that shares
            # parameter/buffer STORAGE with `inner`. An in-place `.to("cpu")`
            # on such a traced object migrates the eager training model to
            # CPU as a side effect, which then explodes on the next
            # `optimizer.step()` with an addmm device-mismatch. `torch.jit.script`
            # already deep-copies params into a new ScriptModule, so its
            # `.to("cpu")` is independent of `inner`. To keep both branches
            # safe uniformly, we deep-copy the ScriptModule BEFORE moving --
            # cheap on the tiny module sizes we save (~19 MB) and eliminates
            # the storage-sharing footgun entirely. The `finally` block below
            # also unconditionally restores `inner` to `orig_device` as a
            # belt-and-suspenders guard against any future scripting mode
            # (e.g. `torch.jit.freeze`) that might reintroduce the aliasing.
            try:
                scripted_cpu = copy.deepcopy(scripted).to("cpu")
            except Exception:
                # deepcopy of a ScriptModule can fail on some torch versions;
                # if it does, save whichever object we have and rely on the
                # `finally` device-restore below to keep `inner` correct.
                try:
                    scripted_cpu = scripted.to("cpu")
                except Exception:
                    scripted_cpu = scripted

            tmp = script_path + ".tmp"
            torch.jit.save(scripted_cpu, tmp)
            os.replace(tmp, script_path)   # atomic
            _log_write(script_path, log=log, kind=f"scripted:{result['method']}")

            # (6) roundtrip: reload + one forward on CPU synthetic data.
            try:
                reloaded = torch.jit.load(script_path, map_location="cpu")
                with torch.no_grad():
                    ex_cpu = torch.zeros(1, seq_len, width)
                    _ = reloaded(ex_cpu)
                result["roundtrip_ok"] = True
            except Exception as e:
                log(_c(
                    f"  [scripted] WARNING: roundtrip check FAILED for "
                    f"{os.path.basename(script_path)} "
                    f"({type(e).__name__}: {e}); state-dict `.pt` is still "
                    f"authoritative.", "yellow"))
        finally:
            # Belt-and-suspenders: restore `inner` to the device it was on
            # when we entered, in case some path above (e.g. a future
            # torch.jit.freeze fallback, or a deepcopy that silently
            # didn't) still migrated its parameters.
            #
            # IMPORTANT: only call `.to()` when the device ACTUALLY differs.
            # `nn.Module.to()` unconditionally runs `_apply(...)`, which in
            # recent PyTorch iterates every parameter and evaluates
            # `param_grad = param.grad` (torch/nn/modules/module.py:~974).
            # On a `torch.compile`-wrapped model whose parameters are
            # exposed via a proxy, that grad access trips the "The .grad
            # attribute of a Tensor that is not a leaf Tensor is being
            # accessed" UserWarning even though nothing here needs to move.
            # Gating the call on a real device change avoids the spurious
            # warning without weakening the safety net: if `inner` ever
            # ends up on the wrong device, we still move it back. (Also
            # covered by this function's warnings.catch_warnings() scope
            # above in the genuine-move case, where the warning is noise
            # from torch.jit internals rather than actionable signal.)
            try:
                current_device = next(inner.parameters()).device
            except StopIteration:
                current_device = orig_device
            if current_device != orig_device:
                try:
                    inner.to(orig_device)
                except Exception:
                    pass
            if was_training:
                inner.train()

    return result


def average_state_dicts(state_dicts):
    """Uniform "model soup" average of N state dicts (Wortsman et al.,
    "Model Soups" -- OVERVIEW.md v8.1 strategy #1): elementwise mean of
    every floating-point tensor, across checkpoints that share IDENTICAL
    keys and shapes.

    Raises `ValueError` on any key or shape mismatch rather than silently
    skipping or broadcasting -- averaging is only meaningful across
    genuinely identical architectures (same TOKENIZATION/VARIANT/EMBED_
    SIZE/N_LAYERS/N_HEADS/AUX_HEAD_FRAMES), and a would-be caller
    souping e.g. a plain arm with `q2_sophia_auxhead` (extra `aux_head.*`
    keys) needs a loud error, not a model quietly missing half its
    ingredients' contribution.

    Integer/bool buffers (e.g. `frame_ids`) are copied from the FIRST
    state_dict unchanged -- nothing to average for those, same convention
    `q1_sophia_ema`'s own EMA update already uses.
    """
    if not state_dicts:
        raise ValueError("average_state_dicts() needs at least one state_dict")
    keys = set(state_dicts[0].keys())
    for i, sd in enumerate(state_dicts[1:], start=1):
        if set(sd.keys()) != keys:
            raise ValueError(
                f"state_dict #{i} has different keys than #0 -- not the "
                f"same architecture, cannot be souped together. "
                f"only-in-#0: {keys - set(sd.keys())}, "
                f"only-in-#{i}: {set(sd.keys()) - keys}")
    out = {}
    for k in keys:
        tensors = [sd[k] for sd in state_dicts]
        shapes = {tuple(t.shape) for t in tensors}
        if len(shapes) != 1:
            raise ValueError(
                f"key {k!r} has mismatched shapes across checkpoints: {shapes}")
        if tensors[0].is_floating_point():
            out[k] = torch.stack([t.float() for t in tensors], dim=0).mean(dim=0).to(tensors[0].dtype)
        else:
            out[k] = tensors[0].clone()
    return out


def save_checkpoint(path, model, optimizer, step, extra, scheduler=None,
                    save_scripted=None, cfg=Config, log=print, tel=None,
                    ema_model=None, weights_from_ema=False):
    """Write a state-dict checkpoint (atomically) and, if enabled, a
    TorchScript companion at `<path without .pt>_scripted.pt`. If `tel` (a
    `_Telemetry` instance) is given, ALSO attempts to upload both files to
    wandb as a versioned Artifact once the local writes succeed.

    Every completed on-disk write is rainbow-logged with the FULL absolute
    path via `_log_write` so an operator scrolling through a long log can
    always answer 'where did that best-rollout artifact go?' without
    re-deriving `Config.CHECKPOINT_DIR`.

    `save_scripted` overrides `Config.SAVE_SCRIPTED_MODELS` for callers that
    want to force the behaviour one way or the other (e.g. the unit test);
    default None means 'obey the config flag'.

    The wandb upload is purely additive and best-effort: the local `.pt`
    (written above, unconditionally) is always the authoritative artifact.
    `tel.log_artifact` never raises and never blocks on the actual network
    transfer (wandb queues it), so passing `tel=None` (the default) or
    having wandb disabled/unreachable changes nothing about this
    function's local-disk behavior.

    `wandb_run_id` (v6.0) is stamped into the payload whenever `tel` has a
    live run, so a FUTURE resume from THIS file can demand
    (`resume="must"`) the exact same wandb run instead of reusing a static
    `f"r{SWEEP_ROUND}_{ARM}"` id with `resume="allow"` -- the combination
    that let an unrelated cold-started process silently append into a
    previous attempt's history (OVERVIEW.md v6.0).

    `weights_from_ema` (docs/CHANGES_2026-11-05.md, fix 2): set by callers
    whose save decision was made on the EMA model's metrics (`_rollout_best`,
    `_best` when EMA_DECAY>0). Then `model_state_dict` -- the key warm-start,
    eval tools and the scripted twin use -- holds the EMA weights that
    actually earned the number, and the live weights move to
    `raw_model_state_dict`. Previously the live weights were saved under the
    EMA's score: in the 2026-11-05 run the step-250 `_rollout_best.pt` was
    labelled +46.95% (EMA) but contained weights that scored +1.80% (raw).
    `_latest.pt` keeps live weights in `model_state_dict` (resume needs
    them) plus `ema_state_dict`.
    """
    use_ema = bool(weights_from_ema) and ema_model is not None
    live_sd = model.state_dict()
    payload = {
        'step': step,
        'epoch': step,          # back-compat: the leaderboard test reads 'epoch'
        'model_state_dict': ema_model.state_dict() if use_ema else live_sd,
        'weights_source': 'ema' if use_ema else 'live',
        'optimizer_state_dict': optimizer.state_dict() if optimizer is not None else None,
        'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
        'config': config_dict(),
        'velocity_metric_units': 'm/s',
        'centroid_loss_units': 'ae_normalized',
    }
    if tel is not None and getattr(tel, "run", None) is not None:
        try:
            payload['wandb_run_id'] = tel.run.id
        except Exception:
            pass
    # q1_sophia_ema (OVERVIEW.md v7.18): persist the EMA shadow weights
    # alongside the live ones, purely for inspectability/future resume --
    # every other caller passes nothing here, so `ema_state_dict` simply
    # doesn't exist in their checkpoints, unchanged from before this field
    # was added.
    if use_ema:
        payload['raw_model_state_dict'] = live_sd
    elif ema_model is not None:
        payload['ema_state_dict'] = ema_model.state_dict()
    payload.update(extra)
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)       # atomic: a killed run never leaves a half file
    _log_write(path, log=log, kind="state_dict")

    script_path = None
    do_scripted = (bool(cfg.SAVE_SCRIPTED_MODELS)
                   if save_scripted is None else bool(save_scripted))
    if do_scripted:
        script_path = path[:-3] + "_scripted.pt" if path.endswith(".pt") \
            else path + "_scripted.pt"
        try:
            save_scripted_model(script_path, ema_model if use_ema else model,
                                cfg=cfg, log=log)
        except Exception as e:
            log(_c(
                f"  [scripted] save failed for {os.path.basename(script_path)}"
                f" ({type(e).__name__}: {e}); state-dict `.pt` was still "
                f"written and is authoritative.", "yellow"))
            script_path = None   # don't try to upload a file that doesn't exist

    if tel is not None:
        artifact_name = os.path.splitext(os.path.basename(path))[0]
        meta = {"step": step, **{k: v for k, v in extra.items()
                                 if isinstance(v, (int, float, str, bool))}}
        tel.log_artifact(artifact_name, [path, script_path], metadata=meta, log=log)


# --------------------------------------------------------------------------- #
# Warm-start (v2.0)
# --------------------------------------------------------------------------- #
# Default checkpoint fed to `--warm-start`: the v1.0 rollout-best winner from
# tests/reports/r1_a3b_delta_ar_deep_dive.md (4.78 M-param, epoch 2400,
# causal OK). NOT `_best.pt` -- the deep dive nominated `_rollout_best.pt`.
#
# Lives under CHECKPOINT_DIR/old/ (the v1.0-frozen-checkpoints bucket from
# this session's saved_models/ reorganisation), NOT CHECKPOINT_DIR itself --
# found the hard way when a default-warm-start launch of h11_ridge_distill
# failed with "checkpoint not found" against the OLD (pre-reorganisation)
# path. Fixed here rather than moving the file back: `old/` is where every
# other v1.0 artifact already lives, so this should point there too.
DEFAULT_WARM_START_CKPT = os.path.join(
    Config.CHECKPOINT_DIR, "old", "r1_a3b_delta_ar_rollout_best.pt")

# Keys whose absence is EXPECTED when warm-starting a v1.0 (NUM_TIME=40)
# checkpoint into a v2.0 (NUM_TIME=80) model, and why:
#   time_embeddings.weight  learned positional embedding of shape
#                           (NUM_TIME, EMBED_SIZE): 40->80, length-dependent.
#                           Cannot be transferred; will be freshly initialised
#                           by the 80-frame model and re-learned during
#                           warm-started training.
# Additionally we honour BENIGN_MISSING_KEYS from tests/test_model_vs_baseline.py
# (causal_mask/feat_mean/feat_std) for the same reasons the leaderboard test
# tolerates them: legacy no-op buffers or normalisation stats that the trainer
# repopulates before the first optimiser step (see `set_feature_stats` above).
#
# `ridge_A` (OVERVIEW.md v6.1/v6.3) is ALSO benign-missing: any v1.0/pre-v6.1
# checkpoint predates the ridge-anchor mechanism entirely, so it simply never
# had this buffer -- the freshly-constructed model's own __init__ already
# registers the correct buffer (a real fitted matrix for DELTA_ANCHOR='ridge',
# or model_variants.py's 1x1 placeholder otherwise) before warm-start ever
# runs, so there is nothing to "transfer" here regardless. Found the hard way
# warm-starting h11_ridge_distill (DELTA_ANCHOR='ridge') from the v1.0
# checkpoint above -- hard-failed on "missing key: ridge_A" before this fix.
WARM_START_LENGTH_DEPENDENT_KEYS = frozenset({"time_embeddings.weight"})
WARM_START_BENIGN_MISSING_KEYS = frozenset({"causal_mask", "feat_mean", "feat_std", "ridge_A"})


def _wsc(text, color):
    """Console-colouring helper local to the warm-start log.

    Honours NO_COLOR (and its de-facto pair PFD_NO_COLOR, already respected
    by persistence_formal_documentation.py) plus non-tty stdout, so piping
    the trainer to a file never emits stray ANSI. Kept intentionally tiny
    and local so this step does not depend on the shared _ANSI helpers that
    live in persistence_formal_documentation.py -- those move into the
    shared module in Step 4.
    """
    if (os.environ.get("NO_COLOR") or os.environ.get("PFD_NO_COLOR")
            or not sys.stdout.isatty()):
        return text
    codes = {"green": "\033[32m", "red": "\033[31m", "yellow": "\033[33m",
             "cyan": "\033[36m", "bold": "\033[1m", "dim": "\033[2m"}
    return f"{codes.get(color, '')}{text}\033[0m"


def convert_head_to_normalized(state_dict, model, log=print):
    """Rewrite a RAW-output checkpoint's `output_head` in place so it computes
    the identical function inside an `OUTPUT_NORMALIZED=True` model
    (docs/CHANGES_2026-11-05.md, fix 7).

    Raw head:        y = W h + b                      (+ anchor if PREDICT_DELTA)
    Normalised head: y = (W' h + b') * s + m          (m omitted under PREDICT_DELTA)
    => W' = W / s[:, None],  b' = (b - m) / s   (b' = b / s under PREDICT_DELTA)

    `s`, `m` = the first `out_width` entries of the checkpoint's own
    feat_std / feat_mean (falling back to the model's buffers if the
    checkpoint has none). Works on prefixed (`_orig_mod.`) and plain keys.
    Returns True if a head was converted.
    """
    wkey = next((k for k in state_dict if k.endswith("output_head.weight")), None)
    if wkey is None:
        return False
    prefix = wkey[:-len("output_head.weight")]
    inner = getattr(model, "_orig_mod", model)
    W = state_dict[wkey]
    width = W.shape[0]
    fs = state_dict.get(prefix + "feat_std", inner.feat_std)
    fm = state_dict.get(prefix + "feat_mean", inner.feat_mean)
    s = fs[:width].to(W.device, W.dtype)
    m = fm[:width].to(W.device, W.dtype)
    state_dict[wkey] = W / s[:, None]
    bkey = prefix + "output_head.bias"
    if bkey in state_dict and state_dict[bkey] is not None:
        shift = torch.zeros_like(m) if getattr(inner, "predict_delta", False) else m
        state_dict[bkey] = (state_dict[bkey] - shift) / s
    log(_wsc("[output-head] converted a raw-output checkpoint head to the "
             "standardised parameterisation (OUTPUT_NORMALIZED=True) -- "
             "exact, same function", "cyan"))
    return True


def load_warm_start(model, ckpt_path, device, log=print,
                     extra_benign_missing=frozenset()):
    """Warm-start `model` from a v1.0 checkpoint under the v2.0 (NUM_TIME=80)
    shape.

    Semantics:
      * Only length-dependent tensors listed in
        `WARM_START_LENGTH_DEPENDENT_KEYS` may be dropped due to shape
        mismatch; everything else must transfer verbatim.
      * `load_state_dict(..., strict=False)` is used, but `strict=False` is
        NOT relied upon as a silent shape-mismatch shield: shape-mismatched
        keys are sanitised out of the state_dict BEFORE the load call, and
        any mismatch outside the allowlist is a hard failure.
      * `unexpected_keys` is always a hard failure (an unexpected key means
        the checkpoint and the current model disagree about architecture,
        which no amount of warm-start will fix).
      * Transferred vs. reinitialised parameter counts are logged in colour.

    `extra_benign_missing` (OVERVIEW.md v7.18): additional key names allowed
    to be MISSING from the checkpoint entirely (as opposed to present with a
    mismatched shape, which is `WARM_START_LENGTH_DEPENDENT_KEYS`'s job) --
    e.g. `q2_sophia_auxhead`'s `aux_head.weight`/`aux_head.bias`, genuinely
    NEW parameters that don't exist in an older checkpoint at all. Empty by
    default, so every existing caller's strictness is unchanged.

    Returns a dict summarising what happened, for W&B / audit logging.
    """
    if not os.path.exists(ckpt_path):
        raise SystemExit(
            f"[warm-start] checkpoint not found: {ckpt_path}. Pass "
            "--warm-start PATH or --no-warm-start.")

    # Rainbow-log the starting-point checkpoint the same way `_log_write`
    # rainbow-logs a completed on-disk write, so "we're STARTING from THIS
    # file" is as visually unmissable in scrollback as "we JUST WROTE that
    # file". Absolute path so remote logs are unambiguous.
    try:
        abs_ckpt = os.path.abspath(ckpt_path)
    except Exception:
        abs_ckpt = str(ckpt_path)
    log(_rainbow(f"[start-from:warm-start] {abs_ckpt}"))
    log(_wsc(f"[warm-start] loading v1.0 winner: {ckpt_path}", "cyan"))
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(ck, dict) and "model_state_dict" in ck:
        state_dict = ck["model_state_dict"]
        ck_meta = {k: ck.get(k) for k in ("step", "epoch", "val_l2",
                                          "train_l2", "rollout_mse")}
    elif isinstance(ck, dict) and "state_dict" in ck:
        state_dict = ck["state_dict"]
        ck_meta = {}
    else:
        state_dict = ck
        ck_meta = {}

    # Strip a leading `_orig_mod.` prefix -- the exact same unwrap this
    # file already applies before SCRIPTING a model (`getattr(model,
    # "_orig_mod", model)`, see save_scripted_model()/moe_aux_loss()),
    # just never applied on the WARM-START read path. A checkpoint saved
    # while wrapped in `torch.compile()` has every key prefixed this way
    # in its raw `state_dict()`; without stripping it here, EVERY key
    # mismatches the current (unwrapped) model and this function's own
    # architecture-drift guard below hard-`SystemExit`s on what looks
    # like total drift but is actually just the compile wrapper's naming
    # convention. Confirmed happening for real: warm-starting from
    # `r2_h11_ridge_distill_rollout_best.pt` (saved under torch.compile)
    # crashed here with ~80 "unexpected keys", one per real parameter.
    state_dict = {
        (k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
        for k, v in state_dict.items()
    }
    ck_cfg = ck.get("config") if isinstance(ck, dict) else None
    if (getattr(getattr(model, "_orig_mod", model), "output_normalized", False)
            and not (ck_cfg or {}).get("OUTPUT_NORMALIZED", False)):
        convert_head_to_normalized(state_dict, model, log=log)
    if isinstance(ck, dict) and ck.get("weights_source"):
        log(_wsc(f"[warm-start] checkpoint weights_source={ck['weights_source']}", "dim"))

    model_sd = model.state_dict()

    # Sanitise: drop keys whose shape does not match the target model's
    # parameter shape. Every dropped key must be in the allowlist, else fail.
    dropped_shape_mismatch = {}
    filtered = {}
    for k, v in state_dict.items():
        if k in model_sd and hasattr(v, "shape"):
            if tuple(v.shape) != tuple(model_sd[k].shape):
                dropped_shape_mismatch[k] = (tuple(v.shape),
                                             tuple(model_sd[k].shape))
                continue
        filtered[k] = v

    bad_shape = [k for k in dropped_shape_mismatch
                 if k not in WARM_START_LENGTH_DEPENDENT_KEYS]
    if bad_shape:
        detail = "\n  ".join(
            f"{k}: ckpt{dropped_shape_mismatch[k][0]} vs model{dropped_shape_mismatch[k][1]}"
            for k in bad_shape)
        raise SystemExit(
            f"[warm-start] REFUSING to load: shape mismatch outside the "
            f"length-dependent allowlist:\n  {detail}\n"
            f"Allowlist: {sorted(WARM_START_LENGTH_DEPENDENT_KEYS)}")

    incompatible = model.load_state_dict(filtered, strict=False)
    unexpected = list(incompatible.unexpected_keys)
    if unexpected:
        raise SystemExit(
            f"[warm-start] REFUSING to load: unexpected keys in checkpoint "
            f"(architecture drift):\n  {unexpected}")

    # `missing_keys` after load = (target params never present in the
    # sanitised state_dict). Allowed = union(dropped-by-shape, BENIGN).
    allowed_missing = (set(dropped_shape_mismatch)
                       | WARM_START_BENIGN_MISSING_KEYS
                       | set(extra_benign_missing))
    bad_missing = [k for k in incompatible.missing_keys
                   if k not in allowed_missing]
    if bad_missing:
        raise SystemExit(
            f"[warm-start] REFUSING to load: missing keys not in allowlist:\n"
            f"  {bad_missing}\n"
            f"Allowed length-dependent: {sorted(WARM_START_LENGTH_DEPENDENT_KEYS)}\n"
            f"Allowed benign:           {sorted(WARM_START_BENIGN_MISSING_KEYS)}")

    # Parameter-count audit. `transferred` counts only rows/columns that
    # actually landed in the model (i.e. every tensor in `filtered` that
    # names a target parameter, not a buffer with no `.numel()` in
    # model_sd -- but state_dict includes both, so we sum over model_sd
    # keys that were populated).
    populated = [k for k in filtered if k in model_sd]
    n_transferred = sum(int(model_sd[k].numel()) for k in populated)
    reinit_keys = [k for k in model_sd if k not in filtered]
    n_reinit = sum(int(model_sd[k].numel()) for k in reinit_keys)
    n_total = sum(int(v.numel()) for v in model_sd.values())
    pct_transferred = 100.0 * n_transferred / max(1, n_total)

    log(_wsc(
        f"[warm-start] transferred {n_transferred/1e6:.2f} M "
        f"({pct_transferred:.2f}% of {n_total/1e6:.2f} M) "
        f"across {len(populated)} tensors", "green"))
    if reinit_keys:
        log(_wsc(
            f"[warm-start] reinitialised {n_reinit/1e6:.4f} M across "
            f"{len(reinit_keys)} tensors: {reinit_keys}", "yellow"))
    if dropped_shape_mismatch:
        for k, (ck_shape, m_shape) in dropped_shape_mismatch.items():
            log(_wsc(
                f"[warm-start]   dropped length-dependent {k}: "
                f"ckpt{ck_shape} -> model{m_shape} (allowlisted; will be "
                f"reinit-and-learned at NUM_TIME={Config.NUM_TIME})",
                "yellow"))
    if ck_meta:
        meta_str = "  ".join(f"{k}={v}" for k, v in ck_meta.items()
                             if v is not None)
        if meta_str:
            log(_wsc(f"[warm-start] source ckpt meta: {meta_str}", "dim"))

    return {
        "warm_start_path": ckpt_path,
        "transferred_params": n_transferred,
        "reinit_params": n_reinit,
        "total_params": n_total,
        "pct_transferred": pct_transferred,
        "dropped_length_dependent": sorted(dropped_shape_mismatch),
        "reinit_keys": reinit_keys,
        "ckpt_meta": {k: v for k, v in ck_meta.items() if v is not None},
    }


def load_resume_checkpoint(model, optimizer, scheduler, latest_path, device,
                           fresh, best, log=print):
    """If `latest_path` exists (and `fresh` is not set), load it into
    `model`/`optimizer`/`scheduler` and pick up training where it left
    off. This is THE mechanism that guarantees any future training run
    picks up an existing checkpoint from `Config.CHECKPOINT_DIR`
    (`saved_models/`) rather than silently starting over -- extracted
    out of `train()` itself (previously inlined) specifically so it has
    a permanent unit test (`tests/test_checkpoint_resume.py`) instead of
    only ever being exercised by a real multi-hour run.

    Mirrors `load_warm_start()`'s shape-sanitisation approach (drop only
    allowlisted length-dependent tensors, hard-fail on anything else),
    plus cross-version detection, scheduler-state restoration, and the
    `wandb_run_id` capture that OVERVIEW.md v6.0 added after the
    two-processes-one-wandb-run incident (section 30.1) -- see that
    section for why a resume's wandb id must come from the checkpoint
    itself, not be re-derived from the arm name.

    Returns `(step, best, did_resume, cross_version, resumed_wandb_run_id)`.
    When `latest_path` doesn't exist, or `fresh` is set, or loading
    fails for any reason: `(0 if not already past that, best unchanged,
    False, False, None)` -- i.e. training proceeds exactly as if no
    checkpoint existed, matching `train()`'s pre-extraction behavior.
    """
    step = 0
    did_resume = False
    cross_version = False
    resumed_wandb_run_id = None

    if not os.path.exists(latest_path) or fresh:
        return step, best, did_resume, cross_version, resumed_wandb_run_id

    try:
        ck = torch.load(latest_path, map_location=device, weights_only=False)
        raw_sd = ck['model_state_dict']
        # A `_latest.pt` written before OUTPUT_NORMALIZED existed has a raw-
        # output head: convert it exactly, and don't reuse its optimizer
        # moments (they were accumulated at the old parameter scale).
        head_converted = False
        if (getattr(getattr(model, "_orig_mod", model), "output_normalized", False)
                and not ck.get('config', {}).get('OUTPUT_NORMALIZED', False)):
            raw_sd = dict(raw_sd)
            head_converted = convert_head_to_normalized(raw_sd, model, log=log)
        # Sanitize length-dependent tensors just like load_warm_start:
        # a `latest.pt` produced by a v1.0 (NUM_TIME=40) run has
        # `time_embeddings.weight` of shape (40, 256), which cannot be
        # copied into the v2.0 (NUM_TIME=80) model's (80, 256) parameter.
        # `strict=False` alone does NOT skip shape-mismatched present
        # keys -- it still raises. So we drop them explicitly and let
        # them stay at their freshly-initialised (or warm-started) values.
        model_sd = model.state_dict()
        dropped = {}
        filtered = {}
        for k, v in raw_sd.items():
            if k in model_sd and hasattr(v, "shape") and tuple(v.shape) != tuple(model_sd[k].shape):
                dropped[k] = (tuple(v.shape), tuple(model_sd[k].shape))
                continue
            filtered[k] = v
        bad = [k for k in dropped if k not in WARM_START_LENGTH_DEPENDENT_KEYS]
        if bad:
            detail = ", ".join(
                f"{k}: ckpt{dropped[k][0]} vs model{dropped[k][1]}" for k in bad)
            raise RuntimeError(
                f"resume shape mismatch outside length-dependent allowlist: {detail}")
        missing, unexpected = model.load_state_dict(filtered, strict=False)
        # Cross-version detection: if length-dependent tensors had to be
        # dropped, this is not a real resume -- it is a warm-start out of
        # a v1.0 (NUM_TIME=40) checkpoint that just happens to be sitting
        # in the v2.0 saved_models/ directory. In that case:
        #   * the step counter from v1.0 is meaningless for v2.0 (v1.0
        #     ran to MAX_STEPS=6000; keeping step=6000 makes the
        #     `while step < MAX_STEPS:` loop exit immediately without
        #     training a single step at NUM_TIME=80 -- observed regression);
        #   * the optimizer's per-parameter moment tensors are stale for
        #     any reinitialised parameter;
        #   * the scheduler's `last_epoch` should start at 0 so the v2.0
        #     run gets its full warmup+cosine schedule, not the v1.0
        #     annealed tail;
        #   * `best` metrics from v1.0 (at NUM_TIME=40, VAL_ROLLOUT_STEPS=728)
        #     are not comparable to v2.0 (VAL_ROLLOUT_STEPS=1768).
        # So we reset step/best/scheduler to fresh in that branch. Same
        # optimizer/scheduler skip still applies for the regular
        # (no-dropped) resume path.
        cross_version = bool(dropped)
        # Branch P (OVERVIEW.md v7.9): AdamW/Lion/Sophia keep incompatible
        # per-parameter state (Lion's exp-avg-only vs. AdamW's exp_avg +
        # exp_avg_sq vs. Sophia's exp_avg + hessian) -- loading one
        # optimizer's state_dict into another crashes on a key mismatch,
        # not a silent no-op. A checkpoint's own 'config' blob already
        # records Config.OPTIMIZER at save time (config_dict() dumps every
        # Config field generically, no special-casing needed) -- compare
        # it against the CURRENT run's optimizer before ever attempting
        # load_state_dict, same "skip with a clear log line" pattern as
        # the cross_version branch below (which this piggybacks on: model
        # weights are still perfectly good to warm-start from either way,
        # only the optimizer's own internal buffers are incompatible).
        ckpt_optimizer = str(ck.get('config', {}).get('OPTIMIZER', 'adamw')).lower()
        optimizer_mismatch = (ckpt_optimizer != str(Config.OPTIMIZER).lower()
                              or head_converted)
        if ck.get('optimizer_state_dict') and not cross_version and not optimizer_mismatch:
            optimizer.load_state_dict(ck['optimizer_state_dict'])
        elif ck.get('optimizer_state_dict') and cross_version:
            log(f"  [resume] skipping optimizer state: length-dependent "
                f"tensors were reinitialised ({sorted(dropped)})")
        elif ck.get('optimizer_state_dict') and optimizer_mismatch:
            log(f"  [resume] skipping optimizer state: checkpoint was saved "
                f"under OPTIMIZER={ckpt_optimizer!r}, this run uses "
                f"{str(Config.OPTIMIZER).lower()!r} -- incompatible "
                f"per-parameter state, starting the optimizer fresh "
                f"(model weights are unaffected).")
        if cross_version:
            log(f"  [resume] cross-version detected (v1.0 -> v2.0): "
                f"resetting step=0 and best/* -- v1.0 metrics at "
                f"NUM_TIME=40 are not comparable to v2.0 at NUM_TIME=80. "
                f"Effectively a warm-start from {latest_path}.")
            step = 0
        else:
            step = int(ck.get('step', 0))
        # Restore scheduler state directly instead of replaying
        # scheduler.step() `step` times: the replay path called
        # scheduler.step() before any optimizer.step() had run in this
        # process, which is exactly the pattern PyTorch warns about
        # ("Detected call of `lr_scheduler.step()` before
        # `optimizer.step()`") and which also silently skips the first
        # scheduled LR value. If the checkpoint carries a scheduler
        # state_dict (v2.0.2+), load it verbatim; else fall back to
        # setting `last_epoch` and rebuilding the LR without calling
        # `.step()` (see PyTorch docs: setting last_epoch and calling
        # get_last_lr is the supported resume-without-warning path).
        sched_sd = ck.get('scheduler_state_dict')
        if sched_sd is not None and not cross_version:
            try:
                scheduler.load_state_dict(sched_sd)
            except Exception as e:
                log(f"  [resume] scheduler.load_state_dict failed "
                    f"({type(e).__name__}: {e}); reconstructing from step")
                sched_sd = None
        elif cross_version:
            # Leave the scheduler at last_epoch=-1 so v2.0 gets its full
            # warmup+cosine schedule; no `.step()` is called pre-optimizer.
            sched_sd = "cross_version_reset"
        if sched_sd is None and step > 0:
            # Reconstruct scheduler position without triggering the
            # step-before-optimizer warning. LambdaLR reads last_epoch
            # and applies the lr_lambda(last_epoch) on the next .step().
            scheduler.last_epoch = step - 1
            for group, base_lr in zip(optimizer.param_groups,
                                      scheduler.base_lrs):
                group['lr'] = base_lr * scheduler.lr_lambdas[0](step - 1)
            scheduler._last_lr = [g['lr'] for g in optimizer.param_groups]
        if not cross_version:
            saved_best = dict(ck.get('best', {}))
            if ck.get('velocity_metric_units') is None:
                # Old LFM-updated metrics omitted FloatConverter.unconvert().
                # Losses remain normalized; only rollout MSE values change.
                for key in ('rollout_mse', 'promoted_rollout_mse'):
                    if key in saved_best:
                        saved_best[key] *= VELOCITY_RANGE_MPS ** 2
                if ck.get('config', {}).get('PROMOTE_METRIC') == 'rollout_mse':
                    if 'promoted_score' in saved_best:
                        saved_best['promoted_score'] *= VELOCITY_RANGE_MPS ** 2
                log("  [resume] converted legacy rollout MSE best values to "
                    "(m/s)^2; training losses and percentage scores unchanged")
            best.update(saved_best)
            # Only a genuine same-shape resume inherits the previous
            # wandb run id -- a cross-version warm-start-in-disguise is
            # a different logical run and must NOT write into the old
            # run's history (see the wandb-id decision below).
            resumed_wandb_run_id = ck.get('wandb_run_id')
        did_resume = True
        # Rainbow-log the resume-from checkpoint the same way
        # `_log_write` rainbow-logs a completed write and
        # `load_warm_start` rainbow-logs its start-from checkpoint,
        # so operators can visually pinpoint "we RESUMED from this
        # exact file at step N" in a long scrollback.
        try:
            abs_resume = os.path.abspath(latest_path)
        except Exception:
            abs_resume = str(latest_path)
        log(_rainbow(f"[start-from:resume] {abs_resume} @ step {step}"))
        log(f"  [resume] {latest_path} at step {step} "
            f"(missing={len(missing)}, unexpected={len(unexpected)}, "
            f"dropped_length_dependent={sorted(dropped)})")
    except Exception as e:
        log(f"  [resume] failed ({type(e).__name__}: {e}); starting fresh")
        step = 0
        did_resume = False
        cross_version = False
        resumed_wandb_run_id = None

    return step, best, did_resume, cross_version, resumed_wandb_run_id


# --------------------------------------------------------------------------- #
# Ridge/linear map, lazily loaded for the per-epoch report's third column
# --------------------------------------------------------------------------- #
_RIDGE_MAP_CACHE: dict = {}
_RIDGE_MAP_WARNED: set = set()


def _load_ridge_map_for_report(cfg, device, log=print):
    """Lazily load and cache the fitted ridge/linear frame map for the
    per-epoch report's THIRD comparison column (model vs. this closed-form
    linear baseline vs. persistence) -- independent of whether the CURRENT
    arm actually trains against it (`Config.RIDGE_DISTILL_WEIGHT` can be
    0.0). This is the same map OVERVIEW.md's own +69%-vs-persistence
    ceiling number comes from (§32.1) -- seeing it live, every epoch,
    answers "how much of the achievable gap has the model actually closed"
    without waiting for a post-hoc analysis.

    Returns `None` (once, with a single dim-colored warning per path) if
    `RIDGE_MAP_PATH` doesn't exist yet (e.g. diagnostics haven't run) or
    `TOKENIZATION` isn't `'token'` (`ridge_rollout_targets()`'s own
    scoping) -- the report just omits the ridge column rather than
    failing the whole eval over a missing/inapplicable file.
    """
    if getattr(cfg, 'TOKENIZATION', 'token') != 'token':
        return None
    path = getattr(cfg, 'RIDGE_MAP_PATH', None)
    if not path:
        return None
    key = (path, str(device))
    if key in _RIDGE_MAP_CACHE:
        return _RIDGE_MAP_CACHE[key]
    if not os.path.exists(path):
        if path not in _RIDGE_MAP_WARNED:
            _RIDGE_MAP_WARNED.add(path)
            log(_c(f"  [report] no ridge map at {path} -- skipping the "
                   f"linear-baseline column (run diagnostics to fit one)", "dim"))
        return None
    # weights_only=True is safe -- this file is always our own locally-fitted
    # output (linear_frame_baseline()'s payload is a plain dict of tensors),
    # same as the RIDGE_DISTILL_WEIGHT load path above.
    payload = torch.load(path, map_location=device, weights_only=True)
    ridge_A = payload['A'].to(device=device, dtype=torch.float32)
    expected_d = cfg.NUM_X * cfg.LATENT_DIM
    if tuple(ridge_A.shape) != (expected_d + 1, expected_d):
        log(_c(f"  [report] ridge map at {path} has shape {tuple(ridge_A.shape)}, "
               f"expected {(expected_d + 1, expected_d)} -- skipping the linear-"
               f"baseline column (fit under a different data/shape configuration)",
               "yellow"))
        _RIDGE_MAP_CACHE[key] = None
        return None
    _RIDGE_MAP_CACHE[key] = ridge_A
    return ridge_A


def pct_improvement(m, p):
    """% improvement of `m` (model or ridge error) over `p` (persistence
    error) -- positive means `m` is smaller/better. Module-level (not a
    closure inside `per_epoch_persistence_report`) so it's independently
    unit-testable and reusable."""
    return (p - m) / max(p, 1e-12) * 100.0


def pct_ceiling_captured(m, p, r):
    """What fraction of the ridge map's own margin over persistence the
    model has captured -- 100% means the model matches the ridge ceiling,
    >100% means it beats it, negative means the model is WORSE than
    persistence even though the ceiling itself is reachable. Returns
    `nan` when there's no usable ceiling to divide by (the ridge map
    doesn't beat persistence on this metric, e.g. right at the start of
    training before the ridge map itself has been validated as a real
    ceiling here)."""
    d_ridge = pct_improvement(r, p)
    if abs(d_ridge) < 1e-9:
        return float('nan')
    return pct_improvement(m, p) / d_ridge * 100.0


def ceiling_bar(pct, width=10):
    """Fixed-width ASCII bar for `pct_ceiling_captured()`'s result --
    clamped to [0, 100] for the fill itself (a negative or >100% value
    still prints via the numeric `captured=...%` text next to it; the bar
    just saturates rather than drawing outside its own box). `nan` (no
    usable ceiling) renders as an all-dash bar."""
    if pct != pct:  # nan
        return "[" + "-" * width + "]"
    filled = int(round(max(0.0, min(100.0, pct)) / 100.0 * width))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


# --------------------------------------------------------------------------- #
# Per-epoch persistence report
# --------------------------------------------------------------------------- #
@torch.no_grad()
def per_epoch_persistence_report(model, val_data, cfg, device, epoch,
                                 optimizer_step, telemetry=None,
                                 n_seqs=32, n_frames=28, chunk=None,
                                 log=print):
    """Roll out `n_frames` on a fixed 32-sequence val subset and compare
    MAE / RMSE / L2 against a persistence baseline (last-context-frame held
    constant) AND, when a fitted ridge/linear map is available (see
    `_load_ridge_map_for_report()`), against that closed-form linear
    baseline too -- scored in DECODED CENTROID VELOCITY space (m/s), all
    three decoded through the same frozen GEN3 decoder, matching the
    training objective (`centroid_velocity_loss`) and OVERVIEW.md's stated
    metric space.

    Prints one colored line per metric: `Δmodel` (model vs. persistence,
    green when the model wins), and -- when the ridge map is available --
    `Δridge` (the ridge map's own margin over persistence, i.e. the
    achievable ceiling per OVERVIEW.md §32.1) and `captured` (what
    fraction of that ceiling the model has actually reached:
    `Δmodel / Δridge * 100`, green >=50%, yellow 0-50%, red negative --
    i.e. moving the wrong direction even though the ceiling itself is
    reachable). Logs the same numbers to W&B under `persistence/*`
    (unchanged keys, for continuity, plus new `*_ridge*` keys), and the
    three `captured_pct` headline numbers ALSO under `00_ceiling/*` -- the
    leading `00_` is deliberate, wandb's default workspace panel/sidebar
    ordering is alphabetical by section, so this is the section most
    workspaces will show first.
    """
    was_training = model.training
    model.eval()
    NX, LD = cfg.NUM_X, cfg.LATENT_DIM
    ctx_frames = int(cfg.VAL_CONTEXT_STEPS)
    max_horizon = max(0, cfg.NUM_TIME - ctx_frames)
    n_frames = int(min(n_frames, max_horizon))
    n_seqs = int(min(n_seqs, val_data.shape[0]))
    if n_seqs <= 0 or n_frames <= 0:
        if was_training:
            model.train()
        return {}

    batch = val_data[:n_seqs]
    target_device = torch.device(device) if isinstance(device, str) else device
    if batch.device != target_device:
        batch = batch.to(target_device, non_blocking=True)

    ridge_A = _load_ridge_map_for_report(cfg, target_device, log=log)

    # Chunked rollout: at NUM_TIME=80 the AR loop grows the sequence to
    # SEQ_LEN=800 tokens (pre-v3.1: 2080) and the attention scores are
    # (chunk * n_heads * L^2 * 4B) PER LAYER. On MPS the caller passes
    # chunk=1 (via regime.eval_micro_batch); on CUDA the full n_seqs runs in
    # one shot. Accumulators are scalar sums scaled by n_seqs at the end.
    chunk = int(chunk) if chunk else int(n_seqs)
    chunk = max(1, min(chunk, n_seqs))
    gt_all = batch[:, :, :LD].reshape(n_seqs, cfg.NUM_TIME, NX, LD)
    n_out = None
    sum_abs_m = sum_sq_m = sum_l2_m = 0.0
    sum_abs_p = sum_sq_p = sum_l2_p = 0.0
    sum_abs_r = sum_sq_r = sum_l2_r = 0.0
    n_elems_m = n_elems_p = n_elems_r = 0     # element count for MAE/RMSE means
    n_l2_m = n_l2_p = n_l2_r = 0               # vector count for L2 means
    for start in range(0, n_seqs, chunk):
        end = min(start + chunk, n_seqs)
        sub = batch[start:end]
        pred_c = rollout_frames(model, sub, cfg,
                                ctx_frames=ctx_frames, n_frames=n_frames)
        k = pred_c.shape[1]
        if n_out is None:
            n_out = k
        else:
            n_out = min(n_out, k)
        gt_c = gt_all[start:end, ctx_frames:ctx_frames + k]
        pers_c = gt_all[start:end, ctx_frames - 1:ctx_frames].expand(
            -1, k, -1, -1).contiguous()
        # rollout_frames() normalizes both tokenizations to trailing
        # (NUM_X, LATENT_DIM), so no to_per_token_latent() reshape is needed
        # before decoding. Score in decoded velocity space (m/s), matching
        # OVERVIEW.md's stated "metric space: centroid velocity" -- these
        # persistence/* numbers were previously raw latent-space MAE/RMSE/L2.
        gt_v = decode_centroid(gt_c, cfg)
        pred_v = decode_centroid(pred_c, cfg)
        pers_v = decode_centroid(pers_c, cfg)
        dm = (pred_v - gt_v).float()
        dp = (pers_v - gt_v).float()
        sum_abs_m += dm.abs().sum().item()
        sum_sq_m += dm.pow(2).sum().item()
        sum_l2_m += torch.linalg.vector_norm(dm, dim=-1).sum().item()
        sum_abs_p += dp.abs().sum().item()
        sum_sq_p += dp.pow(2).sum().item()
        sum_l2_p += torch.linalg.vector_norm(dp, dim=-1).sum().item()
        n_elems_m += dm.numel(); n_elems_p += dp.numel()
        n_l2_m += dm.shape[0] * dm.shape[1] * dm.shape[2]
        n_l2_p += dp.shape[0] * dp.shape[1] * dp.shape[2]

        if ridge_A is not None:
            # Same starting context (last frame before the horizon) as the
            # persistence baseline above -- the ridge map's OWN independent
            # multi-frame rollout from there, never touching the network
            # (ridge_rollout_targets()'s own safety property, see its
            # docstring). Reshape (b, k*NX, LD) -> (b, k, NX, LD) to match
            # gt_v/pred_v/pers_v's shape for an elementwise diff.
            last_frame_lat = gt_all[start:end, ctx_frames - 1].reshape(end - start, NX * LD)
            ridge_c = ridge_rollout_targets(last_frame_lat, ridge_A, cfg, k)
            ridge_c = ridge_c.reshape(end - start, k, NX, LD)
            ridge_v = decode_centroid(ridge_c, cfg)
            dr = (ridge_v - gt_v).float()
            sum_abs_r += dr.abs().sum().item()
            sum_sq_r += dr.pow(2).sum().item()
            sum_l2_r += torch.linalg.vector_norm(dr, dim=-1).sum().item()
            n_elems_r += dr.numel()
            n_l2_r += dr.shape[0] * dr.shape[1] * dr.shape[2]

    mae_m = sum_abs_m / max(n_elems_m, 1)
    rmse_m = (sum_sq_m / max(n_elems_m, 1)) ** 0.5
    l2_m = sum_l2_m / max(n_l2_m, 1)
    mae_p = sum_abs_p / max(n_elems_p, 1)
    rmse_p = (sum_sq_p / max(n_elems_p, 1)) ** 0.5
    l2_p = sum_l2_p / max(n_l2_p, 1)
    if ridge_A is not None:
        mae_r = sum_abs_r / max(n_elems_r, 1)
        rmse_r = (sum_sq_r / max(n_elems_r, 1)) ** 0.5
        l2_r = sum_l2_r / max(n_l2_r, 1)
    else:
        mae_r = rmse_r = l2_r = None

    def _line(name, m, p, r):
        d_model = pct_improvement(m, p)
        colored_dm = _c(f"Δmodel={d_model:+7.2f}%", "green" if d_model > 0 else "red")
        if r is None:
            log(f"epoch {epoch:>3}  {name:<5} model={m:.3e}  pers={p:.3e}   {colored_dm}")
            return
        d_ridge = pct_improvement(r, p)
        colored_dr = _c(f"Δridge={d_ridge:+7.2f}%", "green" if d_ridge > 0 else "red")
        cap = pct_ceiling_captured(m, p, r)
        bar = ceiling_bar(cap)
        if cap != cap:  # nan
            colored_cap = _c(f"captured=  n/a {bar}", "dim")
        elif cap >= 50.0:
            colored_cap = _c(f"captured={cap:+6.1f}% {bar}", "green")
        elif cap >= 0.0:
            colored_cap = _c(f"captured={cap:+6.1f}% {bar}", "yellow")
        else:
            colored_cap = _c(f"captured={cap:+6.1f}% {bar}", "red")
        log(f"epoch {epoch:>3}  {name:<5} model={m:.3e}  ridge={r:.3e}  pers={p:.3e}   "
            f"{colored_dm}  {colored_dr}  {colored_cap}")

    _line("MAE",  mae_m,  mae_p,  mae_r)
    _line("RMSE", rmse_m, rmse_p, rmse_r)
    _line("L2",   l2_m,   l2_p,   l2_r)

    payload = {
        "persistence/mae_model": mae_m,
        "persistence/mae_pers": mae_p,
        "persistence/mae_delta_pct": pct_improvement(mae_m, mae_p),
        "persistence/rmse_model": rmse_m,
        "persistence/rmse_pers": rmse_p,
        "persistence/rmse_delta_pct": pct_improvement(rmse_m, rmse_p),
        "persistence/l2_model": l2_m,
        "persistence/l2_pers": l2_p,
        "persistence/l2_delta_pct": pct_improvement(l2_m, l2_p),
        "persistence/epoch": int(epoch),
        "persistence/horizon_frames": int(n_out),
        "persistence/n_seqs": int(n_seqs),
    }
    if ridge_A is not None:
        payload.update({
            "persistence/mae_ridge": mae_r,
            "persistence/mae_ridge_delta_pct": pct_improvement(mae_r, mae_p),
            "persistence/rmse_ridge": rmse_r,
            "persistence/rmse_ridge_delta_pct": pct_improvement(rmse_r, rmse_p),
            "persistence/l2_ridge": l2_r,
            "persistence/l2_ridge_delta_pct": pct_improvement(l2_r, l2_p),
            # Leading "00_" is deliberate -- see the docstring above. These
            # three numbers ("how much of the achievable ceiling has the
            # model actually captured") are the headline result this whole
            # objective-mismatch investigation (OVERVIEW.md §40.2 on) is
            # ultimately trying to move, so they're worth surfacing first.
            "00_ceiling/mae_captured_pct": pct_ceiling_captured(mae_m, mae_p, mae_r),
            "00_ceiling/rmse_captured_pct": pct_ceiling_captured(rmse_m, rmse_p, rmse_r),
            "00_ceiling/l2_captured_pct": pct_ceiling_captured(l2_m, l2_p, l2_r),
        })
    if telemetry is not None:
        try:
            telemetry.log(payload, step=int(optimizer_step))
        except TypeError:
            telemetry.log(payload)

    if was_training:
        model.train()
    return payload


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train(args, log=print):
    t_start = time.time()

    def _mark(label):
        log(f"  [startup] {label} @ +{time.time() - t_start:.1f}s")

    # Claim this arm before spending any time loading data/model -- refuses
    # to start (rather than silently training alongside) a second launch of
    # the SAME arm while one is already live. See OVERVIEW.md v6.0.
    run_name_for_lock = f"r{Config.SWEEP_ROUND}_{Config.ARM}"
    run_lock_path = acquire_run_lock(Config, run_name_for_lock, log=log)
    _mark("run lock acquired")

    device = Config.DEVICE
    torch.manual_seed(Config.SEED)
    np.random.seed(Config.SEED)

    # Device-adaptive regime: resolved ONCE at startup. Everything the training
    # loop is allowed to know about the hardware flows through this object.
    regime = resolve_train_regime(device)
    print(regime.banner, flush=True)
    _mark("device regime resolved")

    if Config.USE_TF32 and torch.cuda.is_available():
        torch.set_float32_matmul_precision('high')
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if Config.USE_CUDNN_BENCHMARK and torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    # AMP is regime-driven. On CUDA we use bf16 autocast without GradScaler
    # (bf16 has no fp16-style underflow to worry about). On MPS/CPU we do not
    # autocast at all -- the extra dtype juggling costs more than it saves.
    amp_dtype = regime.amp_dtype if regime.use_amp else None
    use_scaler = False

    frame_level = Config.TOKENIZATION == 'frame'

    # -- data ---------------------------------------------------------------
    # If TRAIN_H5 is itself a pre-sampled file (see
    # make_sweep_sample_data.py -- e.g. for uploading a smaller file to a
    # bandwidth-throttled rented box), warn loudly when TRAIN_SUBSET_RATIO
    # would ALSO subset it, since the two fractions compound silently
    # (0.3 pre-sampled * 0.3 --subset-ratio = 0.09 of the original data,
    # not the 0.3 either number alone would suggest).
    try:
        with h5py.File(Config.TRAIN_H5, 'r') as _f:
            _sampled_frac = _f.attrs.get('sampled_fraction')
    except Exception:
        _sampled_frac = None
    if _sampled_frac is not None and float(Config.TRAIN_SUBSET_RATIO) < 1.0:
        log(_c(
            f"  [data] WARNING: {os.path.basename(Config.TRAIN_H5)} is already a "
            f"{float(_sampled_frac):.0%} random sample (see its 'sampled_fraction' "
            f"attr) AND --subset-ratio={Config.TRAIN_SUBSET_RATIO} is set -- these "
            f"compound to {float(_sampled_frac) * float(Config.TRAIN_SUBSET_RATIO):.1%} "
            f"of the original dataset, not {float(Config.TRAIN_SUBSET_RATIO):.0%}. "
            f"Pass --subset-ratio 1.0 if the pre-sampled fraction is already what "
            f"you intended.", "yellow"))

    _mark("starting train_ds load")
    train_ds = TransformerDataset(Config.TRAIN_H5, subset_ratio=Config.TRAIN_SUBSET_RATIO, log=log)
    _mark("train_ds loaded")
    val_ds = TransformerDataset(Config.VAL_H5, subset_ratio=1.0, log=log)
    _mark("val_ds loaded")
    log(f"  [data] train={len(train_ds):,}/{train_ds.total_available:,} sequences  "
        f"val={len(val_ds):,}")
    if not args.cpu_data:
        _preload_to_device(train_ds, "train", device, log)
        _preload_to_device(val_ds, "val", device, log)
    _mark("data resident on compute device")

    # Three generators because a torch Generator is bound to a device and these
    # three consumers can legitimately live on different ones (e.g. --cpu-data
    # keeps the dataset in host memory while the model trains on cuda):
    #   data_gen -> randperm over the dataset tensor
    #   dev_gen  -> noise / scheduled-sampling masks, on the COMPUTE device
    #   cpu_gen  -> scalar draws (randint) which are always CPU
    data_gen = torch.Generator(device=train_ds.data.device)
    data_gen.manual_seed(Config.SEED)
    dev_gen = torch.Generator(device=device)
    dev_gen.manual_seed(Config.SEED + 1)
    cpu_gen = torch.Generator()
    cpu_gen.manual_seed(Config.SEED + 2)

    # Regime-driven physical / effective batch. `Config.BATCH_SIZE` and
    # `Config.ACCUMULATION_STEPS` are no longer read inside the loop.
    micro_batch = int(regime.micro_batch)
    virtual_batch = int(regime.virtual_batch)
    accum_steps = max(1, virtual_batch // micro_batch)
    train_loader = InMemoryBatcher(train_ds.data, micro_batch, shuffle=True,
                                   generator=data_gen)
    stream = infinite_batches(train_loader)
    steps_per_epoch = max(1, len(train_loader) // accum_steps)

    # -- model --------------------------------------------------------------
    model = get_model(Config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"  [model] variant={Config.VARIANT} tokenization={Config.TOKENIZATION} "
        f"E={Config.EMBED_SIZE} L={Config.N_LAYERS} H={Config.N_HEADS} "
        f"params={n_params / 1e6:.2f}M attn_impl={Config.ATTN_IMPL} "
        f"delta={Config.PREDICT_DELTA} rope={Config.USE_ROPE}")
    _mark("model constructed + moved to device")

    if Config.NORMALIZE_FEATURES:
        mean, std = compute_feature_stats(train_ds.data, Config, frame_level)
        model.set_feature_stats(mean, std)
        log(f"  [model] feature stats installed: mean|max|={mean.abs().max():.3f} "
            f"std range [{std.min():.4g}, {std.max():.4g}]")
        _mark("feature stats computed")

    check_token_target(Config)
    if getattr(model, "delta_scaled", False):
        dstd = compute_delta_stats(train_ds.data, Config)
        model.set_delta_stats(dstd)
        log(f"  [model] delta head unit = one-frame latent change std: "
            f"range [{dstd.min():.4g}, {dstd.max():.4g}] "
            f"(median {dstd.median():.4g}; feat_std median "
            f"{model.feat_std[:Config.LATENT_DIM].median():.4g})")

    # -- warm-start (v2.0) --------------------------------------------------
    # Loads the v1.0 rollout-best winner and transfers all shape-compatible
    # weights; the length-dependent positional embedding is dropped and
    # reinitialised for NUM_TIME=80. Skipped when --no-warm-start is set,
    # or when a resume checkpoint exists (--fresh is off and latest.pt is
    # on disk), because the resume block below will overwrite these weights
    # anyway and doing both would waste I/O.
    run_name_for_resume = f"r{Config.SWEEP_ROUND}_{Config.ARM}"
    latest_path_check = os.path.join(
        Config.CHECKPOINT_DIR, f"{run_name_for_resume}_latest.pt")
    will_resume = os.path.exists(latest_path_check) and not args.fresh
    warm_start_summary = None
    if getattr(args, "no_warm_start", False) or not getattr(args, "warm_start", None):
        log(_wsc("  [warm-start] off -- cold start from random init "
                 "(pass --warm-start CKPT to opt in)", "yellow"))
    elif will_resume:
        log(_wsc(
            f"  [warm-start] skipped: {latest_path_check} exists and "
            "--fresh is off; resume will supply the weights.", "dim"))
    else:
        # AUX_HEAD_FRAMES>0 (q2_sophia_auxhead, OVERVIEW.md v7.18) means
        # model.aux_head exists but almost certainly isn't in an OLDER
        # checkpoint at all -- genuinely new params, not a shape mismatch,
        # so they go through load_warm_start()'s extra_benign_missing path
        # rather than WARM_START_LENGTH_DEPENDENT_KEYS.
        aux_missing = ({"aux_head.weight", "aux_head.bias"}
                       if Config.AUX_HEAD_FRAMES > 0 else frozenset())
        warm_start_summary = load_warm_start(
            model, args.warm_start, device, log=lambda s: log("  " + s),
            extra_benign_missing=aux_missing)

    warm_started = warm_start_summary is not None
    _mark("warm-start/resume decision resolved")

    # -- EMA of weights (OVERVIEW.md v7.18, Phase 2 menu item 1,
    # q1_sophia_ema) ---------------------------------------------------------
    # A second, independent model instance (not torch.optim.swa_utils.
    # AveragedModel -- its wrapper doesn't forward arbitrary attributes,
    # and rollout_frames()/frame_ar_loss() read `model.frame_native`
    # directly, which would silently resolve to False against a bare
    # AveragedModel and take the wrong code path). Deep-copied AFTER
    # warm-start/resume so it starts from the exact same weights as
    # `model`, and BEFORE torch.compile wraps `model` below, so it stays
    # a plain eager module -- it's only ever called at VAL_EVERY_STEPS
    # cadence, not worth its own compiled graph.
    ema_model = None
    if Config.EMA_DECAY > 0:
        ema_model = copy.deepcopy(model).to(device)
        ema_model.eval()
        ema_model.requires_grad_(False)
        log(_wsc(f"  [ema] shadow model created, decay={Config.EMA_DECAY}", "cyan"))

    # -- torch.compile (CUDA only, never fatal) ----------------------------
    if regime.compile_model:
        try:
            # dynamic=True: the SAME compiled model is called from both
            # teacher_forced() (fixed shape: micro_batch x full SEQ_LEN)
            # AND the AR-rollout loop (frame_ar_loss/rollout_frames), whose
            # batch is much smaller (AR_SEQS, e.g. 2 vs. micro_batch=32) AND
            # whose sequence length grows by one token/frame on every one of
            # up to AR_FRAMES*NUM_X iterations, from a randomized starting
            # context length picked fresh each call. Without dynamic=True,
            # dynamo specializes a separate compiled graph per exact shape
            # it sees, blows through the default cache_size_limit (8) almost
            # immediately once AR runs, and silently falls back to eager for
            # every shape past that limit -- while the recompilation attempts
            # themselves are real, CPU-bound wall-clock cost paid mid-step,
            # compounding the GPU-idle gaps this run's [/34.x] investigation
            # already found from unnecessary .item() syncs. dynamic=True
            # tells dynamo to treat these as symbolic dims up front instead.
            model = torch.compile(model, dynamic=True)
            log("  [compile] torch.compile(model, dynamic=True): OK")
        except Exception as e:
            log(f"  [compile] torch.compile(model) failed "
                f"({type(e).__name__}: {e}); continuing eager")
    _mark("torch.compile stage done")

    # -- causality gate -----------------------------------------------------
    # NOTE: probe_causality() runs real forward passes -- with torch.compile
    # active this is where the FIRST graph capture/compilation actually
    # happens (lazy), so on a fresh CUDA process this step can itself take
    # real wall-clock time the first time it's hit, not just microseconds.
    probe = probe_causality(model, Config, device)
    log(f"  [causality] before_cut={probe['max_change_before_cut']:.3e} "
        f"after_cut={probe['max_change_after_cut']:.3e} "
        f"tol={probe['tolerance']:.3e} -> causal={probe['causal']}")
    _mark("causality probe done")
    if not probe['causal'] and not args.allow_leak:
        raise RuntimeError(
            f"CAUSALITY PROBE FAILED for arm {Config.ARM}: perturbing inputs at/after "
            f"position {probe['cut_position']} changed earlier outputs by "
            f"{probe['max_change_before_cut']:.3e} (tolerance {probe['tolerance']:.3e}). "
            f"The model can see the future; every metric would be meaningless. "
            f"Pass --allow-leak only if you are deliberately measuring the leak.")
    if not probe['probe_responsive']:
        log("  [causality] WARNING: perturbing the future changed nothing either -- "
            "the probe may not be exercising the model.")

    # -- optimiser ----------------------------------------------------------
    optimizer = build_optimizer(model, Config)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, make_lr_lambda(Config))
    scaler = torch.amp.GradScaler(device='cuda', enabled=use_scaler)

    run_name = f"r{Config.SWEEP_ROUND}_{Config.ARM}"
    os.makedirs(Config.CHECKPOINT_DIR, exist_ok=True)
    latest_path = os.path.join(Config.CHECKPOINT_DIR, f"{run_name}_latest.pt")

    step = 0
    best = {"rollout_mse": float('inf'), "improvement_pct": -float('inf'),
            "val_tf_mse": float('inf'), "train_loss": float('inf'),
            # Tracks the best rollout_mse AMONG evals that actually passed
            # the promotion gate (beats persistence + sane RMS). Distinct
            # from "rollout_mse" above, which is the best-ever-seen value
            # regardless of gate outcome -- kept so the alert below can tell
            # "found a new self-relative low" apart from "promoted a new
            # checkpoint".
            "promoted_rollout_mse": float('inf'),
            # 2026-11-05: the score promotion is decided on (higher=better,
            # see Config.PROMOTE_METRIC) and the val_tf_loss `_best.pt`
            # is now selected on.
            "promoted_score": -float('inf'), "val_tf_loss": float('inf')}
    # Early-stopping state (see Config.EARLY_STOP_PATIENCE_STEPS) -- the
    # patience clock starts counting from THIS process's own resumed
    # `step`, NOT from 0: a resume is itself a fresh operator decision to
    # keep going, so it gets a fresh patience budget rather than
    # inheriting however close to the limit a prior, separate process
    # invocation happened to be (and starting from 0 while `step` is
    # already, say, 4000 would immediately look like a 4000-step-stale
    # promotion and falsely trigger on the very first eval).
    last_promotion_step = step
    early_stopped = False
    # Time-based `_latest.pt` cadence (Config.CHECKPOINT_EVERY_SECONDS),
    # alongside the existing step-based CHECKPOINT_EVERY_STEPS -- whichever
    # fires first triggers the save. Steps alone under-save when step time
    # varies a lot across GPUs (e.g. an H100 run vs. the B300/H200 runs this
    # was tuned against): a slow box goes too long between checkpoints, a
    # fast one wastes I/O checkpointing far more often than needed. Seeded
    # to `t_start` (not 0) so a resumed process doesn't immediately fire a
    # save on its very first step.
    last_checkpoint_wall = t_start

    # THE mechanism that guarantees any future run picks up an existing
    # checkpoint from Config.CHECKPOINT_DIR rather than silently starting
    # over -- see load_resume_checkpoint()'s docstring and
    # tests/test_checkpoint_resume.py.
    step, best, did_resume, cross_version, resumed_wandb_run_id = (
        load_resume_checkpoint(model, optimizer, scheduler, latest_path,
                               device, args.fresh, best, log=log))
    # Keys added 2026-11-05; absent from older checkpoints' `best` dicts.
    best.setdefault("promoted_score", -float('inf'))
    best.setdefault("val_tf_loss", float('inf'))

    # EMA shadow on resume (docs/CHANGES_2026-11-05.md, fix 2b): the shadow
    # was deep-copied ABOVE, before the resume load, i.e. from the freshly
    # initialised (random) weights -- so after every resume the EMA used for
    # promotion restarted from noise. Restore it from the checkpoint's
    # `ema_state_dict`, or from the just-resumed live weights if absent.
    if did_resume and ema_model is not None:
        _ema_sd = None
        try:
            _ck = torch.load(latest_path, map_location=device, weights_only=False)
            _ema_sd = _ck.get("ema_state_dict") if isinstance(_ck, dict) else None
            del _ck
        except Exception as e:
            log(f"  [ema] could not re-read {latest_path} for ema_state_dict ({e})")
        if _ema_sd is not None:
            ema_model.load_state_dict(_ema_sd)
            log(_wsc("  [ema] shadow restored from checkpoint ema_state_dict", "cyan"))
        else:
            ema_model.load_state_dict(getattr(model, "_orig_mod", model).state_dict())
            log(_wsc("  [ema] no ema_state_dict in checkpoint -- shadow reset to "
                     "the resumed live weights", "yellow"))

    # Per-dim latent std for the latent-consistency loss / val_tf_latent_nmse
    # (fix 1). Read from the model's own normaliser buffers AFTER warm-start/
    # resume (those overwrite feat_std with the checkpoint's), so the loss
    # uses exactly the scale the model's input normalisation uses.
    _inner = getattr(model, "_orig_mod", model)
    if Config.NORMALIZE_FEATURES:
        _fstd = _inner.feat_std.detach().float()
    else:
        _fstd = compute_feature_stats(train_ds.data, Config, frame_level)[1].to(device)
        _fstd = torch.where(_fstd < 1e-6, torch.ones_like(_fstd), _fstd)
    if frame_level:
        latent_std = _fstd[:Config.NUM_X * Config.LATENT_DIM].reshape(
            Config.NUM_X, Config.LATENT_DIM).clone()
    else:
        latent_std = _fstd[:Config.LATENT_DIM].clone()
    latent_w = float(Config.LATENT_LOSS_WEIGHT)
    log(f"  [latent-loss] weight={latent_w}  latent std range "
        f"[{latent_std.min():.4g}, {latent_std.max():.4g}]"
        + ("" if latent_w > 0 else "  (DISABLED -- centroid-only objective)"))

    # Fixed, param-stratified rollout-eval rows (fix 3).
    roll_idx, roll_labels = stratified_rollout_indices(
        val_ds.data, Config, int(Config.VAL_ROLLOUT_SEQS))
    _cnt = {}
    for _l in roll_labels:
        _cnt[_l] = _cnt.get(_l, 0) + 1
    log(f"  [eval-set] {len(roll_labels)} rollout sequences, stratified by param: "
        + "  ".join(f"{k}={v}" for k, v in _cnt.items())
        + f"  (promotion metric: {Config.PROMOTE_METRIC})")

    # Impossible-to-miss banner: is this run continuing real progress, or
    # starting over? Deliberately louder than the CUDA/MPS regime banner
    # above (OVERVIEW.md v6.0) -- this exact ambiguity, silently resolved
    # the wrong way, is what cost 12 hours of progress in the incident that
    # motivated this section.
    _print_checkpoint_status_banner(
        resumed=did_resume, cross_version=cross_version,
        warm_started=warm_started, step=step, latest_path=latest_path,
        warm_start_path=args.warm_start, log=log)

    # W&B run name embeds arm, NUM_TIME, and whether warm-start was actually
    # applied on this run (a resumed run or --no-warm-start reads as ws=0).
    wandb_run_name = f"r{Config.SWEEP_ROUND}_{Config.ARM}_t{Config.NUM_TIME}_ws{int(warm_started)}"
    wandb_config = dict(config_dict())
    wandb_config.update({
        "regime.device": regime.device,
        "regime.micro_batch": regime.micro_batch,
        "regime.virtual_batch": regime.virtual_batch,
        "regime.use_amp": regime.use_amp,
        "regime.amp_dtype": str(regime.amp_dtype),
        "regime.compile_model": regime.compile_model,
        "regime.cudnn_benchmark": regime.cudnn_benchmark,
        "warm_started": warm_started,
    })
    # wandb run-id policy (v6.0) -- fixes the incident in OVERVIEW.md v6.0
    # where a cold restart (checkpoint missing/reset) silently appended into
    # a previous attempt's wandb history, because the id was always the
    # static `f"r{SWEEP_ROUND}_{ARM}"` string with `resume="allow"`. Now:
    #   * a genuine same-shape resume reuses the id PERSISTED INSIDE the
    #     checkpoint it just loaded (`resumed_wandb_run_id`, written by
    #     `save_checkpoint` below), with `resume="must"` -- if that id
    #     doesn't actually exist upstream (deleted, wrong project, a
    #     checkpoint from an offline run that never got a real id), fail
    #     that attempt loudly instead of silently starting a run that LOOKS
    #     resumed but shares no real history.
    #   * anything else (cold start, --fresh, cross-version warm-start,
    #     resume that failed) gets a BRAND NEW random id
    #     (`wandb.util.generate_id()`) with `resume="never"` -- a cold start
    #     can no longer land in anyone else's history, ever, regardless of
    #     what `run_name` happens to be.
    def _make_telemetry(run_id, resume_mode):
        kwargs = dict(project=Config.WANDB_PROJECT, name=wandb_run_name,
                      config=wandb_config, resume=resume_mode)
        if run_id:
            kwargs["id"] = run_id
        if getattr(Config, 'WANDB_GROUP', None):
            kwargs["group"] = Config.WANDB_GROUP
        return _Telemetry(not args.no_wandb, log=log, **kwargs)

    def _fresh_wandb_id():
        try:
            import wandb as _wandb_mod
            return _wandb_mod.util.generate_id()
        except Exception:
            return None

    if resumed_wandb_run_id:
        tel = _make_telemetry(resumed_wandb_run_id, "must")
        if tel.run is None and not args.no_wandb:
            log(_bold(
                f"  [wandb] STRICT RESUME FAILED for run id="
                f"{resumed_wandb_run_id!r} (deleted upstream? different "
                f"project? offline previously?) -- starting a NEW wandb run "
                f"instead of risking a silent merge into unrelated history "
                f"(OVERVIEW.md v6.0).", "yellow"))
            tel = _make_telemetry(_fresh_wandb_id(), "never")
    else:
        tel = _make_telemetry(_fresh_wandb_id(), "never")

    # Disable the SEQUENTIAL AR aux loss on MPS/CPU. Even at AR_SEQS=1, the
    # frame_ar loop under token tokenization does `AR_FRAMES * NUM_X`
    # sequential forwards (e.g. 4*10 = 40 for the default arm, post-v3.1; was
    # 4*26=104), each retaining its own full activation graph for backward
    # through `preds`. That accumulates past the 88 GB MPS ceiling regardless
    # of AR_SEQS. CUDA branch keeps the AR loss at the arm-specified AR_SEQS.
    # The primary next-token loss is unaffected either way.
    #
    # `sched` mode is NOT covered by this guard -- empirically verified (not
    # assumed) that `sched_sampling_loss` has a fundamentally different cost
    # profile: exactly two forwards (one no_grad, one with grad) at the
    # ordinary batch/seq shape, no sequential chain, no growing retained
    # graph. Measured on this Mac at the real MPS regime shape
    # (micro_batch=1, SEQ_LEN=800): ~34 MB delta vs. ~32 MB for a normal
    # teacher-forced step -- same order of magnitude, not the exponential
    # blowup frame_ar has. Blocking it here was over-broad; only frame_ar
    # needs the kill-switch.
    if regime.disable_ar and Config.AR_MODE == 'frame_ar':
        log(f"  [regime] disabling AR aux loss ({Config.AR_MODE} -> none) "
            f"on device={regime.device}: sequential rollout retains "
            f"AR_FRAMES*NUM_X={int(Config.AR_FRAMES)*Config.NUM_X} forward "
            f"activation graphs, OOMs on MPS even at AR_SEQS=1. "
            f"CUDA path is untouched. (sched mode is unaffected by this "
            f"guard -- see comment above.)")
        Config.AR_MODE = 'none'
        Config.AR_LOSS_WEIGHT = 0.0
    elif regime.disable_ar and Config.AR_MODE == 'sched':
        log(f"  [regime] AR mode 'sched' kept ACTIVE on device={regime.device} "
            f"(unlike 'frame_ar', its 2-forward cost doesn't scale with "
            f"horizon -- verified empirically, see comment above).")
    elif int(Config.AR_SEQS) > int(regime.aux_micro_batch):
        log(f"  [regime] clamping AR_SEQS {Config.AR_SEQS} -> {regime.aux_micro_batch} "
            f"on device={regime.device} (keeps CUDA defaults untouched)")
        Config.AR_SEQS = int(regime.aux_micro_batch)
    ar_mode = Config.AR_MODE
    ar_target_w = float(Config.AR_LOSS_WEIGHT)
    ar_warm = max(1, int(Config.MAX_STEPS * float(Config.AR_WEIGHT_WARMUP_FRAC)))

    # -- spatial-smoothness penalty (branch R, OVERVIEW.md v7.20) -----------
    # Self-referential (no ground truth), so it's independent of ridge
    # distillation / AR mode entirely -- computed from whatever `pred_lat`
    # the primary teacher-forced loss already built, no extra forward pass.
    spatial_smooth_w_target = float(Config.SPATIAL_SMOOTH_WEIGHT)
    spatial_smooth_warm = max(1, int(Config.MAX_STEPS * float(Config.SPATIAL_SMOOTH_WARMUP_FRAC)))
    if spatial_smooth_w_target > 0 and Config.TOKENIZATION != 'frame':
        raise ValueError(
            f"SPATIAL_SMOOTH_WEIGHT={spatial_smooth_w_target} requires "
            f"TOKENIZATION='frame' (got {Config.TOKENIZATION!r}) -- "
            f"spatial_smoothness_loss() has no per-x-station axis to "
            f"compare under token tokenization.")

    # -- ridge-map distillation loss (v6.1) ---------------------------------
    # Safe reformulation of the abandoned h10_ridge_residual idea -- see
    # ridge_distill_targets()'s docstring for why this can't reproduce that
    # failure. Loaded once here (not per-step) since Config.RIDGE_MAP_PATH
    # is a fixed file for the whole run. Independent of regime.disable_ar /
    # AR_MODE entirely -- this hooks into the always-on per-step
    # teacher-forced loss, not the frame_ar auxiliary loss MPS disables, so
    # it runs identically on every device.
    ridge_distill_w_target = float(Config.RIDGE_DISTILL_WEIGHT)
    ridge_distill_warm = max(1, int(Config.MAX_STEPS * float(Config.RIDGE_DISTILL_WARMUP_FRAC)))
    ridge_A = None
    if ridge_distill_w_target > 0:
        if Config.TOKENIZATION != 'token':
            raise ValueError(
                f"RIDGE_DISTILL_WEIGHT={ridge_distill_w_target} requires "
                f"TOKENIZATION='token' (got {Config.TOKENIZATION!r}) -- "
                f"ridge_distill_targets() shares _ridge_anchor()'s "
                f"token-only alignment convention.")
        ridge_path = getattr(Config, 'RIDGE_MAP_PATH', None)
        if not ridge_path or not os.path.exists(ridge_path):
            raise FileNotFoundError(
                f"RIDGE_DISTILL_WEIGHT={ridge_distill_w_target} requires "
                f"Config.RIDGE_MAP_PATH to point at a fitted ridge map -- "
                f"run diagnostics first (linear_frame_baseline() saves it "
                f"there): {ridge_path}")
        # weights_only=True is safe -- this file is always our own locally-
        # fitted output (linear_frame_baseline()'s payload is a plain dict
        # of tensors), never a third-party file. Same fix as
        # model_variants.py's ridge-map load.
        ridge_payload = torch.load(ridge_path, map_location=device, weights_only=True)
        ridge_A = ridge_payload['A'].to(device=device, dtype=torch.float32)
        expected_d = Config.NUM_X * Config.LATENT_DIM
        if tuple(ridge_A.shape) != (expected_d + 1, expected_d):
            raise ValueError(
                f"ridge map at {ridge_path} has shape {tuple(ridge_A.shape)}, "
                f"expected {(expected_d + 1, expected_d)} for this Config's "
                f"NUM_X={Config.NUM_X}, LATENT_DIM={Config.LATENT_DIM} "
                f"(it was fit under a different data/shape configuration).")
        log(f"  [ridge-distill] loaded {ridge_path} "
            f"(A: {tuple(ridge_A.shape)}) -- weight ramps 0 -> "
            f"{ridge_distill_w_target} over {ridge_distill_warm} steps")
    # Ridge map for evaluate()'s like-for-like linear-ceiling column (fix 3):
    # same rows, same frames as the model -- independent of whether this arm
    # trains against it. None (column omitted) if no map has been fitted.
    ridge_eval_A = (ridge_A if ridge_A is not None
                    else _load_ridge_map_for_report(Config, device, log=log))

    # Early-stop floor (fix 6): never stop before every warm-up ramp in
    # effect has finished -- see Config.EARLY_STOP_MIN_STEPS.
    if Config.EARLY_STOP_MIN_STEPS is None:
        _ramps = [max(1, int(Config.MAX_STEPS * float(Config.WARMUP_FRAC)))]
        if Config.AR_MODE != 'none' and float(Config.AR_LOSS_WEIGHT) > 0:
            _ramps.append(ar_warm)
            if getattr(Config, 'AR_FRAMES_START', None) is not None:
                _ramps.append(max(1, int(Config.MAX_STEPS * float(Config.AR_FRAMES_WARMUP_FRAC))))
        if ridge_distill_w_target > 0:
            _ramps.append(ridge_distill_warm)
        early_stop_min_steps = max(_ramps)
    else:
        early_stop_min_steps = int(Config.EARLY_STOP_MIN_STEPS)
    if Config.EARLY_STOP_PATIENCE_STEPS is not None:
        log(f"  [early-stop] patience={Config.EARLY_STOP_PATIENCE_STEPS} steps, "
            f"not before step {early_stop_min_steps} (curricula/warm-ups done)")

    if getattr(Config, 'AR_FRAMES_START', None) is not None:
        _ar_frames_warm = max(1, int(Config.MAX_STEPS * float(Config.AR_FRAMES_WARMUP_FRAC)))
        log(f"  [ar-curriculum] AR_FRAMES ramps {Config.AR_FRAMES_START} -> "
            f"{Config.AR_FRAMES} over {_ar_frames_warm} steps "
            f"(memory estimate below uses the ceiling, {Config.AR_FRAMES}, "
            f"not the current/starting value)")

    # -- memory expectation printout ---------------------------------------
    # Rough peak-attention-score estimate per code path, so an operator can
    # see at a glance what the resolved regime is spending memory on and
    # spot a regression immediately if a future edit re-inflates a path.
    # Model: peak = B * n_heads * L^2 * 4 bytes, times N_LAYERS for the
    # simultaneously-live layer activations, times a small forward-count
    # factor for the sequential AR loop (retained-graph across forwards).
    def _fmt_bytes(nbytes):
        for unit in ("B", "KiB", "MiB", "GiB"):
            if nbytes < 1024.0 or unit == "GiB":
                return f"{nbytes:.2f} {unit}"
            nbytes /= 1024.0

    def _attn_bytes(B, L, layers=Config.N_LAYERS, heads=Config.N_HEADS,
                    forwards=1):
        return int(B) * heads * (int(L) ** 2) * 4 * layers * forwards

    tf_L = Config.SEQ_LEN - 1
    train_peak = _attn_bytes(micro_batch, tf_L)
    eval_tf_peak = _attn_bytes(regime.eval_micro_batch, tf_L)
    rollout_L = Config.SEQ_LEN
    eval_rollout_peak = _attn_bytes(regime.eval_micro_batch, rollout_L)
    if regime.disable_ar and Config.AR_MODE == 'none':
        ar_peak_str = _c("DISABLED (MPS/CPU, frame_ar guard; sched unaffected)", "yellow")
    elif regime.disable_ar and Config.AR_MODE == 'sched':
        ar_peak_str = _c("sched mode: ~2x a normal train-forward, no retained chain", "green")
    else:
        # Approximate AR peak: activation graphs for AR_FRAMES*NUM_X forwards
        # under token tokenization, at the growing sequence length. Use the
        # final (largest) forward's L as the ceiling estimate.
        #
        # Deliberately reads Config.AR_FRAMES (the curriculum's TARGET/
        # ceiling, OVERVIEW.md v6.3) rather than the curriculum's current
        # step-0 value -- under AR_FRAMES_START, the real horizon grows
        # throughout training, so estimating from anything less than the
        # ceiling would under-report the true eventual peak. Do not "fix"
        # this to read a live/current horizon value.
        n_ar_fwd = int(Config.AR_FRAMES) * (1 if frame_level else Config.NUM_X)
        ar_peak = _attn_bytes(int(Config.AR_SEQS), rollout_L, forwards=n_ar_fwd)
        ar_peak_str = _fmt_bytes(ar_peak) + f" ({n_ar_fwd} retained forwards)"
    log(_bold("  [memory] expected peak attention-score bytes per path "
              "(B*H*L^2*4B * layers):", "cyan"))
    log(f"  [memory]   train forward         B={micro_batch:<3} L={tf_L:<5} "
        f"-> {_fmt_bytes(train_peak)}")
    log(f"  [memory]   eval TF forward       B={regime.eval_micro_batch:<3} "
        f"L={tf_L:<5} -> {_fmt_bytes(eval_tf_peak)}")
    log(f"  [memory]   eval rollout / persistence report  B={regime.eval_micro_batch:<3} "
        f"L={rollout_L:<5} -> {_fmt_bytes(eval_rollout_peak)}")
    log(f"  [memory]   AR aux loss           {ar_peak_str}")
    if regime.device == "mps":
        log(_c("  [memory]   MPS ceiling on this box is ~88 GB "
               "(PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 to override)", "dim"))
    latent_width = (Config.NUM_X * Config.LATENT_DIM) if frame_level else Config.LATENT_DIM

    # The sanity floor, logged before the first step so the whole run can be read
    # against it instead of in a vacuum. First call also lazily loads+jit's the
    # frozen decoder (get_decoder(), cached after this) -- the "[start-from:
    # decoder]" rainbow line comes from inside this call, not before it.
    _mark("starting null_baselines (incl. first decoder load)")
    nulls = null_baselines(val_ds.data, Config, frame_level=frame_level)
    _mark("null_baselines done")
    # Reference for val_tf_latent_nmse: copy-previous-frame in the same
    # standardised latent units (fix 1 health signal).
    with torch.no_grad():
        _nv = min(256, val_ds.data.shape[0])
        _fr = val_ds.data[:_nv, :, :Config.LATENT_DIM].float().reshape(
            _nv, Config.NUM_TIME, Config.NUM_X, Config.LATENT_DIM)
        nulls_latent_nmse_prev = float(latent_consistency_loss(
            _fr[:, :-1], _fr[:, 1:], latent_std.to(_fr.device)))
        del _fr
    log(f"  [floor] latent nMSE of copy-previous-frame: {nulls_latent_nmse_prev:.4g} "
        f"(standardised units; compare against the per-step latent_nmse)")
    # Floor = the best CONSTANT predictor, not specifically zeros. Which of the
    # two is lower depends on how far the latents are offset from zero, and using
    # only "zeros" would hand an easy pass to any data with a mean offset.
    # Gated on `centroid_l2` (AE-normalized velocity L2) -- the actual quantity
    # `train_loss` below is minimised on, not the informational latent-space
    # l2norm/mse/huber keys.
    floor = min(nulls["zeros"]["centroid_l2"], nulls["mean"]["centroid_l2"])
    anchor = nulls["previous frame"]["centroid_l2"]
    log(f"  [floor] trivial predictors on the training objective (AE-normalized velocity L2): "
        + "  ".join(f"{k}={v['centroid_l2']:.6g}"
                    for k, v in nulls.items() if not k.startswith("_")))
    log(f"  [floor] must beat {floor:.6g} (best constant) to have learned anything, "
        f"and {anchor:.6g} (previous-frame anchor) to have a chance against persistence")
    log(f"  [floor] informational latent-space ({Config.LOSS}): "
        + "  ".join(f"{k}={v[Config.LOSS]:.6g}"
                    for k, v in nulls.items() if not k.startswith("_")))

    curves = []
    last_metrics = {}
    log(f"  [train] budget={Config.MAX_STEPS} optimizer steps  "
        f"micro_batch={micro_batch} x accum={accum_steps} "
        f"= effective {micro_batch * accum_steps}  "
        f"steps_per_epoch~{steps_per_epoch}  "
        f"amp={amp_dtype}  loss=centroid_l2 (latent-space {Config.LOSS} is "
        f"informational-only)  device={regime.device}")
    _mark("entering training loop (step 0)")

    stop_reason = "completed"
    # Rate is measured from where this PROCESS started, not from step 0, so an
    # ETA after resuming a checkpoint is not diluted by the earlier run's steps.
    start_step_for_rate = step
    first_vbatch_micro_count_logged = False
    while step < Config.MAX_STEPS:
        model.train()
        optimizer.zero_grad(set_to_none=True)
        primary_acc = ar_acc = distill_acc = ridge_ar_distill_acc = aux_head_acc = 0.0
        smooth_acc = 0.0
        moe_aux_acc = 0.0
        latent_acc = 0.0
        last_pred = last_tgt = None
        ar_w = ar_target_w * min(1.0, (step + 1) / ar_warm) if ar_mode != 'none' else 0.0
        run_ar = (ar_mode != 'none' and ar_w > 0
                  and step % max(1, int(Config.AR_EVERY_N_STEPS)) == 0)
        distill_w = (ridge_distill_w_target * min(1.0, (step + 1) / ridge_distill_warm)
                     if ridge_A is not None else 0.0)
        smooth_w = (spatial_smooth_w_target * min(1.0, (step + 1) / spatial_smooth_warm)
                    if spatial_smooth_w_target > 0 else 0.0)
        current_ar_frames = ar_frames_for_step(step, Config)

        micro_count = 0
        for micro in range(accum_steps):
            batch = next(stream)
            if batch.device.type != device.split(':')[0]:
                batch = batch.to(device, non_blocking=True)

            if regime.use_amp and regime.device == "cuda" and amp_dtype is not None:
                amp_ctx = torch.autocast(device_type='cuda', dtype=amp_dtype)
            else:
                amp_ctx = torch.autocast(device_type='cpu', enabled=False)
            with amp_ctx:
                pred, tgt = teacher_forced(model, batch, Config,
                                           noise_std=Config.NOISE_STD, generator=dev_gen)
                pred_lat = to_per_token_latent(pred, Config)
                tgt_lat = to_per_token_latent(tgt, Config)
                tf_loss = centroid_velocity_loss(pred_lat, tgt_lat, Config)
                # TF_LOSS_WEIGHT=1.0 (default) is a no-op multiply, exactly
                # today's behavior for every arm that doesn't touch it.
                # q3_sophia_rollout_dominant (OVERVIEW.md v7.18) sets this
                # below 1.0 to shift the loss balance toward AR_LOSS_WEIGHT's
                # rollout term instead.
                loss = Config.TF_LOSS_WEIGHT * tf_loss
                # Accumulate as a GPU tensor, NOT via .item() here -- .item()
                # forces a CUDA sync that drains the whole queue and stalls
                # the GPU until the CPU catches up, `accum_steps` times per
                # optimizer step if done in this loop. Materialized to a
                # Python float exactly once below, after the loop, which is
                # the only place a float is actually needed every step (for
                # best["train_loss"]/checkpoint gating).
                # NOTE: accumulates the RAW (unweighted) tf_loss, matching
                # ar_acc/distill_acc's own convention below of storing the
                # pre-weight component value -- keeps "train_loss"'s meaning
                # (compared against `anchor`/`floor` elsewhere) consistent
                # regardless of TF_LOSS_WEIGHT.
                primary_acc = primary_acc + tf_loss.detach()
                last_pred, last_tgt = pred_lat.detach(), tgt_lat.detach()
                # Latent-consistency term (fix 1): pins all 47 latent
                # directions, not just the 3 the decoded centroid sees.
                if latent_w > 0:
                    lat_loss = latent_consistency_loss(pred_lat, tgt_lat, latent_std)
                    latent_acc = latent_acc + lat_loss.detach()
                    loss = loss + latent_w * lat_loss
                # Ridge-distillation term: one matmul against a frozen buffer,
                # no sequential loop -- cheap enough to run on EVERY
                # micro-batch, unlike the AR aux loss below. Computed from the
                # same clean ground-truth slice teacher_forced() builds
                # internally (pre-noise), never from the model's own output --
                # see ridge_distill_targets()'s docstring for why that matters.
                if ridge_A is not None:
                    ridge_inp = to_per_token_latent(batch[:, :-1, :Config.LATENT_DIM], Config)
                    ridge_tgt_lat = ridge_distill_targets(ridge_inp, ridge_A, Config)
                    distill = centroid_velocity_loss(pred_lat, ridge_tgt_lat, Config)
                    # Same sync-avoidance as primary_acc above -- distill_acc
                    # is log-only (see the LOG_EVERY_STEPS-gated block below),
                    # so it never needs a Python float on non-logging steps.
                    distill_acc = distill_acc + distill.detach()
                    loss = loss + distill_w * distill
                # The auxiliary loss is sequential and by far the most expensive
                # part of a step, so it runs on the first micro-batch only.
                if run_ar and micro == 0:
                    aux = (frame_ar_loss(model, batch, Config, generator=cpu_gen,
                                         n_frames_override=current_ar_frames,
                                         ridge_A=ridge_A if distill_w > 0 else None,
                                         latent_std=latent_std if latent_w > 0 else None)
                           if ar_mode == 'frame_ar'
                           else sched_sampling_loss(model, batch, Config,
                                                    Config.SCHED_SAMPLING_P,
                                                    generator=dev_gen))
                    if aux is not None:
                        if isinstance(aux, tuple):
                            # Menu item 2: frame_ar_loss returned
                            # (ground-truth loss, ridge-rollout distill
                            # loss) because ridge_A was passed in above.
                            # Same ar_w/distill_w ramps already governing
                            # the AR loss and the one-step distillation
                            # term now cover the AR-horizon distillation
                            # term too -- one weight per concern, not a
                            # third independent knob.
                            gt_aux, ridge_ar_aux = aux
                            ar_acc = gt_aux.detach()
                            ridge_ar_distill_acc = ridge_ar_aux.detach()
                            loss = loss + ar_w * gt_aux + distill_w * ridge_ar_aux
                        else:
                            ar_acc = aux.detach()
                            loss = loss + ar_w * aux
                # Non-autoregressive multi-horizon auxiliary head
                # (OVERVIEW.md v7.18, q2_sophia_auxhead): a single forward
                # pass, not sequential like the AR loss above, so it runs
                # on EVERY micro-batch (matching the ridge-distill term's
                # own reasoning) rather than being gated to micro==0. No
                # warmup curriculum for a first cut -- unlike AR_LOSS_WEIGHT,
                # this loss has no feedback-loop risk to ramp into cautiously.
                if Config.AUX_HEAD_FRAMES > 0:
                    aux_h = aux_horizon_loss(model, batch, Config, generator=cpu_gen)
                    if aux_h is not None:
                        aux_head_acc = aux_h.detach()
                        loss = loss + Config.AUX_HEAD_LOSS_WEIGHT * aux_h
                # Spatial-smoothness penalty (branch R, OVERVIEW.md v7.20):
                # self-referential, reuses `pred_lat` the primary loss above
                # already built -- no extra forward pass, so it runs on
                # every micro-batch like the ridge-distill term.
                if smooth_w > 0:
                    smooth = spatial_smoothness_loss(pred_lat, Config)
                    if smooth is not None:
                        smooth_acc = smooth.detach()
                        loss = loss + smooth_w * smooth
                # MoE load-balancing auxiliary loss (strategy #6, OVERVIEW.md
                # v8.3): self-referential (router statistics only, no ground
                # truth), computed from the SAME forward pass teacher_forced()
                # already ran above -- no extra forward pass needed. `None`
                # when MOE_NUM_EXPERTS<=0 (every block's mlp is the plain
                # dense FFN, no `last_aux_loss` attribute at all).
                if Config.MOE_NUM_EXPERTS > 0:
                    aux_moe = moe_aux_loss(getattr(model, "_orig_mod", model))
                    if aux_moe is not None:
                        moe_aux_acc = aux_moe.detach()
                        loss = loss + Config.MOE_LOAD_BALANCE_WEIGHT * aux_moe
                loss = loss / accum_steps

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            micro_count += 1

        # First-vbatch accumulation observability: catch an early regression
        # where the loop runs a different number of micro-batches than the
        # regime asked for. Assertion is loud but non-fatal in prod (log only).
        if not first_vbatch_micro_count_logged:
            log(f"  [train] first virtual batch: observed {micro_count} "
                f"micro-batches (expected {accum_steps})")
            assert micro_count == accum_steps, (
                f"accumulation mismatch: observed {micro_count} vs expected {accum_steps}")
            first_vbatch_micro_count_logged = True

        if Config.GRAD_CLIP and Config.GRAD_CLIP > 0:
            if use_scaler:
                scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), Config.GRAD_CLIP)
        else:
            grad_norm = torch.tensor(float('nan'))

        # SophiaG's diagonal-Hessian EMA (OVERVIEW.md v7.9) -- reuses the
        # SAME (already clipped) gradient this step's ordinary update is
        # about to use, no extra forward/backward pass. True no-op for
        # every non-Sophia arm (doesn't even evaluate the step-modulo).
        if Config.OPTIMIZER == 'sophia' and step % max(1, int(Config.SOPHIA_HESSIAN_UPDATE_EVERY)) == 0:
            optimizer.update_hessian()

        # optimizer.step() + zero_grad() only when accumulated == accum_steps,
        # which is enforced by the accum_steps-length inner for-loop above.
        # SophiaG's step() takes a `bs` kwarg (scales its per-parameter
        # update ratio, see sophia_opt's own sophiag() -- defaults to
        # 5120, which is NOT this run's real effective batch size) that
        # AdamW/Lion don't accept at all -- only passed when relevant.
        step_kwargs = ({'bs': Config.BATCH_SIZE * Config.ACCUMULATION_STEPS}
                       if Config.OPTIMIZER == 'sophia' else {})
        if use_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step(**step_kwargs)
        scheduler.step()
        step += 1

        # EMA shadow update (q1_sophia_ema, OVERVIEW.md v7.18) -- true
        # no-op when EMA_DECAY<=0 (ema_model is None). Integer/bool
        # buffers (e.g. frame_ids) are copied verbatim, not EMA'd -- there
        # is nothing to average for those.
        if ema_model is not None:
            with torch.no_grad():
                # `getattr(model, "_orig_mod", model)`: if torch.compile
                # wrapped `model`, its own .state_dict() keys are prefixed
                # "_orig_mod." (same unwrap this file already does before
                # TorchScript-exporting a compiled model, :3162) -- without
                # this, `live_sd[k]` would KeyError against ema_model's
                # (never-compiled) unprefixed keys.
                live_sd = getattr(model, "_orig_mod", model).state_dict()
                for k, v_ema in ema_model.state_dict().items():
                    v_live = live_sd[k]
                    if v_ema.is_floating_point():
                        v_ema.mul_(Config.EMA_DECAY).add_(v_live, alpha=1.0 - Config.EMA_DECAY)
                    else:
                        v_ema.copy_(v_live)

        # The one sync per optimizer step that's actually unavoidable: this
        # value is needed as a Python float every step (best["train_loss"]
        # tracking, checkpoint-save gating below), not just on logging steps.
        train_loss = (primary_acc / accum_steps).item()
        prev_train_best = best["train_loss"]
        best["train_loss"] = min(best["train_loss"], train_loss)
        # Save a train-best checkpoint on any real improvement so a run that
        # crosses the previous-frame anchor early (e.g. step 25) has a durable
        # artifact on disk, not just an in-memory `best["train_loss"]`. Rate is
        # bounded by LOG_EVERY_STEPS via the gate below so we never write on
        # every single optimizer step. The checkpoint is also gated on beating
        # the anchor floor: below that the "improvement" is still worse than
        # the previous-frame baseline and not worth persisting as best.
        train_improved = train_loss < prev_train_best and train_loss < anchor
        crossed_anchor = prev_train_best >= anchor and train_loss < anchor

        # Log the first few steps unconditionally. These runs are unattended and
        # often remote, and a log that shows nothing until step LOG_EVERY_STEPS is
        # indistinguishable from a hang -- the first three lines confirm the loop
        # is alive and give an immediate per-step cost to extrapolate from.
        if step <= 3 or step % Config.LOG_EVERY_STEPS == 0:
            lr = scheduler.get_last_lr()[0]
            # train_loss IS the centroid velocity L2 (see centroid_velocity_loss
            # above) -- mirrored here under an explicit key so it isn't
            # ambiguous with the retired latent-space objective in wandb.
            payload = {"step": step, "train_loss": train_loss,
                       "train/centroid_l2": train_loss, "lr": lr,
                       "grad_norm": float(grad_norm), "ar_weight": ar_w}
            # Per-dim breakdown on the last micro-batch of this virtual batch
            # (diagnostic only, no_grad -- doesn't affect the gradient just
            # computed). Bounded to the LOG_EVERY_STEPS cadence, not every step.
            if last_pred is not None:
                with torch.no_grad():
                    dim_err = centroid_per_dim_errors(last_pred, last_tgt, Config)
                payload.update({f"train/{k}": v for k, v in dim_err.items()})
            # ar_acc/distill_acc/ridge_ar_distill_acc are GPU tensors when
            # their loss was actually computed this step (else the 0.0
            # float init from above, when e.g. run_ar was False) -- only
            # materialized to a Python float here, on the LOG_EVERY_STEPS
            # cadence, never per-micro-batch (see the accumulation loop
            # above for why that sync matters).
            if run_ar:
                payload["ar_loss"] = ar_acc.item() if torch.is_tensor(ar_acc) else ar_acc
                payload["ar_frames_current"] = current_ar_frames
                if distill_w > 0:
                    payload["ridge_ar_distill_loss"] = (
                        ridge_ar_distill_acc.item()
                        if torch.is_tensor(ridge_ar_distill_acc) else ridge_ar_distill_acc)
            if ridge_A is not None:
                payload["ridge_distill_loss"] = (distill_acc / accum_steps).item() \
                    if torch.is_tensor(distill_acc) else distill_acc / accum_steps
                payload["ridge_distill_weight"] = distill_w
            if Config.AUX_HEAD_FRAMES > 0:
                payload["aux_head_loss"] = (
                    aux_head_acc.item() if torch.is_tensor(aux_head_acc) else aux_head_acc)
            if smooth_w > 0:
                payload["spatial_smooth_loss"] = (
                    smooth_acc.item() if torch.is_tensor(smooth_acc) else smooth_acc)
                payload["spatial_smooth_weight"] = smooth_w
            if Config.MOE_NUM_EXPERTS > 0:
                payload["moe_aux_loss"] = (
                    moe_aux_acc.item() if torch.is_tensor(moe_aux_acc) else moe_aux_acc)
            if latent_w > 0:
                payload["train/latent_nmse"] = (
                    (latent_acc / accum_steps).item()
                    if torch.is_tensor(latent_acc) else latent_acc / accum_steps)
            if torch.cuda.is_available():
                payload["vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
            # `step=step` EXPLICITLY -- without it, wandb auto-increments its
            # own internal step counter by 1 PER CALL, independent of our
            # real optimizer step. On any step that's also an eval step, this
            # call AND the eval's tel.log() below both fire, advancing
            # wandb's internal counter by 2 for that one real step -- over
            # many eval cycles this drifts wandb's counter ahead of the real
            # step count, so per_epoch_persistence_report's explicit
            # `step=int(optimizer_step)` call later ends up logging to a step
            # BEHIND wandb's already-drifted position, producing "Tried to
            # log to step N that is less than the current step" warnings
            # (confirmed happening on real runs, e.g. s8_h9_moreseqs_scaled).
            # Every tel.log() call in this file must pass the SAME real step
            # value -- never mix implicit (auto-increment) and explicit.
            tel.log(payload, step=step)
            # OVERVIEW.md v10.8: the old middle branch here ("worse than the
            # previous-frame anchor", red) fired on 100% of 73 logged steps
            # across round 320's entire run -- including at its clean,
            # noise-free validation checkpoints, including its OWN peak
            # (step 250, val_tf_loss=0.009874 vs anchor=0.00740, at the
            # exact same step the real rollout metric read +46.60% vs
            # persistence). Confirmed NOT a training-noise artifact (the
            # comparison against clean val_tf_loss showed the identical
            # pattern) but a real, structural mismatch: `anchor` is a
            # ONE-STEP, never-compounding "copy the previous frame"
            # baseline -- unusually strong on smooth physical data
            # specifically BECAUSE it never compounds -- while the metric
            # that actually matters (`improvement_pct`) is a MULTI-STEP
            # autoregressive rollout comparison, where persistence's error
            # compounds and a genuinely-learned model can win by a wide
            # margin while still losing the one-step comparison every time.
            # Removed as a per-step alarm entirely -- it was structurally
            # incapable of ever showing green on a real run and provided no
            # signal. `floor` (below) is a different, real problem
            # (failing to beat a trivial CONSTANT predictor genuinely does
            # mean something is broken) and stays. The positive case
            # (`crossed_anchor`, still green) is now the only anchor-
            # related signal ever shown, since it's the rare, actually
            # informative direction -- not because it happens often, but
            # because it happens when it means something.
            flag = ""
            if train_loss > floor:
                flag = _c(f"  <-- WORSE THAN PREDICTING ZERO ({floor:.6f})", "red")
            elif crossed_anchor:
                flag = _c(
                    f"  <-- beats previous-frame anchor ({anchor:.6f}); "
                    f"saving _train_best.pt", "green")
            elapsed = time.time() - t_start
            eta = ""
            if step >= 3:
                per_step = elapsed / max(1, step - start_step_for_rate)
                eta = f"  eta~{per_step * (Config.MAX_STEPS - step) / 3600:.1f}h"
            lat_str = (f"  latent_nmse={payload['train/latent_nmse']:.4g}"
                       if "train/latent_nmse" in payload else "")
            log(f"  step {step:>6}/{Config.MAX_STEPS}  train(centroid_l2)={train_loss:.6f}"
                f"{lat_str}  lr={lr:.2e}  gnorm={float(grad_norm):.3f}  "
                f"{elapsed / 60:.1f}m{eta}{flag}")
            if last_pred is not None:
                log(f"    [centroid] mae_vx={dim_err['mae_vx']:.4g} "
                    f"mae_vy={dim_err['mae_vy']:.4g} mae_vz={dim_err['mae_vz']:.4g}  "
                    f"rmse_vx={dim_err['rmse_vx']:.4g} rmse_vy={dim_err['rmse_vy']:.4g} "
                    f"rmse_vz={dim_err['rmse_vz']:.4g}")
            # Persist train-best on new minima (post-anchor). Placed inside the
            # log cadence so I/O is bounded to at most ~1 write per
            # LOG_EVERY_STEPS optimizer steps, not per step.
            if train_improved:
                save_checkpoint(
                    os.path.join(Config.CHECKPOINT_DIR, f"{run_name}_train_best.pt"),
                    model, optimizer, step,
                    {'train_l2': train_loss, 'best': dict(best)},
                    scheduler=scheduler, tel=tel, ema_model=ema_model)
                tel.set_summary("best_train_loss", best["train_loss"])

        hit_budget = step >= Config.MAX_STEPS

        # Per-epoch persistence report on a fixed 32-sequence val subset.
        # Distinct from the VAL_EVERY_STEPS evaluation above -- this fires
        # once per epoch and is cheap enough (28-frame rollout on 32 seqs)
        # to be affordable every epoch, including on MPS.
        if step % steps_per_epoch == 0 or hit_budget:
            epoch = step // steps_per_epoch
            try:
                per_epoch_persistence_report(
                    model, val_ds.data, Config, device,
                    epoch=epoch, optimizer_step=step, telemetry=tel,
                    n_seqs=32, n_frames=28,
                    chunk=regime.eval_micro_batch, log=log)
            except Exception as e:
                log(f"  [persistence] report failed "
                    f"({type(e).__name__}: {e}); continuing")

        if step % Config.VAL_EVERY_STEPS == 0 or hit_budget:
            # Printed BEFORE the eval, not just after (the existing "[eval]"
            # line below only reports rollout_seconds retroactively) --
            # `rollout_frames()` is a small-batch, sequential autoregressive
            # decode with no KV-cache reuse (a full re-forward over the
            # growing context on every one of its NUM_TIME-VAL_CONTEXT_STEPS
            # iterations), which is inherently GPU-underutilizing compared
            # to a batched training step. Flagged as the likely cause of
            # periodic GPU-utilization dips observed on a live `nvidia-smi`
            # trace even with 3 arms training concurrently (OVERVIEW.md
            # v7.16) -- this marker lets a live trace be correlated to the
            # exact wall-clock moment without waiting for the eval to finish.
            log(f"  [eval] step {step}: starting rollout eval "
                f"({Config.VAL_ROLLOUT_SEQS} seqs, sequential decode)...")
            _eval_kw = dict(amp_dtype=amp_dtype, chunk=regime.eval_micro_batch,
                            tf_batch_size=regime.eval_micro_batch,
                            roll_idx=roll_idx, roll_labels=roll_labels,
                            ridge_A=ridge_eval_A, latent_std=latent_std)
            m = evaluate(model, val_ds.data, Config, device, **_eval_kw)
            if ema_model is not None:
                # q1_sophia_ema exists specifically to test whether EMA'd
                # weights roll out better than the raw trajectory -- so the
                # EMA numbers become the primary ones this loop's
                # best/promotion-gate tracking (below) and wandb see; the
                # raw (non-EMA) numbers are kept under raw_* purely for
                # side-by-side comparison, not used for any decision.
                log(f"  [eval] step {step}: starting EMA rollout eval "
                    f"({Config.VAL_ROLLOUT_SEQS} seqs, sequential decode)...")
                m_ema = evaluate(ema_model, val_ds.data, Config, device, **_eval_kw)
                for k in ("rollout_mse", "improvement_pct", "val_tf_mse",
                         "val_tf_loss", "improvement_pct_frame1",
                         "improvement_pct_frame_last", "improvement_pct_param_mean",
                         "val_tf_latent_nmse"):
                    if k in m:
                        m[f"raw_{k}"] = m[k]
                m.update(m_ema)
                log(f"  [eval] step {step}: raw IMPROVEMENT="
                    f"{m['raw_improvement_pct']:+.2f}%  EMA IMPROVEMENT="
                    f"{m['improvement_pct']:+.2f}%  (the EMA weights are what "
                    f"gets saved on promotion)")
            m["step"] = step
            m["train_loss"] = train_loss
            m["lr"] = scheduler.get_last_lr()[0]
            m["wall_seconds"] = time.time() - t_start
            last_metrics = m
            # train/val gap on the SAME quantity, so an overfitting verdict does
            # not depend on comparing two differently-scaled losses.
            m["train_val_gap"] = m["val_tf_loss"] - train_loss
            curves.append({k: m[k] for k in (
                "step", "train_loss", "val_tf_loss", "val_tf_mse", "rollout_mse",
                "persistence_mse", "improvement_pct", "improvement_pct_frame1",
                "improvement_pct_frame_last", "lr", "wall_seconds")})
            # `improvement_pct_per_frame`/`rollout_mse_per_frame` are lists,
            # so the scalar-only filter below drops them -- meaning wandb
            # never saw the actual rollout SHAPE, only 3 fixed points
            # (frame1/half/last). Sample every 8th frame as its own scalar
            # key so wandb renders the curve as one line per sampled frame,
            # growing over training -- this is what actually shows whether
            # a run is stabilising or drifting, not just its final number.
            wandb_payload = {k: v for k, v in m.items() if not isinstance(v, list)}
            pf = m.get("improvement_pct_per_frame") or []
            for i in range(0, len(pf), 8):
                wandb_payload[f"frame_improvement/f{i:02d}"] = pf[i]
            wandb_payload["rollout_rmse_mps"] = m["rollout_mse"] ** 0.5
            # `step=step` EXPLICITLY -- see the identical comment at the
            # per-step tel.log(payload, step=step) call above for why mixing
            # implicit and explicit step= across calls on the same wandb run
            # drifts wandb's internal counter and causes spurious "step is
            # less than current step" warnings/dropped data.
            tel.log(wandb_payload, step=step)

            log(f"  [eval] step {step}: val_tf={m['val_tf_loss']:.6f} "
                f"rollout_mse={m['rollout_mse']:.6f} pers_mse={m['persistence_mse']:.6f} "
                f"IMPROVEMENT={m['improvement_pct']:+.2f}%  "
                f"(frame1 {m['improvement_pct_frame1']:+.2f}%, "
                f"last {m['improvement_pct_frame_last']:+.2f}%)  "
                f"[{m['rollout_sequences']} seqs, {m['rollout_seconds']:.1f}s]")
            # Per-experiment breakdown + ridge on the same rows (fix 3).
            _pp = [k.split("/", 1)[1] for k in m if k.startswith("improvement_pct/")]
            if _pp:
                parts = []
                for lab in _pp:
                    s = f"{lab} {m[f'improvement_pct/{lab}']:+.2f}%"
                    if f"ridge_improvement_pct/{lab}" in m:
                        s += f" (ridge {m[f'ridge_improvement_pct/{lab}']:+.2f}%)"
                    parts.append(s)
                tail = ""
                if "ridge_improvement_pct_param_mean" in m:
                    tail = (f"  | ridge mean {m['ridge_improvement_pct_param_mean']:+.2f}%"
                            f"  ceiling captured {m['ceiling_captured_pct']:.1f}%")
                log(f"  [eval] step {step}: per-param  " + "  ".join(parts)
                    + f"  | MEAN {m.get('improvement_pct_param_mean', float('nan')):+.2f}%"
                    + tail)
            if "val_tf_latent_nmse" in m:
                log(f"  [eval] step {step}: val latent nMSE={m['val_tf_latent_nmse']:.4g} "
                    f"(standardised units; copy-previous-frame is ~"
                    f"{nulls_latent_nmse_prev:.3g} -- far above that means the "
                    f"predicted latents are off the data manifold)")

            if m["improvement_pct"] > best["improvement_pct"]:
                best["improvement_pct"] = m["improvement_pct"]
            # Promotion gate: a new self-relative low in rollout_mse is
            # necessary but NOT sufficient to promote a checkpoint as
            # "best". It must also actually beat the persistence baseline,
            # and pass an absolute sanity ceiling on implied RMS velocity --
            # otherwise a diverging rollout can keep re-earning "best" just
            # by being marginally less catastrophic than its own history,
            # which is exactly what happened before this gate existed.
            # Promotion score (fix 3): per-experiment mean improvement by
            # default, or the old pooled rollout_mse -- higher is better.
            if (Config.PROMOTE_METRIC == 'improvement_param_mean'
                    and "improvement_pct_param_mean" in m):
                score = m["improvement_pct_param_mean"]
                beats_persistence = score > 0
                score_desc = f"param-mean {score:+.2f}%"
            else:
                score = -m["rollout_mse"]
                beats_persistence = m["improvement_pct"] > 0
                score_desc = f"rollout_mse {m['rollout_mse']:.6f}"
            found_new_low = score > best["promoted_score"]   # "new best score"
            if m["rollout_mse"] < best["rollout_mse"]:
                best["rollout_mse"] = m["rollout_mse"]
            rollout_rmse = m["rollout_mse"] ** 0.5
            is_sane = rollout_rmse < Config.MAX_SANE_ROLLOUT_RMSE_MPS
            promotable = beats_persistence and is_sane
            promoted_this_eval = found_new_low and promotable
            if promoted_this_eval:
                best["promoted_score"] = score
                best["promoted_rollout_mse"] = m["rollout_mse"]
                best["promoted_step"] = step
                save_checkpoint(
                    os.path.join(Config.CHECKPOINT_DIR, f"{run_name}_rollout_best.pt"),
                    model, optimizer, step,
                    {'rollout_mse': m['rollout_mse'], 'val_l2': m['val_tf_loss'],
                     'improvement': m['improvement_pct'],
                     'improvement_param_mean': m.get('improvement_pct_param_mean'),
                     'train_l2': train_loss, 'best': dict(best)},
                    scheduler=scheduler, tel=tel, ema_model=ema_model,
                    weights_from_ema=ema_model is not None)
                log(f"  --> new best rollout ({score_desc}; pooled "
                    f"{m['improvement_pct']:+.2f}% vs persistence)"
                    + ("  [EMA weights saved]" if ema_model is not None else ""))
            elif found_new_low and not promotable:
                # Found a new low relative to this run's own history, but it
                # would NOT have been a legitimate promotion -- this is
                # exactly the silent failure mode the old gate had. Surface
                # it loudly: unattended runs can go 10+ hours between anyone
                # actually reading the console.
                reason = []
                if not beats_persistence:
                    reason.append(f"loses to persistence ({m['improvement_pct']:+.2f}%)")
                if not is_sane:
                    reason.append(f"implied RMS {rollout_rmse:.3g} m/s exceeds sanity "
                                  f"ceiling {Config.MAX_SANE_ROLLOUT_RMSE_MPS:.3g} m/s")
                reason_str = "; ".join(reason)
                log(_c(f"  [alert] new rollout_mse low ({m['rollout_mse']:.6f}) NOT "
                       f"promoted to _rollout_best.pt: {reason_str}", "red"))
                tel.alert(
                    title=f"{run_name}: rollout regression",
                    text=(f"step {step}: rollout_mse={m['rollout_mse']:.6g} is a new "
                          f"self-relative low but was not promoted -- {reason_str}."))
                append_local_alert(Config, run_name, {
                    "step": step, "type": "rollout_not_promoted",
                    "rollout_mse": m["rollout_mse"], "rollout_rmse_mps": rollout_rmse,
                    "improvement_pct": m["improvement_pct"],
                    "beats_persistence": beats_persistence, "is_sane": is_sane,
                    "reason": reason_str,
                }, log=log)
            tel.set_summary("rollout_beats_persistence", bool(beats_persistence))
            tel.set_summary("latest_improvement_pct", m["improvement_pct"])
            # `_best.pt` (fix 4): selected on val_tf_loss -- the quantity the
            # model is actually trained on -- not val_tf_mse (raw latent MSE),
            # which under the old centroid-only objective was dominated by
            # untrained, off-manifold latent directions. val_tf_mse is still
            # tracked for reference.
            best["val_tf_mse"] = min(best["val_tf_mse"], m["val_tf_mse"])
            if m["val_tf_loss"] < best["val_tf_loss"]:
                best["val_tf_loss"] = m["val_tf_loss"]
                save_checkpoint(
                    os.path.join(Config.CHECKPOINT_DIR, f"{run_name}_best.pt"),
                    model, optimizer, step,
                    {'val_l2': m['val_tf_loss'], 'rollout_mse': m['rollout_mse'],
                     'improvement': m['improvement_pct'], 'train_l2': train_loss,
                     'best': dict(best)},
                    scheduler=scheduler, tel=tel, ema_model=ema_model,
                    weights_from_ema=ema_model is not None)
            tel.set_summary("best_rollout_mse", best["rollout_mse"])
            tel.set_summary("best_improvement_pct", best["improvement_pct"])

            if promoted_this_eval:
                last_promotion_step = step
            if (Config.EARLY_STOP_PATIENCE_STEPS is not None
                    and step >= early_stop_min_steps
                    and (step - last_promotion_step) >= Config.EARLY_STOP_PATIENCE_STEPS):
                stalled_steps = step - last_promotion_step
                stop_reason = (
                    f"early stop: {stalled_steps} steps "
                    f"(patience={Config.EARLY_STOP_PATIENCE_STEPS}) since the last new "
                    f"promoted rollout checkpoint (step {last_promotion_step})")
                log(_bold(
                    f"  [early-stop] {stop_reason} -- best.promoted_rollout_mse="
                    f"{best['promoted_rollout_mse']:.6g} "
                    f"({best['improvement_pct']:+.2f}% vs persistence). "
                    f"Stopping at step {step} instead of continuing to "
                    f"Config.MAX_STEPS={Config.MAX_STEPS}.", "yellow"))
                early_stopped = True
                # Same treatment as a MAX_HOURS/MAX_STEPS stop: this
                # iteration's checkpoint save (right below) and per-epoch
                # report above are both gated on `hit_budget`, so this
                # step's state gets saved as a real final state, not
                # silently dropped between CHECKPOINT_EVERY_STEPS ticks.
                hit_budget = True

        due_for_time_checkpoint = (
            (time.time() - last_checkpoint_wall) >= Config.CHECKPOINT_EVERY_SECONDS)
        if step % Config.CHECKPOINT_EVERY_STEPS == 0 or due_for_time_checkpoint or hit_budget:
            save_checkpoint(latest_path, model, optimizer, step,
                            {'train_l2': train_loss, 'best': dict(best),
                             'val_l2': best['val_tf_mse'],
                             'rollout_mse': best['rollout_mse'],
                             'improvement': best['improvement_pct']},
                            scheduler=scheduler, tel=tel,
                            # live weights stay in model_state_dict (resume);
                            # EMA shadow rides along as ema_state_dict so a
                            # resumed run's EMA continues instead of resetting.
                            ema_model=ema_model)
            last_checkpoint_wall = time.time()
            archive_latest_checkpoint(Config, run_name, latest_path, step, log=log)
            write_status_json(Config, run_name, step, train_loss, best,
                              last_metrics, t_start, log=log)
            touch_run_lock(run_lock_path)
        elif step % Config.RUN_LOCK_TOUCH_EVERY_STEPS == 0:
            # Cheap heartbeat-only touch (no checkpoint write) -- keeps
            # the stale-lock detector's real cadence intact now that a
            # full checkpoint save is far rarer than every
            # RUN_LOCK_TOUCH_EVERY_STEPS steps (see Config's own comment
            # on why these two are deliberately decoupled). `elif`, not
            # a second independent `if`: the block above already touches
            # the lock on every iteration it fires (including whenever
            # `hit_budget` is set, so no need to repeat that check here),
            # this only covers the gap in between.
            touch_run_lock(run_lock_path)

        if (time.time() - t_start) / 3600.0 > Config.MAX_HOURS:
            stop_reason = f"wall-clock limit ({Config.MAX_HOURS}h)"
            log(f"  [train] stopping: {stop_reason}")
            break

        if early_stopped:
            break

    final = curves[-1] if curves else {}
    result = {
        "arm": Config.ARM,
        "round": Config.SWEEP_ROUND,
        "run_name": run_name,
        "stop_reason": stop_reason,
        "steps_completed": step,
        "wall_seconds": time.time() - t_start,
        "params_m": n_params / 1e6,
        "causality_probe": probe,
        "null_baselines": nulls,
        "constant_floor": floor,
        "anchor_floor": anchor,
        "beat_constant_predictor": bool(best["train_loss"] < floor),
        "beat_frame_anchor": bool(best["train_loss"] < anchor),
        "ever_promoted_rollout_checkpoint": bool(best["promoted_rollout_mse"] < float('inf')),
        "config": {k: v for k, v in config_dict().items()
                   if isinstance(v, (int, float, str, bool, tuple, list))},
        "arm_spec": {k: v for k, v in resolve_arm(Config.ARM).items() if k != "overrides"},
        "best": best,
        "final": final,
        "curves": curves,
        # Per-frame breakdown of the last evaluation. This is what separates
        # "one-step prediction is fine but error accumulates" (good frame 1,
        # collapsing tail) from "the model never learned anything" (flat ~0%).
        "final_per_frame_improvement_pct": last_metrics.get("improvement_pct_per_frame", []),
        "final_improvement_pct": last_metrics.get("improvement_pct"),
        "final_train_val_gap": last_metrics.get("train_val_gap"),
        "final_val_tf_loss": last_metrics.get("val_tf_loss"),
    }

    # `run_name` (r{ROUND}_{ARM}), NOT bare Config.ARM -- an earlier
    # version keyed this on ARM alone, so two ROUNDS of the SAME arm
    # (e.g. r10/r11/r12 of s7_h9_scaled, run concurrently as an
    # ablation) silently clobbered each other's final summary here,
    # leaving only whichever one happened to finish last. Confirmed
    # losing r11/r12's own stop_reason this way after a real 3-slot
    # same-arm batch.
    out_json = os.path.join(args.out_dir, f"{run_name}.json")
    os.makedirs(args.out_dir, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2, default=str)
    log(f"  [done] arm={Config.ARM} steps={step} "
        f"best_improvement={best['improvement_pct']:+.2f}% -> {out_json}")

    tel.finish()
    return result


# --------------------------------------------------------------------------- #
# Diagnostics entry point
# --------------------------------------------------------------------------- #
def run_diagnostics(args, log=print):
    device = Config.DEVICE
    out = {"device": device, "torch_version": torch.__version__}
    if torch.cuda.is_available():
        out["gpu"] = torch.cuda.get_device_name(0)
        out["gpu_count"] = torch.cuda.device_count()
        out["bf16_supported"] = torch.cuda.is_bf16_supported()
    log(f"[diag] torch={torch.__version__} device={device} "
        f"gpu={out.get('gpu', 'n/a')} x{out.get('gpu_count', 0)}")

    log("\n[diag] --- causality of the OLD nn.MultiheadAttention is_causal call ---")
    out["legacy_mha_probe"] = probe_legacy_attention(Config, device)
    log(f"  {out['legacy_mha_probe']}")

    log("\n[diag] --- old symmetric vs fixed causal Conv1d padding ---")
    out["conv_padding_probe"] = probe_symmetric_conv_leak(device)
    for k, v in out["conv_padding_probe"].items():
        log(f"  {k:<28} max change in PAST outputs from a FUTURE perturbation = {v:.3e}")

    log("\n[diag] --- causality of each model configuration we intend to train ---")
    out["model_probes"] = {}
    for arm_name, spec in ROUND1_ARMS.items():
        saved = {k: getattr(Config, k) for k in spec.get("overrides", {})}
        try:
            for k, v in spec.get("overrides", {}).items():
                setattr(Config, k, v)
            m = get_model(Config).to(device)
            p = probe_causality(m, Config, device)
            out["model_probes"][arm_name] = p
            log(f"  {arm_name:<14} causal={p['causal']!s:<5} "
                f"before={p['max_change_before_cut']:.3e} "
                f"after={p['max_change_after_cut']:.3e}")
            del m
        except Exception as e:
            out["model_probes"][arm_name] = {"error": f"{type(e).__name__}: {e}"}
            log(f"  {arm_name:<14} ERROR {type(e).__name__}: {e}")
        finally:
            for k, v in saved.items():
                setattr(Config, k, v)
            Config.USE_SWIGLU = False
            if device == "cuda":
                torch.cuda.empty_cache()

    train_ds = TransformerDataset(Config.TRAIN_H5, subset_ratio=Config.TRAIN_SUBSET_RATIO)
    val_ds = TransformerDataset(Config.VAL_H5, subset_ratio=1.0)
    out["train_sequences"] = len(train_ds)
    out["val_sequences"] = len(val_ds)

    log("\n[diag] --- SANITY FLOOR: what trivial predictors score on the training objective ---")
    out["null_baselines"] = {}
    for tok, frame_level in (("token", False), ("frame", True)):
        nb = null_baselines(val_ds.data, Config, frame_level=frame_level)
        out["null_baselines"][tok] = nb
        log(f"  tokenization={tok}  (target std = {nb['_target_std']:.6f})")
        for name in [k for k in nb if not k.startswith("_")]:
            log(f"    {name:<16} l2norm={nb[name]['l2norm']:.6f}  mse={nb[name]['mse']:.3e}")
    log("  Compare a run's `train_loss` against these. A train loss ABOVE the "
        "zero-predictor means the model has learned nothing at all, and the cause is "
        "conditioning or optimisation -- not capacity, not exposure bias, not "
        "architecture.")

    log("\n[diag] --- is there learnable temporal structure beyond persistence? ---")
    lin = linear_frame_baseline(train_ds.data, val_ds.data, Config, device, log=log)
    out["linear_baseline"] = lin
    log(f"  [raw latent space, 470-dim -- NOT comparable to an arm's IMPROV%]")
    log(f"  persistence MSE   = {lin['persistence_mse']:.8f}")
    log(f"  linear-map MSE    = {lin['linear_mse']:.8f}")
    log(f"  linear IMPROVEMENT over persistence = {lin['improvement_pct']:+.2f}% "
        f"(1 frame ahead: {lin['improvement_pct_frame1']:+.2f}%)")
    log(f"  [decoded centroid velocity space, m/s -- apples-to-apples with an "
        f"arm's IMPROV%/roll MSE/pers MSE]")
    log(f"  persistence MSE   = {lin['persistence_mse_centroid']:.8f}")
    log(f"  linear-map MSE    = {lin['linear_mse_centroid']:.8f}")
    log(f"  linear IMPROVEMENT over persistence = {lin['improvement_pct_centroid']:+.2f}% "
        f"(1 frame ahead: {lin['improvement_pct_frame1_centroid']:+.2f}%)")
    log("  Read the CENTROID figure as the floor a competent model must clear -- it is "
        "in the same units evaluate() scores arms in. If the sweep's best arm cannot "
        "beat it, the model is the problem; if the linear map is also ~0%, persistence "
        "is genuinely strong at this dt and the framing must change.")

    # Statistics that decide the over- vs under-fitting question for free.
    mean, std = compute_feature_stats(train_ds.data, Config, frame_level=False)
    out["feature_stats"] = {
        "latent_std_mean": float(std[:Config.LATENT_DIM].mean()),
        "latent_std_max": float(std[:Config.LATENT_DIM].max()),
        "meta_cols_mean": [round(float(v), 4) for v in mean[Config.LATENT_DIM:]],
        "meta_cols_std": [round(float(v), 4) for v in std[Config.LATENT_DIM:]],
    }
    log(f"\n[diag] latent std (mean over 47 dims) = {out['feature_stats']['latent_std_mean']:.4f}")
    log(f"[diag] columns 47:52 mean = {out['feature_stats']['meta_cols_mean']}")
    log(f"[diag] columns 47:52 std  = {out['feature_stats']['meta_cols_std']}")
    log("  (Those columns went into the same nn.Linear as latents with std "
        f"~{out['feature_stats']['latent_std_mean']:.3f}; NORMALIZE_FEATURES fixes the mismatch.)")

    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, "diagnostics.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2, default=str)
    log(f"\n[diag] written to {path}")
    return out


# --------------------------------------------------------------------------- #
# v2.0 pinning smoke path
# --------------------------------------------------------------------------- #
def run_smoke_test(args):
    """Build the 80-frame model and prove the pinning is coherent.

    This runs BEFORE any real training loop and touches NO HDF5 data. It:

      1. Builds `get_model(Config)` at the pinned `NUM_TIME=80` /
         `SEQ_LEN=800` shape (v3.1: NUM_X restricted 26->10).
      2. Calls `probe_causality(model, Config, device)` and asserts
         `causal is True`. If the probe fails, this function raises
         SystemExit BEFORE the first optimizer step -- which is the whole
         point of the gate.
      3. Only then runs a handful (`--smoke-steps`, default 3) of
         `micro_batch=1` forward + backward + step cycles on synthetic
         (800-token) tensors, to prove the shapes flow end-to-end at the
         new sequence length.

    Intentionally minimal: no data loader, no checkpoint I/O, no W&B. This
    is the shape/causality gate the pinning step needs -- the device-adaptive
    regime and warm-start live in later steps.
    """
    device = Config.DEVICE if args.device is None else args.device
    log = print
    # Print the device-adaptive regime banner even in the smoke path so the
    # colored banner is exercised end-to-end during CPU validation.
    regime = resolve_train_regime(device)
    print(regime.banner, flush=True)
    log(f"[smoke] regime: device={regime.device} micro_batch={regime.micro_batch} "
        f"virtual_batch={regime.virtual_batch} use_amp={regime.use_amp} "
        f"compile={regime.compile_model}")
    log(f"[smoke] pinned v3.1: NUM_TIME={Config.NUM_TIME}, "
        f"NUM_X={Config.NUM_X}, SEQ_LEN={Config.SEQ_LEN} "
        f"(expected 800), device={device}")
    if (Config.NUM_TIME, Config.NUM_X, Config.SEQ_LEN) != (80, 10, 800):
        raise SystemExit(f"[smoke] pinning invariant violated: "
                         f"NUM_TIME={Config.NUM_TIME}, NUM_X={Config.NUM_X}, "
                         f"SEQ_LEN={Config.SEQ_LEN}")

    torch.manual_seed(Config.SEED)
    model = get_model(Config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"[smoke] built {type(model).__name__} "
        f"({n_params/1e6:.2f} M params, frame_native={getattr(model, 'frame_native', False)})")

    # -- causality gate ----------------------------------------------------
    probe = probe_causality(model, Config, device)
    log(f"[smoke] probe_causality: before_cut={probe['max_change_before_cut']:.3e} "
        f"after_cut={probe['max_change_after_cut']:.3e} "
        f"tol={probe['tolerance']:.3e} causal={probe['causal']}")
    if not probe["causal"]:
        raise SystemExit(
            f"[smoke] causality gate FAILED at NUM_TIME={Config.NUM_TIME}: "
            f"outputs before the cut moved {probe['max_change_before_cut']:.3e} "
            f"(tolerance {probe['tolerance']:.3e}). Refusing to run optimizer "
            "steps on a leaky model."
        )
    if not probe["probe_responsive"]:
        raise SystemExit("[smoke] probe non-responsive: post-cut outputs did not move; "
                         "the probe is not exercising the model.")
    log("[smoke] causality gate PASSED. Running "
        f"{args.smoke_steps} x micro_batch=1 forward+backward on synthetic data.")

    # -- micro_batch=1 shakedown ------------------------------------------
    frame_native = bool(getattr(model, 'frame_native', False))
    if frame_native:
        # (B, NUM_TIME, frame_dim + FRAME_META_COLS)
        width = Config.NUM_X * Config.LATENT_DIM + FRAME_META_COLS
        seq_len = Config.NUM_TIME
    else:
        width = Config.INPUT_DIM
        seq_len = Config.SEQ_LEN

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    model.train()
    for step in range(int(args.smoke_steps)):
        x = torch.randn(1, seq_len, width, device=device)
        y = torch.randn_like(x[..., :model.output_head.out_features])
        pred = model(x)
        loss = F.mse_loss(pred, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        log(f"[smoke]   step {step+1}/{args.smoke_steps}: loss={loss.item():.4e}")

    log("[smoke] OK: 80-frame model builds, is causal, and trains one micro-batch at a time.")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", default=None, help="arm name (see --list-arms)")
    p.add_argument("--round", type=int, default=1)
    p.add_argument("--list-arms", action="store_true")
    p.add_argument("--diagnostics-only", action="store_true",
                   help="run the causality probes and linear baseline, then exit")
    p.add_argument("--out-dir", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "sweep_logs", "manual"))
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--max-hours", type=float, default=None)
    p.add_argument("--val-every", type=int, default=None)
    p.add_argument("--early-stop-patience-steps", type=int, default=None,
                   help="stop after this many STEPS (not evals -- comparable to "
                        "MAX_STEPS/VAL_EVERY_STEPS, independent of --val-every) "
                        "with no new PROMOTED rollout checkpoint (beats "
                        "persistence AND clears the sane-RMS gate AND improves "
                        "on the best-ever promoted rollout_mse -- the exact "
                        "_rollout_best.pt condition, not just any self-relative "
                        "low). Actual granularity is bounded by --val-every "
                        "(an eval only happens that often); a value smaller than "
                        "--val-every has no additional effect beyond stopping on "
                        "the very next non-promoting eval. Default None disables "
                        "early stopping entirely, unchanged behavior. Added "
                        "after OVERVIEW.md v6.9/v7.0's finding that every "
                        "production-scale arm tried so far peaks around step "
                        "2000-4000 then declines for thousands of further steps "
                        "while train_loss keeps improving.")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--accum", type=int, default=None)
    p.add_argument("--subset-ratio", type=float, default=None)
    p.add_argument("--rollout-seqs", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--cpu-data", action="store_true",
                   help="keep the dataset in host memory instead of on the GPU")
    p.add_argument("--fresh", action="store_true", help="ignore any existing checkpoint")
    p.add_argument("--allow-leak", action="store_true",
                   help="do not abort when the causality probe fails")
    p.add_argument("--warm-start", default=None, metavar="CKPT",
                   help="OPT-IN (2026-11-05): checkpoint to warm-start from. "
                        "Default is a COLD start (random init) -- see "
                        "docs/CHANGES_2026-11-05.md for why. Loaded with "
                        "strict=False after sanitising length-dependent tensors; "
                        "any missing/unexpected keys outside the allowlist are a "
                        "hard failure. Ignored when a resume checkpoint exists.")
    p.add_argument("--no-warm-start", action="store_true",
                   help="cold start (now the default; kept so old command lines "
                        "still parse). Overrides --warm-start if both are given.")
    p.add_argument("--smoke-test", action="store_true",
                   help="v2.0 pinning smoke path: build the 80-frame model, prove "
                        "probe_causality(...)['causal'] is True, then run a handful of "
                        "micro_batch=1 forward+backward steps on synthetic data. NO "
                        "optimizer step runs before the causality gate passes; no HDF5 "
                        "data is touched. Exits nonzero on causality failure.")
    p.add_argument("--smoke-steps", type=int, default=3,
                   help="number of micro_batch=1 forward+backward passes in --smoke-test")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="ad-hoc Config overrides, applied after the arm")
    return p


def _coerce(raw):
    for cast in (int, float):
        try:
            return cast(raw)
        except ValueError:
            pass
    low = raw.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("none", "null"):
        return None
    return raw


def main(argv=None):
    args = build_parser().parse_args(argv)
    print_device_detection_banner(args.device)

    if args.list_arms:
        for rnd in (1, 2):
            print(f"\n=== ROUND {rnd} ===")
            if rnd == 1:
                for name, spec in ROUND1_ARMS.items():
                    print(f"  {name:<16} {spec['desc']}")
            else:
                for branch, blob in ROUND2_ARMS.items():
                    if not blob["arms"]:
                        continue
                    print(f"  -- branch {branch}: {blob['title']}")
                    for name, spec in blob["arms"].items():
                        print(f"     {name:<20} {spec['desc']}")
        return 0

    Config.SWEEP_ROUND = args.round
    # No-arg default (plan Step 2 "No-arg default on Mac"): running
    #   python train_production_transformer_deep_dive.py
    # with zero CLI flags launches the v1.0 winner arm (`a3b_delta_ar`) --
    # its default `--warm-start` target (`r1_a3b_delta_ar_rollout_best.pt`)
    # is already on disk, so this pairs a coherent arm with a coherent
    # warm-start on the same line. `--arm NAME` / `--diagnostics-only` /
    # `--smoke-test` / `--list-arms` remain explicit overrides.
    if not args.arm and not (args.list_arms or args.diagnostics_only or args.smoke_test):
        args.arm = "a3b_delta_ar"
    if args.arm:
        apply_arm(args.arm)

    # CLI beats the arm, so a launcher can impose one shared budget on every arm.
    for attr, value in (("MAX_STEPS", args.max_steps), ("MAX_HOURS", args.max_hours),
                        ("VAL_EVERY_STEPS", args.val_every), ("SEED", args.seed),
                        ("BATCH_SIZE", args.batch_size),
                        ("ACCUMULATION_STEPS", args.accum),
                        ("TRAIN_SUBSET_RATIO", args.subset_ratio),
                        ("VAL_ROLLOUT_SEQS", args.rollout_seqs),
                        ("DEVICE", args.device),
                        ("EARLY_STOP_PATIENCE_STEPS", args.early_stop_patience_steps)):
        if value is not None:
            setattr(Config, attr, value)
    for item in args.set:
        if "=" not in item:
            raise SystemExit(f"--set expects KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        if not hasattr(Config, k):
            raise SystemExit(f"--set: unknown Config field {k!r}")
        if k in PINNED_CONFIG_FIELDS:
            raise SystemExit(
                f"--set cannot override pinned v2.0 Config field {k!r}")
        setattr(Config, k, _coerce(v))

    # Derived fields, recomputed after every override (including
    # HALF_TIME_MODE's NUM_TIME halving) so the `config` dict stored in
    # each checkpoint is self-consistent. VAL_ROLLOUT_STEPS in particular is
    # read back by tests/test_model_vs_baseline.py to size its horizon, and a
    # stale 728 against an overridden VAL_CONTEXT_STEPS would silently mis-scope
    # the evaluation.
    resolve_derived_config_fields()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.diagnostics_only:
        run_diagnostics(args)
        return 0

    if args.smoke_test:
        return run_smoke_test(args)

    if not args.arm:
        # Unreachable under the no-arg default above; kept as a defensive
        # guard so any future code path that clears args.arm still fails
        # loudly rather than launching an unconfigured run.
        raise SystemExit("need --arm NAME (or --diagnostics-only / --list-arms / --smoke-test)")
    train(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
