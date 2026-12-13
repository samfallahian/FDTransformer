#!/usr/bin/env python3
"""Publication figures for the small-cube transformer (PNG for viewing, PDF for the paper).

Reads committed results only (no GPU, no data directory needed):
  rollouts/<name>/per_horizon.csv, per_sequence.csv, summary.json   (rollout.py)
  runs/<name>/history.csv                                           (train.py)

Figures (written to --output-dir, overwritten on each run; they are derived files):
  fig1_rollout_1to79      error vs horizon, 1 observed -> 79 generated frames, 95% bands
  fig2_rollout_60to20     error vs horizon, 60 observed -> 20 generated frames, 95% bands
  fig3_ratio_to_linear    transformer / linear error ratio vs horizon, both settings, 95% bands
  fig4_training_curves    teacher-forced final-frame error vs optimiser step, runs 1-3
  fig5_headline           error 1 and 20 frames ahead (60 observed), all methods side by side

Colour follows the method in every figure (validated palette, adjacent CVD dE >= 11.8):
transformer blue, linear orange, true persistence aqua; v1 and the encoder ceiling are
neutral references. Every line is labelled directly at its end.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLOR = {"transformer": "#257de0", "linear": "#f47230", "true_persistence": "#00b894",
         "v1": INK, "ceiling": "#9c9c9c"}
LABEL = {"transformer": "Small-cube transformer", "linear": "Linear (= latent persistence)",
         "true_persistence": "True persistence", "v1": "v1 transformer (5×5×5)", "ceiling": "Encoder ceiling"}
STYLE = {"v1": "--", "ceiling": ":"}
SCALE, UNIT = 1e3, "×10⁻³ m/s"                    # errors are plotted in units of 1e-3 m/s


def setup():
    plt.rcParams.update({
        "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 9.5, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0,
        "ytick.major.size": 0, "text.color": INK, "legend.frameon": False, "savefig.bbox": "tight",
        "savefig.facecolor": "white", "figure.facecolor": "white", "pdf.fonttype": 42})


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    return name


def caption(fig, text):
    fig.text(0.01, -0.02, text, ha="left", va="top", fontsize=8, color=INK2, wrap=True)


def end_labels(ax, items, x_end, log=False, min_gap=0.055):
    """Direct labels at line ends, nudged apart. items: [(y, text, colour)]."""
    lo, hi = ax.get_ylim()
    f = (lambda v: np.log10(v)) if log else (lambda v: v)
    finv = (lambda v: 10 ** v) if log else (lambda v: v)
    span = f(hi) - f(lo)
    pos = sorted([(f(y), t, c) for y, t, c in items])
    placed = []
    for y, t, c in pos:
        if placed and y - placed[-1][0] < min_gap * span:
            y = placed[-1][0] + min_gap * span
        placed.append([y, t, c])
    for y, t, c, *ls in placed:
        ax.annotate("━━", (x_end, finv(y)), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.5,
                    color=c, annotation_clip=False)
        ax.annotate(t, (x_end, finv(y)), xytext=(24, 0), textcoords="offset points", va="center", fontsize=8.5,
                    color=INK, annotation_clip=False)


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def bootstrap_l2(per_sequence, methods, horizons, n_boot=500, seed=0):
    """Global centroid L2 per horizon with a 95% bootstrap band over windows, from per-sequence RMSE."""
    rng = np.random.default_rng(seed)
    data = {}
    for r in per_sequence:
        if r["method"] in methods:
            data.setdefault((r["method"], int(r["horizon"])), []).append(3.0 * float(r["rmse"]) ** 2)
    out = {m: {"mid": [], "lo": [], "hi": []} for m in methods}
    n = len(next(iter(data.values())))
    idx = rng.integers(0, n, size=(n_boot, n))
    for m in methods:
        for h in range(1, horizons + 1):
            v = np.asarray(data[(m, h)])
            boots = np.sqrt(v[idx].mean(1))
            out[m]["mid"].append(np.sqrt(v.mean()))
            out[m]["lo"].append(np.percentile(boots, 2.5))
            out[m]["hi"].append(np.percentile(boots, 97.5))
    return {m: {k: np.asarray(v) for k, v in d.items()} for m, d in out.items()}


def rollout_figure(rdir, out, name, title, v1_note):
    s = json.loads((rdir / "summary.json").read_text())
    hs = s["horizons"]
    x = np.arange(1, hs + 1)
    methods = ("transformer", "linear", "true_persistence", "ceiling")
    band = bootstrap_l2(read_csv(rdir / "per_sequence.csv"), methods, hs)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ends = []
    for m in methods:
        d = band[m]
        if m != "ceiling":
            ax.fill_between(x, d["lo"] * SCALE, d["hi"] * SCALE, color=COLOR[m], alpha=0.18, lw=0)
        ax.plot(x, d["mid"] * SCALE, color=COLOR[m], lw=2.2 if m == "transformer" else 1.6, ls=STYLE.get(m, "-"))
        ends.append((d["mid"][-1] * SCALE, LABEL[m], COLOR[m]))
    v1 = s.get("v1_per_horizon")
    if v1:
        y = np.asarray([r["autoregressive_v1"]["global_centroid_l2"] for r in v1]) * SCALE
        ax.plot(x[:len(y)], y, color=COLOR["v1"], lw=1.2, ls="--")
        ends.append((y[-1], LABEL["v1"], COLOR["v1"]))
    ax.set_xlim(1, hs)
    ax.set_ylim(0, None)
    ax.set_xlabel("Frames ahead (forecast horizon)")
    ax.set_ylabel(f"Centroid velocity error, L2 ({UNIT})")
    ax.set_title(title)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    end_labels(ax, ends, hs)
    caption(fig, f"{s['samples']:,} evaluation windows (v1's, seed 42), scored against the physical velocities. "
                 f"Shaded: 95% bootstrap interval over windows. Free-running: every frame is generated from the "
                 f"model's own predictions. {v1_note}")
    return save(fig, out, name)


def ratio_figure(rdirs, out):
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    shades = {"60 observed → 20 forecast": ("#257de0", "-"), "1 observed → 79 forecast": ("#0e3d7e", "--")}
    ends, xmax = [], 0
    for (lab, rdir) in rdirs:
        rows = read_csv(rdir / "per_horizon.csv")
        x = np.asarray([int(r["horizon"]) for r in rows])
        y = np.asarray([float(r["ratio_vs_linear"]) for r in rows])
        lo = np.asarray([float(r["ratio_vs_linear_ci_lo"]) for r in rows])
        hi = np.asarray([float(r["ratio_vs_linear_ci_hi"]) for r in rows])
        c, ls = shades[lab]
        ax.fill_between(x, lo, hi, color=c, alpha=0.18, lw=0)
        ax.plot(x, y, color=c, lw=2, ls=ls)
        ends.append((y[-1], lab, c))
        xmax = max(xmax, x[-1])
    ax.axhline(1.0, color=INK2, lw=1)
    ax.annotate("equal to linear", (xmax, 1.0), xytext=(-4, 4), textcoords="offset points", ha="right",
                fontsize=8, color=INK2)
    ax.set_xlim(1, xmax)
    ax.set_ylim(0.3, 1.1)
    ax.set_xlabel("Frames ahead (forecast horizon)")
    ax.set_ylabel("Transformer error ÷ linear error")
    ax.set_title("Transformer error relative to the free-running linear model")
    end_labels(ax, ends, xmax)
    caption(fig, "Ratio of centroid L2 errors; below 1 means the transformer is more accurate. Shaded: 95% paired "
                 "bootstrap interval over the 1,000 evaluation windows.")
    return save(fig, out, "fig3_ratio_to_linear")


def training_figure(runs, out):
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    spec = [("small_latent10_e50x4000", "Run 1: absolute target, raw inputs", "#9c9c9c", ":"),
            ("small_latent10_delta_e50x4000", "Run 2: delta target, raw inputs (flat)", INK2, "--"),
            ("small_latent10_delta_norm_e50x4000", "Run 3: delta target, normalized inputs", COLOR["transformer"], "-")]
    ends, ref, xmax = [], None, 0
    for name, lab, c, ls in spec:
        path = runs / name / "history.csv"
        if not path.is_file():
            continue
        rows = read_csv(path)
        x = np.asarray([int(r["step"]) for r in rows])
        y = np.asarray([float(r["final_transformer_global_centroid_l2"]) for r in rows]) * SCALE
        ax.plot(x, y, color=c, lw=2.2 if "Run 3" in lab else 1.5, ls=ls, marker="o" if len(x) < 15 else None, ms=3)
        ends.append((y[-1], lab, c))
        xmax = max(xmax, x[-1])
        if "final_linear_global_centroid_l2" in rows[-1] and rows[-1]["final_linear_global_centroid_l2"]:
            ref = rows[-1]
    ax.set_yscale("log")
    ax.set_xlim(0, xmax)
    if ref is not None:
        for key, lab, c, ls in (("final_latent_persistence_global_centroid_l2", "Latent persistence", "#b5b5b5", "-"),
                                ("final_persistence_global_centroid_l2", "True persistence", COLOR["true_persistence"], "-"),
                                ("final_linear_global_centroid_l2", "Linear, teacher-forced", COLOR["linear"], "-"),
                                ("final_reconstruction_global_centroid_l2", "Encoder ceiling", "#9c9c9c", ":")):
            v = float(ref[key]) * SCALE
            ax.axhline(v, color=c, lw=1.1, ls=ls, zorder=1)
            ends.append((v, lab, c))
    ax.set_ylim(1.5, None)
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([2, 3, 5, 10, 20, 50]))
    ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Optimiser steps (effective batch 32)")
    ax.set_ylabel(f"Centroid velocity error, L2 ({UNIT}, log scale)")
    ax.set_title("Training progress: one-step error on the final frame")
    end_labels(ax, ends, xmax, log=True, min_gap=0.045)
    caption(fig, "Teacher-forced one-step prediction (true previous frames as input), 400 validation windows, "
                 "final frame of each window. Runs 1 and 2 were stopped once it was clear they were not learning.")
    return save(fig, out, "fig4_training_curves")


def headline_figure(rdir, out):
    s = json.loads((rdir / "summary.json").read_text())
    ph, v1 = s["per_horizon"], s.get("v1_per_horizon")
    methods = ["transformer", "linear", "true_persistence"] + (["v1"] if v1 else [])
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), sharex=True)
    for ax, h in zip(axes, (1, 20)):
        vals = [SCALE * (ph[h - 1][m]["global_centroid_l2"] if m != "v1" else v1[h - 1]["autoregressive_v1"]["global_centroid_l2"])
                for m in methods]
        y = np.arange(len(methods))[::-1]
        ax.barh(y, vals, height=0.62, color=[COLOR[m] if m != "v1" else "#666666" for m in methods], edgecolor="white",
                linewidth=2)
        for yi, v in zip(y, vals):
            ax.annotate(f"{v:.2f}", (v, yi), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
        ax.set_yticks(y, [LABEL[m].replace(" (= latent persistence)", "") for m in methods])
        ax.set_title(f"{h} frame{'s' if h > 1 else ''} ahead", fontsize=10)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", colors=INK)
    axes[1].set_yticklabels([])
    axes[0].set_xlabel(f"Centroid velocity error, L2 ({UNIT})")
    axes[1].set_xlabel(f"Centroid velocity error, L2 ({UNIT})")
    axes[0].set_xlim(0, max(axes[0].get_xlim()[1], axes[1].get_xlim()[1]) * 1.18)
    fig.suptitle("Forecast error after 60 observed frames, free-running", x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    caption(fig, f"{s['samples']:,} evaluation windows, identical for every method including v1. v1 differs in input "
                 "size and also in training setup (raw inputs, absolute target), so this is not yet a controlled "
                 "size comparison.")
    return save(fig, out, "fig5_headline")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rollouts-dir", type=Path, default=HERE / "rollouts")
    p.add_argument("--runs-dir", type=Path, default=HERE / "runs")
    p.add_argument("--tag", default="delta_norm_e50", help="Rollout folder prefix")
    p.add_argument("--output-dir", type=Path, default=HERE / "figures")
    a = p.parse_args(argv)
    setup()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    r79 = a.rollouts_dir / f"{a.tag}_ctx1_h79_n1000"
    r79_100 = a.rollouts_dir / f"{a.tag}_ctx1_h79_n100"
    r20 = a.rollouts_dir / f"{a.tag}_ctx60_h20_n1000"
    made = []
    if r79.is_dir():
        note = ""
        if r79_100.is_dir():                                          # v1 only exists for 100 of the 1,000 windows
            s = json.loads((r79 / "summary.json").read_text())
            s100 = json.loads((r79_100 / "summary.json").read_text())
            s["v1_per_horizon"] = s100.get("v1_per_horizon")
            (a.output_dir / ".tmp_r79").mkdir(exist_ok=True)
            tmp = a.output_dir / ".tmp_r79"
            (tmp / "summary.json").write_text(json.dumps(s))
            (tmp / "per_sequence.csv").write_bytes((r79 / "per_sequence.csv").read_bytes())
            note = "v1 (dashed) was evaluated on 100 of these windows only, in its own earlier run."
            made.append(rollout_figure(tmp, a.output_dir, "fig1_rollout_1to79",
                                       "Forecast error from a single observed frame", note))
            for f in tmp.iterdir():
                f.unlink()
            tmp.rmdir()
        else:
            made.append(rollout_figure(r79, a.output_dir, "fig1_rollout_1to79",
                                       "Forecast error from a single observed frame", note))
    if r20.is_dir():
        made.append(rollout_figure(r20, a.output_dir, "fig2_rollout_60to20",
                                   "Forecast error after 60 observed frames", "v1 (dashed) on the same windows."))
        made.append(headline_figure(r20, a.output_dir))
    pairs = [(lab, d) for lab, d in (("60 observed → 20 forecast", r20), ("1 observed → 79 forecast", r79)) if d.is_dir()]
    if pairs:
        made.append(ratio_figure(pairs, a.output_dir))
    if a.runs_dir.is_dir():
        made.append(training_figure(a.runs_dir, a.output_dir))
    print(f"wrote {len(made)} figures (PNG + PDF) to {a.output_dir}: {', '.join(sorted(made))}")


if __name__ == "__main__":
    main()
