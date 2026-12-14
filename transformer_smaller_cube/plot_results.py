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
  fig5_headline           error 1 and 20 frames ahead (60 observed), all methods side by side,
                          including the Large 5×5×5 (retrained) trained identically
  fig6_small_vs_large     small 3x3x3 vs Large 5×5×5 (retrained), both settings at 1,000 windows,
                          95% bands, and the paired large / small error ratio
  fig7_per_window         per-window final-horizon error, large vs small (paired scatter),
                          with the divergent windows marked

Colour follows the method in every figure (validated palette, adjacent CVD dE >= 11.8):
transformer blue, linear orange, true persistence aqua; v1 and the encoder ceiling are
neutral references. Input size is ordinal, so it is a one-hue blue ramp (validated with
--ordinal): small #257de0 (the default transformer blue), large #0e3d7e, and #84b9f3
reserved for the singleton (centre-only) size. Every line is labelled directly at its end.

Divergent window: a free-running window whose component RMSE exceeds DIVERGE_RMSE (0.1 m/s)
at any horizon. That is above the worst error of persistence or linear in any window of
any setting (0.089 m/s), so it marks a model that has run away, not a hard window.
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
SIZE_COLOR = {"singleton": "#84b9f3", "small": "#257de0", "large": "#0e3d7e"}   # ordinal blue ramp
SIZE_LABEL = {"small": "Small 3×3×3", "large": "Large 5×5×5 (retrained)"}
DIVERGE_RMSE = 0.1                                # m/s, component RMSE; see the module docstring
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
    """Direct labels at line ends, nudged apart. items: [(y, text, colour)] or [(y, text, colour, linestyle)];
    the swatch shows the line style, so two lines of one colour stay distinguishable."""
    lo, hi = ax.get_ylim()
    f = (lambda v: np.log10(v)) if log else (lambda v: v)
    finv = (lambda v: 10 ** v) if log else (lambda v: v)
    span = f(hi) - f(lo)
    pos = sorted([(f(it[0]), it[1], it[2], it[3] if len(it) > 3 else "-") for it in items])
    placed = []
    for y, t, c, ls in pos:
        if placed and y - placed[-1][0] < min_gap * span:
            y = placed[-1][0] + min_gap * span
        placed.append([y, t, c, ls])
    swatch = {"-": "━━", "--": "╍╍", ":": "┅┅"}
    for y, t, c, ls in placed:
        ax.annotate(swatch.get(ls, "━━"), (x_end, finv(y)), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.5,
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
        ends.append((d["mid"][-1] * SCALE, LABEL[m], COLOR[m], STYLE.get(m, "-")))
    v1 = s.get("v1_per_horizon")
    if v1:
        y = np.asarray([r["autoregressive_v1"]["global_centroid_l2"] for r in v1]) * SCALE
        ax.plot(x[:len(y)], y, color=COLOR["v1"], lw=1.2, ls="--")
        ends.append((y[-1], LABEL["v1"], COLOR["v1"], "--"))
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
    shades = {"60 observed → 20 forecast": (COLOR["transformer"], "-"), "1 observed → 79 forecast": (COLOR["transformer"], "--")}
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
        ends.append((y[-1], lab, c, ls))
        xmax = max(xmax, x[-1])
    ax.axhline(1.0, color=INK2, lw=1)
    ax.annotate("equal to linear", (xmax, 1.0), xytext=(-4, 4), textcoords="offset points", ha="right",
                fontsize=8, color=INK2)
    ax.set_xlim(1, xmax)
    ax.set_ylim(0.3, 1.1)
    ax.set_xlabel("Frames ahead (forecast horizon)")
    ax.set_ylabel("Transformer error ÷ linear error")
    ax.set_title("Small-cube transformer error relative to the free-running linear model")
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
        ends.append((y[-1], lab, c, ls))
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
            ends.append((v, lab, c, ls))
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


def headline_figure(rdir, out, large_rdir=None):
    s = json.loads((rdir / "summary.json").read_text())
    ph, v1 = s["per_horizon"], s.get("v1_per_horizon")
    large = json.loads((large_rdir / "summary.json").read_text())["per_horizon"] if large_rdir else None
    rows = [("Small 3×3×3", COLOR["transformer"], lambda h: ph[h - 1]["transformer"])]
    if large:
        rows.append(("Large 5×5×5 (retrained)", SIZE_COLOR["large"], lambda h: large[h - 1]["transformer"]))
    rows += [("Linear", COLOR["linear"], lambda h: ph[h - 1]["linear"]),
             ("True persistence", COLOR["true_persistence"], lambda h: ph[h - 1]["true_persistence"])]
    if v1:
        rows.append(("v1 published (5×5×5)", "#666666", lambda h: v1[h - 1]["autoregressive_v1"]))
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 0.55 * len(rows) + 0.9), sharex=True)
    for ax, h in zip(axes, (1, 20)):
        vals = [SCALE * get(h)["global_centroid_l2"] for _, _, get in rows]
        y = np.arange(len(rows))[::-1]
        ax.barh(y, vals, height=0.62, color=[c for _, c, _ in rows], edgecolor="white", linewidth=2)
        for yi, v in zip(y, vals):
            ax.annotate(f"{v:.2f}", (v, yi), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
        ax.set_yticks(y, [lab for lab, _, _ in rows])
        ax.set_title(f"{h} frame{'s' if h > 1 else ''} ahead", fontsize=10)
        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", colors=INK)
    axes[1].set_yticklabels([])
    for ax in axes:
        ax.set_xlabel(f"Centroid velocity error, L2 ({UNIT})")
    axes[0].set_xlim(0, max(axes[0].get_xlim()[1], axes[1].get_xlim()[1]) * 1.18)
    fig.suptitle("Forecast error after 60 observed frames, free-running", x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    note = ("The small cube and the Large 5×5×5 (retrained) share the model, objective, input scaling, training windows and "
            "budget; only the input size (and its encoder) differs. v1 is the same 5×5×5 input as published, "
            "trained with raw inputs and an absolute target." if large else
            "v1 differs in input size and also in training setup (raw inputs, absolute target), so this is not yet "
            "a controlled size comparison.")
    caption(fig, f"{s['samples']:,} evaluation windows, identical for every method including v1. Linear is fitted on "
                 f"the small-cube latents. {note}")
    return save(fig, out, "fig5_headline")


def per_window(rdir, methods=("transformer", "true_persistence", "linear")):
    """{method: (windows, horizons) component RMSE}, plus the window ids, from per_sequence.csv."""
    raw = {}
    for r in read_csv(rdir / "per_sequence.csv"):
        if r["method"] in methods:
            raw.setdefault(r["method"], {}).setdefault(int(r["sample_index"]), {})[int(r["horizon"])] = float(r["rmse"])
    ids = sorted(next(iter(raw.values())))
    hs = sorted(raw[methods[0]][ids[0]])
    return {m: np.asarray([[raw[m][i][h] for h in hs] for i in ids]) for m in raw}, np.asarray(ids)


def divergent(rmse):
    """Boolean mask of windows whose error ever exceeds DIVERGE_RMSE."""
    return (rmse > DIVERGE_RMSE).any(axis=1)


def paired_compare(small_dir, large_dir, n_boot=2000, seed=0):
    """Small vs large on identical windows: L2 per horizon with bands, paired ratio with CI, with and without
    the large model's divergent windows."""
    S, ids_s = per_window(small_dir)
    L, ids_l = per_window(large_dir)
    if not np.array_equal(ids_s, ids_l):
        raise ValueError(f"window sets differ: {small_dir} vs {large_dir}")
    rng = np.random.default_rng(seed)
    n = len(ids_s)
    idx = rng.integers(0, n, size=(n_boot, n))
    sse_s, sse_l = 3 * S["transformer"] ** 2, 3 * L["transformer"] ** 2   # (windows, horizons), squared vector L2
    div = divergent(L["transformer"]) | divergent(S["transformer"])
    keep = ~div

    def l2(sse):
        return np.sqrt(sse.mean(0))

    def band(sse):
        b = np.sqrt(sse[idx].mean(1))
        return np.percentile(b, 2.5, 0), np.percentile(b, 97.5, 0)

    rb = np.sqrt(sse_l[idx].sum(1) / sse_s[idx].sum(1))
    return {"h": np.arange(1, sse_s.shape[1] + 1), "ids": ids_s, "div": div,
            "small": l2(sse_s), "large": l2(sse_l), "large_keep": l2(sse_l[keep]), "small_band": band(sse_s),
            "large_band": band(sse_l), "persistence": l2(3 * S["true_persistence"] ** 2),
            "linear_small": l2(3 * S["linear"] ** 2), "linear_large": l2(3 * L["linear"] ** 2),
            "ratio": np.sqrt(sse_l.sum(0) / sse_s.sum(0)), "ratio_lo": np.percentile(rb, 2.5, 0),
            "ratio_hi": np.percentile(rb, 97.5, 0), "ratio_keep": np.sqrt(sse_l[keep].sum(0) / sse_s[keep].sum(0)),
            "rmse_small": S["transformer"], "rmse_large": L["transformer"]}


def v1_curve(*summaries):
    for path in summaries:
        if path and (path / "summary.json").is_file():
            v1 = json.loads((path / "summary.json").read_text()).get("v1_per_horizon")
            if v1:
                return np.asarray([r["autoregressive_v1"]["global_centroid_l2"] for r in v1])
    return None


def small_vs_large_figure(settings, out):
    """settings: [(title, compare_dict, v1_curve_or_None, v1_note)]."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw={"width_ratios": [1, 1.3, 1], "wspace": 0.95})
    cl, cs, cp = SIZE_COLOR["large"], SIZE_COLOR["small"], COLOR["true_persistence"]
    for ax, (title, d, v1, _) in zip(axes[:2], settings):
        h, ends = d["h"], []
        ax.plot(h, d["persistence"] * SCALE, color=cp, lw=1.6)
        ends.append((d["persistence"][-1] * SCALE, "True persistence", cp))
        if v1 is not None:
            y = v1[:len(h)] * SCALE
            ax.plot(h[:len(y)], y, color=INK, lw=1.1, ls="--")
            ends.append((y[-1], "v1 published", INK, "--"))
        for key, c, lab in (("small", cs, SIZE_LABEL["small"]), ("large", cl, SIZE_LABEL["large"])):
            lo, hi = d[key + "_band"]
            ax.fill_between(h, lo * SCALE, hi * SCALE, color=c, alpha=0.16, lw=0)
            ax.plot(h, d[key] * SCALE, color=c, lw=2.2)
            ends.append((d[key][-1] * SCALE, lab, c))
        nd = int(d["div"].sum())
        if nd:
            ax.plot(h, d["large_keep"] * SCALE, color=cl, lw=1.4, ls=":")
            ends.append((d["large_keep"][-1] * SCALE, f"Large, {nd} divergent removed", cl, ":"))
        ax.set_xlim(1, h[-1])
        ax.set_ylim(0, None)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.set_xlabel("Frames ahead (forecast horizon)")
        ax.set_ylabel(f"Centroid velocity error, L2 ({UNIT})")
        ax.set_title(title)
        end_labels(ax, ends, h[-1], min_gap=0.06)
    ax = axes[2]
    for (title, d, _, _), ls in zip(settings, ("-", "--")):
        lab = title.split(",")[0].replace(" observed", "").replace(" forecast", "")
        ax.fill_between(d["h"], d["ratio_lo"], d["ratio_hi"], color=cl, alpha=0.14, lw=0)
        ax.plot(d["h"], d["ratio"], color=cl, lw=2, ls=ls)
        ax.annotate(lab, (d["h"][-1], d["ratio"][-1]), xytext=(5, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=INK, annotation_clip=False)
        if d["div"].any():
            ax.plot(d["h"], d["ratio_keep"], color=cl, lw=1.2, ls=":")
    ax.axhline(1.0, color=INK2, lw=1)
    ax.set_xscale("log")
    ticks = [1, 2, 5, 10, 20, 40, 79]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(1, 79)
    ax.set_ylim(0.8, None)
    ax.text(1.15, 1.2, "↑ small better", fontsize=8, color=INK2, va="bottom")
    ax.text(1.15, 0.86, "↓ large better", fontsize=8, color=INK2, va="top")
    ax.text(1.15, 2.3, "dotted: divergent windows removed", fontsize=8, color=INK2, va="top")
    ax.set_xlabel("Frames ahead (log scale)")
    ax.set_ylabel("Large (retrained) error ÷ small error")
    ax.set_title("Large (retrained) ÷ small, paired 95% interval")
    fig.suptitle("Small 3×3×3 vs Large 5×5×5 (retrained), identical training, free-running on identical windows", x=0.01,
                 ha="left", fontweight="bold", fontsize=12, y=1.02)
    notes = " ".join(n for *_, n in settings if n)
    caption(fig, "Both trained with the delta target and normalized inputs, 50 × 4,000 windows on MPS. Shaded: 95% "
                 "bootstrap interval over windows (ratio: paired, same windows). Divergent window: component RMSE "
                 f"above {DIVERGE_RMSE} m/s at any horizon (persistence and linear never exceed 0.089 m/s). {notes}")
    return save(fig, out, "fig6_small_vs_large")


def per_window_figure(settings, out):
    """settings: [(title, compare_dict)]. Paired scatter of final-horizon error per window."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw={"wspace": 0.3})
    for ax, (title, d) in zip(axes, settings):
        xs = np.sqrt(3) * d["rmse_small"][:, -1] * SCALE
        ys = np.sqrt(3) * d["rmse_large"][:, -1] * SCALE
        div = d["div"]
        ax.scatter(xs[~div], ys[~div], s=7, color=SIZE_COLOR["large"], alpha=0.35, lw=0)
        ax.scatter(xs[div], ys[div], s=46, facecolor="white", edgecolor=SIZE_COLOR["large"], lw=1.6, zorder=3)
        for i in np.flatnonzero(div):
            ax.annotate(f"window {d['ids'][i]}", (xs[i], ys[i]), xytext=(6, -2), textcoords="offset points",
                        fontsize=8, color=INK, va="top")
        lo = min(xs.min(), ys.min()) * 0.8
        hi = max(xs.max(), ys.max()) * 1.25
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        worse = 100 * (ys > xs).mean()
        med = np.median(ys / xs)
        ax.text(0.97, 0.04, f"large worse in {worse:.0f}% of windows\nmedian large ÷ small {med:.2f}\n"
                            f"{int(div.sum())} divergent (circled)", transform=ax.transAxes, va="bottom", ha="right",
                fontsize=8.5, color=INK)
        ax.annotate("equal error", (hi / 1.6, hi / 1.6), xytext=(4, -10), textcoords="offset points", fontsize=8,
                    color=INK2, rotation=45, ha="left", va="top")
        ax.set_xlabel(f"Small 3×3×3 error ({UNIT}, log)")
        ax.set_ylabel(f"Large 5×5×5 (retrained) error ({UNIT}, log)")
        ax.set_title(title)
    caption(fig, "Each dot is one evaluation window, scored at the final horizon (centroid L2 of that window). Above "
                 "the diagonal, the Large 5×5×5 (retrained) is worse on that window. 1,000 windows per panel, identical for both "
                 f"sizes. Divergent: component RMSE above {DIVERGE_RMSE} m/s at any horizon.")
    return save(fig, out, "fig7_per_window")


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
        large20 = a.rollouts_dir / f"large_{a.tag}_ctx60_h20_n1000"
        made.append(headline_figure(r20, a.output_dir, large20 if large20.is_dir() else None))
    pairs = [(lab, d) for lab, d in (("60 observed → 20 forecast", r20), ("1 observed → 79 forecast", r79)) if d.is_dir()]
    if pairs:
        made.append(ratio_figure(pairs, a.output_dir))
    l20, l79 = a.rollouts_dir / f"large_{a.tag}_ctx60_h20_n1000", a.rollouts_dir / f"large_{a.tag}_ctx1_h79_n1000"
    if all(d.is_dir() for d in (r20, r79, l20, l79)):
        c20, c79 = paired_compare(r20, l20), paired_compare(r79, l79)
        made.append(small_vs_large_figure(
            [("60 observed → 20 forecast, 1,000 windows", c20, v1_curve(r20), ""),
             ("1 observed → 79 forecast, 1,000 windows", c79, v1_curve(r79_100),
              "v1 (dashed, 1 → 79) was evaluated on 100 of these windows only.")], a.output_dir))
        made.append(per_window_figure([("60 → 20: error 20 frames ahead", c20),
                                       ("1 → 79: error 79 frames ahead", c79)], a.output_dir))
        for lab, c in (("60->20", c20), ("1->79", c79)):
            for hh in sorted({1, 5, 10, 20, int(c["h"][-1])} & set(c["h"].tolist())):
                k = hh - 1
                print(f"{lab} h{hh:<3d} small {c['small'][k]:.3e}  large {c['large'][k]:.3e}  ratio {c['ratio'][k]:.3f} "
                      f"[{c['ratio_lo'][k]:.3f}, {c['ratio_hi'][k]:.3f}]  without divergent {c['ratio_keep'][k]:.3f}  "
                      f"large w/o div {c['large_keep'][k]:.3e}  linear(large) {c['linear_large'][k]:.3e}  "
                      f"persistence {c['persistence'][k]:.3e}")
            print(f"{lab} divergent windows: {c['ids'][c['div']].tolist()}  "
                  f"(small-model divergences: {int(divergent(c['rmse_small']).sum())})")
    if a.runs_dir.is_dir():
        made.append(training_figure(a.runs_dir, a.output_dir))
    print(f"wrote {len(made)} figures (PNG + PDF) to {a.output_dir}: {', '.join(sorted(made))}")


if __name__ == "__main__":
    main()
