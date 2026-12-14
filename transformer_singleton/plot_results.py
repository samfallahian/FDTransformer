#!/usr/bin/env python3
"""Three-size figures for the v2 study: Singleton (centre only), Small 3×3×3, Large 5×5×5 (retrained).

All three sizes were trained by transformer_smaller_cube/train.py with identical settings
(--predict-delta --normalize, 50 epochs x 4,000 windows, effective batch 32, lr 1e-4, MPS)
and are scored on the same 400 validation windows (teacher-forced) and the same 1,000 v1
evaluation windows (free-running) against the same truth. Reads committed results only
(no GPU, no data directory needed):
  runs:     transformer_singleton/runs/singleton_centre3_delta_norm_e50x4000/history.csv
            transformer_smaller_cube/runs/{small_latent10,large_latent47}_delta_norm_e50x4000/history.csv
  rollouts: transformer_singleton/rollouts/singleton_delta_norm_e50_<setting>/
            transformer_smaller_cube/rollouts/{,large_}delta_norm_e50_<setting>/
            (per_sequence.csv, summary.json; settings ctx60_h20_n1000, ctx1_h79_n1000, ctx1_h79_n100)

Figures (PNG for viewing, PDF for the paper; written to --output-dir, overwritten each run):
  figS1_training_three_sizes   teacher-forced final-frame error per epoch (log scale), the
                               ratio to each size's own linear baseline, and the final-epoch
                               error budget per size (codec ceiling, transformer, linear).
  figS2_rollouts_three_sizes   free-running error vs horizon, 60->20 and 1->79 (1,000 windows),
                               all three sizes with 95% bootstrap bands, persistence, the
                               singleton's linear model, v1 (published) dashed.
  figS3_paired_ratios          singleton / small and singleton / large error ratio vs horizon,
                               paired 95% bootstrap interval, both settings.
  figS4_per_window             per-window final-horizon error, singleton vs small and vs large
                               (paired scatter), divergent windows circled.
  figS5_headline               bars at the first and last horizon of both settings, all methods.

Paired statistics (ratios with intervals, divergent windows) are printed to the console.
Divergent window: component RMSE above 0.1 m/s at any horizon (DIVERGE_RMSE, as in
transformer_smaller_cube/plot_results.py).

Colours and helpers come from transformer_smaller_cube/plot_results.py: input size is an
ordinal one-hue blue ramp (singleton #84b9f3, small #257de0, large #0e3d7e, validated with
--ordinal), linear is orange, true persistence aqua, the codec ceiling neutral grey.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from transformer_smaller_cube.plot_results import (COLOR, DIVERGE_RMSE, INK, INK2, SCALE, SIZE_COLOR,  # noqa: E402
                                                   UNIT, caption, divergent, end_labels, per_window, plt,
                                                   read_csv, save, setup, v1_curve)
import matplotlib.ticker  # noqa: E402

RUNS = {"singleton": ROOT / "transformer_singleton/runs/singleton_centre3_delta_norm_e50x4000",
        "small": ROOT / "transformer_smaller_cube/runs/small_latent10_delta_norm_e50x4000",
        "large": ROOT / "transformer_smaller_cube/runs/large_latent47_delta_norm_e50x4000"}
NAME = {"singleton": "Singleton (centre only)", "small": "Small 3×3×3", "large": "Large 5×5×5 (retrained)"}
ORDER = ("singleton", "small", "large")
ROLLOUTS = {"singleton": ROOT / "transformer_singleton/rollouts/singleton_delta_norm_e50_{}",
            "small": ROOT / "transformer_smaller_cube/rollouts/delta_norm_e50_{}",
            "large": ROOT / "transformer_smaller_cube/rollouts/large_delta_norm_e50_{}"}
SETTINGS = (("ctx60_h20_n1000", "60 observed → 20 forecast", "ctx60_h20_n1000"),
            ("ctx1_h79_n1000", "1 observed → 79 forecast", "ctx1_h79_n100"))   # (setting, title, v1 source)


def history(size):
    rows = read_csv(RUNS[size] / "history.csv")
    col = lambda k: np.asarray([float(r[k]) for r in rows])  # noqa: E731
    return {"epoch": col("epoch").astype(int),
            "tf": col("final_transformer_global_centroid_l2"),
            "linear": col("final_linear_global_centroid_l2"),
            "persistence": col("final_persistence_global_centroid_l2"),
            "ceiling": col("final_reconstruction_global_centroid_l2")}


def training_figure(out):
    h = {s: history(s) for s in ORDER}
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 4.8), gridspec_kw={"width_ratios": [1.15, 1.15, 1.0]})
    fig.subplots_adjust(wspace=0.95)

    # A: transformer error per epoch, log scale, with persistence (identical for all sizes)
    ax = axes[0]
    ends = []
    for s in ORDER:
        ax.plot(h[s]["epoch"], h[s]["tf"] * SCALE, color=SIZE_COLOR[s], lw=2.2)
        ends.append((h[s]["tf"][-1] * SCALE, NAME[s], SIZE_COLOR[s]))
    pers = h["singleton"]["persistence"][-1] * SCALE
    ax.axhline(pers, color=COLOR["true_persistence"], lw=1.2, zorder=1)
    ends.append((pers, "True persistence", COLOR["true_persistence"]))
    ax.set_yscale("log")
    ax.set_xlim(1, 50)
    ax.set_ylim(1.0, 6.0)
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([1, 1.5, 2, 3, 4, 5]))
    ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Epoch (125 optimiser steps each)")
    ax.set_ylabel(f"Centroid velocity error, L2 ({UNIT}, log)")
    ax.set_title("Transformer one-step error, final frame")
    end_labels(ax, ends, 50, log=True, min_gap=0.06)

    # B: ratio to each size's own teacher-forced linear baseline
    ax = axes[1]
    ends = []
    for s in ORDER:
        r = h[s]["tf"] / h[s]["linear"]
        ax.plot(h[s]["epoch"], r, color=SIZE_COLOR[s], lw=2.2)
        ends.append((r[-1], f"{NAME[s]}  {r[-1]:.2f}", SIZE_COLOR[s]))
    ax.axhline(1.0, color=INK2, lw=1.0, zorder=1)
    ax.text(49, 1.03, "↑ linear better", ha="right", va="bottom", fontsize=8, color=INK2)
    ax.text(49, 0.97, "↓ transformer better", ha="right", va="top", fontsize=8, color=INK2)
    ax.set_xlim(1, 50)
    ax.set_ylim(0.5, 4.0)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.5, 0.7, 1, 1.5, 2, 3, 4]))
    ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Transformer error ÷ own linear baseline (log)")
    ax.set_title("Against each size's linear model")
    end_labels(ax, ends, 50, log=True, min_gap=0.06)

    # C: final-epoch error budget per size
    ax = axes[2]
    bars = (("ceiling", "Codec ceiling", "#9c9c9c"), ("tf", "Transformer", None), ("linear", "Linear", COLOR["linear"]))
    w = 0.24
    for i, s in enumerate(ORDER):
        for j, (key, _, c) in enumerate(bars):
            v = h[s][key][-1] * SCALE
            x = i + (j - 1) * (w + 0.06)
            ax.bar(x, v, width=w, color=c or SIZE_COLOR[s], zorder=2)
            ax.annotate(f"{v:.2f}", (x, v), xytext=(0, 3), textcoords="offset points", ha="center",
                        va="bottom", fontsize=7, color=INK)
    ax.axhline(pers, color=COLOR["true_persistence"], lw=1.2, zorder=1)
    ax.annotate("true persistence", (2.45, pers), xytext=(0, 3), textcoords="offset points", ha="right",
                va="bottom", fontsize=8, color=INK2)
    ax.set_axisbelow(True)
    ax.set_xticks(range(3), ["Singleton", "Small\n3×3×3", "Large 5×5×5\n(retrained)"])
    ax.set_ylim(0, 4.8)
    ax.set_ylabel(f"Final-frame L2 ({UNIT})")
    ax.set_title("Epoch 50: ceiling | transformer | linear")
    ax.grid(axis="x", visible=False)

    fig.suptitle("Three input sizes, identical training: teacher-forced one-step error", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", y=1.04)
    caption(fig, "Teacher-forced one-step prediction (true previous frames as input), 400 validation windows, final "
                 "frame of each window; all three trained with the delta target and normalized inputs, 50 × 4,000 "
                 "windows on MPS. Each size's linear baseline is fitted on its own inputs (singleton: true velocities; "
                 "small: decoded 10-latent codec; large: decoded v1 47-latent codec), so the bars differ. Codec ceiling: "
                 "error of decoding the true latent (0 for the singleton, which has no codec). In panel C the bars in "
                 "each group are, left to right: codec ceiling (grey), transformer (blue), linear (orange).")
    return save(fig, out, "figS1_training_three_sizes")


def rollout_dir(size, setting):
    return Path(str(ROLLOUTS[size]).format(setting))


def three_way(setting, n_boot=2000, seed=0):
    """All three sizes on identical windows: L2 per horizon with bands, paired singleton ratios with CI."""
    R, ids = {}, None
    for size in ORDER:
        R[size], i = per_window(rollout_dir(size, setting))
        if ids is not None and not np.array_equal(ids, i):
            raise ValueError(f"window sets differ for {setting}: {size}")
        ids = i
    rng = np.random.default_rng(seed)
    n = len(ids)
    idx = rng.integers(0, n, size=(n_boot, n))
    sse = {s: 3 * R[s]["transformer"] ** 2 for s in ORDER}           # (windows, horizons), squared vector L2
    div = {s: divergent(R[s]["transformer"]) for s in ORDER}
    l2 = lambda x: np.sqrt(x.mean(0))  # noqa: E731

    def band(x):
        b = np.sqrt(x[idx].mean(1))
        return np.percentile(b, 2.5, 0), np.percentile(b, 97.5, 0)

    def ratio(a, b):
        keep = ~(div[a] | div[b])
        rb = np.sqrt(sse[a][idx].sum(1) / sse[b][idx].sum(1))
        return {"mid": np.sqrt(sse[a].sum(0) / sse[b].sum(0)), "lo": np.percentile(rb, 2.5, 0),
                "hi": np.percentile(rb, 97.5, 0), "keep": np.sqrt(sse[a][keep].sum(0) / sse[b][keep].sum(0)),
                "worse": (sse[a][:, -1] > sse[b][:, -1]).mean()}

    keep_large = ~div["large"]
    return {"h": np.arange(1, sse["singleton"].shape[1] + 1), "ids": ids, "div": div,
            "l2": {s: l2(sse[s]) for s in ORDER}, "band": {s: band(sse[s]) for s in ORDER},
            "large_keep": l2(sse["large"][keep_large]),
            "persistence": l2(3 * R["singleton"]["true_persistence"] ** 2),
            "linear": l2(3 * R["singleton"]["linear"] ** 2),
            "vs_small": ratio("singleton", "small"), "vs_large": ratio("singleton", "large"),
            "final": {s: np.sqrt(3) * R[s]["transformer"][:, -1] for s in ORDER}}


def rollouts_figure(data, out):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    fig.subplots_adjust(wspace=0.7)
    for ax, (setting, title, v1src) in zip(axes, SETTINGS):
        d = data[setting]
        h = d["h"]
        ends = []
        for s in ORDER:
            lo, hi = d["band"][s]
            ax.fill_between(h, lo * SCALE, hi * SCALE, color=SIZE_COLOR[s], alpha=0.18, lw=0)
            ax.plot(h, d["l2"][s] * SCALE, color=SIZE_COLOR[s], lw=2.2)
            ends.append((d["l2"][s][-1] * SCALE, NAME[s], SIZE_COLOR[s]))
        nd = int(d["div"]["large"].sum())
        if nd:
            ax.plot(h, d["large_keep"] * SCALE, color=SIZE_COLOR["large"], lw=1.4, ls=":")
            ends.append((d["large_keep"][-1] * SCALE, f"Large, {nd} divergent removed", SIZE_COLOR["large"], ":"))
        ax.plot(h, d["persistence"] * SCALE, color=COLOR["true_persistence"], lw=1.5)
        ends.append((d["persistence"][-1] * SCALE, "True persistence", COLOR["true_persistence"]))
        ax.plot(h, d["linear"] * SCALE, color=COLOR["linear"], lw=1.5)
        ends.append((d["linear"][-1] * SCALE, "Linear (singleton inputs)", COLOR["linear"]))
        v1 = v1_curve(rollout_dir("singleton", v1src))
        if v1 is not None:
            ax.plot(np.arange(1, len(v1) + 1), v1 * SCALE, color=INK, lw=1.1, ls="--")
            ends.append((v1[-1] * SCALE, "v1 published", INK, "--"))
        ax.set_xlim(1, h[-1])
        ax.set_ylim(0, None)
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2 if h[-1] <= 20 else 10))
        ax.set_xlabel("Frames ahead (forecast horizon)")
        ax.set_ylabel(f"Centroid velocity error, L2 ({UNIT})")
        ax.set_title(f"{title}, 1,000 windows")
        end_labels(ax, ends, h[-1], min_gap=0.06)
    fig.suptitle("Three input sizes, identical training: free-running forecast error", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", y=1.04)
    caption(fig, "All sizes trained with the delta target and normalized inputs, 50 × 4,000 windows on MPS, and rolled "
                 "out on the same v1 evaluation windows. Shaded: 95% bootstrap interval over windows. Linear: the "
                 "free-running least-squares model on the singleton's true velocities (with one observed frame it "
                 "equals persistence). Divergent window: component RMSE above "
                 f"{DIVERGE_RMSE} m/s at any horizon. v1 (dashed) in the 1 → 79 panel was evaluated on 100 of these "
                 "windows only.")
    return save(fig, out, "figS2_rollouts_three_sizes")


def ratio_figure(data, out):
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.6))
    fig.subplots_adjust(wspace=0.9)
    for ax, (setting, title, _) in zip(axes, SETTINGS):
        d = data[setting]
        h = d["h"]
        ends = []
        for key, s, lab in (("vs_small", "small", "÷ Small 3×3×3"), ("vs_large", "large", "÷ Large (retrained)")):
            r = d[key]
            ax.fill_between(h, r["lo"], r["hi"], color=SIZE_COLOR[s], alpha=0.18, lw=0)
            ax.plot(h, r["mid"], color=SIZE_COLOR[s], lw=2.2)
            ends.append((r["mid"][-1], f"{lab}  {r['mid'][-1]:.2f}", SIZE_COLOR[s]))
        if d["div"]["large"].any():
            r = d["vs_large"]["keep"]
            ax.plot(h, r, color=SIZE_COLOR["large"], lw=1.4, ls=":")
            ends.append((r[-1], f"÷ Large, divergent removed  {r[-1]:.2f}", SIZE_COLOR["large"], ":"))
        ax.axhline(1.0, color=INK2, lw=1.0, zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(1, h[-1])
        ax.set_ylim(0.5, 1.3)
        ticks = [1, 2, 5, 10, 20] + ([40, 79] if h[-1] > 20 else [])
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.text(1.1, 1.27, "↑ singleton worse", fontsize=8, color=INK2, va="top")
        ax.text(1.1, 0.53, "↓ singleton better", fontsize=8, color=INK2, va="bottom")
        ax.set_xlabel("Frames ahead (log scale)")
        ax.set_ylabel("Singleton error ÷ other size's error")
        ax.set_title(f"{title}, paired 95% interval")
        end_labels(ax, ends, h[-1], min_gap=0.07)
    fig.suptitle("Singleton relative to the small and large inputs, same windows", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", y=1.04)
    caption(fig, "Ratio of global centroid L2 over the same 1,000 windows at each horizon; shaded: paired bootstrap 95% "
                 "interval (windows resampled together). Dotted: the large model's divergent windows removed "
                 f"(component RMSE above {DIVERGE_RMSE} m/s at any horizon; the singleton has none).")
    return save(fig, out, "figS3_paired_ratios")


def per_window_figure(data, out):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.6), gridspec_kw={"wspace": 0.32, "hspace": 0.38})
    for col, (setting, title, _) in enumerate(SETTINGS):
        d = data[setting]
        hz = int(d["h"][-1])
        for row, other in enumerate(("small", "large")):
            ax = axes[row, col]
            xs, ys = d["final"][other] * SCALE, d["final"]["singleton"] * SCALE
            div = d["div"][other] | d["div"]["singleton"]
            ax.scatter(xs[~div], ys[~div], s=7, color=SIZE_COLOR[other], alpha=0.4, lw=0)
            ax.scatter(xs[div], ys[div], s=46, facecolor="white", edgecolor=SIZE_COLOR[other], lw=1.6, zorder=3)
            for n_, i in enumerate(np.flatnonzero(div)):         # alternate below/above so neighbours don't collide
                ax.annotate(f"window {d['ids'][i]}", (xs[i], ys[i]), xytext=(-4, -8 if n_ % 2 == 0 else 8),
                            textcoords="offset points", fontsize=8, color=INK, ha="right",
                            va="top" if n_ % 2 == 0 else "bottom")
            lo, hi = min(xs.min(), ys.min()) * 0.8, max(xs.max(), ys.max()) * 1.25
            ax.plot([lo, hi], [lo, hi], color=INK2, lw=1)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal")
            ax.text(0.97, 0.04, f"singleton worse in {100 * (ys > xs).mean():.0f}% of windows\n"
                                f"median singleton ÷ {other} {np.median(ys / xs):.2f}\n"
                                + (f"{int(div.sum())} divergent (circled)" if div.any() else "no divergent windows"),
                    transform=ax.transAxes, va="bottom",
                    ha="right", fontsize=8.5, color=INK)
            ax.set_xlabel(f"{NAME[other]} error ({UNIT}, log)")
            ax.set_ylabel(f"Singleton error ({UNIT}, log)")
            ax.set_title(f"{title.split(',')[0].replace(' observed', '').replace(' forecast', '')}: "
                         f"{hz} frames ahead")
    caption(fig, "Each dot is one evaluation window, scored at the final horizon (centroid L2 of that window). Below the "
                 "diagonal the singleton is better on that window. 1,000 windows per panel, identical for all sizes. "
                 f"Divergent: component RMSE above {DIVERGE_RMSE} m/s at any horizon (all are the large model's).")
    return save(fig, out, "figS4_per_window")


def headline_figure(data, out):
    panels = [("ctx60_h20_n1000", 1), ("ctx60_h20_n1000", 20), ("ctx1_h79_n1000", 1), ("ctx1_h79_n1000", 79)]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4), sharey=True, gridspec_kw={"wspace": 0.25})
    rows = [(NAME["singleton"], SIZE_COLOR["singleton"]), (NAME["small"], SIZE_COLOR["small"]),
            (NAME["large"], SIZE_COLOR["large"]), ("Linear (singleton inputs)", COLOR["linear"]),
            ("True persistence", COLOR["true_persistence"]), ("v1 published (5×5×5)", "#666666")]
    for ax, (setting, hz) in zip(axes, panels):
        d = data[setting]
        k = hz - 1
        vals = [d["l2"]["singleton"][k], d["l2"]["small"][k], d["l2"]["large"][k], d["linear"][k],
                d["persistence"][k]]
        v1 = v1_curve(rollout_dir("singleton", setting)) if setting.startswith("ctx60") else None
        vals.append(v1[k] if v1 is not None else np.nan)
        y = np.arange(len(rows))[::-1]
        for yi, v, (_, c) in zip(y, vals, rows):
            if np.isfinite(v):
                ax.barh(yi, v * SCALE, height=0.62, color=c, zorder=2)
                ax.annotate(f"{v * SCALE:.2f}", (v * SCALE, yi), xytext=(4, 0), textcoords="offset points",
                            va="center", fontsize=8, color=INK)
            else:
                ax.annotate("not on these windows", (0, yi), xytext=(4, 0), textcoords="offset points",
                            va="center", fontsize=7.5, color=INK2)
        ax.set_yticks(y, [r[0] for r in rows])
        ax.set_axisbelow(True)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(v for v in vals if np.isfinite(v)) * SCALE * 1.22)
        ax.set_xlabel(f"L2 ({UNIT})")
        lab = "60 observed" if setting.startswith("ctx60") else "1 observed"
        ax.set_title(f"{lab}, {hz} frame{'s' if hz > 1 else ''} ahead")
    fig.suptitle("Free-running forecast error at the first and last horizon, 1,000 windows", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", y=1.05)
    caption(fig, "Same 1,000 v1 evaluation windows for every bar in a panel. Linear: free-running least squares on the "
                 "singleton's true velocities. v1 (published) is shown where it was evaluated on the same windows "
                 "(60 → 20); for 1 → 79 it exists only on 100 of them (see the singleton README).")
    return save(fig, out, "figS5_headline")


def print_stats(data):
    for setting, title, v1src in SETTINGS:
        d = data[setting]
        print(f"\n== {title} ({len(d['ids'])} windows)")
        for hz in sorted({1, 5, 10, 20, int(d["h"][-1])}):
            k = hz - 1
            a, b = d["vs_small"], d["vs_large"]
            print(f"h{hz:<3d} singleton {d['l2']['singleton'][k]:.3e}  small {d['l2']['small'][k]:.3e}  "
                  f"large {d['l2']['large'][k]:.3e} (w/o div {d['large_keep'][k]:.3e})  linear {d['linear'][k]:.3e}  "
                  f"persistence {d['persistence'][k]:.3e} | S/small {a['mid'][k]:.3f} [{a['lo'][k]:.3f}, {a['hi'][k]:.3f}]"
                  f"  S/large {b['mid'][k]:.3f} [{b['lo'][k]:.3f}, {b['hi'][k]:.3f}] w/o div {b['keep'][k]:.3f}")
        print("divergent windows:", {s: d["ids"][d["div"][s]].tolist() for s in ORDER})
        print(f"final horizon: singleton worse than small in {100 * d['vs_small']['worse']:.1f}% of windows, "
              f"than large in {100 * d['vs_large']['worse']:.1f}%")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "figures")
    a = p.parse_args(argv)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    setup()
    names = [training_figure(a.output_dir)]
    if all(rollout_dir(sz, st).is_dir() for sz in ORDER for st, _, _ in SETTINGS):
        data = {st: three_way(st) for st, _, _ in SETTINGS}
        names += [rollouts_figure(data, a.output_dir), ratio_figure(data, a.output_dir),
                  per_window_figure(data, a.output_dir), headline_figure(data, a.output_dir)]
        print_stats(data)
    print(f"wrote {len(names)} figure(s) (PNG + PDF) to {a.output_dir}: {', '.join(names)}")


if __name__ == "__main__":
    main()
