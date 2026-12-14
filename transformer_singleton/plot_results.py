#!/usr/bin/env python3
"""Three-size figures for the v2 study: Singleton (centre only), Small 3×3×3, Large 5×5×5 (retrained).

All three sizes were trained by transformer_smaller_cube/train.py with identical settings
(--predict-delta --normalize, 50 epochs x 4,000 windows, effective batch 32, lr 1e-4, MPS)
and are scored on the same 400 validation windows against the same truth. Reads committed
results only (no GPU, no data directory needed):
  transformer_singleton/runs/singleton_centre3_delta_norm_e50x4000/history.csv
  transformer_smaller_cube/runs/small_latent10_delta_norm_e50x4000/history.csv
  transformer_smaller_cube/runs/large_latent47_delta_norm_e50x4000/history.csv

Figures (PNG for viewing, PDF for the paper; written to --output-dir, overwritten each run):
  figS1_training_three_sizes   teacher-forced final-frame error per epoch (log scale), the
                               ratio to each size's own linear baseline, and the final-epoch
                               error budget per size (codec ceiling, transformer, linear).

Free-running (rollout) three-size figures are added once the singleton rollouts exist.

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
from transformer_smaller_cube.plot_results import (COLOR, INK, INK2, SCALE, SIZE_COLOR, UNIT,  # noqa: E402
                                                   caption, end_labels, plt, read_csv, save, setup)
import matplotlib.ticker  # noqa: E402

RUNS = {"singleton": ROOT / "transformer_singleton/runs/singleton_centre3_delta_norm_e50x4000",
        "small": ROOT / "transformer_smaller_cube/runs/small_latent10_delta_norm_e50x4000",
        "large": ROOT / "transformer_smaller_cube/runs/large_latent47_delta_norm_e50x4000"}
NAME = {"singleton": "Singleton (centre only)", "small": "Small 3×3×3", "large": "Large 5×5×5 (retrained)"}
ORDER = ("singleton", "small", "large")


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


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "figures")
    a = p.parse_args(argv)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    setup()
    names = [training_figure(a.output_dir)]
    print(f"wrote {len(names)} figure(s) (PNG + PDF) to {a.output_dir}: {', '.join(names)}")


if __name__ == "__main__":
    main()
