"""Plot per-window distributions from an existing rollout per-sequence CSV."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch


METHODS = (("autoregressive_v1", "Transformer", "#3977b7"),
           ("fixed_persistence", "Persistence", "#e68b36"),
           ("decoded_target", "Autoencoder", "#55a868"))
METRICS = (("mean_vector_l2", "Mean centroid vector L2"),
           ("rmse", "Component RMSE"), ("mae", "Component MAE"))


def select_data(data, horizons, sample_count=None, seed=42):
    frames = [data.loc[data.horizon == h] for h in horizons]
    samples = [set(frame.sample_index) for frame in frames]
    if not samples[0] or any(s != samples[0] for s in samples) or any(
        len(frame) != len(samples[0]) for frame in frames
    ):
        raise ValueError("Every horizon must contain the same unique sample indices")
    if sample_count is not None:
        if sample_count < 1 or sample_count > len(samples[0]):
            raise ValueError("Sample count must be between 1 and the number of available windows")
        selected = np.random.default_rng(seed).choice(sorted(samples[0]), sample_count, replace=False)
        data = data.loc[data.sample_index.isin(selected)]
    return data.loc[data.horizon.isin(horizons)]


def select_horizons(data, all_horizons, start=None, end=None):
    if not all_horizons and (start is not None or end is not None):
        raise ValueError("Horizon bounds require --all-horizons")
    if start is not None and end is not None and start > end:
        raise ValueError("Start horizon must not exceed end horizon")
    horizons = sorted(data.horizon.unique()) if all_horizons else [1, 20]
    horizons = [h for h in horizons if (start is None or h >= start) and (end is None or h <= end)]
    if not horizons:
        raise ValueError("No horizons found in the selected range")
    return horizons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--all-horizons", action="store_true", help="Plot every available horizon")
    parser.add_argument("--start-horizon", type=int, help="First horizon to plot (inclusive)")
    parser.add_argument("--end-horizon", type=int, help="Last horizon to plot (inclusive)")
    parser.add_argument("--samples", type=int, help="Number of windows to sample without replacement")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve() == args.csv.resolve():
        raise FileExistsError(f"Output already exists or is the input: {args.output}")
    data = pd.read_csv(args.csv)
    horizons = select_horizons(data, args.all_horizons, args.start_horizon, args.end_horizon)
    data = select_data(data, horizons, args.samples, args.seed)
    sample_count = data.sample_index.nunique()
    fig, axes = plt.subplots(3, 1, figsize=(14, 9)) if args.all_horizons else plt.subplots(1, 3, figsize=(13, 4.5))
    for ax, (metric, title) in zip(axes, METRICS):
        for offset, (method, _, color) in zip((-0.23, 0, 0.23), METHODS):
            values = [data.loc[data.horizon == h, f"{method}_{metric}"].to_numpy() for h in horizons]
            if any(len(v) == 0 or not np.isfinite(v).all() or (v <= 0).any() for v in values):
                raise ValueError(f"Missing, non-finite or non-positive values for {method} {metric}")
            boxes = ax.boxplot(values, positions=np.arange(len(horizons)) + offset, widths=0.2,
                               patch_artist=True, showfliers=False, whis=1.5)
            for box in boxes["boxes"]:
                box.set_facecolor(color)
            for median in boxes["medians"]:
                median.set_color("black")
        ax.set_yscale("log")
        ax.set_xticks(range(len(horizons)), [str(h) for h in horizons])
        ax.set(title=title, xlabel="Forecast horizon (frames)", ylabel="Error vs physical centroid (m/s)")
        ax.grid(axis="y", alpha=0.25)
    fig.legend(handles=[Patch(facecolor=c, label=label) for _, label, c in METHODS],
               loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.94))
    fig.suptitle(f"Physical-centroid rollout: {sample_count:,} sampled windows")
    fig.text(0.5, 0.01, "Boxes: 25th–75th percentile; line: median; whiskers: 1.5 × IQR; outliers hidden. Log scale.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.86))
    fig.savefig(args.output, dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()