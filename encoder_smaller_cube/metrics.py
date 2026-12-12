"""Error metrics, using the project's existing definitions verbatim.

``errors`` is imported from ``performance_experiments/autoencoder_baseline.py``
(the v1 autoencoder centroid baseline), so every v2 number uses the same four
quantities, in m/s:

- ``global_centroid_l2``  sqrt(mean squared velocity-vector error norm)  (L2, RMS)
- ``mean_centroid_l2``    mean velocity-vector error norm                (L2, mean)
- ``component_rmse``      sqrt(mean squared component error)             (RMSE)
- ``component_mae``       mean absolute component error                  (absolute)

Scaled cube values are converted to m/s with ``helpers.TransformLatent.FloatConverter``
(physical = (scaled - shift) / scale), as in ``transformer/compare_v1_baselines.decode``.
Unconverted scaled centre values match the stored ``original_v*`` columns to
within 3e-8 m/s (checked on 6p4/0500), so m/s errors against unconverted cube
values are faithful to errors against the physical originals.
"""
import numpy as np

from helpers.TransformLatent import FloatConverter
from performance_experiments.autoencoder_baseline import errors

CONVERTER = FloatConverter()
METRIC_KEYS = ("global_centroid_l2", "mean_centroid_l2", "component_rmse", "component_mae")


def to_ms(scaled):
    return (np.asarray(scaled, dtype=np.float64) - CONVERTER.shift) / CONVERTER.scale


def point_metrics(pred_scaled, truth_scaled):
    """Metrics over every 3-component point in (N, P*3) or (N, 3) scaled arrays, in m/s."""
    pred, truth = to_ms(pred_scaled).reshape(-1, 3), to_ms(truth_scaled).reshape(-1, 3)
    return errors(pred, truth)


def centre_metrics(pred_scaled, truth_scaled, centre_index):
    """Metrics at the cube centre (the quantity the transformer is scored on)."""
    sl = slice(centre_index, centre_index + 3)
    return point_metrics(np.asarray(pred_scaled)[:, sl], np.asarray(truth_scaled)[:, sl])


def fmt(metrics):
    return " ".join(f"{k}={metrics[k]:.3e}" for k in METRIC_KEYS)
