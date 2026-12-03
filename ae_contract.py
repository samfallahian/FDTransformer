"""GEN3 velocity scaling from LFM:TransformLatent.FloatConverter.

The frozen AE encodes/decodes scaled velocities, not physical m/s.
These fixed upstream bounds are independent of transformer feature statistics.
"""

import torch

VELOCITY_MIN_MPS = -0.197745
VELOCITY_MAX_MPS = 0.263599
VELOCITY_RANGE_MPS = VELOCITY_MAX_MPS - VELOCITY_MIN_MPS


def velocity_to_mps(decoded: torch.Tensor) -> torch.Tensor:
    """Undo upstream scaling without clipping or breaking autograd."""
    return decoded * VELOCITY_RANGE_MPS + VELOCITY_MIN_MPS
