# v2 Transformer on Centroid Velocities Only (planned)

> **Three-size study:** this is the **centroid-only (1×1×1)** input size. See "Version 2" in the
> root `README.md` for all three sizes (large 5×5×5, small 3×3×3, centroid only).

Part of the **v2** study (see the root `README.md`). Status: **planned. There is
no code here yet.**

## Plan

Remove the encoder entirely. Each token is the centroid's own velocity plus the
v1 metadata:

| | v1 | centroid only |
| --- | --- | --- |
| Token features | 47 latent + 5 metadata = 52 | vx, vy, vz (normalised) + 5 metadata = **8** |
| Encoder / decoder | AttentionSE | none: the model predicts velocity directly |
| Sequence | 80 × 26 = 2,080 tokens | same |

Steps:

1. Build HDF5 windows from the same source cases, start frames and y/z lines as
   v1. Read the centre-point velocity (`velocity_dx_0_dy_0_dz_0_{x,y,z}`, which
   equals the scaled `vx, vy, vz`) and z-score it with training-set statistics,
   saved with the dataset. Also normalise the x, y, z coordinates and the
   parameter with training-set statistics, so no feature dominates by scale.
2. Train `OrderedTransformerV1` with `input_dim=8` and 3 outputs, with the same
   model size and step budget as v1 and the small-cube run.
3. Score exactly as in v1: same windows, same horizons, persistence baseline,
   physical m/s velocities. With no autoencoder there is no reconstruction
   ceiling: the only error is forecast error after un-normalising and un-scaling.

This is the ablation that shows whether the encoder helps at all: if the
centroid-only model matches or beats v1, the cube and encoder cost compute
without adding predictive skill.
