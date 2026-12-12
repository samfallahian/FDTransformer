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

1. Use the same windows as v1 and the small cube. No new data pass is needed:
   - `transformer_smaller_cube/index_v1_windows.py` has already recovered every
     v1 window (250,000 training, 2,000 validation);
   - the latent field (`field_latent10_ft1/<case>/centre.npy`) already stores the
     scaled centre velocity at every grid point and frame.

   z-score the velocity with training-set statistics, saved with the run.
   Keep the 5 metadata features in v1's raw units, as the other two sizes do,
   so the input representation is the only thing that changes.
2. Train `OrderedTransformerV1` with `input_dim=8` and 3 outputs, with the same
   model size and step budget as v1 and the small-cube run.
3. Score exactly as in v1: same windows, same horizons, persistence baseline,
   physical m/s velocities. With no autoencoder there is no reconstruction
   ceiling: the only error is forecast error after un-normalising and un-scaling.

Note that v1 and the small cube are trained on error in latent space, not on
the scored velocity error. This model trains directly on velocity and has no
encoder floor, so it may not follow the large → small trend in either direction.

This is the ablation that shows whether the encoder helps at all: if the
centroid-only model matches or beats v1, the cube and encoder cost compute
without adding predictive skill.
