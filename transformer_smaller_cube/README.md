# v2 Transformer on Small-Cube Latents (planned)

> **Three-size study:** this is the **small (3×3×3)** input size. See "Version 2" in the
> root `README.md` for all three sizes (large 5×5×5, small 3×3×3, centroid only).

Part of the **v2** study (see the root `README.md`). Status: **planned. There is
no code here yet**; it depends on a trained `encoder_smaller_cube` model.

## Plan

Keep everything from v1 (`transformer/`) except the per-token latent:

| | v1 | v2 small cube |
| --- | --- | --- |
| Token features | 47 latent + x, y, z, relative time, parameter = 52 | 10 latent + same 5 metadata = **15** |
| Sequence | 80 frames × 26 x-positions = 2,080 tokens | same |
| Windows | `training_data.h5` / `validation_data.h5` | same windows, re-encoded |
| Decoder for scoring | v1 AttentionSE (375 → centre point) | small-cube decoder (81 → centre point) |

Steps:

1. Re-encode the **same** windows used by v1 (same `source_case`, start frame,
   y/z line) with the small-cube encoder, so the only change is the
   representation. The 81 inputs come from the 375 cube columns already in
   `Final_Cubed_OG_Data_wLatent`.
2. Train `OrderedTransformerV1` with `input_dim=15`. Keep the depth, width,
   optimiser and step budget from v1, and log wall time and validation loss
   against step.
3. Evaluate with `transformer/compare_v1_rollout.py`-style rollouts: the same
   sampled windows (seed 42), the same context/horizon settings (60→20 and 1→79),
   persistence and autoencoder-reconstruction references, and scoring against
   physical centroid velocities in m/s.

Note: the x-positions are 4 grid units apart, and so are cube points. A
radius-2 cube therefore shares 4 of its 5 x-planes with the neighbouring token's
cube; a radius-1 cube shares 2 of 3. Each token carries less information that
its neighbours already hold.
