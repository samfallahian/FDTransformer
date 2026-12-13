#!/usr/bin/env python3
"""Identity "codec" for the singleton (centre-only) input size.

The singleton transformer works directly on the scaled centre velocity (u, v, w):
there is no encoder, so its "latent" is the velocity itself. The shared training
and rollout code (``transformer_smaller_cube/train.py``, ``rollout.py``) talks to
a codec only through ``latent_dim`` and ``decode()``. This module supplies one that
passes values through unchanged, so the singleton runs through exactly the same
code path as the small and large sizes.

With this codec, by construction:
  - "latent persistence" is identical to true persistence (no codec error), and
  - the reconstruction ceiling is exactly 0.

Write the TorchScript file the singleton field points at (committed to the repo,
so its sha256 in the field manifest is stable):

    python transformer_singleton/identity_decoder.py \
        --output transformer_singleton/identity_decoder_scripted.pt
"""
import argparse
from pathlib import Path

import torch
from torch import nn

LATENT_DIM = 3                      # u, v, w at the centre point (scaled cube units)
DEFAULT_PATH = Path(__file__).resolve().parent / "identity_decoder_scripted.pt"


class IdentityDecoder(nn.Module):
    """Pass-through codec with the interface the shared code expects."""

    latent_dim: int
    centre_index: int

    def __init__(self, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.latent_dim = latent_dim
        self.centre_index = 0       # the decoded vector *is* the centre velocity

    @torch.jit.export
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return x

    @torch.jit.export
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z


def write_scripted(path=DEFAULT_PATH):
    """Script and save the identity decoder; returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.script(IdentityDecoder().eval()).save(str(path))
    return path


def check_identity(path, n=1000, seed=0):
    """Load a scripted decoder and confirm it is a 3-wide identity. Returns the max abs error (must be 0)."""
    dec = torch.jit.load(str(path), map_location="cpu").eval()
    if int(dec.latent_dim) != LATENT_DIM:
        raise ValueError(f"{path}: latent_dim {dec.latent_dim}, expected {LATENT_DIM}")
    x = torch.randn(n, LATENT_DIM, generator=torch.Generator().manual_seed(seed))
    with torch.no_grad():
        err = float((dec.decode(x) - x).abs().max())
    if err != 0.0:
        raise ValueError(f"{path} is not an identity decoder (max abs error {err})")
    return err


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, default=DEFAULT_PATH)
    a = p.parse_args(argv)
    path = write_scripted(a.output)
    check_identity(path)
    print(f"wrote {path} (identity, latent_dim {LATENT_DIM})")


if __name__ == "__main__":
    main()
