"""Column names for the 3x3x3 (radius-1) cube inside the existing 5x5x5 cubes.

Existing cube files store 375 columns named
``velocity_dx_{o}_dy_{o}_dz_{o}_{x|y|z}`` with offsets o in m2, m1, 0, p1, p2.
The smaller cube keeps offsets m1, 0, p1 only: 27 points x 3 components = 81.
Order is dx-major, then dy, dz, then component, matching the 375-column order.
"""

OFFSETS = ("m1", "0", "p1")
COMPONENTS = ("x", "y", "z")
SMALL_CUBE_COLUMNS = tuple(
    f"velocity_dx_{dx}_dy_{dy}_dz_{dz}_{c}"
    for dx in OFFSETS for dy in OFFSETS for dz in OFFSETS for c in COMPONENTS
)
CENTER_COLUMNS = tuple(f"velocity_dx_0_dy_0_dz_0_{c}" for c in COMPONENTS)
INPUT_DIM = len(SMALL_CUBE_COLUMNS)  # 81
# The v1 encoder compresses 375 -> 47 (7.98x). 81 -> 10 (8.1x) is the closest
# match to that ratio; use --latent-dim 8 for 10.1x.
LATENT_DIM = 10
CENTER_INDEX = SMALL_CUBE_COLUMNS.index(CENTER_COLUMNS[0])  # first of 3 centre columns

# Full v1 5x5x5 cube order (375 columns) and where the 81 inner columns sit in it.
FULL_OFFSETS = ("m2", "m1", "0", "p1", "p2")
FULL_CUBE_COLUMNS = tuple(
    f"velocity_dx_{dx}_dy_{dy}_dz_{dz}_{c}"
    for dx in FULL_OFFSETS for dy in FULL_OFFSETS for dz in FULL_OFFSETS for c in COMPONENTS
)
INNER_IN_FULL = tuple(FULL_CUBE_COLUMNS.index(c) for c in SMALL_CUBE_COLUMNS)
