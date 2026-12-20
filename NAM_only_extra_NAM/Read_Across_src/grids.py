"""
grids.py -- the search grid for the extra-NAM study.

ONE GRID, NARROW, and that is a decision rather than an omission. `NAM_only_cluster` carries a WIDE
grid as well, and widening rho_{i,t}'s axes there made its NESTED score WORSE (0.1141 narrow ->
0.1222 wide) while the in-sample maximum did not move: a bigger box bought nothing but optimism, and
the folds stopped agreeing about the best setting (3 distinct -> 10). Repeating that here would add
cost and confound the comparison this study exists to make, so the box is `models.GRIDS` verbatim.

WHAT THE PANEL SIZE DOES TO THE GRID, which is worth reporting in its own right:

                 |T| = 3          |T| = 4        because
  rho                  7                7        one axis, RHO
  rho_t              343             2401        one axis PER NAM -- 7^|T|
  rho_it              36               36        LAMBDA_P x RHO0 x ETA: DIMENSION-FREE in |T|

rho_{i,t} absorbs a new assay without a new hyperparameter; rho_t pays 7x for it. That asymmetry is
part of the argument, and it is also why rho_t carries ~98% of this study's compute and is run at only
the two conditions where it is the control.

The sizes above follow `models.GRIDS`, which slices its rho_t axes by `len(TEST_COLS)` -- so under
NAM4_MODE=off this file yields 7 / 343 / 36 and the bundle can reproduce `tuned.py` exactly.

ETA = 1 stays out, as everywhere else in the project. The statistic is anchor agreement, which reads
y_{i,t}, so at eta = 1 the link is odd about zero and the likelihood stops reading it -- the
degenerate point `verify.py` check 11 measures.
"""
import os, sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from data import TEST_COLS
from models import GRIDS

MODELS = ("rho", "rho_t", "rho_it")

NARROW = {m: dict(GRIDS[(m, "uniform")]) for m in MODELS}

# 2-4 settings per model: a deterministic smoke gate, not a search. The rho_t row is sliced by the
# panel size for the same reason models.GRIDS is -- a dead RHO4 axis would double the gate's cost and
# silently test nothing.
_TINY_RHO_T = {"RHO1": [2], "RHO2": [6], "RHO3": [2, 4], "RHO4": [4]}
TINY = {"rho":    {"RHO": [2, 4]},
        "rho_t":  {k: v for k, v in _TINY_RHO_T.items()
                   if k in ("RHO1", "RHO2", "RHO3", "RHO4")[:len(TEST_COLS)]},
        "rho_it": {"LAMBDA_P": [0, 0.5], "RHO0": [8], "ETA": [0.0]}}
# ETA = 0.0, NOT the 0.9 NAM_only_cluster's TINY uses. At eta = 0.9 under a uniform prior the belief
# saturates on the FIRST assay, so rho_{i,t} stops at the MIN_TESTS floor (assays = 1.0000) and never
# acquires NAM4 at all -- the gate would then report an identical Brier whether the synthetic assay
# reached the panel or not, which is exactly the silent-wrong-experiment failure the gate exists to
# catch. eta = 0 is also what both real searches actually choose.

CHOICES = {"narrow": NARROW, "tiny": TINY}

# no chemical parameter may appear in any grid -- the folder is NAM-only by definition, and stays so:
# the synthetic assay enters through the PANEL, never through a chemical hyperparameter.
CHEM_KEYS = ("LAMBDA_F", "LAMBDA_C", "ALPHA", "N_MIN")


def n_settings(grid):
    n = 1
    for v in grid.values():
        n *= len(v)
    return n


def verify():
    """No grid may mention a chemical parameter, and rho_t must free exactly one axis per NAM in the
    panel -- an axis short would silently leave that NAM's transfer strength inheriting RHO."""
    for name, G in CHOICES.items():
        for m in MODELS:
            bad = [k for k in G[m] if k in CHEM_KEYS]
            assert not bad, f"{name}/{m} reads chemical parameters {bad}"
        want = {("RHO1", "RHO2", "RHO3", "RHO4")[:len(TEST_COLS)]}
        got = tuple(sorted(G["rho_t"]))
        assert got == tuple(sorted(next(iter(want)))), f"{name}/rho_t frees {got}, not one axis per NAM"
    assert n_settings(NARROW["rho_it"]) == 36, "rho_it's grid must not change with the panel size"

    print(f"grids: |T| = {len(TEST_COLS)} ({', '.join(TEST_COLS)}); rho_t frees one axis per NAM and "
          f"no grid\n       reads a chemical parameter ✓")
    for name in ("narrow", "tiny"):
        print(f"  {name:7} " + "   ".join(f"{m} {n_settings(CHOICES[name][m]):5d}" for m in MODELS)
              + f"   total {sum(n_settings(CHOICES[name][m]) for m in MODELS):6d}")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    verify()
