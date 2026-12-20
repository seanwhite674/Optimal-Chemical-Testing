"""
grids.py -- the search grids for the NAM-only study.

`models.GRIDS` is NOT modified. `Read_Across_src/tuned.py` asserts against it and the chemical-prior
runs' settings-count parity depends on it, so the widened axes live here as a local override.

TWO GRIDS, AND THEY MEASURE DIFFERENT THINGS.

  NARROW  models.GRIDS[(m, "uniform")] verbatim: 7 / 343 / 36 settings. Keeps parity with the
          chemical-prior runs, so the optimism columns of the two priors are charged for searches of
          comparable size and can be compared directly.

  WIDE    the same, except rho_it's three axes are extended to 280 settings. `tuned.py` records the
          narrow uniform optimum at (LAMBDA_P 2, RHO0 24, ETA 0.9) -- the TOP of all three axes -- so
          the narrow optimum is unresolved and may lie outside the box.

A bigger search buys a better in-sample number and is charged for it in the optimism column. Neither
grid is the "right" one: run both, and say which produced any number that gets quoted.

ETA = 1 stays out of both. The statistic is anchor agreement, which reads y_{i,t}, so at eta = 1 the
link is odd about zero and the likelihood stops reading it -- the degenerate point `verify.py`
check 11 measures.
"""
import os, sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from models import GRIDS

MODELS = ("rho", "rho_t", "rho_it")

NARROW = {m: dict(GRIDS[(m, "uniform")]) for m in MODELS}

WIDE = {**{m: dict(NARROW[m]) for m in MODELS},
        "rho_it": {"LAMBDA_P": [0, 0.25, 0.5, 1, 2, 4, 8],
                   "RHO0":     [2, 4, 8, 12, 16, 24, 32, 48],
                   "ETA":      [0, 0.25, 0.5, 0.75, 0.9]}}

# 2-4 settings per model: a deterministic smoke gate, not a search
TINY = {"rho":    {"RHO": [2, 4]},
        "rho_t":  {"RHO1": [2], "RHO2": [6], "RHO3": [2, 4]},
        "rho_it": {"LAMBDA_P": [0, 0.5], "RHO0": [8], "ETA": [0.9]}}

CHOICES = {"narrow": NARROW, "wide": WIDE, "tiny": TINY}

# no chemical parameter may appear in any grid -- the folder is NAM-only by definition
CHEM_KEYS = ("LAMBDA_F", "LAMBDA_C", "ALPHA", "N_MIN")


def n_settings(grid):
    n = 1
    for v in grid.values():
        n *= len(v)
    return n


def verify():
    """WIDE must contain NARROW axis by axis, so the wide search cannot miss an optimum the narrow
    one could find; and no grid may mention a chemical parameter."""
    for name, G in CHOICES.items():
        for m in MODELS:
            bad = [k for k in G[m] if k in CHEM_KEYS]
            assert not bad, f"{name}/{m} reads chemical parameters {bad}"
    for m in MODELS:
        for k, vals in NARROW[m].items():
            assert k in WIDE[m], f"WIDE/{m} dropped axis {k}"
            missing = [v for v in vals if v not in WIDE[m][k]]
            assert not missing, f"WIDE/{m}/{k} does not contain NARROW values {missing}"
    print("grids: WIDE contains NARROW on every axis, and no grid reads a chemical parameter ✓")
    for name in ("narrow", "wide", "tiny"):
        print(f"  {name:7} " + "   ".join(f"{m} {n_settings(CHOICES[name][m]):4d}" for m in MODELS)
              + f"   total {sum(n_settings(CHOICES[name][m]) for m in MODELS):5d}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    verify()
