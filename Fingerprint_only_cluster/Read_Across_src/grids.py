"""
grids.py -- the search grids for the fingerprint-only study.

THIS FILE OWNS ONLY THE WIDENING. The model, and with it the narrow grid, is defined once in
`fingerprint_only.py` and imported here -- so the two cannot disagree, and the bundle contains no
statement about what the model is.

TWO GRIDS, AND THEY MEASURE DIFFERENT THINGS.

  NARROW  `fingerprint_only.GRIDS`: the chemical row of `models.GRIDS` minus the axes that are dead at
          LAMBDA_C = 0. 28 / 1372 / 144 settings. Keeps parity with the chemical-prior runs, so the
          optimism columns of the two are charged for searches of comparable size.

  WIDE    LAMBDA_F extended from 4 values to 9, and rho_it's three transfer axes extended exactly as
          `NAM_only_cluster/Read_Across_src/grids.py` extends them. 63 / 3087 / 2520 settings.

Two reasons to widen, one per family of axes:

  LAMBDA_F   `fingerprint_only.TUNED` puts it at 5 on all three rungs, INTERIOR to [2, 5, 10, 20] --
             so the narrow box is not obviously wrong, but its neighbours are 2 and 10 and the optimum
             is unresolved between them. The wide axis puts 3 and 8 on either side.

  rho_it     `fingerprint_only.EDGE` records LAMBDA_P = 2 at the TOP of its axis and ETA = 0 at the
             BOTTOM of its. The top one may lie outside the box; the bottom one cannot, since ETA < 0
             is outside the model's domain, but a finer axis resolves how flat it is there.

A bigger search buys a better in-sample number and is charged for it in the optimism column. Neither
grid is the "right" one: run both, and say which produced any number that gets quoted.

ETA = 1 stays out of both. The statistic is anchor agreement, which reads y_{i,t}, so at eta = 1 the
link is odd about zero and the likelihood stops reading it -- the degenerate point `verify.py` check 11
measures.
"""
import os, sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from fingerprint_only import GRIDS as NARROW, BANNED

MODELS = ("rho", "rho_t", "rho_it")

# The one prior axis, widened around the narrow optimum of 5. Contains [2, 5, 10, 20].
_LF_WIDE = [1, 2, 3, 5, 8, 10, 15, 20, 30]

WIDE = {m: {**NARROW[m], "LAMBDA_F": _LF_WIDE} for m in MODELS}
WIDE["rho_it"] = {"LAMBDA_F": _LF_WIDE,
                  "LAMBDA_P": [0, 0.25, 0.5, 1, 2, 4, 8],
                  "RHO0":     [2, 4, 8, 12, 16, 24, 32, 48],
                  "ETA":      [0, 0.25, 0.5, 0.75, 0.9]}

# 2-4 settings per model: a deterministic smoke gate, not a search
TINY = {"rho":    {"LAMBDA_F": [5], "RHO": [2, 4]},
        "rho_t":  {"LAMBDA_F": [5], "RHO1": [2], "RHO2": [6], "RHO3": [2, 4]},
        "rho_it": {"LAMBDA_F": [5], "LAMBDA_P": [0, 2], "RHO0": [12], "ETA": [0]}}

# The placeholder for the diagnostics notebook: real settings, real spread over every axis, a few
# minutes on a laptop. NOT a result -- too coarse to quote -- but enough for every cell to execute.
SMALL = {"rho":    {"LAMBDA_F": [2, 5, 10, 20], "RHO": [0.5, 1, 2, 4, 6, 8, 12]},
         "rho_t":  {"LAMBDA_F": [2, 5, 10, 20], "RHO1": [2, 4, 8], "RHO2": [2, 4, 8],
                    "RHO3": [2, 4, 8]},
         "rho_it": {"LAMBDA_F": [5, 10], "LAMBDA_P": [0, 0.5, 2], "RHO0": [8, 12], "ETA": [0, 0.9]}}

CHOICES = {"narrow": NARROW, "wide": WIDE, "tiny": TINY, "small": SMALL}


def n_settings(grid):
    n = 1
    for v in grid.values():
        n *= len(v)
    return n


def verify():
    """WIDE must contain NARROW axis by axis, so the wide search cannot miss an optimum the narrow one
    could find; no grid may free an axis that is dead at LAMBDA_C = 0; and every grid must free
    LAMBDA_F, whose absence would be a silent reversion to the default rather than a visible error."""
    for name, G in CHOICES.items():
        for m in MODELS:
            bad = [k for k in G[m] if k in BANNED]
            assert not bad, f"{name}/{m} frees {bad}, which is dead at LAMBDA_C = 0"
            assert "LAMBDA_F" in G[m], f"{name}/{m} does not free LAMBDA_F, the only prior axis"
    for m in MODELS:
        for k, vals in NARROW[m].items():
            assert k in WIDE[m], f"WIDE/{m} dropped axis {k}"
            missing = [v for v in vals if v not in WIDE[m][k]]
            assert not missing, f"WIDE/{m}/{k} does not contain NARROW values {missing}"
    print("grids: WIDE contains NARROW on every axis; every grid frees LAMBDA_F and none frees an "
          "axis\n       that is dead at LAMBDA_C = 0 ✓")
    for name in ("narrow", "wide", "tiny", "small"):
        print(f"  {name:7} " + "   ".join(f"{m} {n_settings(CHOICES[name][m]):4d}" for m in MODELS)
              + f"   total {sum(n_settings(CHOICES[name][m]) for m in MODELS):5d}")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    verify()
