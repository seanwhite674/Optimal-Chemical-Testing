"""
tuned.py -- the tuned setting for each of the six cells, and the numbers they must reproduce.

Kept out of `models.py` on purpose: this is the file that changes when the grids are re-run, and it is
what the thesis quotes. `python tuned.py` re-tunes every cell from scratch and asserts the settings
below still win, so the recorded numbers cannot quietly drift away from the code.

WHICH GRID THESE COME FROM MATTERS, because two different grids are in circulation and they give
different leave-one-out optima:

  A. `models.GRIDS` -- used here. Copied from the completed nested run (`nested_out/meta.json`), it
     FREES LAMBDA_F / LAMBDA_C / ALPHA in all three chemical-prior cells. 168 / 8232 / 864 settings.
  B. `tmc_models.GRIDS` -- HOLDS the prior at ra_models.TUNED["chem_prior"] = (5, 4, 0.1) for rho_t
     and rho_it, while the scalar cell still freed it. 168 / 216 / 150 settings.

Grid B is where the widely quoted triple 0.1030 / 0.1025 / 0.0990 comes from, and it is INTERNALLY
INCONSISTENT: the scalar number was tuned over the prior axes while the other two inherited a fixed
prior, so the three rungs are not charged for the same search. Grid A treats all three alike, which is
why the nested run used it, and it finds better in-sample optima (0.1030 / 0.1021 / 0.0931) -- a
bigger search finding a better in-sample number is exactly what the optimism column measures, not
evidence that the models improved. `REFERENCE` below records grid B so the difference stays visible;
`verify_tuned` reproduces BOTH.
"""
import os, sys
import numpy as np
from dataclasses import replace

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import models as X
from models import Params, GRIDS, N_FREE, cross_entropy, leave_one_out, load_context


# The winner of `models.GRIDS` for each cell (grid A). N_MIN = 6 throughout.
TUNED = {
    ("rho",    "uniform"):    Params(PRIOR="uniform", RHO=6.0),
    ("rho",    "chem_prior"): Params(PRIOR="chem_prior", LAMBDA_F=5.0, LAMBDA_C=4.0, ALPHA=0.1,
                                     RHO=4.0),
    ("rho_t",  "uniform"):    Params(PRIOR="uniform", RHO1=4.0, RHO2=6.0, RHO3=6.0),
    ("rho_t",  "chem_prior"): Params(PRIOR="chem_prior", LAMBDA_F=2.0, LAMBDA_C=8.0, ALPHA=0.1,
                                     RHO1=4.0, RHO2=4.0, RHO3=8.0),
    ("rho_it", "uniform"):    Params(PRIOR="uniform", LAMBDA_P=2.0, RHO0=24.0, ETA=0.9),
    ("rho_it", "chem_prior"): Params(PRIOR="chem_prior", LAMBDA_F=5.0, LAMBDA_C=8.0, ALPHA=0.1,
                                     LAMBDA_P=0.5, RHO0=12.0, ETA=0.9),
}

# Leave-one-out scores at those settings.
SCORES = {
    ("rho",    "uniform"):    {"brier": 0.1115, "xent": 0.3691, "accuracy": 0.862, "avg_tests": 1.81},
    ("rho",    "chem_prior"): {"brier": 0.1030, "xent": 0.3362, "accuracy": 0.862, "avg_tests": 1.67},
    ("rho_t",  "uniform"):    {"brier": 0.1115, "xent": 0.3674, "accuracy": 0.862, "avg_tests": 1.81},
    ("rho_t",  "chem_prior"): {"brier": 0.1021, "xent": 0.3579, "accuracy": 0.862, "avg_tests": 1.62},
    ("rho_it", "uniform"):    {"brier": 0.1057, "xent": 0.3344, "accuracy": 0.850, "avg_tests": 2.72},
    ("rho_it", "chem_prior"): {"brier": 0.0931, "xent": 0.3298, "accuracy": 0.850, "avg_tests": 1.76},
}

# The two scalar cells are PUBLISHED numbers carried through from `Case_Guided_Results` via
# `ra_models.PUBLISHED`. They are pinned: if the port ever stops reproducing them, section 1.1 and
# this chapter are quietly reporting different models.
PUBLISHED = {
    ("rho", "uniform"):    {"brier": 0.1115, "accuracy": 0.862, "avg_tests": 1.81, "FP": 20, "FN": 3},
    ("rho", "chem_prior"): {"brier": 0.1030, "accuracy": 0.862, "avg_tests": 1.67, "FP": 18, "FN": 5},
}

# Grid B -- the prior held at (5, 4, 0.1). Recorded because the 0.1025 / 0.0990 pair is quoted in
# `Read_Across_Results/nested_out/optimism.csv` as the LOO-tuned number the honest scores are
# measured against, so both must remain reproducible from this module.
REFERENCE = {
    ("rho_t",  "chem_prior"): {"grid": {"RHO1": [1, 2, 4, 6, 8, 12], "RHO2": [1, 2, 4, 6, 8, 12],
                                        "RHO3": [1, 2, 4, 6, 8, 12]},
                               "brier": 0.1025,
                               "best": {"RHO1": 2.0, "RHO2": 6.0, "RHO3": 4.0}},
    ("rho_it", "chem_prior"): {"grid": {"LAMBDA_P": [0, 0.5, 1, 2, 4],
                                        "RHO0": [4, 8, 12, 16, 24, 48],
                                        "ETA": [0, 0.25, 0.5, 0.75, 0.9]},
                               "brier": 0.0990,
                               "best": {"LAMBDA_P": 0.5, "RHO0": 8.0, "ETA": 0.9}},
}
REFERENCE_PRIOR = dict(LAMBDA_F=5.0, LAMBDA_C=4.0, ALPHA=0.1, N_MIN=6)

# Settings that sit on a grid boundary, so the optimum may not be interior. Not a bug -- a stated
# limit of a coarse grid -- but it belongs next to the numbers rather than in a notebook cell.
EDGE = {
    ("rho_it", "uniform"):    ["LAMBDA_P = 2 (top)", "RHO0 = 24 (top)", "ETA = 0.9 (top)"],
    ("rho_it", "chem_prior"): ["LAMBDA_C = 8 (top)", "ETA = 0.9 (top)"],
    ("rho_t",  "chem_prior"): ["LAMBDA_F = 2 (bottom)", "LAMBDA_C = 8 (top)"],
}


def score(ctx, model, P):
    """Leave-one-out Brier, cross-entropy, accuracy, mean NAMs run, and the confusion counts."""
    post, nt = leave_one_out(ctx, model, P)
    z = ctx.z_full
    pred = (post >= P.THETA).astype(int)
    return {"brier": float(np.mean((post - z) ** 2)), "xent": cross_entropy(post, z),
            "accuracy": float(np.mean(pred == z)), "avg_tests": float(nt.mean()),
            "FP": int(((pred == 1) & (z == 0)).sum()), "FN": int(((pred == 0) & (z == 1)).sum())}


def verify_tuned(ctx, retune=True):
    """Assert the recorded settings still score what they say, still win their grid, and that the two
    published cells reproduce `Case_Guided_Results`."""
    # 1. the recorded settings score what SCORES says
    for cell, P in TUNED.items():
        got, want = score(ctx, cell[0], P), SCORES[cell]
        for k, prec in (("brier", 5e-5), ("xent", 5e-5), ("accuracy", 5e-4), ("avg_tests", 5e-3)):
            assert abs(got[k] - want[k]) < prec, (cell, k, got[k], want[k])

    # 2. the two published cells reproduce the numbers section 1.1 reports
    for cell, want in PUBLISHED.items():
        got = score(ctx, cell[0], TUNED[cell])
        for k, prec in (("brier", 5e-4), ("accuracy", 5e-4), ("avg_tests", 5e-3)):
            assert abs(got[k] - want[k]) < prec, (cell, k, got[k], want[k])
        for k in ("FP", "FN"):
            assert got[k] == want[k], (cell, k, got[k], want[k])
        print(f"  {str(cell):28} Brier {got['brier']:.4f}  accuracy {got['accuracy']:.3f}  "
              f"FP {got['FP']}  FN {got['FN']}  = published ✓")

    # 3. grid B still reproduces the numbers `nested_out/optimism.csv` measures optimism against
    for cell, ref in REFERENCE.items():
        res, _ = X.grid_search(ctx, cell[0], ref["grid"],
                               Params(PRIOR=cell[1], **REFERENCE_PRIOR), verbose=False)
        b = res.iloc[0]
        assert abs(float(b["brier"]) - ref["brier"]) < 5e-5, (cell, "reference", b["brier"])
        assert all(abs(float(b[k]) - v) < 1e-9 for k, v in ref["best"].items()), (cell, "ref best")
        print(f"  {str(cell):28} Brier {b['brier']:.4f} over {len(res):4d} settings, prior held "
              f"at (5, 4, 0.1)  = nested_out ✓")

    # 4. the recorded setting really is the winner of its own grid (slow -- 9.5k fits)
    if retune:
        for cell, grid in GRIDS.items():
            res, best_P = X.grid_search(ctx, cell[0], grid, Params(PRIOR=cell[1]), verbose=False)
            assert abs(float(res.iloc[0]["brier"]) - SCORES[cell]["brier"]) < 5e-5, \
                (cell, "re-tuned Brier moved", res.iloc[0]["brier"])
            for k in grid:
                assert abs(getattr(best_P, k) - getattr(TUNED[cell], k)) < 1e-9, \
                    (cell, k, getattr(best_P, k), getattr(TUNED[cell], k))
            print(f"  {str(cell):28} still wins its {len(res):4d}-setting grid ✓")


def table(ctx):
    """The 2 x 3 headline: what each rung costs in free parameters and what it buys."""
    import pandas as pd
    rows = []
    for cell, P in TUNED.items():
        s = score(ctx, cell[0], P)
        rows.append({"model": cell[0], "prior": cell[1], "free params": N_FREE[cell],
                     "settings": int(np.prod([len(v) for v in GRIDS[cell].values()])),
                     **{k: s[k] for k in ("brier", "xent", "accuracy", "avg_tests", "FP", "FN")},
                     "grid edge": ", ".join(EDGE.get(cell, [])) or "-"})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ctx = load_context()
    print(table(ctx).round(4).to_string(index=False), "\n")
    verify_tuned(ctx, retune="--fast" not in sys.argv)
    print("\ntuned: every recorded setting reproduces its score and wins its grid; both published\n"
          "       scalar cells reproduce Case_Guided_Results; grid B reproduces nested_out ✓")
