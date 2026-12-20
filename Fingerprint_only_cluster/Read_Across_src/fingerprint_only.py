"""
fingerprint_only.py -- the FINGERPRINT-ONLY row: structural similarity, no alerts, no mechanisms.

The chemical prior mixes two very different kinds of information into one matrix:

    K_chem(b_i, b_j) = exp( -LAMBDA_F d_ij  +  LAMBDA_C phi_ij )
                             \\_________/        \\___________/
                            Tanimoto on the      expert alerts and
                            binary fingerprint   mechanism classes

so a gain from "chemistry" cannot be attributed to either half. This module is the middle rung of the
prior ladder, which splits that gain in two:

    uniform            ->    fingerprint only    ->    fingerprint + expert knowledge
    PRIOR="uniform"          LAMBDA_C = 0              PRIOR="chem_prior", LAMBDA_C > 0
    NAM_only_cluster/        this file                 Read_Across_Results/

THE MODEL IS ONE LINE. `LAMBDA_C = 0` collapses phi out of `k_chem`, leaving exp(-LAMBDA_F d_ij)
exactly. Because `models.fold_fit` builds ONE K_chem and hands it to both `prior_weights` and
`kappa_cache` -> `kappa_0` -- which is literally `KC.copy()` -- the mechanistic term leaves the prior
w^(0) AND the neighbourhood kappa^(0) in the same move. Nothing has to be excluded from kappa by hand.
`verify_fp` asserts both halves rather than asserting the prior and describing the rest.

`ALPHA` and `N_MIN` become DEAD PARAMETERS: they enter only through phi. Two consequences.

  1. LAMBDA_C = 0 is NOT inside the chemical grid (`models.GRIDS` frees LAMBDA_C over [1, 4, 8]), so no
     completed chemical run could have found this model. It is a genuinely new cell, not a re-reading
     of an old one.

  2. `ctx.alert_size` is the ONLY panel-aggregate quantity in `Context`, and it gates the N_MIN boost
     inside phi. At LAMBDA_C = 0 it reaches nothing, so the aggregate leak that the nested driver's
     `strict` flag exists to remove is INERT here. Fingerprint-only is leak-free by construction, which
     the full chemical run is not.

WHY NOT A NEW `PRIOR` NAME. `models.py` already frames its degenerate cells as slices of a bigger one:
RHO1 = RHO2 = RHO3 is the `rho` model inside the `rho_t` grid, and LAMBDA_P = 0 is the
state-independent kernel. This is the same move -- the LAMBDA_C = 0 slice of the chemical prior -- and
keeping it that way means the 2 x 3 design of the write-up is untouched and `models.py` needs no edit.

LAMBDA_F IS FREE. The ablation re-optimises it rather than inheriting `tuned.TUNED`'s value, which was
chosen in the presence of the phi boost and would handicap the model that no longer has one. It is the
only prior axis here, so every rung -- including scalar `rho` -- carries one tuned prior parameter, and
the optimism column is charged for it.

    python fingerprint_only.py            the six invariances, the control, and the tuned table
    python fingerprint_only.py --fast     skip the re-tune
"""
import os, sys
import numpy as np
from dataclasses import replace

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import models as X
from models import (Params, MODELS, k_chem, kappa_0, prior_weights, leave_one_out, load_context,
                    grid_search)
from tuned import score


# ==================================================================================================
# The model
# ==================================================================================================
FP_BASE = Params(PRIOR="chem_prior", LAMBDA_C=0.0)

# Dead at LAMBDA_C = 0, because they enter only through phi. A grid that freed one of them would move a
# parameter that changes nothing, wasting the search and -- worse -- overriding LAMBDA_C itself in the
# case of LAMBDA_C. `verify_fp` and the bundles' `grids.verify()` both refuse them.
BANNED = ("LAMBDA_C", "ALPHA", "N_MIN")

# DERIVED from the chemical row rather than retyped, so settings-count parity with
# `Read_Across_Results/` cannot drift when either grid is edited:
#
#     rho     4 x   7 =   28        LAMBDA_F, RHO
#     rho_t   4 x 343 = 1372        LAMBDA_F, RHO1 / RHO2 / RHO3
#     rho_it  4 x  36 =  144        LAMBDA_F, LAMBDA_P / RHO0 / ETA
#
# Key order is preserved, so LAMBDA_F varies slowest and a tie broken by index breaks the same way as
# in `models.grid_search`.
GRIDS = {m: {k: v for k, v in X.GRIDS[(m, "chem_prior")].items() if k not in BANNED}
         for m in MODELS}

N_FREE = {m: len(g) for m, g in GRIDS.items()}


def fp_params(model=None, **kw):
    """`FP_BASE` with `kw` applied, refusing anything in `BANNED`. Use this rather than
    `replace(FP_BASE, ...)` so a stray LAMBDA_C cannot quietly turn the study back into the chemical
    one."""
    bad = [k for k in kw if k in BANNED]
    assert not bad, f"fingerprint-only forbids {bad}: they are dead at LAMBDA_C = 0"
    return replace(FP_BASE, **kw)


# ==================================================================================================
# The tuned setting for each rung, and the leave-one-out scores they must reproduce
# ==================================================================================================
# Winners of `GRIDS` above, found by full-panel leave-one-out, ranked Brier ASC then accuracy DESC --
# the same criterion as `tuned.py`. `Fingerprint_only_cluster/run_nested.py` asserts SCORES on every
# narrow greedy run, exactly as the NAM-only driver asserts `tuned.SCORES`.
TUNED = {
    "rho":    fp_params(LAMBDA_F=5.0, RHO=4.0),
    "rho_t":  fp_params(LAMBDA_F=5.0, RHO1=2.0, RHO2=6.0, RHO3=4.0),
    "rho_it": fp_params(LAMBDA_F=5.0, LAMBDA_P=2.0, RHO0=12.0, ETA=0.0),
}

# Five decimals on the proper scores, not four as in `tuned.py`: rho_it's Brier rounds to within
# 4.7e-5 of the 4-decimal value and `verify_scores` asserts at 5e-5, which is too close to a boundary
# to leave to rounding.
SCORES = {
    "rho":    {"brier": 0.10546, "xent": 0.34259, "accuracy": 0.868, "avg_tests": 1.89,
               "FP": 18, "FN": 4},
    "rho_t":  {"brier": 0.10460, "xent": 0.33650, "accuracy": 0.856, "avg_tests": 2.02,
               "FP": 18, "FN": 6},
    "rho_it": {"brier": 0.10405, "xent": 0.33483, "accuracy": 0.856, "avg_tests": 2.68,
               "FP": 19, "FN": 5},
}

# WHERE THIS ROW SITS. Leave-one-out Brier at the tuned setting, all from `models.GRIDS` (grid A):
#
#     rung        uniform      fingerprint only      fingerprint + expert
#     rho          0.1115           0.1055                  0.1030
#     rho_t        0.1115           0.1046                  0.1021
#     rho_it       0.1057           0.1041                  0.0931
#
# Monotone across the ladder on every rung, which is the decomposition this file exists to supply.
# These are LOO-TUNED and therefore flattering; the honest comparison is the nested one.
#
# LAMBDA_F = 5 wins all three rungs and is INTERIOR to [2, 5, 10, 20] -- the prior does not want to be
# pushed to either extreme once phi is gone.

# Settings sitting on a grid boundary, so the optimum may not be interior -- a stated limit of a coarse
# grid, recorded next to the numbers rather than left in a notebook cell.
#
# rho_it's ETA = 0 is worth reading twice. The uniform row wants ETA = 0.9, INVERTING a contradicted
# anchor; with a fingerprint neighbourhood it wants ETA = 0, MUTING one instead. A kernel that already
# localises has no use for the inversion the uniform one relied on.
EDGE = {
    "rho_it": ["LAMBDA_P = 2 (top)", "ETA = 0 (bottom)"],
}


# ==================================================================================================
# The guard: prove no alert or mechanism information enters
# ==================================================================================================
def _alert_size_over(ctx, subset):
    """`ctx` with alert_size recounted over `subset` only -- the panel-aggregate leak that the nested
    driver's `strict` flag removes. Reproduced here so this check does not depend on a bundle."""
    return replace(ctx, alert_size=ctx.same_alert[:, np.asarray(subset)].sum(1))


# The two settings differ in EVERY parameter that phi reads, and in nothing else.
_A = dict(ALPHA=0.1, N_MIN=6)
_B = dict(ALPHA=0.9, N_MIN=2)


def _predictions_move(ctx, lambda_c):
    """True if ALPHA / N_MIN change any leave-one-out prediction at this LAMBDA_C. Expected False at
    LAMBDA_C = 0 and True above it -- that pair is what makes this a measurement rather than a
    comment."""
    for model in MODELS:
        PA = replace(FP_BASE, LAMBDA_C=lambda_c, **_A)
        PB = replace(FP_BASE, LAMBDA_C=lambda_c, **_B)
        if not np.array_equal(leave_one_out(ctx, model, PA)[0], leave_one_out(ctx, model, PB)[0]):
            return True
    return False


def verify_fp(ctx, verbose=True):
    """Six checks that the phi term is gone from everywhere it could hide, plus a control."""
    KA = k_chem(ctx, replace(FP_BASE, **_A))
    KB = k_chem(ctx, replace(FP_BASE, **_B))

    # 1. K_chem IS the Tanimoto kernel. Exact equality, not allclose: at LAMBDA_C = 0 the phi term is
    #    multiplied by zero before the exp, so there is no rounding to tolerate.
    assert np.array_equal(KA, np.exp(-FP_BASE.LAMBDA_F * ctx.Tdist)), "K_chem is not exp(-LAMBDA_F d)"
    assert np.array_equal(KA, KB), "K_chem read ALPHA or N_MIN at LAMBDA_C = 0"

    # 2. THE NEIGHBOURHOOD, not only the prior. kappa^(0) is `KC.copy()` with a zeroed diagonal, so it
    #    inherits the same invariance -- this is the half that would need excluding by hand if the
    #    prior and the kernel were built from two different matrices.
    assert np.array_equal(kappa_0(ctx.N, FP_BASE, KA), kappa_0(ctx.N, FP_BASE, KB)), \
        "kappa^(0) read a mechanistic parameter"

    # 3. the prior row, over a real library with the candidate excluded
    hist = np.delete(np.arange(ctx.N), 0)
    assert np.array_equal(prior_weights(ctx, 0, hist, FP_BASE, KA),
                          prior_weights(ctx, 0, hist, FP_BASE, KB)), "w^(0) read a mechanistic parameter"

    # 4. and therefore no PREDICTION moves, on any rung. The three above are structural; this one is
    #    the claim the thesis actually makes.
    assert not _predictions_move(ctx, 0.0), "a prediction read ALPHA or N_MIN at LAMBDA_C = 0"

    # 5. THE PANEL LEAK IS INERT. `alert_size` counts alert members over all N and gates the N_MIN
    #    boost, so under the chemical prior aggregate structure from a held-out fold reaches the model.
    #    At LAMBDA_C = 0 it reaches nothing, so this study is leak-free whether or not `strict` is set.
    tr = np.arange(ctx.N)[: (2 * ctx.N) // 3]
    ctx_tr = _alert_size_over(ctx, tr)
    assert not np.array_equal(ctx.alert_size, ctx_tr.alert_size), "the subset did not move alert_size"
    for model in MODELS:
        assert np.array_equal(leave_one_out(ctx, model, FP_BASE)[0],
                              leave_one_out(ctx_tr, model, FP_BASE)[0]), \
            ("a prediction read the panel-wide alert_size", model)

    # 6. the base carries LAMBDA_C = 0 and no grid frees anything that would override it
    assert FP_BASE.LAMBDA_C == 0.0 and FP_BASE.PRIOR == "chem_prior"
    for m, g in GRIDS.items():
        bad = [k for k in g if k in BANNED]
        assert not bad, f"the {m} grid frees {bad}"
        assert "LAMBDA_F" in g, f"the {m} grid does not free LAMBDA_F, the only prior axis"
        assert g == {k: v for k, v in X.GRIDS[(m, "chem_prior")].items() if k not in BANNED}, \
            f"the {m} grid is no longer the chemical row minus {BANNED}"

    # CONTROL. The same test at LAMBDA_C = 4 must FAIL. A guard that cannot fail is not a guard.
    control = _predictions_move(ctx, 4.0)
    assert control, ("ALPHA / N_MIN moved nothing even at LAMBDA_C = 4, so check 4 proves nothing "
                     "about the mechanistic term")

    if verbose:
        n_al = int((ctx.alert_size > 0).sum())
        n_cl = int(sum(len(s) > 0 for s in ctx.class_sets))
        print("fingerprint_only: K_chem = exp(-LAMBDA_F d) EXACTLY at LAMBDA_C = 0, so the prior w^(0)\n"
              "        and the neighbourhood kappa^(0) are both pure Tanimoto -- one matrix, so nothing\n"
              "        has to be excluded from kappa by hand. ALPHA and N_MIN move no prediction on any\n"
              f"        rung, and neither does recounting alert_size over {len(tr)} of {ctx.N} chemicals,\n"
              "        so the aggregate leak `strict` exists to remove is inert here.")
        print(f"        Discarded by this row: {n_al} chemicals carrying an alert and {n_cl} carrying a\n"
              f"        mechanism class, over {ctx.N} in total.")
        print("        CONTROL: at LAMBDA_C = 4 the same ALPHA / N_MIN test FAILS, so check 4 is\n"
              f"        measuring the mechanistic term and not an absent one. Grids are the chemical\n"
              f"        row minus {BANNED}: " +
              ", ".join(f"{m} {int(np.prod([len(v) for v in GRIDS[m].values()]))}" for m in MODELS) +
              " settings \u2713")


def verify_scores(ctx, retune=True):
    """`SCORES` still describes `TUNED`, and `TUNED` still wins `GRIDS`."""
    for m, P in TUNED.items():
        got, want = score(ctx, m, P), SCORES[m]
        for k, prec in (("brier", 5e-5), ("xent", 5e-5), ("accuracy", 5e-4), ("avg_tests", 5e-3)):
            assert abs(got[k] - want[k]) < prec, (m, k, got[k], want[k])
        for k in ("FP", "FN"):
            assert got[k] == want[k], (m, k, got[k], want[k])
    if retune:
        for m, grid in GRIDS.items():
            res, best_P = grid_search(ctx, m, grid, FP_BASE, verbose=False)
            assert abs(float(res.iloc[0]["brier"]) - SCORES[m]["brier"]) < 5e-5, \
                (m, "re-tuned Brier moved", res.iloc[0]["brier"])
            for k in grid:
                assert abs(getattr(best_P, k) - getattr(TUNED[m], k)) < 1e-9, \
                    (m, k, getattr(best_P, k), getattr(TUNED[m], k))
            print(f"  {m:8} still wins its {len(res):4d}-setting grid \u2713")


def table(ctx):
    """What each rung costs in free parameters and what it buys, in `tuned.table`'s shape."""
    import pandas as pd
    rows = []
    for m, P in TUNED.items():
        s = score(ctx, m, P)
        rows.append({"model": m, "prior": "fingerprint_only", "free params": N_FREE[m],
                     "settings": int(np.prod([len(v) for v in GRIDS[m].values()])),
                     **{k: s[k] for k in ("brier", "xent", "accuracy", "avg_tests", "FP", "FN")},
                     "grid edge": ", ".join(EDGE.get(m, [])) or "-"})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ctx = load_context()
    verify_fp(ctx)
    print()
    print(table(ctx).round(4).to_string(index=False), "\n")
    verify_scores(ctx, retune="--fast" not in sys.argv)
