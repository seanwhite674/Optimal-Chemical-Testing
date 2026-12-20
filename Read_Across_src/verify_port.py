"""
verify_port.py -- assert this module reproduces `Read_Across_Results/tmc_models.py` exactly.

This folder is a DISTILLATION of tmc_models, not new method work, so the strongest possible check is
that the six surviving cells give bit-identical predictions to the module the existing results were
computed with. Run it once; keep it as long as tmc_models is still around.

Model and field mapping:

    this module                        tmc_models
    ("rho",    prior)                  "scalar",        PRIOR=prior
    ("rho_t",  prior)                  "per_test",      PRIOR=prior
    ("rho_it", "uniform")              "rho_it_seq",    PRIOR="uniform",    S0_MODE="flat"
    ("rho_it", "chem_prior")           "rho_it_seq_ct", PRIOR="chem_prior", S0_MODE="flat"

    ETA                                ASYM        (ASYM0/1/2 left NaN, so they inherit it)
    RHO0                               RHO0        (RHO0_1..3 left NaN, so they inherit it)

TWO KNOWN DIFFERENCES, and the checks below pin both rather than absorbing them into a loose tolerance.

1. THE EPS CLIP. `tmc_models.agreement_pairwise` clips a to [1e-6, 1 - 1e-6]; this module does not,
   because a is a weighted mean of indicators and `g_eta` is bounded. The two paths differ only where
   a lands exactly on {0, 1}, so check 1 COUNTS those entries. It reports 0, so the clip never binds
   on this panel and contributes nothing.

2. THE KERNEL'S ALGEBRAIC FORM. tmc_models writes kappa^(k) as exp(+LAMBDA_P * #agreements); this
   module writes the write-up's exp(-LAMBDA_P * #disagreements). They differ by exp(LAMBDA_P |O_k|),
   which is constant across j for fixed i and so cancels on row normalisation -- exactly, in real
   arithmetic. In floating point the two orderings differ in the last bit, so `rho_it` posteriors
   agree to ~4e-16 rather than bit-exactly. Check 2 asserts the row-normalised kernels agree at
   machine precision, which is what licenses the tolerance; `rho` and `rho_t` touch no kernel and are
   still required to be BIT-identical.
"""
import os, sys
import numpy as np
from itertools import combinations
from dataclasses import replace

_HERE = os.path.dirname(os.path.abspath(__file__))
_OLD  = os.path.join(os.path.dirname(_HERE), "Read_Across_Results")
for p in (_HERE, _OLD):
    if p not in sys.path:
        sys.path.insert(0, p)

import models as X
from models import Params, TEST_COLS
import tmc_models as T
from tmc_models import ParamsT

# (this model, tmc model) for each of the six cells
CELLS = {("rho",    "uniform"):    "scalar",
         ("rho",    "chem_prior"): "scalar",
         ("rho_t",  "uniform"):    "per_test",
         ("rho_t",  "chem_prior"): "per_test",
         ("rho_it", "uniform"):    "rho_it_seq",
         ("rho_it", "chem_prior"): "rho_it_seq_ct"}

# a few settings per model, chosen to hit the nested special cases as well as the interior
SETTINGS = {
    "rho":    [{"RHO": 2.0}, {"RHO": 6.0}, {"RHO": 12.0}],
    "rho_t":  [{"RHO1": 4.0, "RHO2": 6.0, "RHO3": 6.0},
               {"RHO1": 0.5, "RHO2": 12.0, "RHO3": 2.0},
               {"RHO1": 4.0, "RHO2": 4.0, "RHO3": 4.0}],       # the tied slice == the `rho` model
    "rho_it": [{"LAMBDA_P": 0.5, "RHO0": 12.0, "ETA": 0.9},    # the modal nested-CV winner
               {"LAMBDA_P": 2.0, "RHO0": 12.0, "ETA": 0.0},
               {"LAMBDA_P": 0.0, "RHO0": 8.0,  "ETA": 0.5},    # no locality / state-independent
               {"LAMBDA_P": 1.5, "RHO0": 4.0,  "ETA": 0.5}],
}

# the prior parameters, held at the values `ra_models.TUNED["chem_prior"]` publishes
CHEM = {"LAMBDA_F": 5.0, "LAMBDA_C": 4.0, "ALPHA": 0.1, "N_MIN": 6}


def to_old(model, setting, prior):
    """The tmc_models ParamsT for one of this module's settings."""
    s = dict(setting)
    if "ETA" in s:
        s["ASYM"] = s.pop("ETA")                 # the rename; ASYM0/1/2 stay NaN and inherit it
    return ParamsT(PRIOR=prior, S0_MODE="flat", **CHEM, **s)


def count_clipped(ctx, prior, lam_p, eps=T.EPS):
    """How many agreement values land exactly on {0, 1}, over every state a rollout can reach. This
    is the only place the dropped EPS clip could change a number."""
    P = Params(PRIOR=prior, LAMBDA_P=lam_p, **CHEM)
    KC = X.k_chem(ctx, P) if prior == "chem_prior" else None
    cache = X.kappa_cache(ctx, P, KC)
    n = 0
    for c in range(ctx.N):
        h = np.delete(np.arange(ctx.N), c)
        Yloc = {t: ctx.Y[t][h] for t in TEST_COLS}
        same = {t: (Yloc[t][:, None] == Yloc[t][None, :]).astype(float) for t in TEST_COLS}
        for O, K in cache.items():
            Kh = K[np.ix_(h, h)]
            for t in TEST_COLS:
                a = X.agreement(Kh, same[t])
                n += int(((a <= eps) | (a >= 1.0 - eps)).sum())
    return n


def kernel_form_gap(ctx, prior, lam_p):
    """max |kappatilde - kappatilde_tmc| over every reachable state, the two forms row-normalised.
    Zero in real arithmetic; this measures the floating-point cost of writing the exponent as the
    write-up does."""
    P = Params(PRIOR=prior, LAMBDA_P=lam_p, **CHEM)
    P_old = ParamsT(PRIOR=prior, LAMBDA_P=lam_p, **CHEM)
    KC = X.k_chem(ctx, P) if prior == "chem_prior" else None
    SM, chem = T.same_matrices(ctx), (X.k_chem(ctx, P) if prior == "chem_prior" else None)
    K0, NEQ = X.kappa_0(ctx.N, P, KC), X.neq_matrices(ctx)
    rown = lambda K: K / K.sum(1, keepdims=True)
    gap = 0.0
    for r in range(len(TEST_COLS) + 1):
        for O in combinations(TEST_COLS, r):
            A = X.kappa_at(K0, NEQ, list(O), P)                    # exp(-LAMBDA_P #disagree)
            B = T.kappa_seq(SM, list(O), P_old)                    # exp(+LAMBDA_P #agree)
            if chem is not None:
                B = B * np.where(np.eye(ctx.N, dtype=bool), 0.0, chem)
            gap = max(gap, float(np.abs(rown(A) - rown(B)).max()))
    return gap


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ctx = X.load_context()
    print(f"N = {ctx.N}\n")

    # 1. does the dropped EPS clip ever bind?
    clipped = 0
    for prior in ("uniform", "chem_prior"):
        for lam_p in (0.0, 0.5, 1.5, 2.0):
            clipped += count_clipped(ctx, prior, lam_p)
    assert clipped == 0, f"the dropped EPS clip would bind on {clipped} agreement values"
    print(f"1. agreement values on the clip boundary, over every candidate x state x NAM: {clipped}"
          f"  -> the clip never binds ✓")

    # 2. the two kernel forms agree at machine precision once row-normalised
    kgap = max(kernel_form_gap(ctx, p, l)
               for p in ("uniform", "chem_prior") for l in (0.0, 0.5, 1.5, 2.0))
    assert kgap < 1e-14, ("the two kappa forms are not the same kernel", kgap)
    print(f"2. exp(-LAMBDA_P #disagree) vs exp(+LAMBDA_P #agree), row-normalised: "
          f"max difference {kgap:.2e} ✓\n")

    # 3. every cell, every setting. `rho` and `rho_t` touch no kernel, so they must be BIT-identical;
    #    `rho_it` inherits the machine-precision reordering measured above.
    worst = {"rho": 0.0, "rho_t": 0.0, "rho_it": 0.0}
    for (model, prior), old in CELLS.items():
        for setting in SETTINGS[model]:
            P_new = Params(PRIOR=prior, **CHEM, **setting)
            P_old = to_old(model, setting, prior)
            p_new, n_new = X.leave_one_out(ctx, model, P_new)
            p_old, n_old = T.leave_one_out(ctx, old, P_old)
            d = float(np.abs(p_new - p_old).max())
            worst[model] = max(worst[model], d)
            # n_tests is the check that matters most: a stopping or selection divergence would show
            # up here even where the posteriors are within tolerance
            assert np.array_equal(n_new, n_old), (model, prior, setting, "n_tests differ")
            if model in ("rho", "rho_t"):
                assert np.array_equal(p_new, p_old), (model, prior, setting, f"max |dp| = {d:g}")
            else:
                assert d < 1e-12, (model, prior, setting, f"max |dp| = {d:g}")
            print(f"  {model:7} / {prior:10}  vs  {old:14}  {str(setting):52}  "
                  f"max|dp| = {d:.2e}  n_tests exact ✓")

    n_fits = sum(len(SETTINGS[m]) for m, _ in CELLS)
    print(f"\nverify_port: all six cells reproduce tmc_models over {n_fits} leave-one-out fits.\n"
          f"             n_tests identical everywhere; rho and rho_t BIT-identical "
          f"({worst['rho']:.0e} / {worst['rho_t']:.0e}),\n"
          f"             rho_it within {worst['rho_it']:.1e} -- the kernel reordering of check 2 ✓")


if __name__ == "__main__":
    main()
