"""
full_chem.py -- the FULL CHEMICAL row of rho_{i,t}, and the three links that can drive it.

The prior ladder's third rung. Both terms of K_chem are kept at full strength -- Tanimoto distance AND
the expert alert / mechanism boost -- so this is the row the other two are measured against:

    uniform                ->    fingerprint only        ->    fingerprint + expert
    PRIOR = "uniform"            LAMBDA_C = 0                  this file
    NAM_only_cluster/            Fingerprint_only_cluster/     Read_Across_Full_Chem_cluster/

WHAT VARIES HERE IS THE LINK, NOT THE PRIOR. Write the transfer strength as

    rho_{i,t}^(k) = RHO0 * scale * g(2 a_{i,t}^(k) - 1 ; eta)

    n_eff,i^(k) = 1 / sum_{j != i} (kappatilde^(k)_ij)^2      participation ratio of the anchor's row
    s_i^(k)     = (n_eff - 1) / (n_eff - 1 + TAU)             saturating support, in [0, 1)

and the three links differ only in where s enters:

    ETA_SCALE     scale   eta       what it says
    ---------     -----   -------   -------------------------------------------------------------
    const         1       ETA       the write-up's model: one slope for every contradicted anchor
    neff          1       ETA * s   a contradiction is discounted when few neighbours support it
    neff_full     s       ETA       the WHOLE transfer is discounted, contradiction or not

WHY neff_full EXISTS. eta acts only where a_{i,t} < 1/2, which is a third of anchor-NAM pairs on this
panel -- and in the worst failures of the completed `neff` run essentially NONE of the belief sits on
such an anchor. Row 94 (z = 0, predicted 0.9999) carries 0.000 / 0.193 / 0.032 of its prior weight on
contradicted anchors; row 27 carries 0.001 / 0.348 / 0.078. The `neff` link cannot reach either.

But those same rows have a weight-mean n_eff near 7 against a panel median of 38: the analogues
carrying the wrong belief sit in tight, isolated neighbourhoods. The information was already there and
the link was not reading it. `neff_full` reads n_eff as confidence in a_{i,t} AS AN ESTIMATE, which has
nothing to do with its sign -- and that leaves eta meaning exactly one thing, the agree/contradict
asymmetry, instead of being entangled with confidence.

TAU AND ETA_SCALE ARE DECLARED PER RUN, NEVER FITTED. Both are refused by every grid (see `BANNED`),
so "no new hyperparameter" is literally true: a run states its link and its TAU, and the nested CV
chooses neither. TAU = 1 is exactly s = 1 - 1/n_eff; check 0 asserts that identity rather than arguing
it. TAU matters far more under `neff_full`, where it damps everything rather than only contradictions
-- see the table beside SCORES.

NESTING, WHICH IS NOT WHAT IT LOOKS LIKE. At ETA = 0, `const` and `neff` agree exactly: both mute a
contradicted anchor. `neff_full` agrees with NEITHER, because s still scales the positive branch; it
collapses to `const` only as TAU -> 0. So it is a genuinely separate link, not a reparameterisation,
and no setting of ETA reproduces the write-up's model. Say which link produced any number that gets
quoted.

    python full_chem.py            every variant: the structural checks, the controls, the tuned table
    python full_chem.py --fast     skip the re-tune
"""
import os, sys
import numpy as np
from dataclasses import replace

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import models as X
from models import (Params, k_chem, kappa_cache, obs_key, n_eff, eta_at, scale_at,
                    leave_one_out, load_context, grid_search, TEST_COLS)
from tuned import score

MODEL = "rho_it"

TAU = 5.0                     # the default
ETA_SCALE = "neff"            # the default link
ETA_SCALES = ("const", "neff", "neff_full")

# TAU AND ETA_SCALE ARE DECLARED PER RUN, NOT FITTED. Both are kept out of every grid (see BANNED) so
# "no new hyperparameter" stays literally true: a run states them, and the nested CV never chooses.
#
# THE THREE LINKS.  rho_{i,t} = RHO0 * scale * g(2a - 1 ; eta), with s = (n_eff-1)/(n_eff-1+TAU):
#
#     const       scale = 1      eta = ETA        the write-up's model
#     neff        scale = 1      eta = ETA * s    s discounts CONTRADICTIONS only
#     neff_full   scale = s      eta = ETA        s discounts the WHOLE transfer
#
# "neff" is silent wherever a_{i,t} >= 1/2, which is two thirds of anchor-NAM pairs on this panel --
# and, crucially, ~100% of the belief in the worst failures of the completed run (row 94: 0.000 /
# 0.193 / 0.032 of the prior weight sits on contradicted anchors). "neff_full" reads n_eff as
# confidence in a_{i,t} AS AN ESTIMATE, independent of sign, so it reaches those cases.
#
# NESTING. At ETA = 0 "const" and "neff" agree exactly (both mute a contradicted anchor). "neff_full"
# agrees with NEITHER, because s still scales the positive branch; it collapses to "const" only as
# TAU -> 0. `verify_fc` asserts all three facts.
#
# WHICH TAU. Under "neff" tau only modulates contradictions and tau = 1 wins. Under "neff_full" it
# damps the whole transfer, so it matters far more and the answer differs by criterion -- see SCORES.
TAUS = (1.0, 2.0, 5.0)

# The runnable cells, each with a pinned TUNED / SCORES row. `--tau` and `--eta-scale` accept more
# than these; only these carry a reference for the self-check.
VARIANTS = (("const", 5.0),
            ("neff", 1.0), ("neff", 5.0),
            ("neff_full", 1.0), ("neff_full", 2.0), ("neff_full", 5.0))

# The model, in one line. The prior is untouched and at full strength; only the link varies.
FC_BASE = Params(PRIOR="chem_prior", ETA_SCALE=ETA_SCALE, TAU=TAU)


def fc_base(eta_scale=ETA_SCALE, tau=TAU):
    """`FC_BASE` at a chosen link and TAU. The one place a run picks its variant."""
    tau = float(tau)
    assert eta_scale in ETA_SCALES, f"ETA_SCALE must be one of {ETA_SCALES}, got {eta_scale!r}"
    assert tau > 0.0, f"TAU must be > 0, got {tau}"
    return replace(FC_BASE, ETA_SCALE=eta_scale, TAU=tau)

# DERIVED from the chemical row with the ETA axis widened 3 -> 5, so the other five axes cannot drift.
# 4 * 3 * 2 * 3 * 4 * 5 = 1440 settings.
_ETA_AXIS = [0, 0.25, 0.5, 0.75, 0.9]
GRIDS = {MODEL: {**{k: v for k, v in X.GRIDS[(MODEL, "chem_prior")].items() if k != "ETA"},
                 "ETA": _ETA_AXIS}}

N_FREE = {m: len(g) for m, g in GRIDS.items()}

# TAU is NOT an axis. Freeing it would make the support's half-point a tuned quantity, and the point of
# the parameterisation is that "how many neighbours count as confidence" is stated up front.
BANNED = ("TAU", "ETA_SCALE")


def fc_params(eta_scale=ETA_SCALE, tau=TAU, **kw):
    """`fc_base(eta_scale, tau)` with `kw` applied, refusing anything in `BANNED`. Both are passed
    positionally rather than as keywords precisely because the keyword route is the one that must
    stay closed."""
    bad = [k for k in kw if k in BANNED]
    assert not bad, f"{bad} is a stated constant of this model, not a tunable"
    return replace(fc_base(eta_scale, tau), **kw)


# ==================================================================================================
# The tuned setting per variant, and the score it must reproduce
# ==================================================================================================
# KEYED BY (ETA_SCALE, TAU). Filled by tuning the full 1440-setting grid at each variant; see
# `verify_scores`, which re-tunes and asserts the winners.
# A FIXED PROBE SETTING for the structural checks -- deliberately NOT "the tuned setting", which
# differs by variant. `verify_fc` holds the five other axes here so that what it measures is the LINK
# and nothing else.
_PROBE = dict(LAMBDA_F=5.0, LAMBDA_C=8.0, ALPHA=0.1, LAMBDA_P=0.5, RHO0=12.0, ETA=0.9)

# KEYED BY (ETA_SCALE, TAU). Each is the winner of the full 1440-setting grid at that variant --
# they do NOT share a setting, which is why there is no single `_BEST`.
TUNED = {
    ("const",     5.0): fc_params("const", 5.0, LAMBDA_F=5.0, LAMBDA_C=8.0, ALPHA=0.1,
                                  LAMBDA_P=0.5, RHO0=12.0, ETA=0.75),
    ("neff",      1.0): fc_params("neff", 1.0, LAMBDA_F=5.0, LAMBDA_C=8.0, ALPHA=0.1,
                                  LAMBDA_P=0.5, RHO0=12.0, ETA=0.9),
    ("neff",      5.0): fc_params("neff", 5.0, LAMBDA_F=5.0, LAMBDA_C=8.0, ALPHA=0.1,
                                  LAMBDA_P=0.5, RHO0=12.0, ETA=0.9),
    ("neff_full", 1.0): fc_params("neff_full", 1.0, LAMBDA_F=5.0, LAMBDA_C=8.0, ALPHA=0.1,
                                  LAMBDA_P=0.5, RHO0=24.0, ETA=0.5),
    ("neff_full", 2.0): fc_params("neff_full", 2.0, LAMBDA_F=5.0, LAMBDA_C=8.0, ALPHA=0.1,
                                  LAMBDA_P=2.0, RHO0=24.0, ETA=0.0),
    ("neff_full", 5.0): fc_params("neff_full", 5.0, LAMBDA_F=5.0, LAMBDA_C=4.0, ALPHA=0.1,
                                  LAMBDA_P=0.5, RHO0=24.0, ETA=0.5),
}

# Five decimals on the proper scores and three on avg_tests, so `verify_scores` is not asserting
# against a rounding boundary.
SCORES = {
    ("const",     5.0): {"brier": 0.09204, "xent": 0.32704, "accuracy": 0.856,
                         "avg_tests": 1.802, "FP": 19, "FN": 5},
    ("neff",      1.0): {"brier": 0.09376, "xent": 0.33144, "accuracy": 0.856,
                         "avg_tests": 1.749, "FP": 19, "FN": 5},
    ("neff",      5.0): {"brier": 0.09475, "xent": 0.33350, "accuracy": 0.850,
                         "avg_tests": 1.719, "FP": 19, "FN": 6},
    ("neff_full", 1.0): {"brier": 0.09198, "xent": 0.32418, "accuracy": 0.862,
                         "avg_tests": 1.784, "FP": 14, "FN": 9},
    ("neff_full", 2.0): {"brier": 0.09241, "xent": 0.32140, "accuracy": 0.856,
                         "avg_tests": 2.000, "FP": 18, "FN": 6},
    ("neff_full", 5.0): {"brier": 0.09197, "xent": 0.30850, "accuracy": 0.856,
                         "avg_tests": 1.695, "FP": 20, "FN": 4},
}

# HOW THE SIX COMPARE. Leave-one-out, each at its OWN tuned setting over the same 1440-setting grid:
#
#   link        TAU   brier      xent      acc     tests   FP/FN   tuned setting differs from const by
#   ---------   ---   --------   -------   -----   -----   -----   ---------------------------------
#   const        -    0.09204    0.32704   0.856   1.802   19/5    --
#   neff         1    0.09376    0.33144   0.856   1.749   19/5    ETA .75 -> .9
#   neff         5    0.09475    0.33350   0.850   1.719   19/6    ETA .75 -> .9
#   neff_full    1    0.09198    0.32418   0.862   1.784   14/9    RHO0 12 -> 24, ETA .75 -> .5
#   neff_full    2    0.09241    0.32140   0.856   2.000   18/6    LAMBDA_P .5 -> 2, RHO0 -> 24, ETA 0
#   neff_full    5   *0.09197*  *0.30850*  0.856   1.695   20/4    LAMBDA_C 8 -> 4, RHO0 -> 24, ETA .5
#
# READ THE WHOLE ROW, NOT THE BRIER. neff_full at TAU 1 and TAU 5 are tied on Brier to 5e-6 and differ
# completely in behaviour:
#
#   TAU 1  buys ACCURACY (0.862, the best figure any variant reaches) by cutting FP 19 -> 14, and pays
#          for it in FN 5 -> 9. On a 134/33 toxic panel an FN is a missed toxic chemical, so this is
#          the wrong direction for screening however good the Brier looks.
#   TAU 5  buys CALIBRATION and COST: cross-entropy 0.3085 against 0.327 for every other variant -- a
#          margin nothing else comes close to -- FN 4, the fewest of any, and 1.695 assays, also the
#          fewest. It is the only variant whose LAMBDA_C is INTERIOR (4, not the axis top of 8), i.e.
#          the only one not pressed against the mechanistic-boost edge.
#
# So the earlier reading that "TAU 5 is dominated under this link" was an artefact of a restricted
# scan that held LAMBDA_C at 8 and LAMBDA_P at 0.5. Freeing them reverses it. TAU 2 is the one that
# turns out to be dominated, and is kept only to show the interior of the TAU axis.
#
# ALL OF THESE ARE TUNED and therefore flattering. This grid searches 1440 settings against the
# chemical row's 864, so every row here is charged more optimism than `Read_Across_Results/nested_out`.
# Whether any of it survives an honest nested evaluation is what the cluster job measures. Do not quote
# the comparison from here.

# Settings on a grid boundary, so the optimum may not be interior.
EDGE = {
    ("const",     5.0): ["LAMBDA_C = 8 (top)", "ALPHA = 0.1 (bottom)"],
    ("neff",      1.0): ["LAMBDA_C = 8 (top)", "ALPHA = 0.1 (bottom)", "ETA = 0.9 (top)"],
    ("neff",      5.0): ["LAMBDA_C = 8 (top)", "ALPHA = 0.1 (bottom)", "ETA = 0.9 (top)"],
    ("neff_full", 1.0): ["LAMBDA_C = 8 (top)", "ALPHA = 0.1 (bottom)", "RHO0 = 24 (top)"],
    ("neff_full", 2.0): ["LAMBDA_C = 8 (top)", "ALPHA = 0.1 (bottom)", "LAMBDA_P = 2 (top)",
                         "RHO0 = 24 (top)", "ETA = 0 (bottom)"],
    ("neff_full", 5.0): ["ALPHA = 0.1 (bottom)", "RHO0 = 24 (top)"],
}


# ==================================================================================================
# The support, and the checks

# ==================================================================================================
def support(ne, tau=TAU):
    """s = (n_eff - 1) / (n_eff - 1 + tau). Re-exported from `models._support` so a notebook can plot
    the curve without building a Params, and so this module and the engine cannot drift."""
    return X._support(ne, tau)


def _kernels(ctx, P):
    """{observed set: kappa^(k)} restricted to a real library, the candidate excluded."""
    KCACHE = kappa_cache(ctx, P, k_chem(ctx, P))
    hist = np.delete(np.arange(ctx.N), 0)
    return {O: KCACHE[O][np.ix_(hist, hist)] for O in KCACHE}, len(hist)


def verify_fc(ctx, eta_scale=ETA_SCALE, tau=TAU, verbose=True):
    """Eleven checks on ONE variant, three of them CONTROLS that must fail to be worth anything.
    `python full_chem.py` runs the lot over every entry of VARIANTS."""
    tau = float(tau)
    P = fc_params(eta_scale, tau, **_PROBE)
    KS, n = _kernels(ctx, P)
    scaled = eta_scale != "const"
    full = eta_scale == "neff_full"

    # 0. TAU = 1 IS 1 - 1/n_eff. Algebraically (n-1)/(n-1+1) = (n-1)/n, so that "simplification" is a
    #    member of this one-parameter family rather than a second link, and needs no separate code
    #    path. Asserted honestly: exact in R, while the two EXPRESSIONS can differ by one ulp in
    #    float64. Bit-exact on the reference values, within two ulps of 1.0 everywhere.
    _exact = np.array([1.0, 2.0, 5.0, 9.0, 40.0, 166.0, 1e6])
    assert np.array_equal(support(_exact, 1.0), 1.0 - 1.0 / _exact), \
        "support at TAU = 1 is not 1 - 1/n_eff on the reference values"
    _ne = np.concatenate([_exact, np.linspace(1.0, 200.0, 4001),
                          np.geomspace(1.0001, 1e6, 2000)])
    assert np.max(np.abs(support(_ne, 1.0) - (1.0 - 1.0 / _ne))) <= 2.3e-16, \
        "support at TAU = 1 departs from 1 - 1/n_eff by more than rounding"

    # 1. n_eff is EXACTLY 1 on a point mass and EXACTLY n on a flat row -- the two anchors of the
    #    interpretation, checked on synthetic rows rather than inferred from the data.
    pt = np.zeros((3, 3)); pt[:, 0] = 1.0; pt[0, 0] = 0.0; pt[0, 1] = 1.0
    assert np.allclose(n_eff(pt), 1.0), "n_eff of a point-mass row is not 1"
    flat = np.ones((4, 4)); np.fill_diagonal(flat, 0.0)
    assert np.allclose(n_eff(flat), 3.0), "n_eff of a flat row over 3 neighbours is not 3"

    # 2. and it stays in [1, n] on every row of every state a rollout can reach, at several LAMBDA_P
    for lp in (0.0, 0.5, 2.0, 8.0):
        Ks, nn = _kernels(ctx, replace(P, LAMBDA_P=lp))
        for O, K in Ks.items():
            ne = n_eff(K)
            assert ne.min() >= 1.0 - 1e-9 and ne.max() <= nn + 1e-9, (lp, O, ne.min(), ne.max())

    # 3. the support's three defining points at THIS tau, then its range on the real kernels
    assert support(1.0, tau) == 0.0, "s is not 0 at n_eff = 1"
    assert abs(support(1.0 + tau, tau) - 0.5) < 1e-12, f"s is not 1/2 at n_eff = 1 + TAU = {1+tau:g}"
    assert 0.999 < support(1e12, tau) < 1.0, "s does not saturate towards 1"
    for O, K in KS.items():
        sv = support(n_eff(K), tau)
        assert sv.min() >= 0.0 and sv.max() < 1.0, (O, "s left [0, 1)")

    # 4. THE eta = 1 DEGENERACY. Under "neff" the support is folded into eta, so eta_i < ETA strictly
    #    and the boundary is unreachable BY CONSTRUCTION. Under "neff_full" and "const" eta_i = ETA
    #    exactly, so safety rests on the GRID stopping below 1 -- a weaker guarantee, asserted as
    #    such rather than claimed to be structural.
    worst = max(float(np.max(np.asarray(eta_at(K, replace(P, ETA=float(e))))))
                for e in _ETA_AXIS for K in KS.values())
    if eta_scale == "neff":
        assert worst < max(_ETA_AXIS), "the neff support did not strictly reduce eta"
    assert worst < 1.0, "an anchor reached eta = 1"
    assert max(_ETA_AXIS) < 1.0, "the ETA axis reaches the degenerate point"

    # 5. THE BRANCH IS LIVE, and it is the right one. Exactly one of eta / scale is a per-anchor
    #    vector under a scaled link, and neither is under the constant one.
    K0 = KS[obs_key([])]
    ev, sv2 = np.ndim(eta_at(K0, P)), np.ndim(scale_at(K0, P))
    want = (1, 0) if eta_scale == "neff" else (0, 1) if full else (0, 0)
    assert (ev, sv2) == want, \
        f"{eta_scale}: eta ndim {ev}, scale ndim {sv2} -- the wrong factor is carrying n_eff"

    # 6. |rho| <= RHO0 on every reachable state, under every link -- scale <= 1 and |g| <= 1.
    Yl = {t: ctx.Y[t][np.delete(np.arange(ctx.N), 0)] for t in TEST_COLS}
    sm = {t: (Yl[t][:, None] == Yl[t][None, :]).astype(float) for t in TEST_COLS}
    for O, K in KS.items():
        for t, v in X.rho_it(K, sm, P).items():
            assert np.abs(v).max() <= P.RHO0 + 1e-9, (O, t, "rho left [-RHO0, RHO0]")

    # 7. THE NESTING, which differs by link. "const" and "neff" share the pure-muting edge at ETA = 0;
    #    "neff_full" shares it with neither, because s still scales the POSITIVE branch.
    a = leave_one_out(ctx, MODEL, replace(P, ETA=0.0))[0]
    b = leave_one_out(ctx, MODEL, replace(P, ETA=0.0, ETA_SCALE="const"))[0]
    if full:
        assert not np.array_equal(a, b), "neff_full matched const at ETA = 0; s is not scaling"
    else:
        assert np.array_equal(a, b), "ETA = 0 is not the shared pure-muting edge"

    # 8. CONTROL. A scaled link must DIFFER from the constant one at ETA > 0, or it is decorative.
    c = leave_one_out(ctx, MODEL, P)[0]
    d = leave_one_out(ctx, MODEL, replace(P, ETA_SCALE="const"))[0]
    moved = float(np.abs(c - d).max())
    if scaled:
        assert not np.array_equal(c, d), f"{eta_scale} predicts exactly what the constant link does"

    # 9. CONTROL. TAU is the knob it claims to be, and its two limits differ BY LINK:
    #      neff       large TAU -> s -> 0 -> pure muting;  TAU -> 0 -> the constant link
    #      neff_full  large TAU -> s -> 0 -> rho -> 0, i.e. the model returns the PRIOR;
    #                 TAU -> 0 -> s -> 1 -> the constant link
    if scaled:
        big = leave_one_out(ctx, MODEL, replace(P, TAU=1e9))[0]
        assert np.allclose(leave_one_out(ctx, MODEL, replace(P, TAU=1e-9))[0], d, atol=1e-6), \
            "TAU -> 0 did not collapse to the constant link"
        if full:
            pri = leave_one_out(ctx, MODEL, replace(P, RHO0=0.0))[0]
            assert np.allclose(big, pri, atol=1e-6), "large TAU did not collapse to the prior"
        else:
            assert np.allclose(big, a, atol=1e-9), "large TAU did not collapse to pure muting"

    # 10. CONTROL. Under the constant link TAU is INERT -- it must move nothing at all.
    if not scaled:
        for t2 in (0.5, 2.0, 100.0):
            assert np.array_equal(leave_one_out(ctx, MODEL, replace(P, TAU=t2))[0], c), \
                f"TAU = {t2} moved the constant link, where it should be inert"

    if verbose:
        ne0 = n_eff(K0)
        q = lambda v: "  ".join(f"{x:7.3f}"
                                for x in np.percentile(np.asarray(v, dtype=float), [0, 25, 50, 75, 100]))
        form = {"const":     "rho0 * g(2a-1 ; ETA)",
                "neff":      "rho0 * g(2a-1 ; ETA*s)     -- s on the CONTRADICTION branch",
                "neff_full": "rho0 * s * g(2a-1 ; ETA)   -- s on the WHOLE link"}[eta_scale]
        head = f"full_chem [{eta_scale}, TAU = {tau:g}]" if scaled else f"full_chem [{eta_scale}, TAU inert]"
        print(f"{head}  {form}")
        if scaled:
            bc = lambda v: np.broadcast_to(np.asarray(v, dtype=float), ne0.shape)
            print(f"        s      {q(support(ne0, tau))}     (min / p25 / med / p75 / max, s_0)")
            print(f"        eta_i  {q(bc(eta_at(K0, P)))}   ceiling ETA = {P.ETA:g}")
            print(f"        scale  {q(bc(scale_at(K0, P)))}")
            why = "by construction" if eta_scale == "neff" else f"because the axis stops at {max(_ETA_AXIS):g}"
            print(f"        largest eta_i over the WHOLE grid and every state: {worst:.4f} < 1 ({why})")
            lim = "the prior" if full else "pure muting"
            nest = ("ETA = 0 matches NEITHER const nor neff -- nested in nothing"
                    if full else "ETA = 0 is the shared pure-muting edge")
            print(f"        CONTROLS: differs from the constant link by up to {moved:.4f} in the posterior;")
            print(f"        TAU -> 0 recovers it, large TAU collapses to {lim}; {nest} ✓")
        else:
            print(f"        eta_i  {q(np.broadcast_to(float(eta_at(K0, P)), ne0.shape))}   (scalar, = ETA)")
            print("        CONTROL: TAU is inert here and moves nothing at 0.5 / 2 / 100 ✓")


def verify_scores(ctx, retune=True):
    """`SCORES[v]` still describes `TUNED[v]`, and `TUNED[v]` still wins `GRIDS`, at every variant."""
    for v in VARIANTS:
        got, want = score(ctx, MODEL, TUNED[v]), SCORES[v]
        for k, prec in (("brier", 5e-5), ("xent", 5e-5), ("accuracy", 5e-4), ("avg_tests", 5e-3)):
            assert abs(got[k] - want[k]) < prec, (v, k, got[k], want[k])
        for k in ("FP", "FN"):
            assert got[k] == want[k], (v, k, got[k], want[k])
    if retune:
        for v in VARIANTS:
            res, best_P = grid_search(ctx, MODEL, GRIDS[MODEL], fc_base(*v), verbose=False)
            assert abs(float(res.iloc[0]["brier"]) - SCORES[v]["brier"]) < 5e-5, \
                (v, "re-tuned Brier moved", res.iloc[0]["brier"])
            for k in GRIDS[MODEL]:
                assert abs(getattr(best_P, k) - getattr(TUNED[v], k)) < 1e-9, \
                    (v, k, getattr(best_P, k), getattr(TUNED[v], k))
            print(f"  {v[0]:10} TAU {v[1]:<4g} still wins its {len(res):4d}-setting grid ✓")


def table(ctx):
    """One row per runnable variant, in `tuned.table` shape."""
    import pandas as pd
    rows = []
    for v in VARIANTS:
        sc = score(ctx, MODEL, TUNED[v])
        rows.append({"link": v[0], "TAU": ("-" if v[0] == "const" else f"{v[1]:g}"),
                     "free params": N_FREE[MODEL],
                     "settings": int(np.prod([len(x) for x in GRIDS[MODEL].values()])),
                     **{k: sc[k] for k in ("brier", "xent", "accuracy", "avg_tests", "FP", "FN")},
                     "grid edge": ", ".join(EDGE.get(v, [])) or "-"})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ctx = load_context()
    for v in VARIANTS:
        verify_fc(ctx, *v)
        print()
    print(table(ctx).round(4).to_string(index=False), "\n")
    verify_scores(ctx, retune="--fast" not in sys.argv)
