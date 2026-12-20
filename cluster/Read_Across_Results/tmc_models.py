"""
tmc_models.py -- transfer-model comparison, with the prior held UNIFORM throughout.

`01_prior_comparison.ipynb` varies the prior and holds the transfer strength at a tuned scalar. This
module does the opposite: every model here uses `ra_models.prior_uniform`, so no chemical information
enters the belief at all, and the only thing that changes is how the reliability rho is set.

  1  scalar     rho_t = RHO                       one number for every assay and analogue
  2  per_test   rho_t in {RHO1, RHO2, RHO3}       one per assay, all three learned
  3  rho_it     rho_{i,t}(s_k)                    per analogue AND per state

Model 1 is not reimplemented -- it is `ra_models.MODELS["uniform"]`, called through
`ra_models.leave_one_out`. Models 2 and 3 get engines here.

Model 3 follows Case_Guided_Results/09_rho_it_seq but is restricted to TEST information. After the
first observation the neighbourhood around each anchor is reweighted by agreement with that result:

    kappa_ij^(1)  ~  kappa_ij^(0) * exp(BETA * 1{y_{j,t1} = y*_{t1}}),   sum over j != i = 1
    a_it^(1)      =  sum_{j != i} kappa_ij^(1) 1{y_{j,t} = y_{i,t}}
    rho_it(s_1)   =  RHO0 * log(a_it^(1) / (1 - a_it^(1)))

and the recursion continues past s_1, each new observation multiplying in another factor.

THE KEY FACT ABOUT kappa^(0), because it decides whether the model can learn at all. The update factor
depends on the NEIGHBOUR j, not the anchor i, so kappa^(k)_ij = kappa^(0)_ij * c_j for a single shared
vector c. If kappa^(0) is FLAT then kappa^(k) carries no anchor index either, and

    a_{i,t} = m_t        when y_{i,t} = 1          (m_t = the c-weighted positive rate on t)
            = 1 - m_t    when y_{i,t} = 0

are exactly complementary, so rho = +-RHO0 logit(m_t). The likelihood is sigma(rho/2) for y_{i,t}=1 and
1 - sigma(rho/2) otherwise, and 1 - sigma(-r/2) = sigma(r/2) -- so the sign flip cancels the outcome flip
and EVERY analogue receives the same likelihood. The update becomes a constant rescaling: the weights do
not move, the information gain is ~0, and the model cannot learn. Only the leave-one-out term breaks it,
at order 1/N. `verify()` check 3 asserts this rather than leaving it as a claim.

Model 09 escapes because its kappa^(0) is the chemical kernel, hence anchor-specific. The repair that
stays inside test information is to build kappa^(0) from ASSAY-PATTERN similarity:

    KAPPA0_MODE = "flat"     kappa^(0)_ij = 1/(N-1)                      -- the degenerate case
    KAPPA0_MODE = "pattern"  kappa^(0)_ij ~ exp(LAMBDA_P * agree_ij),    agree_ij = #{t: y_it = y_jt}

so an anchor's neighbours are the analogues that behave like it across the assay panel. Anchor-specific,
no chemistry, and the symmetry is broken.
"""
import os, sys
import numpy as np
import pandas as pd
from dataclasses import dataclass, replace

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import ra_models as M
from ra_models import TEST_COLS, Bundle
from src_case_based import kl_bernoulli, stopping_threshold

EPS = 1e-6          # agreement clip, the same convention as cgr_rho_it


# ==================================================================================================
# Parameters
# ==================================================================================================
@dataclass(frozen=True)
class ParamsT(M.Params):
    # model 2: one reliability per assay. NaN inherits P.RHO, so a plain M.Params behaves like model 1.
    RHO1: float = float("nan")
    RHO2: float = float("nan")
    RHO3: float = float("nan")
    # model 3
    LAMBDA_P: float = 1.0     # assay-pattern similarity in kappa^(0)  (0 => flat kernel)
    BETA:     float = 1.0     # pairwise: penalty per observed assay on which i and j DISAGREE
    # NB named ETA, not GAMMA: M.Params.GAMMA is the KL STOPPING parameter and must not be shadowed.
    ETA:      float = 0.0     # one-sided: bonus per observed assay on which j matches the RESULT y*
    # rho_it_agree (transfer_local_agreement.md SS1-5)
    # Weight on 1{z_i = z_j} in kappa. NaN INHERITS LAMBDA_P, which is the default: the label is then
    # just another binary attribute alongside the K-1 assays, counted at the same weight, and the
    # kernel has ONE sharpness parameter rather than two. Set 0.0 for the assay-only ablation, or any
    # other value to weight the label separately again.
    LAMBDA_Z: float = float("nan")
    # NB named ASYM, not GAMMA, for the same reason as ETA above. This is the `gamma` of S5: the
    # slope applied to BELOW-chance agreement. ASYM = 1 is the degenerate point -- keep it out of grids.
    ASYM:     float = 0.0     # rho = RHO0 * g(2a-1), g(x) = x if x >= 0 else ASYM * x
    # rho_it_seq / rho_it_seq_ct: gamma PER STATE. NaN inherits ASYM, as ASYM1/ASYM2 do, so a P
    # carrying only ASYM has ONE GLOBAL gamma -- which is what the chemically seeded model wants,
    # since its a^(0) is a real locality measure.
    #
    # Set it to 0.0 EXPLICITLY when kappa^(0) is FLAT. There a^(0) is m_t or 1 - m_t and measures
    # majority membership, so any ASYM0 > 0 MIS-SIGNS a minority anchor (S4.2: 0 mutes it to
    # L1 = 1/2, anything larger inverts it). `transfer_sequential_s0_diagnostics` pins it for that
    # reason; the pinning is deliberate and belongs in the caller, not in this default.
    ASYM0:    float = float("nan")
    # gamma_1 and gamma_2, for s_1 and s_2 where the kernel IS local. NaN inherits ASYM, so a P with
    # ASYM alone reproduces the single-gamma model exactly -- the same convention as RHO0_1..3.
    ASYM1:    float = float("nan")
    ASYM2:    float = float("nan")
    RHO0:     float = 4.0     # transfer scale: rho_it = RHO0 * logit(a_it)
    # per-assay transfer scale for the loao model, rho_it = RHO0_t * logit(a+_it). NaN inherits RHO0,
    # so a P with these unset reproduces the single-scale model exactly.
    RHO0_1:   float = float("nan")
    RHO0_2:   float = float("nan")
    RHO0_3:   float = float("nan")
    RHO_S0:   float = 6.0     # scalar reliability at s_0, where no assay has been observed yet
    # rho_it_seq only: what to do at s_0, where kappa^(0) is flat. "flat" is the specification of
    # transfer_sequential_rho_it.md SS1 taken literally; "scalar" is the RHO_S0 fallback that
    # `rollout_pairwise` uses instead. See S4.2 -- the flat form makes a^(0) a majority-membership
    # test, so it is the default but not obviously the right choice, and both are reported.
    S0_MODE:  str   = "flat"
    # Which prior over the latent analogue index. "uniform" is this module's original setting and
    # stays the default, so every existing caller is unaffected; "chem_prior" is
    # M.prior_tanimoto_mech, w0_i ~ exp(-LAMBDA_F d_i + LAMBDA_C phi_i).
    PRIOR:    str   = "uniform"


PRIORS = {"uniform": M.prior_uniform, "chem_prior": M.prior_tanimoto_mech}


def prior_of(P):
    """The prior function named by P.PRIOR."""
    if P.PRIOR not in PRIORS:
        raise ValueError(f"PRIOR must be one of {tuple(PRIORS)}, got {P.PRIOR!r}")
    return PRIORS[P.PRIOR]


def rho_per_test(P):
    """{assay: rho_t} for model 2. NaN inherits P.RHO, so RHO alone reproduces model 1 exactly."""
    out, fallback = {}, float(P.RHO)
    for t, name in zip(TEST_COLS, ("RHO1", "RHO2", "RHO3")):
        v = float(getattr(P, name, np.nan))
        out[t] = fallback if np.isnan(v) else v
    return out


# ==================================================================================================
# Model 2 -- one reliability per assay
# ==================================================================================================
def likelihood_per_test(ctx, hist, P):
    """L1[t][i] = P(Y_t* = 1 | H = i). rho_t does not depend on the weights, so this is fixed for the
    whole rollout and is built once per candidate."""
    rho = rho_per_test(P)
    return {t: M.sigma(ctx.Y[t][hist], rho[t]) for t in TEST_COLS}


def gains_at(w, z_hist, remaining, L1):
    """Expected-KL information gain per remaining assay, from a precomputed likelihood table."""
    p_k = float(w @ z_hist)
    g = {}
    for t in remaining:
        l1 = L1[t]; l0 = 1.0 - l1
        P1 = float(l1 @ w); P0 = float(l0 @ w)
        r1 = w * l1; r0 = w * l0
        s1, s0 = r1.sum(), r0.sum()
        pz1 = float(r1 @ z_hist) / s1 if s1 > 0 else p_k
        pz0 = float(r0 @ z_hist) / s0 if s0 > 0 else p_k
        g[t] = P1 * kl_bernoulli(pz1, p_k) + P0 * kl_bernoulli(pz0, p_k)
    return g, p_k


def rollout_static(ctx, cand, hist, w0, z_hist, L1, P, gamma, min_tests, force_all=False):
    """Greedy max-IG assay choice + KL stopping, with a fixed likelihood table."""
    w = w0.copy()
    remaining, n = list(TEST_COLS), 0
    tests_run, outs = {}, []
    traj = [float(w @ z_hist)]
    while remaining:
        g, p_k = gains_at(w, z_hist, remaining, L1)
        best = max(remaining, key=lambda t: g[t])
        if not force_all and n >= min_tests and g[best] < stopping_threshold(p_k, gamma, P.THETA):
            break
        v = int(ctx.Y[best][cand])
        l1 = L1[best]
        w = w * (l1 if v == 1 else (1.0 - l1))
        s = w.sum()
        assert s > 0.0, f"analogue weight annihilated by {best}={v} (candidate {cand})"
        w = w / s
        remaining.remove(best); n += 1
        tests_run[best] = v; outs.append(v)
        traj.append(float(w @ z_hist))
    return {"post": float(w @ z_hist), "n_tests": n, "w_final": w, "tests_run": tests_run,
            "outs": outs, "traj": traj,
            "eig0": max(gains_at(w0, z_hist, list(TEST_COLS), L1)[0].values())}


# ==================================================================================================
# Model 3 -- per analogue and per state, from test information only
# ==================================================================================================
def agree_counts(ctx):
    """agree_ij = #{t : y_{i,t} = y_{j,t}}, in {0,1,2,3}. The only similarity this module uses."""
    Y = np.column_stack([ctx.Y[t] for t in TEST_COLS])
    return sum((Y[:, k][:, None] == Y[:, k][None, :]).astype(float) for k in range(Y.shape[1]))


def kappa0(ctx, P, mode="pattern"):
    """The baseline neighbourhood, N x N with a zero diagonal (every sum below runs over j != i).

    "flat"    -- 1 off the diagonal. Carries no anchor index, which is what makes the model degenerate;
                 kept so that the literal specification can be run and reported.
    "pattern" -- exp(LAMBDA_P * agree_ij): an anchor's neighbours are the analogues that behave like it
                 across the assay panel. Anchor-specific, and still test information only.
    """
    N = ctx.N
    if mode == "flat":
        K = np.ones((N, N))
    elif mode == "pattern":
        K = np.exp(P.LAMBDA_P * agree_counts(ctx))
    else:
        raise ValueError(f"unknown kappa0 mode {mode!r}")
    np.fill_diagonal(K, 0.0)
    return K


def agreement_c(Kh, c, y_t):
    """a_{i,t} at the current neighbourhood weights, in two matvecs. No rank-one correction needed:
    `Kh` already excludes the held-out candidate, so every sum runs over the historical set only."""
    den = Kh @ c
    n1 = Kh @ (c * (y_t == 1))                  # neighbourhood mass on the analogues with y_{j,t} = 1
    num = np.where(y_t == 1, n1, den - n1)      # agreement is with the ANCHOR's own outcome
    return np.clip(num / den, EPS, 1.0 - EPS)


def rho_and_L1(Kh, c, Yloc, rho0):
    """(rho, L1) for every assay at the current neighbourhood weights."""
    rho, L1 = {}, {}
    for t in TEST_COLS:
        a = agreement_c(Kh, c, Yloc[t])
        rho[t] = rho0 * np.log(a / (1.0 - a))
        L1[t] = M.sigma(Yloc[t], rho[t])
    return rho, L1


# --------------------------------------------------------------------------------------------------
# LEAVE-ONE-ASSAY-OUT kernel with the agreement keyed to a FIXED REFERENCE.
#
# Both earlier attempts defined a_{i,t} as the neighbourhood's agreement with the ANCHOR'S OWN outcome on
# t. That is what kills them: two anchors sharing a neighbourhood but differing in y_{i,t} then get exactly
# complementary agreements, hence opposite-signed rho, and since the likelihood is sigma(rho/2) when
# y* = y_{i,t} and 1 - sigma(rho/2) otherwise, with 1 - sigma(-r/2) = sigma(r/2), the sign flip cancels the
# outcome flip and the likelihood stops depending on y_{i,t} -- the one quantity transfer conveys.
#
# This formulation fixes both halves:
#
#   kappa_ij^(t) ~ exp(LAMBDA_P * sum_{u in T \ {t}} 1{y_iu = y_ju}),   j != i,  zero diagonal
#   a+_{i,t}     = sum_{j!=i} kappa_ij^(t) 1{y_jt = 1} / sum_{j!=i} kappa_ij^(t)
#   rho_{i,t}    = RHO0 * logit(a+_{i,t})
#
#   * the neighbourhood reads T \ {t} and the statistic reads t, so the metric and the statistic never
#     share a bit -- non-circular, unlike the `pattern` kernel which counted agreement over ALL assays;
#   * a+ is the neighbourhood's POSITIVE RATE, not agreement with the anchor. It does not reference
#     y_{i,t} at all, so anchors sharing a neighbourhood get the SAME rho whatever their own record says,
#     and the likelihood genuinely differs between them. No cancellation is possible.
#
# rho_{i,t} is STATE-INDEPENDENT (T \ {t} is every assay but the target, not just the observed ones), so
# the likelihood table is fixed for the whole rollout, built once per candidate, and `rollout_static`
# handles it. Two free parameters, and no s_0 fallback is needed.
# --------------------------------------------------------------------------------------------------
def kappa_loao(ctx, P):
    """{assay: N x N kernel} where the neighbourhood for target assay t is built from agreement on every
    OTHER assay. Zero diagonal, since every sum runs over j != i."""
    K = {}
    for t in TEST_COLS:
        agree = sum((ctx.Y[u][:, None] == ctx.Y[u][None, :]).astype(float)
                    for u in TEST_COLS if u != t)
        A = np.exp(P.LAMBDA_P * agree)
        np.fill_diagonal(A, 0.0)
        K[t] = A
    return K


# --------------------------------------------------------------------------------------------------
# ANCHOR AGREEMENT -- transfer_local_agreement.md, sections 1-5.
#
# Two changes from `rho_loao` above, which uses the neighbourhood POSITIVE RATE through a logit:
#
#   1. the statistic conditions on the anchor's OWN record,
#        a_{i,t} = sum_{j != i} ktilde_ij 1{y_jt = y_it}   ( = pbar if y_it = 1, else 1 - pbar )
#      which is what the likelihood actually asks for -- "will the candidate reproduce i's result?"
#      rather than "is this region positive?";
#
#   2. the link is two-sided and NOT odd about a = 1/2,
#        rho_{i,t} = RHO0 * g(2 a_{i,t} - 1),     g(x) = x if x >= 0 else ASYM * x
#      The Proposition of S4 says the likelihood stops reading y_{i,t} exactly when the link IS odd
#      about 1/2 -- which is why the logit form had to use the positive rate instead. ASYM = 1 is that
#      odd case; every other value keeps the model case-based.
#
# The kernel also admits the historical label, the only information bit available beyond the assays,
# taking the neighbourhood from 4 anchor classes to 8.
# --------------------------------------------------------------------------------------------------
def g_link(x, asym):
    """The bounded two-sided link  g_gamma(x) = x if x >= 0 else gamma * x,  for x = 2 * (a statistic
    in [0,1]) - 1. Shared by `rho_agree` and `rho_ra`, which differ only in which statistic they feed
    it. Bounded by construction, so nothing diverges and no clip is needed."""
    return np.where(x >= 0.0, x, asym * x)


def lambda_z_of(P):
    """The weight on 1{z_i = z_j}. NaN inherits LAMBDA_P -- the default -- so the label is just
    another binary attribute and the kernel has a single sharpness parameter."""
    v = float(getattr(P, "LAMBDA_Z", np.nan))
    return float(P.LAMBDA_P) if np.isnan(v) else v


def kappa_agree(ctx, P):
    """{assay: N x N kernel}, zero diagonal:

        kappa^(t)_ij ~ exp( LAMBDA_P * #agreements on T \\ {t}  +  LAMBDA_Z * 1{z_i = z_j} )

    With LAMBDA_Z inheriting LAMBDA_P (the default) this is one parameter over a count of shared
    attributes -- the K-1 other assays and the label, treated alike:

        kappa^(t)_ij ~ exp( LAMBDA_P * ( #agreements on T \\ {t} + 1{z_i = z_j} ) )

    LAMBDA_Z = 0 recovers the assay-only kernel of `kappa_loao`. Both terms are test-side, so no
    chemical descriptor is read."""
    samez = (ctx.z_full[:, None] == ctx.z_full[None, :]).astype(float)
    lz = lambda_z_of(P)
    K = {}
    for t in TEST_COLS:
        agree = sum((ctx.Y[u][:, None] == ctx.Y[u][None, :]).astype(float)
                    for u in TEST_COLS if u != t)
        A = np.exp(P.LAMBDA_P * agree + lz * samez)
        np.fill_diagonal(A, 0.0)
        K[t] = A
    return K


def agreement_agree(ctx, K, hist, P):
    """a_{i,t}, the kernel-weighted fraction of i's neighbours that MATCH i on assay t.

    Computed from the positive rate rather than by forming an N x N indicator: by the S3 identity
    a = pbar when y_it = 1 and 1 - pbar when y_it = 0, so one matvec per assay suffices."""
    a = {}
    for t in TEST_COLS:
        Kh = K[t][np.ix_(hist, hist)]          # the candidate is excluded from every neighbourhood
        y = ctx.Y[t][hist]
        pbar = (Kh @ (y == 1).astype(float)) / Kh.sum(1)
        a[t] = np.where(y == 1, pbar, 1.0 - pbar)
    return a


def rho_agree(ctx, K, hist, P):
    """rho_{i,t} = RHO0_t * g(2 a_{i,t} - 1),  g(x) = x if x >= 0 else ASYM * x.

    Bounded in [-ASYM * RHO0_t, RHO0_t], so unlike the logit form nothing diverges at a in {0, 1} and
    no clip is needed. ASYM = 0 sends a contradicted anchor to rho = 0 (uninformative); ASYM in (0, 1)
    inverts it at a discount; ASYM = 1 is degenerate.

    RHO0_t comes from `rho0_per_test`: RHO0_1..3 default to NaN and inherit the single RHO0, so the
    tied model is the RHO0_1 = RHO0_2 = RHO0_3 slice of the per-assay one and both run here."""
    rho0 = rho0_per_test(P)
    a = agreement_agree(ctx, K, hist, P)
    return {t: rho0[t] * g_link(2.0 * a[t] - 1.0, P.ASYM) for t in TEST_COLS}


def likelihood_agree(ctx, K, hist, P):
    """L1[t][i] = P(Y_t* = 1 | H = i). State-independent, so built once per candidate."""
    rho = rho_agree(ctx, K, hist, P)
    return {t: M.sigma(ctx.Y[t][hist], rho[t]) for t in TEST_COLS}


def chem_kernel(ctx, P):
    """The unnormalised chemical-similarity kernel with each HISTORICAL chemical in turn as the query
    -- the same functional form as `M.prior_tanimoto_mech`, so this is the prior's own notion of
    "near", reused to say whose outcome should transfer. Zero diagonal, every sum runs over j != i.

    Symmetric even though the N_MIN gate reads the query's alert group, because same_alert[i,j]
    implies alert_size[i] == alert_size[j]. Identical to `cgr_rho_it.kappa_kernel`; `verify()` asserts
    it row by row against the prior."""
    strong = ctx.same_alert & (ctx.alert_size[:, None] >= P.N_MIN)
    mech   = ctx.same_alert | ctx.shared_cls
    phi    = strong + P.ALPHA * (mech & ~strong)
    K = np.exp(-P.LAMBDA_F * ctx.Tdist + P.LAMBDA_C * phi)
    np.fill_diagonal(K, 0.0)
    return K


def kappa_loao_chem(ctx, P):
    """{assay: N x N kernel} combining CHEMISTRY with assay-pattern agreement:

        kappa^(t)_ij  ~  exp( LAMBDA_P sum_{u != t} 1{y_iu = y_ju} - LAMBDA_F d_ij + LAMBDA_C phi_ij )

    The assay term still reads T \\ {t}, so the neighbourhood used to judge assay t is never defined
    by t itself. The chemical term needs no such exclusion -- it carries no assay information -- but
    it does need the CANDIDATE excluded, which `leave_one_out` does by slicing to `hist`.

    Nests both earlier kernels: LAMBDA_P = 0 is the pure chemical kernel of `cgr_rho_it` (model 07),
    and LAMBDA_F = LAMBDA_C = 0 is `kappa_loao`, the uniform-prior kernel."""
    chem = chem_kernel(ctx, P)                      # already zero on the diagonal
    K = {}
    for t in TEST_COLS:
        agree = sum((ctx.Y[u][:, None] == ctx.Y[u][None, :]).astype(float)
                    for u in TEST_COLS if u != t)
        A = chem * np.exp(P.LAMBDA_P * agree)
        np.fill_diagonal(A, 0.0)
        K[t] = A
    return K


def rho0_per_test(P):
    """{assay: RHO0_t}, the per-assay transfer scale. NaN inherits P.RHO0, so RHO0 alone reproduces the
    single-scale model exactly -- the same fallback convention as `rho_per_test`."""
    out, fallback = {}, float(P.RHO0)
    for t, name in zip(TEST_COLS, ("RHO0_1", "RHO0_2", "RHO0_3")):
        v = float(getattr(P, name, np.nan))
        out[t] = fallback if np.isnan(v) else v
    return out


def rho_loao(ctx, K, hist, P):
    """rho_{i,t} = RHO0_t * logit(a+_{i,t}) for each i in `hist`. `a+` is the neighbourhood's positive rate
    on t -- keyed to y_{j,t}=1, never to the anchor's own outcome, which is what avoids the cancellation.

    RHO0_t defaults to the single RHO0, so `rho_it_loao` is the tied RHO0_1 = RHO0_2 = RHO0_3 slice of
    `rho_it_loao_t`, exactly as `scalar` is the tied slice of `per_test`."""
    rho0 = rho0_per_test(P)
    rho = {}
    for t in TEST_COLS:
        Kh = K[t][np.ix_(hist, hist)]          # the candidate is excluded from every neighbourhood
        y = ctx.Y[t][hist]
        ap = np.clip((Kh @ (y == 1).astype(float)) / Kh.sum(1), EPS, 1.0 - EPS)
        rho[t] = rho0[t] * np.log(ap / (1.0 - ap))
    return rho


def likelihood_loao(ctx, K, hist, P):
    """L1[t][i] = P(Y_t* = 1 | H = i). Fixed for the whole rollout, so built once per candidate."""
    rho = rho_loao(ctx, K, hist, P)
    return {t: M.sigma(ctx.Y[t][hist], rho[t]) for t in TEST_COLS}


# --------------------------------------------------------------------------------------------------
# READ-ACROSS TRANSFER -- the CHEMICAL kernel with the BOUNDED link.
#
#   kappa^(t)_ij = exp( -LAMBDA_F d_ij + LAMBDA_C phi_ij + LAMBDA_P sum_{u != t} 1{y_iu = y_ju} )
#   pbar_{i,t}   = sum_{j != i} ktilde^(t)_ij 1{y_jt = 1}          the neighbourhood POSITIVE RATE
#   rho_{i,t}    = RHO0_t * g_gamma(2 pbar_{i,t} - 1)
#
# The kernel is `kappa_loao_chem`, shared with `rho_it_loao_ct`; the link is `g_link`, shared with
# `rho_it_agree`. This is the one combination neither of those covers, and it differs from each in
# exactly one place, which is what makes both comparisons clean.
#
# TWO PROPERTIES ARE SPECIFIC TO THIS COMBINATION, and both cut against habits formed on the other
# two models -- they are asserted in `verify()` rather than left here as prose.
#
# 1. ASYM = 1 IS NOT DEGENERATE HERE. The S4 Proposition of transfer_local_agreement.md says the
#    likelihood stops reading y_{i,t} when the link is odd about 1/2 -- but it is a statement about
#    statistics that READ y_{i,t}, i.e. the anchor agreement of `rho_agree`. pbar never reads y_{i,t}:
#    it is keyed to y_{j,t} = 1 for the neighbours. So the likelihood reads the anchor's own outcome
#    only through M.sigma, two anchors sharing a kernel row but differing on y_{i,t} get L and 1 - L,
#    and no cancellation is possible at ANY gamma. ASYM = 1 is simply the plain linear link
#    rho = RHO0 (2 pbar - 1), and it is deliberately INSIDE the grid. Do not copy the exclusion
#    comment from `rho_it_agree`.
#
# 2. LAMBDA_F BREAKS THE RESOLUTION CEILING. rho_{i,t} depends on the anchor only through its kernel
#    row. With an assay-only kernel that row is fixed by the pattern on T \ {t}, so rho takes at most
#    2^(K-1) = 4 values -- a factor, not an analogue-specific quantity, and no tuning changes it.
#    d_ij is real-valued Tanimoto distance, so at LAMBDA_F > 0 every anchor has a distinct row and rho
#    takes up to N-1 values. This is the only rho_{i,t} in the module that is genuinely per-analogue.
#
#    That is a statement about rho, NOT about assay selection. Under a UNIFORM prior w0 is flat and
#    the rho vector is common to every candidate up to the single held-out element, so the step-0
#    choice stays candidate-independent however continuous rho becomes. The prior is what makes
#    selection case-specific; this model separates the two claims cleanly.
#
# rho is STATE-INDEPENDENT (T \ {t} is every assay but the target, and chemistry reads no assay at
# all), so the likelihood table is built once per candidate and `rollout_static` is the right engine.
# --------------------------------------------------------------------------------------------------
def kappa_ra(ctx, P):
    """The read-across kernel: chemistry plus assay-pattern agreement, zero diagonal.

    Identical to `kappa_loao_chem`, and deliberately delegates rather than duplicating -- `verify()`
    asserts the two agree. Named separately so the kernel is findable from the model name."""
    return kappa_loao_chem(ctx, P)


def rho_ra(ctx, K, hist, P):
    """rho_{i,t} = RHO0_t * g(2 pbar_{i,t} - 1),  g(x) = x if x >= 0 else ASYM * x.

    The same statistic as `rho_loao` -- the neighbourhood positive rate -- through a different link.
    Bounded in [-ASYM * RHO0_t, RHO0_t], so unlike the logit form nothing can diverge at pbar in
    {0, 1} and no EPS clip is needed. The difference is one of SCALE, not of clipping: on this data
    the logit form's clip does not actually bind (`verify()` counts 0 entries), but it still reaches
    |rho| = 21.7 where the bounded link is held to 4 -- a likelihood of 1 - 2e-5 from a neighbourhood
    that is merely lopsided. Which behaviour is wanted is the question the notebook measures.

    RHO0_t comes from `rho0_per_test`, so the tied model is the RHO0_1 = RHO0_2 = RHO0_3 slice."""
    rho0 = rho0_per_test(P)
    rho = {}
    for t in TEST_COLS:
        Kh = K[t][np.ix_(hist, hist)]          # the candidate is excluded from every neighbourhood
        y = ctx.Y[t][hist]
        pbar = (Kh @ (y == 1).astype(float)) / Kh.sum(1)
        rho[t] = rho0[t] * g_link(2.0 * pbar - 1.0, P.ASYM)
    return rho


def likelihood_ra(ctx, K, hist, P):
    """L1[t][i] = P(Y_t* = 1 | H = i). State-independent, so built once per candidate."""
    rho = rho_ra(ctx, K, hist, P)
    return {t: M.sigma(ctx.Y[t][hist], rho[t]) for t in TEST_COLS}


# --------------------------------------------------------------------------------------------------
# The PAIRWISE compatibility kernel -- the repair for the one-sided degeneracy above.
#
# A one-sided factor exp(BETA 1{y_{j,t1} = y*}) depends on the neighbour j alone, which is exactly why
# it collapses. A pairwise factor compares the two HISTORICAL analogues instead, so it depends on both
# i and j and creates real anchor-specific structure:
#
#   c_ij(s_k) = exp(-BETA * sum_{u in O_k} 1{y_iu != y_ju})  *  exp(ETA * sum_{u in O_k} 1{y_ju = y*_u})
#               \_______ pairwise, anchor-specific _______/     \______ one-sided, outcome-aware _____/
#
# Both terms are SUMMED over the observed assays, so each new result sharpens the neighbourhood further
# rather than replacing the previous one. ETA = 0 is the pure pairwise form; BETA = 0 is the degenerate
# original; BETA = ETA = 0 is flat.
#
# It also removes the circularity that sinks the `pattern` kernel. `d_ij` reads only the OBSERVED assays,
# while rho_{i,t} is needed only for the UNOBSERVED ones -- an observed assay has left `remaining` -- so
# the metric ("who is near i") and the statistic ("do they agree with i on t") never share a bit. Flat
# kappa^(0) is therefore the correct baseline here, not a concession.
# --------------------------------------------------------------------------------------------------
def neq_matrices(ctx):
    """NEQ[t][i,j] = 1 where analogues i and j DISAGREE on assay t. Built once per context; the pairwise
    penalty for an observed set O is then just the sum of these, which is why the kernel costs nothing."""
    return {t: (ctx.Y[t][:, None] != ctx.Y[t][None, :]).astype(float) for t in TEST_COLS}


def pairwise_kernel(NEQh, observed, g, P):
    """kappa^(k) over `hist`, unnormalised. `observed` is the list of assays run so far and `g` the
    one-sided per-neighbour vector. Depends on the observed SET only through NEQ, so no outcome enters
    the pairwise half -- that is what keeps it anchor-specific rather than neighbour-specific."""
    D = np.zeros_like(next(iter(NEQh.values())))
    for u in observed:
        D = D + NEQh[u]
    K = np.exp(-P.BETA * D)
    np.fill_diagonal(K, 0.0)                    # every sum runs over j != i
    return K * g[None, :]                       # the one-sided term scales columns


def agreement_pairwise(K, same_t):
    """a_{i,t} = sum_{j!=i} kappa_ij 1{y_jt = y_it} / sum_{j!=i} kappa_ij, for a full matrix kernel."""
    den = K.sum(1)
    num = (K * same_t).sum(1)
    return np.clip(num / den, EPS, 1.0 - EPS)


def rho_and_L1_pairwise(K, same, Yloc, rho0):
    rho, L1 = {}, {}
    for t in TEST_COLS:
        a = agreement_pairwise(K, same[t])
        rho[t] = rho0 * np.log(a / (1.0 - a))
        L1[t] = M.sigma(Yloc[t], rho[t])
    return rho, L1


def rollout_pairwise(ctx, cand, hist, w0, z_hist, NEQh, same, Yloc, P, gamma, min_tests,
                     force_all=False):
    """As `rollout_rho_it`, but the neighbourhood is the pairwise kernel above.

    At s_0 nothing has been observed, so the pairwise kernel is flat and would be degenerate; the model
    uses a SCALAR `RHO_S0` there and switches to rho_{i,t} from s_1. That matches the specification,
    which defines only rho_{i,t}(s_1), and makes the first assay choice identical to the scalar model's."""
    w = w0.copy()
    remaining, n = list(TEST_COLS), 0
    observed, tests_run, outs = [], {}, []
    traj = [float(w @ z_hist)]
    L1 = {t: M.sigma(Yloc[t], P.RHO_S0) for t in TEST_COLS}      # s_0: scalar fallback
    eig0 = max(gains_at(w0, z_hist, list(TEST_COLS), L1)[0].values())
    g = np.ones(len(hist))
    while remaining:
        gains, p_k = gains_at(w, z_hist, remaining, L1)
        best = max(remaining, key=lambda t: gains[t])
        if not force_all and n >= min_tests and gains[best] < stopping_threshold(p_k, gamma, P.THETA):
            break
        v = int(ctx.Y[best][cand])
        w = w * (L1[best] if v == 1 else (1.0 - L1[best]))
        s = w.sum()
        assert s > 0.0, f"analogue weight annihilated by {best}={v} (candidate {cand})"
        w = w / s
        observed.append(best)
        g = g * np.exp(P.ETA * (Yloc[best] == v))               # one-sided term, summed over O_k
        g = g / g.max()
        remaining.remove(best); n += 1
        tests_run[best] = v; outs.append(v)
        traj.append(float(w @ z_hist))
        K = pairwise_kernel(NEQh, observed, g, P)
        _, L1 = rho_and_L1_pairwise(K, same, Yloc, P.RHO0)
    return {"post": float(w @ z_hist), "n_tests": n, "w_final": w, "observed": observed,
            "tests_run": tests_run, "outs": outs, "traj": traj, "eig0": eig0}


# --------------------------------------------------------------------------------------------------
# SEQUENTIAL rho^(k) -- transfer_sequential_rho_it.md.
#
#   ktilde^(k)_ij  ~  exp( LAMBDA_P * sum_{u in O_k} 1{y_iu = y_ju} ),   j != i
#   a^(k)_{i,t}    =  sum_{j != i} ktilde^(k)_ij 1{y_jt = y_it},         t in U_k
#   rho^(k)_{i,t}  =  RHO0_t * g_ASYM( 2 a^(k)_{i,t} - 1 )
#
# O_0 is empty, so the exponent is an empty sum and kappa^(0) is flat: step 0 is the k = 0 case of the
# same formula, not a separate rule.
#
# RELATION TO `pairwise_kernel`, which this deliberately does NOT call. That form is
# exp(-BETA * #disagreements); this one is exp(+LAMBDA_P * #agreements). They differ by a factor
# exp(LAMBDA_P |O_k|) that is constant across j for fixed i, so they are the SAME kernel once the row
# is normalised -- and `verify()` asserts exactly that rather than leaving it as a claim. The kernel is
# written in the specification's own form so the code reads like the derivation.
#
# The one genuinely new part is the LINK. `rho_and_L1_pairwise` uses the logit, and `verify()` check 9
# records what that costs: within an observed-pattern class, two anchors differing only in y_{i,t}
# receive nearly the same likelihood, because the logit is odd about 1/2 and the sign flip cancels the
# outcome flip. g_ASYM is not odd for ASYM != 1, so the cancellation is broken by construction. That is
# the whole point of the model, and check "cancellation broken" below is the measurement of it.
#
# ASYM = 1 IS THE DEGENERATE POINT HERE -- the opposite of `rho_it_ra`. The statistic is ANCHOR
# AGREEMENT, which reads y_{i,t}, so the S4 Proposition applies and ASYM = 1 must stay out of the grid.
# In `rho_it_ra` the statistic is the positive rate, which does not read y_{i,t}, and there ASYM = 1 is
# an ordinary interior value. The two rules are opposite; do not transpose them.
#
# ETA plays no part: the kernel reads the observed SET only, never the outcomes and never the weights.
# That keeps the update Bayes (no w in the likelihood) and makes L1 a pure function of `observed`, so
# there are at most 2^K distinct likelihood tables and the diagnostics need one extra argument rather
# than a filtering state.
# --------------------------------------------------------------------------------------------------
def same_matrices(ctx):
    """SAME[t][i,j] = 1 where analogues i and j AGREE on assay t -- the specification's indicator."""
    return {t: (ctx.Y[t][:, None] == ctx.Y[t][None, :]).astype(float) for t in TEST_COLS}


def kappa_seq(SAMEh, observed, P):
    """kappa^(k) over `hist`, unnormalised: exp(LAMBDA_P * #agreements on O_k), zero diagonal.

    `observed` empty gives an empty sum, hence the flat kappa^(0) of the specification's step 0."""
    A = np.zeros_like(next(iter(SAMEh.values())))
    for u in observed:
        A = A + SAMEh[u]
    K = np.exp(P.LAMBDA_P * A)
    np.fill_diagonal(K, 0.0)                    # every sum runs over j != i
    return K


def seq_kernels(ctx, P, chem=False):
    """{observed subset: full N x N kernel} for every subset a rollout can reach -- at most 2^K = 8.

    The point is that kappa_seq depends ONLY on LAMBDA_P and the observed set: not on RHO0, not on
    ASYM. Built per candidate per state it costs ~500 exp() of a 166 x 166 matrix per fit; built here
    it costs 8 of a 167 x 167, and the rollout just slices. Zeroing the diagonal on the full matrix
    and then slicing to `hist` gives exactly the same sub-kernel as slicing first and zeroing after,
    because `hist` excludes the candidate -- `verify()` asserts the two paths agree to machine
    precision rather than leaving that as an argument.

    `chem` seeds the neighbourhood with `chem_kernel` instead of a flat kappa^(0), which is the whole
    of `rho_it_seq_ct` (transfer_chem_sequential_rho_it.md). Both factors already carry a zero
    diagonal, so the product does too, and at |O| = K-1 the result coincides EXACTLY with
    `kappa_loao_chem` for the one remaining assay -- also asserted."""
    from itertools import combinations
    SM = same_matrices(ctx)
    C = chem_kernel(ctx, P) if chem else None
    out = {}
    for r in range(len(TEST_COLS) + 1):
        for O in combinations(TEST_COLS, r):
            K = kappa_seq(SM, list(O), P)
            out[O] = K if C is None else K * C
    return out


def asym_at(P, k):
    """The gamma that applies at state s_k, in ONE place so the engine and the diagnostics cannot
    disagree about which state gets which -- the same reason `kappa_for` and `rho0_per_test` exist.

    ASYM0 / ASYM1 / ASYM2 all inherit ASYM when NaN, so a P carrying only ASYM is the single global
    gamma. Pin a state by setting its field explicitly -- ASYM0 = 0.0 for a FLAT kappa^(0), where any
    positive gamma mis-signs a minority anchor (S4.2)."""
    v = float(getattr(P, ("ASYM0", "ASYM1", "ASYM2")[min(k, 2)], np.nan))
    return float(P.ASYM) if np.isnan(v) else v


def _seq_key(observed):
    """Kernel key. The exponent is a SUM of indicators, so the kernel depends on the observed SET and
    not the order it was collected in."""
    return tuple(t for t in TEST_COLS if t in observed)


def rho_and_L1_seq(K, same, Yloc, P, k):
    """(rho^(k), L1) at state s_k, through the BOUNDED link in place of the logit.

    `k` is the number of assays observed, and it picks the gamma via `asym_at`: s_0 gets ASYM0 (0 by
    default, which mutes a contradicted anchor rather than inverting it), s_1 and s_2 get gamma_1 and
    gamma_2. Bounded in [-gamma * RHO0_t, RHO0_t], so nothing diverges at a in {0, 1}."""
    rho0, g = rho0_per_test(P), asym_at(P, k)
    rho, L1 = {}, {}
    for t in TEST_COLS:
        a = agreement_pairwise(K, same[t])
        rho[t] = rho0[t] * g_link(2.0 * a - 1.0, g)
        L1[t] = M.sigma(Yloc[t], rho[t])
    return rho, L1


def rollout_seq(ctx, cand, hist, w0, z_hist, KFULL, same, Yloc, P, gamma, min_tests,
                force_all=False):
    """As `rollout_pairwise`, but the kernel is the agreement form and the link is bounded.

    Shorter than `rollout_pairwise` because ETA = 0 leaves no one-sided vector to carry: the kernel is
    a function of `observed` alone, so it is rebuilt from scratch at each state.

    S0_MODE picks what happens at s_0, where kappa^(0) is flat:
      "flat"    the specification literally -- rho^(0) = RHO0 g(2 a^(0) - 1). a^(0) then takes only two
                values, m_t and 1 - m_t, so it measures majority membership rather than locality, and
                every minority-class anchor gets L1 >= 1/2 whatever ASYM is (see S4.2 and the
                step-0 direction check in `verify()`). This is the default because it is the spec.
      "scalar"  the RHO_S0 fallback `rollout_pairwise` uses, which sidesteps that."""
    w = w0.copy()
    remaining, n = list(TEST_COLS), 0
    observed, tests_run, outs = [], {}, []
    traj = [float(w @ z_hist)]
    Kh = lambda O: KFULL[_seq_key(O)][np.ix_(hist, hist)]   # candidate excluded from every nbhd
    if P.S0_MODE == "scalar":
        L1 = {t: M.sigma(Yloc[t], P.RHO_S0) for t in TEST_COLS}
    else:
        _, L1 = rho_and_L1_seq(Kh([]), same, Yloc, P, 0)     # empty O_0 => flat kernel, gamma_0
    eig0 = max(gains_at(w0, z_hist, list(TEST_COLS), L1)[0].values())
    while remaining:
        gains, p_k = gains_at(w, z_hist, remaining, L1)
        best = max(remaining, key=lambda t: gains[t])
        if not force_all and n >= min_tests and gains[best] < stopping_threshold(p_k, gamma, P.THETA):
            break
        v = int(ctx.Y[best][cand])
        w = w * (L1[best] if v == 1 else (1.0 - L1[best]))
        s = w.sum()
        assert s > 0.0, f"analogue weight annihilated by {best}={v} (candidate {cand})"
        w = w / s
        observed.append(best)
        remaining.remove(best); n += 1
        tests_run[best] = v; outs.append(v)
        traj.append(float(w @ z_hist))
        _, L1 = rho_and_L1_seq(Kh(observed), same, Yloc, P, len(observed))   # rho at the new state
    return {"post": float(w @ z_hist), "n_tests": n, "w_final": w, "observed": observed,
            "tests_run": tests_run, "outs": outs, "traj": traj, "eig0": eig0}


def rollout_rho_it(ctx, cand, hist, w0, z_hist, Kh, Yloc, P, gamma, min_tests, force_all=False):
    """As `rollout_static`, but the likelihood is rebuilt at every state: the observed outcome reweights
    the neighbourhood, which moves the agreement, which moves rho.

    The reweighting factor exp(BETA * 1{y_{j,t} = v}) depends on the neighbour j only, so it applies the
    same multiplier to every row of kappa and the whole state is one vector `c`."""
    w = w0.copy(); c = np.ones(len(hist))
    remaining, n = list(TEST_COLS), 0
    tests_run, outs = {}, []
    traj = [float(w @ z_hist)]
    _, L1 = rho_and_L1(Kh, c, Yloc, P.RHO0)                  # s_0 uses kappa^(0) alone (c = 1)
    eig0 = max(gains_at(w0, z_hist, list(TEST_COLS), L1)[0].values())
    while remaining:
        g, p_k = gains_at(w, z_hist, remaining, L1)
        best = max(remaining, key=lambda t: g[t])
        if not force_all and n >= min_tests and g[best] < stopping_threshold(p_k, gamma, P.THETA):
            break
        v = int(ctx.Y[best][cand])
        w = w * (L1[best] if v == 1 else (1.0 - L1[best]))
        s = w.sum()
        assert s > 0.0, f"analogue weight annihilated by {best}={v} (candidate {cand})"
        w = w / s
        c = c * np.exp(P.BETA * (Yloc[best] == v))            # agreement with the observed result
        c = c / c.max()                                      # free: a_{i,t} is a ratio
        remaining.remove(best); n += 1
        tests_run[best] = v; outs.append(v)
        traj.append(float(w @ z_hist))
        _, L1 = rho_and_L1(Kh, c, Yloc, P.RHO0)              # rho at the new state
    return {"post": float(w @ z_hist), "n_tests": n, "w_final": w, "c_final": c,
            "tests_run": tests_run, "outs": outs, "traj": traj, "eig0": eig0}


# ==================================================================================================
# Leave-one-out, shared across models 2 and 3
# ==================================================================================================
MODELS = ("scalar", "per_test", "rho_it_pattern", "rho_it_flat", "rho_it_pairwise", "rho_it_loao",
          "rho_it_loao_t", "rho_it_loao_ct", "rho_it_agree", "rho_it_ra", "rho_it_seq",
          "rho_it_seq_ct")

# One engine, several grids. `rho_it_loao` ties RHO0 across assays and `rho_it_loao_t` frees RHO0_1..3;
# `rho_it_loao_ct` is the same again but with CHEMISTRY in the kernel (`kappa_loao_chem`). All three
# use the POSITIVE RATE through a logit.
_LOAO = ("rho_it_loao", "rho_it_loao_t", "rho_it_loao_ct")
_LOAO_CHEM = ("rho_it_loao_ct",)
# `rho_it_agree` instead uses ANCHOR AGREEMENT through the two-sided link -- see the block above.
_AGREE = ("rho_it_agree",)
# `rho_it_ra` is the READ-ACROSS model: the chemical kernel of `rho_it_loao_ct` with the bounded link
# of `rho_it_agree`, on the positive rate. One change from each, so both comparisons are clean.
_RA = ("rho_it_ra",)
# `rho_it_seq` is the only STATE-DEPENDENT model here: its likelihood is rebuilt at every state, so it
# cannot use `rollout_static` and the diagnostics must be told which state to evaluate at.
_SEQ = ("rho_it_seq", "rho_it_seq_ct")
# `rho_it_seq_ct` seeds that neighbourhood with CHEMISTRY instead of a flat kappa^(0)
_SEQ_CHEM = ("rho_it_seq_ct",)
_STATEFUL = ("rho_it_pattern", "rho_it_flat", "rho_it_pairwise") + _SEQ


def kappa_for(ctx, model, P):
    """The leave-one-assay-out kernel for `model`. Kept in one place so the engine and the diagnostics
    cannot disagree about which kernel a model is built on."""
    if model in _AGREE:
        return kappa_agree(ctx, P)
    if model in _RA:
        return kappa_ra(ctx, P)
    return kappa_loao_chem(ctx, P) if model in _LOAO_CHEM else kappa_loao(ctx, P)

_KMODE = {"rho_it_pattern": "pattern", "rho_it_flat": "flat"}


def leave_one_out(ctx, model, P, collect=False):
    """Every chemical held out in turn. `model` is one of MODELS; "scalar" delegates to ra_models so
    model 1 is never reimplemented here."""
    if model == "scalar":
        return M.leave_one_out(ctx, M.MODELS[P.PRIOR], P, collect=collect)
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}")

    prior = prior_of(P)
    N = ctx.N
    K = kappa0(ctx, P, _KMODE[model]) if model in _KMODE else None
    if model in _LOAO + _AGREE + _RA:
        K = kappa_for(ctx, model, P)                             # one kernel per target assay
    if model in ("rho_it_pairwise",) + _SEQ:
        NEQ = neq_matrices(ctx)                                  # once per context, not per candidate
        SAME = {t: (ctx.Y[t][:, None] == ctx.Y[t][None, :]) for t in TEST_COLS}
        # every kernel the rollout can reach, built ONCE per fit -- see `seq_kernels`
        KFULL = seq_kernels(ctx, P, chem=model in _SEQ_CHEM) if model in _SEQ else None
    post_stop = np.empty(N); n_tests = np.empty(N, dtype=int)
    if collect:
        prior_p = np.empty(N); post_all = np.empty(N)
        ESS = np.empty(N); ess_stop = np.empty(N); ess_all = np.empty(N)
        maxw = np.empty(N); eig0 = np.empty(N)
        w0_list, tests_run, traj_all, traj_out = [], {}, {}, {}
    for i in range(N):
        h = np.array([j for j in range(N) if j != i])
        z_hist = ctx.z_full[h].astype(float)
        w0 = prior(ctx, i, h, P)
        Yloc = {t: ctx.Y[t][h] for t in TEST_COLS}
        if model == "per_test":
            L1 = likelihood_per_test(ctx, h, P)
            run = lambda g, mt, fa=False: rollout_static(ctx, i, h, w0, z_hist, L1, P, g, mt, fa)
        elif model in _LOAO:
            L1 = likelihood_loao(ctx, K, h, P)                   # state-independent, so built once
            run = lambda g, mt, fa=False: rollout_static(ctx, i, h, w0, z_hist, L1, P, g, mt, fa)
        elif model in _AGREE:
            L1 = likelihood_agree(ctx, K, h, P)                  # likewise fixed for the rollout
            run = lambda g, mt, fa=False: rollout_static(ctx, i, h, w0, z_hist, L1, P, g, mt, fa)
        elif model in _RA:
            L1 = likelihood_ra(ctx, K, h, P)                     # likewise fixed for the rollout
            run = lambda g, mt, fa=False: rollout_static(ctx, i, h, w0, z_hist, L1, P, g, mt, fa)
        elif model == "rho_it_pairwise":
            NEQh = {t: NEQ[t][np.ix_(h, h)] for t in TEST_COLS}   # candidate excluded from every nbhd
            sameh = {t: SAME[t][np.ix_(h, h)] for t in TEST_COLS}
            run = lambda g, mt, fa=False: rollout_pairwise(ctx, i, h, w0, z_hist, NEQh, sameh, Yloc,
                                                           P, g, mt, fa)
        elif model in _SEQ:
            sameh = {t: SAME[t][np.ix_(h, h)] for t in TEST_COLS}
            run = lambda g, mt, fa=False: rollout_seq(ctx, i, h, w0, z_hist, KFULL, sameh, Yloc,
                                                      P, g, mt, fa)
        else:
            Kh = K[np.ix_(h, h)]                             # candidate excluded from every neighbourhood
            run = lambda g, mt, fa=False: rollout_rho_it(ctx, i, h, w0, z_hist, Kh, Yloc, P, g, mt, fa)
        rs = run(P.GAMMA, P.MIN_TESTS)
        post_stop[i] = rs["post"]; n_tests[i] = rs["n_tests"]
        if collect:
            ra = run(1.0, 0, True)
            prior_p[i] = float(w0 @ z_hist); post_all[i] = ra["post"]
            ESS[i] = 1.0 / float(np.sum(w0 ** 2)); maxw[i] = float(w0.max())
            ess_stop[i] = 1.0 / float(np.sum(rs["w_final"] ** 2))
            ess_all[i] = 1.0 / float(np.sum(ra["w_final"] ** 2))
            eig0[i] = rs["eig0"]
            w0_list.append(w0); tests_run[i] = rs["tests_run"]
            traj_all[i] = ra["traj"]; traj_out[i] = ra["outs"]
    if not collect:
        return post_stop, n_tests
    return Bundle(model, ctx.z_full.copy(), P, prior_p, post_stop, post_all, n_tests,
                  ESS, ess_stop, ess_all, maxw, eig0, w0_list, tests_run, traj_all, traj_out, ctx=ctx)


# --------------------------------------------------------------------------------------------------
# The same rollout, for an ARBITRARY candidate set and an arbitrary analogue library per candidate.
#
# `leave_one_out` is the special case cands = 0..N-1, hist_of(i) = everything but i. Nested CV needs
# two more, and both must be able to restrict the LIBRARY, not just the candidate:
#
#   inner LOO on a training fold   cands = tr,  hist_of(i) = tr \ {i}
#   outer prediction               cands = te,  hist_of(c) = tr        (never contains c)
#
# Restricting the library is the whole point: selecting hyperparameters against an inner LOO whose
# analogues include the held-out chemicals would leak them, which is exactly the shortcut
# `ra_holdout.nested_cv` takes when it selects over a precomputed full-panel LOO matrix.
#
# `leave_one_out` is deliberately NOT refactored to call this. It delegates "scalar" to
# `ra_models.leave_one_out`, and four notebooks' published numbers depend on that path. The cost is
# one duplicated loop; `verify()` asserts the two agree to machine precision, which is what keeps the
# duplication honest. Here "scalar" instead goes through `likelihood_per_test`, which reproduces it
# because `rho_per_test` falls back to P.RHO when RHO1..3 are NaN (verify() check 1).
# --------------------------------------------------------------------------------------------------
def fold_fit(ctx, model, P, cands, hist_of, collect=False):
    """Roll out `model` for each candidate in `cands`, using `hist_of(c)` as its analogue library.

    Returns a dict of per-candidate arrays in `cands` order, plus the dicts keyed by CHEMICAL index
    (not position) so results from several folds pool without re-indexing."""
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}")
    prior = prior_of(P)
    cands = np.asarray(cands)
    n = len(cands)
    K = kappa0(ctx, P, _KMODE[model]) if model in _KMODE else None
    if model in _LOAO + _AGREE + _RA:
        K = kappa_for(ctx, model, P)
    if model in ("rho_it_pairwise",) + _SEQ:
        NEQ = neq_matrices(ctx)
        SAME = {t: (ctx.Y[t][:, None] == ctx.Y[t][None, :]) for t in TEST_COLS}
        KFULL = seq_kernels(ctx, P, chem=model in _SEQ_CHEM) if model in _SEQ else None
    post_stop = np.empty(n); n_tests = np.empty(n, dtype=int)
    if collect:
        prior_p = np.empty(n); post_all = np.empty(n)
        ESS = np.empty(n); ess_stop = np.empty(n); ess_all = np.empty(n)
        maxw = np.empty(n); eig0 = np.empty(n)
        w0_list, tests_run, traj_all, traj_out = {}, {}, {}, {}
    for pos, i in enumerate(cands):
        i = int(i)
        h = np.asarray(hist_of(i))
        assert i not in set(h.tolist()), f"candidate {i} is inside its own library"
        z_hist = ctx.z_full[h].astype(float)
        w0 = prior(ctx, i, h, P)
        Yloc = {t: ctx.Y[t][h] for t in TEST_COLS}
        if model in ("scalar", "per_test"):
            L1 = likelihood_per_test(ctx, h, P)          # rho_per_test falls back to RHO for scalar
            run = lambda g, mt, fa=False: rollout_static(ctx, i, h, w0, z_hist, L1, P, g, mt, fa)
        elif model in _LOAO:
            L1 = likelihood_loao(ctx, K, h, P)
            run = lambda g, mt, fa=False: rollout_static(ctx, i, h, w0, z_hist, L1, P, g, mt, fa)
        elif model in _AGREE:
            L1 = likelihood_agree(ctx, K, h, P)
            run = lambda g, mt, fa=False: rollout_static(ctx, i, h, w0, z_hist, L1, P, g, mt, fa)
        elif model in _RA:
            L1 = likelihood_ra(ctx, K, h, P)
            run = lambda g, mt, fa=False: rollout_static(ctx, i, h, w0, z_hist, L1, P, g, mt, fa)
        elif model == "rho_it_pairwise":
            NEQh = {t: NEQ[t][np.ix_(h, h)] for t in TEST_COLS}
            sameh = {t: SAME[t][np.ix_(h, h)] for t in TEST_COLS}
            run = lambda g, mt, fa=False: rollout_pairwise(ctx, i, h, w0, z_hist, NEQh, sameh, Yloc,
                                                           P, g, mt, fa)
        elif model in _SEQ:
            sameh = {t: SAME[t][np.ix_(h, h)] for t in TEST_COLS}
            run = lambda g, mt, fa=False: rollout_seq(ctx, i, h, w0, z_hist, KFULL, sameh, Yloc,
                                                      P, g, mt, fa)
        else:
            Kh = K[np.ix_(h, h)]
            run = lambda g, mt, fa=False: rollout_rho_it(ctx, i, h, w0, z_hist, Kh, Yloc, P, g, mt, fa)
        rs = run(P.GAMMA, P.MIN_TESTS)
        post_stop[pos] = rs["post"]; n_tests[pos] = rs["n_tests"]
        if collect:
            ra = run(1.0, 0, True)
            prior_p[pos] = float(w0 @ z_hist); post_all[pos] = ra["post"]
            ESS[pos] = 1.0 / float(np.sum(w0 ** 2)); maxw[pos] = float(w0.max())
            ess_stop[pos] = 1.0 / float(np.sum(rs["w_final"] ** 2))
            ess_all[pos] = 1.0 / float(np.sum(ra["w_final"] ** 2))
            eig0[pos] = rs["eig0"]
            w0_list[i] = w0; tests_run[i] = rs["tests_run"]
            traj_all[i] = ra["traj"]; traj_out[i] = ra["outs"]
    out = {"cands": cands, "post_stop": post_stop, "n_tests": n_tests}
    if collect:
        out.update(prior_p=prior_p, post_all=post_all, ESS=ESS, ess_stop=ess_stop, ess_all=ess_all,
                   maxw=maxw, eig0=eig0, w0_list=w0_list, tests_run=tests_run,
                   traj_all=traj_all, traj_out=traj_out)
    return out


XENT_EPS = 1e-12        # log loss is unbounded, so a saturated prediction has to be clipped


def cross_entropy(post, z, eps=XENT_EPS):
    """Mean negative log predictive density in NATS:  -(1/N) sum_i [z_i ln p_i + (1-z_i) ln(1-p_i)].

    Unlike Brier this is unbounded, so it punishes a confident error far harder than a hesitant one --
    p = 0.997 on a non-toxic chemical costs ~5.8 nats against Brier's 0.99. Expect it to prefer less
    confident settings (smaller RHO) than Brier does."""
    p = np.clip(np.asarray(post, dtype=float), eps, 1.0 - eps)
    zz = np.asarray(z, dtype=float)
    return float(-np.mean(zz * np.log(p) + (1.0 - zz) * np.log1p(-p)))


OBJECTIVES = ("brier", "cross_entropy")


def grid_search(ctx, model, grids, base_P, verbose=True, objective="brier"):
    """Grid over the keys of `grids`, ranked by `objective` ASC then accuracy DESC.

    `objective` is "brier" (the project's usual criterion) or "cross_entropy". BOTH are always computed
    and returned, so switching the ranking never hides what the other metric would have said."""
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}, got {objective!r}")
    keys = list(grids)
    def combos(ks):
        if not ks:
            yield {}; return
        for v in grids[ks[0]]:
            for rest in combos(ks[1:]):
                yield {ks[0]: v, **rest}
    rows = []; z = ctx.z_full
    for setting in combos(keys):
        P = replace(base_P, **setting)
        post, nt = leave_one_out(ctx, model, P)
        pred = (post >= P.THETA).astype(int)
        rows.append({**setting, "brier": float(np.mean((post - z) ** 2)),
                     "cross_entropy": cross_entropy(post, z),
                     "accuracy": float(np.mean(pred == z)), "avg_tests": float(nt.mean())})
    res = pd.DataFrame(rows).sort_values([objective, "accuracy"],
                                         ascending=[True, False]).reset_index(drop=True)
    best = res.iloc[0]
    best_P = replace(base_P, **{k: float(best[k]) for k in keys})
    if verbose:
        print(f"[{model}] grid: {len(res)} settings, {objective} asc / accuracy desc\n")
        print(res.head(8).round(4).to_string(index=False))
        print(f"\nbest: {best[keys].to_dict()}  ->  Brier {best.brier:.4f}, "
              f"cross-entropy {best.cross_entropy:.4f}, accuracy {best.accuracy:.3f}, "
              f"avg_tests {best.avg_tests:.2f}")
    return res, best_P


# ==================================================================================================
# The grids, and the tuned settings once found
# ==================================================================================================
GRIDS = {
    "scalar":         {"RHO": [0.5, 1, 2, 4, 6, 8, 12]},
    "per_test":       {"RHO1": [1, 2, 4, 6, 8, 12], "RHO2": [1, 2, 4, 6, 8, 12],
                       "RHO3": [1, 2, 4, 6, 8, 12]},
    # LAMBDA_P = 0 is the flat kernel and BETA = 0 is no reweighting: both nested special cases are
    # deliberately inside the grid, so the search can fall back to them if they are genuinely better
    "rho_it_pattern": {"LAMBDA_P": [0, 0.5, 1, 1.5, 2, 3], "BETA": [0, 0.5, 1, 1.5, 2, 3],
                       "RHO0": [1, 2, 4, 6, 8]},
    "rho_it_flat":    {"BETA": [0, 0.5, 1, 1.5, 2, 3], "RHO0": [1, 2, 4, 6, 8]},
    # ETA = 0 is the pure pairwise form, BETA = 0 the degenerate original, both 0 fully flat -- all
    # three nested special cases sit inside the grid so the search can fall back to any of them.
    # RHO_S0 is not tuned: the s_0 rule IS the scalar model, whose optimum is already known.
    "rho_it_pairwise": {"BETA": [0, 0.5, 1, 2, 4], "ETA": [0, 0.5, 1, 2, 4],
                        "RHO0": [1, 2, 4, 8]},
    # LAMBDA_P = 0 is the flat kernel (rho constant per assay) -- the nested no-locality case, kept
    # inside the grid. RHO0 runs well past the value the search wants so the optimum can be interior.
    "rho_it_loao":     {"LAMBDA_P": [0, 0.1, 0.25, 0.5, 1, 1.5, 3],
                        "RHO0": [2, 4, 6, 8, 12, 16, 24, 32]},
    # the per-assay scale. RHO0_1 = RHO0_2 = RHO0_3 is `rho_it_loao`, and it is inside the grid.
    "rho_it_loao_t":   {"LAMBDA_P": [0, 0.1, 0.25, 0.5, 1, 1.5, 3],
                        "RHO0_1": [2, 4, 6, 8, 12, 16], "RHO0_2": [2, 4, 6, 8, 12, 16],
                        "RHO0_3": [2, 4, 6, 8, 12, 16]},
    # chemistry in the kernel. LAMBDA_F / LAMBDA_C / ALPHA are held at the prior's tuned values --
    # the kernel IS the prior's notion of "near", so re-tuning them here would let the neighbourhood
    # drift away from the prior it is meant to reuse. LAMBDA_P = 0 is then the pure chemical kernel.
    "rho_it_loao_ct":  {"LAMBDA_P": [0, 0.1, 0.25, 0.5, 1, 1.5, 3],
                        "RHO0": [2, 4, 6, 8, 12, 16]},
    # anchor agreement. LAMBDA_Z = 0 (assay-only kernel) and ASYM = 0 (no inversion) are both nested
    # special cases and are deliberately inside the grid. ASYM = 1 is deliberately OUTSIDE it: that is
    # the odd link of the S4 Proposition, where the likelihood stops reading y_{i,t} altogether.
    # ONE sharpness parameter: LAMBDA_Z is left out of the grid, so it inherits LAMBDA_P and the
    # label is counted as just another shared attribute. LAMBDA_P now has to span what LAMBDA_Z used
    # to reach on its own, hence the range to 8, where it SATURATES (Brier identical at 8/16/32/64).
    # ASYM stops at 0.9 by DECISION, not by optimisation: swept through the excluded ASYM = 1, Brier
    # keeps improving (0.1094 / 0.1092 / 0.1082 / 0.1073 at 0.9 / 1 / 2 / 4), so the data prefers a
    # model that has stopped reading y_{i,t}. Past ASYM = 1 it is not a case-based model.
    # Free RHO0_1..3 instead of RHO0 for the per-assay scale (5 free parameters instead of 3); a
    # two-stage search -- shape first, then the scales -- keeps that affordable.
    "rho_it_agree":    {"LAMBDA_P": [0, 0.25, 0.5, 1, 2, 4, 8],
                        "RHO0":     [1, 2, 4, 6, 8, 12],
                        "ASYM":     [0, 0.25, 0.5, 0.75, 0.9]},
    # READ-ACROSS. Unlike `rho_it_loao_ct`, LAMBDA_F and LAMBDA_C are TUNED here rather than held at
    # the prior's values: this model runs under the UNIFORM prior, so there are no prior values to
    # inherit and the transfer kernel has to find its own notion of "near". ALPHA and N_MIN stay
    # fixed -- they define the SHAPE of phi, while LAMBDA_C is its weight, which is exactly the
    # one-parameter LAMBDA_U phi_ij of the specification.
    #
    # Nested special cases, all deliberately inside the grid: LAMBDA_F = LAMBDA_C = 0 is `kappa_loao`
    # (assay-only, and rho collapses to 2^(K-1) = 4 levels); LAMBDA_P = 0 is the pure chemical kernel;
    # ASYM = 0 is no inversion.
    #
    # ASYM = 1 IS DELIBERATELY IN THE GRID, unlike `rho_it_agree` above. There the S4 Proposition
    # makes it the degenerate point; here the statistic is the POSITIVE RATE, which never reads
    # y_{i,t}, so no cancellation is possible at any gamma and ASYM = 1 is just the plain linear link.
    # `verify()` asserts the contrast, so this is not a matter of remembering the difference.
    #
    # RHO0 runs to 48 because that is where it SATURATES on this data: with a near-flat kernel
    # rho = RHO0 (2 m_t - 1) with m_t ~ 0.8, so the likelihood is already deterministic by 48 and the
    # Brier is identical at 48 / 64 / 96 / 128 / 192. An edge flag on it is benign; one on 16 was not.
    #
    # ASYM is only IDENTIFIED when the kernel is sharp enough to produce below-chance neighbourhoods.
    # On this majority-positive panel a flat kernel gives x = 2 pbar - 1 >= 0 for EVERY anchor, so
    # every ASYM is the same model and the tuned value means nothing. Callers should report the share
    # of anchors with x < 0 alongside it (0% flat, 5-27% at LAMBDA_F=5, LAMBDA_C=4, LAMBDA_P=1).
    #
    # Five free parameters will not take a full product (86k settings), so callers alternate
    # kernel/link to a fixed point rather than running a single pass -- one pass does NOT converge
    # here, the re-pass moves the kernel.
    # All five parameters, ONE coarse exhaustive product (1280 settings). Two alternatives were tried
    # and rejected: a FINE grid searched by alternating coordinate descent did not converge in one
    # pass (the kernel moved from LAMBDA_C=12 to 0 on the re-pass), and INHERITING LAMBDA_F/LAMBDA_C
    # from TUNED["chem_prior"] the way `rho_it_loao_ct` does cost real accuracy -- the prior's
    # LAMBDA_F=5 is a much tighter neighbourhood than the transfer role wants (freed it prefers 1-2),
    # and held there the model scored worse than its own chemistry-off ablation on both scores.
    #
    # Coarse-but-exhaustive cannot resolve adjacent grid values, which is a stated limit rather than
    # a hidden risk. The lists contain every optimum the finer searches found.
    #
    # ALPHA and N_MIN stay out of the grid: they fix the SHAPE of phi_ij, while LAMBDA_C is its
    # weight -- the one-parameter LAMBDA_U phi_ij of the specification.
    "rho_it_ra":       {"LAMBDA_F": [0, 1, 2, 5], "LAMBDA_C": [0, 4, 8, 16],
                        "LAMBDA_P": [0, 0.5, 1, 2],
                        "RHO0":     [2, 4, 8, 16, 32],
                        "ASYM":     [0, 0.5, 1, 2]},
    # SEQUENTIAL, transfer_sequential_rho_it.md. LAMBDA_P = 0 is the flat kernel at EVERY state -- the
    # nested no-locality case -- and is deliberately in the grid.
    #
    # ASYM = 1 IS DELIBERATELY OUT, the opposite of `rho_it_ra` above. The statistic here is ANCHOR
    # AGREEMENT, which reads y_{i,t}, so the S4 Proposition applies and ASYM = 1 is the degenerate
    # point. In `rho_it_ra` the statistic is the positive rate, which does not read y_{i,t}, so there
    # ASYM = 1 is an ordinary interior value and stays IN. Check which statistic a model uses before
    # copying either rule.
    #
    # Only 100 settings: the engine rebuilds a 166 x 166 kernel at every state, so a fit costs ~0.5 s
    # against ~0.12 s for the static models.
    # LAMBDA_P SATURATES at 8 (cross-entropy identical at 8 / 16 / 32) -- the kernel is a hard
    # partition by then, so an edge flag there is benign. RHO0 runs to 48 and does NOT saturate
    # cleanly: at LAMBDA_P=1, ASYM=0 the Brier is 0.1192 / 0.1192 / 0.1205 / 0.1210 / 0.1173 / 0.1202
    # at 12 / 16 / 24 / 32 / 48 / 64. The likelihood is saturated and single chemicals flip, so the
    # landscape is not smooth in RHO0 and a quoted optimum should say so.
    # gamma is PER STATE. ASYM0 is not in the grid: it is pinned at 0, the only value in [0,1] that
    # does not mis-sign a minority anchor at the flat s_0 kernel (S4.2). ASYM1 and ASYM2 are fitted
    # for s_1 and s_2, where the kernel is local and inversion can mean what it is meant to.
    # ASYM1 = ASYM2 is the nested single-gamma model and is inside the grid.
    "rho_it_seq":      {"LAMBDA_P": [0, 0.5, 1, 2, 4],
                        "RHO0":     [4, 8, 12, 16, 24, 48],
                        "ASYM1":    [0, 0.25, 0.5, 0.75],
                        "ASYM2":    [0, 0.25, 0.5, 0.75]},
    # CHEMICALLY SEEDED sequential (transfer_chem_sequential_rho_it.md). ONE global gamma: ASYM0 /
    # ASYM1 / ASYM2 all inherit ASYM, so a^(0) is a genuine locality measure and there is no reason
    # to pin s_0 the way the flat-seed model must. LAMBDA_F / LAMBDA_C / ALPHA / N_MIN are HELD at
    # ra_models.TUNED["chem_prior"] -- the same decision `rho_it_loao_ct` makes, and at its strongest
    # here because the prior in that notebook IS the chemical prior, so the transfer kernel reuses
    # the prior's own notion of "near" rather than inventing a second one.
    #
    # LAMBDA_P = 0 is the pure chemical kernel at every state -- i.e. STATE-INDEPENDENT, the nested
    # case that falsifies the sequential mechanism. It is deliberately in the grid.
    # ASYM = 1 is out: the statistic is anchor agreement, so the S4 Proposition applies.
    # ASYM runs to 0.9 so its optimum is INTERIOR: swept at LAMBDA_P=0.5, RHO0=12 the Brier is
    # 0.0996 / 0.0993 / 0.0992 / 0.1005 / 0.1007 / 0.1003 / 0.1005 at 0.6 / 0.7 / 0.75 / 0.8 / 0.85 /
    # 0.9 / 1.0, so it genuinely turns over just after 0.75 and the old grid boundary merely landed
    # on it. gamma = 1 stays OUT and is worse than 0.75 at every LAMBDA_P, so the model is not
    # heading for the degenerate limit.
    "rho_it_seq_ct":   {"LAMBDA_P": [0, 0.5, 1, 2, 4],
                        "RHO0":     [4, 8, 12, 16, 24, 48],
                        "ASYM":     [0, 0.25, 0.5, 0.75, 0.9]},
}

N_FREE = {"scalar": 1, "per_test": 3, "rho_it_pattern": 3, "rho_it_flat": 2, "rho_it_pairwise": 3,
          "rho_it_loao": 2, "rho_it_loao_t": 4, "rho_it_loao_ct": 2,
          "rho_it_agree": 3,          # LAMBDA_P, RHO0, ASYM; 5 if RHO0_1..3 are freed
          "rho_it_ra": 5,             # LAMBDA_F, LAMBDA_C, LAMBDA_P, RHO0, ASYM; 7 if RHO0_1..3 are
                                      # freed. ALPHA/N_MIN are held, so they do not count
          "rho_it_seq": 4,            # LAMBDA_P, RHO0, ASYM1, ASYM2; 6 if RHO0_1..3 freed. ASYM0 is
                                      # pinned at 0 by the caller, not fitted, so it does not count
          "rho_it_seq_ct": 3}         # LAMBDA_P, RHO0, one global ASYM; 5 if RHO0_1..3 freed.
                                      # LAMBDA_F/LAMBDA_C/ALPHA are held at the prior's values


# ==================================================================================================
# Self-checks
# ==================================================================================================
def degeneracy_probe(ctx, P, mode, cand=27, t1=None):
    """How much the likelihood actually varies across analogues after one observation -- the quantity
    that decides whether the model can learn. Returns a row per assay."""
    h = np.array([j for j in range(ctx.N) if j != cand])
    z_hist = ctx.z_full[h].astype(float)
    Yloc = {t: ctx.Y[t][h] for t in TEST_COLS}
    Kh = kappa0(ctx, P, mode)[np.ix_(h, h)]
    w0 = M.prior_uniform(ctx, cand, h, P)

    _, L1 = rho_and_L1(Kh, np.ones(len(h)), Yloc, P.RHO0)
    if t1 is None:                                        # the assay the model would actually pick
        t1 = max(TEST_COLS, key=lambda t: gains_at(w0, z_hist, list(TEST_COLS), L1)[0][t])
    v = int(ctx.Y[t1][cand])
    c = np.exp(P.BETA * (Yloc[t1] == v)); c = c / c.max()
    rho, L1 = rho_and_L1(Kh, c, Yloc, P.RHO0)
    w1 = w0 * (L1[t1] if v == 1 else 1 - L1[t1]); w1 = w1 / w1.sum()
    g, _ = gains_at(w1, z_hist, [t for t in TEST_COLS if t != t1], L1)
    return pd.DataFrame([{
        "kappa0": mode, "observed": f"{t1}={v}", "assay": t,
        "distinct rho": len(np.unique(np.round(rho[t], 9))),
        "rho min": rho[t].min(), "rho max": rho[t].max(),
        "L1 spread": float(L1[t].max() - L1[t].min()),
        "IG at s_1": g.get(t, np.nan)} for t in TEST_COLS])


def pairwise_probe(ctx, P, cand=27, t1="NAM3"):
    """The structure of the pairwise kernel after one observation, grouped by (the anchor's outcome on the
    OBSERVED assay, the anchor's own outcome on the assay being predicted).

    The point of the grouping: variation ACROSS observed-pattern classes is the locality the model gains,
    while variation WITHIN a class -- between anchors differing only in y_{i,t} -- is what the residual
    cancellation removes. Reporting both side by side is the only way to see which is which."""
    h = np.array([j for j in range(ctx.N) if j != cand])
    Yloc = {t: ctx.Y[t][h] for t in TEST_COLS}
    NEQh = {t: (Yloc[t][:, None] != Yloc[t][None, :]).astype(float) for t in TEST_COLS}
    same = {t: (Yloc[t][:, None] == Yloc[t][None, :]) for t in TEST_COLS}
    v = int(ctx.Y[t1][cand])
    g = np.exp(P.ETA * (Yloc[t1] == v)); g = g / g.max()
    K = pairwise_kernel(NEQh, [t1], g, P)
    rho, L1 = rho_and_L1_pairwise(K, same, Yloc, P.RHO0)
    rows = []
    for t in TEST_COLS:
        for obs in (0, 1):
            for own in (0, 1):
                m = (Yloc[t1] == obs) & (Yloc[t] == own)
                if not m.any():
                    continue
                rows.append({"assay": t, "observed": f"{t1}={v}", "y_obs": obs, "y_own": own,
                             "n": int(m.sum()), "a": float(np.mean(
                                 agreement_pairwise(K, same[t])[m])),
                             "rho": float(rho[t][m].mean()), "L1": float(L1[t][m].mean())})
    df = pd.DataFrame(rows)
    # how much of the likelihood variation is across classes vs within them
    summ = []
    for t in TEST_COLS:
        d = df[df.assay == t]
        across = d.groupby("y_obs")["L1"].mean()
        within = d.groupby("y_obs")["L1"].apply(lambda s: s.max() - s.min())
        summ.append({"assay": t, "is observed": t == t1,
                     "L1 spread ACROSS observed classes": float(across.max() - across.min()),
                     "L1 spread WITHIN a class (max)": float(within.max())})
    return df, pd.DataFrame(summ)


def replace_ctx_assay(ctx, t, new_y):
    """A shallow copy of `ctx` with assay `t`'s outcomes replaced. Used only by the non-circularity
    check: permuting the TARGET assay must leave kappa^(t) untouched, permuting any other must not."""
    from dataclasses import replace as _dc_replace
    Y = dict(ctx.Y); Y[t] = np.asarray(new_y)
    return _dc_replace(ctx, Y=Y)


def verify(ctx, tol=1e-12):
    """Assert the engines behave, that model 2 nests model 1, that the collapse to one vector is exact,
    and that the flat kernel really is degenerate."""
    base = ParamsT(N_MIN=6)

    # 1. model 2 with one shared rho IS model 1
    for c in (0, 27, 93, 120):
        h = np.array([j for j in range(ctx.N) if j != c])
        zh = ctx.z_full[h].astype(float)
        P = replace(base, RHO=4.0, RHO1=4.0, RHO2=4.0, RHO3=4.0)
        w0 = M.prior_uniform(ctx, c, h, P)
        mine = rollout_static(ctx, c, h, w0, zh, likelihood_per_test(ctx, h, P), P,
                              P.GAMMA, P.MIN_TESTS)
        ref = M.rollout(ctx, c, h, w0, zh, replace(P, RHO=4.0), P.GAMMA, P.MIN_TESTS)
        assert mine["tests_run"] == ref["tests_run"], (c, mine["tests_run"], ref["tests_run"])
        assert abs(mine["post"] - ref["post"]) < tol
        assert np.abs(mine["w_final"] - ref["w_final"]).max() < tol
    #    and NaN inherits RHO, so a bare RHO reproduces model 1 too
    assert rho_per_test(replace(base, RHO=6.0)) == {t: 6.0 for t in TEST_COLS}
    assert rho_per_test(replace(base, RHO=6.0, RHO2=2.0)) == {"NAM1": 6.0, "NAM2": 2.0, "NAM3": 6.0}

    # 2. BETA = 0 leaves c constant, so rho_it is static across the rollout
    P0 = replace(base, BETA=0.0, LAMBDA_P=1.0, RHO0=4.0)
    for c in (0, 27):
        h = np.array([j for j in range(ctx.N) if j != c])
        Kh = kappa0(ctx, P0, "pattern")[np.ix_(h, h)]
        Yloc = {t: ctx.Y[t][h] for t in TEST_COLS}
        r0, _ = rho_and_L1(Kh, np.ones(len(h)), Yloc, P0.RHO0)
        rs = rollout_rho_it(ctx, c, h, M.prior_uniform(ctx, c, h, P0),
                            ctx.z_full[h].astype(float), Kh, Yloc, P0, 1.0, 0, True)
        rT, _ = rho_and_L1(Kh, rs["c_final"], Yloc, P0.RHO0)
        assert max(np.abs(rT[t] - r0[t]).max() for t in TEST_COLS) < 1e-9

    # 3. THE DEGENERACY: with a flat kernel every analogue gets the same likelihood, so the assay
    #    carries no information. Asserted, not merely asserted in prose.
    Pf = replace(base, BETA=1.5, RHO0=4.0)
    flat = degeneracy_probe(ctx, Pf, "flat")
    assert flat["L1 spread"].max() < 1e-2, flat
    assert np.nanmax(flat["IG at s_1"].to_numpy()) < 1e-3, flat
    #    and the pattern kernel is NOT degenerate -- otherwise the repair would be pointless
    pat = degeneracy_probe(ctx, replace(base, BETA=1.5, LAMBDA_P=1.5, RHO0=4.0), "pattern")
    assert pat["L1 spread"].max() > 20 * flat["L1 spread"].max(), pat

    # 4. the collapse is exact: N explicit per-anchor row-normalised updates == the shared vector c
    rng = np.random.default_rng(0)
    Pp = replace(base, LAMBDA_P=1.5, BETA=1.0, RHO0=4.0)
    for c in (0, 27):
        h = np.array([j for j in range(ctx.N) if j != c])
        Kh = kappa0(ctx, Pp, "pattern")[np.ix_(h, h)]
        Yloc = {t: ctx.Y[t][h] for t in TEST_COLS}
        Kexp = Kh.copy(); cvec = np.ones(len(h))
        for _ in range(3):
            f = np.exp(Pp.BETA * rng.integers(0, 2, len(h)))     # any per-neighbour factor will do
            Kexp = Kexp * f[None, :]
            Kexp = Kexp / Kexp.sum(1, keepdims=True)             # explicit per-row normalisation
            cvec = cvec * f
        for t in TEST_COLS:
            same = (Yloc[t][None, :] == Yloc[t][:, None])
            a_exp = np.clip((Kexp * same).sum(1) / Kexp.sum(1), EPS, 1 - EPS)
            assert np.abs(a_exp - agreement_c(Kh, cvec, Yloc[t])).max() < 1e-12, (c, t)

    # 5. likelihood strictly inside (0,1), predictive sums to 1, rho finite
    for c in (0, 27):
        h = np.array([j for j in range(ctx.N) if j != c])
        Kh = kappa0(ctx, Pp, "pattern")[np.ix_(h, h)]
        Yloc = {t: ctx.Y[t][h] for t in TEST_COLS}
        w0 = M.prior_uniform(ctx, c, h, Pp)
        rho, L1 = rho_and_L1(Kh, np.ones(len(h)), Yloc, Pp.RHO0)
        for t in TEST_COLS:
            assert ((L1[t] > 0) & (L1[t] < 1)).all() and np.isfinite(rho[t]).all()
            assert abs(float(L1[t] @ w0) + float((1 - L1[t]) @ w0) - 1.0) < tol

    # 6. the candidate is in no neighbourhood: Kh is the sub-kernel over hist, diagonal zero
    K = kappa0(ctx, Pp, "pattern")
    assert np.allclose(np.diag(K), 0.0)
    for c in (0, 27):
        h = np.array([j for j in range(ctx.N) if j != c])
        assert K[np.ix_(h, h)].shape == (ctx.N - 1, ctx.N - 1)
        assert c not in set(h.tolist())

    # ---- the PAIRWISE kernel -------------------------------------------------------------------
    Ppw = replace(base, BETA=1.5, ETA=0.0, RHO0=4.0, RHO_S0=6.0)

    # 7. ETA = 0 is the pure pairwise form and must NOT be degenerate on the unobserved assays
    dfp, sump = pairwise_probe(ctx, Ppw)
    unobs = sump[~sump["is observed"]]
    assert unobs["L1 spread ACROSS observed classes"].min() > 0.1, sump

    # 8. BETA = 0 collapses the pairwise term, leaving the one-sided factor -- degenerate again
    _, sum_b0 = pairwise_probe(ctx, replace(Ppw, BETA=0.0, ETA=1.5))
    ub0 = sum_b0[~sum_b0["is observed"]]
    assert ub0["L1 spread ACROSS observed classes"].max() < 1e-2, sum_b0
    #    and BETA = ETA = 0 is the fully flat kernel
    _, sum_00 = pairwise_probe(ctx, replace(Ppw, BETA=0.0, ETA=0.0))
    assert sum_00[~sum_00["is observed"]]["L1 spread ACROSS observed classes"].max() < 1e-2

    # 9. THE RESIDUAL CANCELLATION. Within one observed-pattern class, two anchors differing only in
    #    their own outcome on t still receive nearly the same likelihood -- one transfers as-is and the
    #    other flipped, and both convey the same class consensus. This bounds what the model can express,
    #    so it is asserted rather than left as prose.
    for _, r in unobs.iterrows():
        assert r["L1 spread WITHIN a class (max)"] * 5 < r["L1 spread ACROSS observed classes"], r

    # 10. the structural ceilings: distinct neighbourhoods <= 2^|O_k|, and |O_k|+1 weight tiers
    h = np.array([j for j in range(ctx.N) if j != 27])
    Yloc = {t: ctx.Y[t][h] for t in TEST_COLS}
    NEQh = {t: (Yloc[t][:, None] != Yloc[t][None, :]).astype(float) for t in TEST_COLS}
    for O in ([TEST_COLS[0]], TEST_COLS[:2]):
        K = pairwise_kernel(NEQh, O, np.ones(len(h)), Ppw)
        tiers = len(np.unique(np.round(K[K > 0], 9)))
        assert tiers == len(O) + 1, (O, tiers)
        # count the neighbourhood SHAPES before the self-exclusion: the zeroed diagonal would otherwise
        # make all 166 rows trivially distinct and say nothing about the structure
        D = sum(NEQh[u] for u in O)
        shapes = len(np.unique(D, axis=0))
        assert shapes <= 2 ** len(O), (O, shapes)
        # and the shape is determined by the anchor's outcomes on the observed assays alone
        obs_pat = np.column_stack([Yloc[u] for u in O])
        assert shapes == len(np.unique(obs_pat, axis=0)), (O, shapes)

    # 11. at s_0 the model is the scalar model, so with RHO_S0 = the scalar RHO the FIRST assay chosen
    #     must match model 1's for every candidate
    Psc = replace(base, RHO=6.0)
    Ppw6 = replace(Ppw, RHO_S0=6.0)
    b_pw = leave_one_out(ctx, "rho_it_pairwise", Ppw6, collect=True)
    b_sc = leave_one_out(ctx, "scalar", Psc, collect=True)
    first = lambda b, i: next(iter(b.tests_run[i]), None)
    assert all(first(b_pw, i) == first(b_sc, i) for i in range(ctx.N)), "s_0 fallback is not model 1"

    # 12. the candidate is excluded from every pairwise neighbourhood (diagonal zero, sub-kernel only)
    for c in (0, 27):
        hh = np.array([j for j in range(ctx.N) if j != c])
        NQ = {t: (ctx.Y[t][hh][:, None] != ctx.Y[t][hh][None, :]).astype(float) for t in TEST_COLS}
        K = pairwise_kernel(NQ, [TEST_COLS[0]], np.ones(len(hh)), Ppw)
        assert np.allclose(np.diag(K), 0.0) and K.shape == (ctx.N - 1, ctx.N - 1)

    # ---- the LEAVE-ONE-ASSAY-OUT kernel with a fixed-reference agreement -------------------------
    Plo = replace(base, LAMBDA_P=1.0, RHO0=4.0)
    hh = np.array([j for j in range(ctx.N) if j != 27])
    Klo = kappa_loao(ctx, Plo)

    # 13. kappa^(t) really excludes t: permuting y_{.,t} leaves it unchanged, permuting another assay
    #     does not. This is the non-circularity, asserted rather than argued.
    rng2 = np.random.default_rng(1)
    for t in TEST_COLS:
        other = [u for u in TEST_COLS if u != t][0]
        for target, expect_same in ((t, True), (other, False)):
            ctx2 = replace_ctx_assay(ctx, target, rng2.permutation(ctx.Y[target]))
            K2 = kappa_loao(ctx2, Plo)
            same = np.allclose(K2[t], Klo[t])
            assert same == expect_same, (t, target, same)

    # 14. THE CANCELLATION IS GONE. The likelihood must now differ between the anchors that record a
    #     positive and those that record a negative -- it differed by ~0.02 for the pairwise kernel.
    L1lo = likelihood_loao(ctx, Klo, hh, Plo)
    for t in TEST_COLS:
        y = ctx.Y[t][hh]
        gap = abs(L1lo[t][y == 1].mean() - L1lo[t][y == 0].mean())
        assert gap > 0.1, (t, gap)

    # 15. LAMBDA_P = 0 is the flat kernel, so a+ is the global positive rate and rho is constant per
    #     assay up to the leave-one-out term
    r0 = rho_loao(ctx, kappa_loao(ctx, replace(Plo, LAMBDA_P=0.0)), hh, replace(Plo, LAMBDA_P=0.0))
    for t in TEST_COLS:
        assert r0[t].std() < 0.5, (t, r0[t].std())

    # 16. rho is STATE-INDEPENDENT: the table does not depend on what has been observed, which is why
    #     `rollout_static` is the right engine
    assert all(np.allclose(L1lo[t], likelihood_loao(ctx, Klo, hh, Plo)[t]) for t in TEST_COLS)

    # 17. likelihood strictly inside (0,1), predictive sums to 1, rho finite
    w0lo = M.prior_uniform(ctx, 27, hh, Plo)
    rlo = rho_loao(ctx, Klo, hh, Plo)
    for t in TEST_COLS:
        assert ((L1lo[t] > 0) & (L1lo[t] < 1)).all() and np.isfinite(rlo[t]).all()
        assert abs(float(L1lo[t] @ w0lo) + float((1 - L1lo[t]) @ w0lo) - 1.0) < tol

    # 18. the candidate is excluded from every neighbourhood
    for t in TEST_COLS:
        assert np.allclose(np.diag(Klo[t]), 0.0)
        assert Klo[t][np.ix_(hh, hh)].shape == (ctx.N - 1, ctx.N - 1)

    print("tmc_models: per-test rho nests the scalar model, BETA=0 is static, the collapse to one\n"
          "            vector is exact, the flat kernel is degenerate and the pattern kernel is not,\n"
          "            the PAIRWISE kernel is non-degenerate with BETA>0 and degenerate at BETA=0,\n"
          "            the residual within-class cancellation holds, the 2^|O| / |O|+1 ceilings hold,\n"
          "            s_0 reproduces the scalar model's first assay, candidate excluded,\n"
          "            the LEAVE-ONE-ASSAY-OUT kernel excludes its target assay and its fixed-reference\n"
          "            agreement removes the cancellation (y_it gap > 0.1 on every assay) ✓")

    # ==============================================================================================
    # ANCHOR AGREEMENT -- transfer_local_agreement.md SS1-5, checks 1-6 of its S9
    # ==============================================================================================
    Pa = replace(base, LAMBDA_P=1.0, RHO0=4.0, ASYM=0.5)      # LAMBDA_Z NaN -> inherits LAMBDA_P
    assert np.isnan(Pa.LAMBDA_Z) and lambda_z_of(Pa) == Pa.LAMBDA_P, "LAMBDA_Z did not inherit"
    assert lambda_z_of(replace(Pa, LAMBDA_Z=0.0)) == 0.0, "explicit LAMBDA_Z was overridden"
    # the inherited kernel IS one parameter over a count of shared attributes (assays + label)
    _samez = (ctx.z_full[:, None] == ctx.z_full[None, :]).astype(float)
    for t in TEST_COLS:
        cnt = _samez + sum((ctx.Y[u][:, None] == ctx.Y[u][None, :]).astype(float)
                           for u in TEST_COLS if u != t)
        A = np.exp(Pa.LAMBDA_P * cnt); np.fill_diagonal(A, 0.0)
        assert np.allclose(kappa_agree(ctx, Pa)[t], A), ("inherited kernel is not a single count", t)
    # per-assay scales: tying RHO0_1..3 to RHO0 must reproduce the tied model exactly
    _h = np.array([j for j in range(ctx.N) if j != 0])
    _Ka = kappa_agree(ctx, Pa)
    _tied = rho_agree(ctx, _Ka, _h, Pa)
    _free = rho_agree(ctx, _Ka, _h, replace(Pa, RHO0_1=Pa.RHO0, RHO0_2=Pa.RHO0, RHO0_3=Pa.RHO0))
    assert all(np.allclose(_tied[t], _free[t]) for t in TEST_COLS), "RHO0_t tying is not exact"
    # g() does not depend on the scale, so a per-assay RHO0_t must factor out exactly
    _c = {TEST_COLS[0]: 1.0, TEST_COLS[1]: 8.0, TEST_COLS[2]: 4.0}
    _diff = rho_agree(ctx, _Ka, _h, replace(Pa, RHO0_1=_c[TEST_COLS[0]], RHO0_2=_c[TEST_COLS[1]],
                                            RHO0_3=_c[TEST_COLS[2]]))
    for t in TEST_COLS:
        assert np.allclose(_diff[t], (_c[t] / Pa.RHO0) * _tied[t]), ("RHO0_t does not scale", t)
    Ka = kappa_agree(ctx, Pa)
    c0 = 27
    h0 = np.array([j for j in range(ctx.N) if j != c0])

    # 5. the candidate is in no row and no column, and the diagonal is zero
    for t in TEST_COLS:
        assert np.allclose(np.diag(Ka[t]), 0.0), "kappa_agree has a non-zero diagonal"
    Kh0 = {t: Ka[t][np.ix_(h0, h0)] for t in TEST_COLS}
    assert all(Kh0[t].shape == (ctx.N - 1, ctx.N - 1) for t in TEST_COLS)

    # 1. range: a in [0,1] and rho in [-ASYM*RHO0, RHO0]
    a_tab = agreement_agree(ctx, Ka, h0, Pa)
    r_tab = rho_agree(ctx, Ka, h0, Pa)
    for t in TEST_COLS:
        assert a_tab[t].min() >= 0.0 and a_tab[t].max() <= 1.0, ("a out of range", t)
        assert r_tab[t].min() >= -Pa.ASYM * Pa.RHO0 - 1e-12, ("rho below the floor", t)
        assert r_tab[t].max() <= Pa.RHO0 + 1e-12, ("rho above RHO0", t)

    # 2. NON-DEGENERACY. Anchors sharing a kernel row but differing on y_it must receive different
    #    likelihoods at ASYM != 1, and equal ones (to O(1/N)) at ASYM = 1 -- the S4 Proposition.
    def _descriptors(t):
        """Anchor i enters kappa^(t) only through its pattern on T \\ {t} and its label, so this is
        exactly the equivalence class the S6 resolution bound counts. Grouping by the kernel ROW would
        find nothing -- the zeroed diagonal sits in a different column for every anchor."""
        others = [u for u in TEST_COLS if u != t]
        return [(*(int(ctx.Y[u][j]) for u in others), int(ctx.z_full[j])) for j in h0]

    def _pair_gap(P_):
        """max |L1(i) - L1(i')| over anchors sharing a descriptor but differing on y_it, per assay."""
        K_ = kappa_agree(ctx, P_)
        L_ = likelihood_agree(ctx, K_, h0, P_)
        out = {}
        for t in TEST_COLS:
            grp = {}
            for k, d in enumerate(_descriptors(t)):
                grp.setdefault(d, []).append(k)
            y = ctx.Y[t][h0]
            gaps = [abs(L_[t][p] - L_[t][q])
                    for g in grp.values() for p in g for q in g if y[p] != y[q]]
            out[t] = max(gaps) if gaps else np.nan
        return out

    #    At ASYM = 1 the collapse is not exact: an anchor is absent from its OWN neighbourhood, so two
    #    same-descriptor anchors have slightly different pbar. That residual is bounded by one
    #    neighbour's share of the row mass, w, propagated through the link:
    #        |dL1| ~ sigma'(rho/2) * drho/2 = (1/4) * RHO0 * w
    #    Assert against THAT, not against a guessed constant -- on this data w = 0.034 and the bound
    #    is 0.034, which is what the measured ASYM=1 gap comes out at.
    gap_ok = _pair_gap(replace(Pa, ASYM=0.5))
    gap_bad = _pair_gap(replace(Pa, ASYM=1.0))
    _KhP = Ka[TEST_COLS[0]][np.ix_(h0, h0)]
    w_max = float((_KhP / _KhP.sum(1, keepdims=True)).max())
    resid = 0.25 * Pa.RHO0 * w_max
    for t in TEST_COLS:
        if not np.isnan(gap_ok[t]):
            assert gap_bad[t] <= 1.25 * resid, ("ASYM=1 gap exceeds the self-exclusion residual",
                                                t, gap_bad[t], resid)
            assert gap_ok[t] > 3.0 * gap_bad[t], ("ASYM=0.5 should separate same-descriptor anchors "
                                                  "far beyond the residual", t, gap_ok[t], gap_bad[t])

    # 3. the PLUG-IN collapse: rho = 2 logit(a) returns P(Y*=1|H=i) = pbar for BOTH outcomes
    Kh = {t: Ka[t][np.ix_(h0, h0)] for t in TEST_COLS}
    for t in TEST_COLS:
        y = ctx.Y[t][h0]
        pbar = (Kh[t] @ (y == 1).astype(float)) / Kh[t].sum(1)
        aa = np.clip(np.where(y == 1, pbar, 1.0 - pbar), EPS, 1.0 - EPS)
        L_plug = M.sigma(y, 2.0 * np.log(aa / (1.0 - aa)))
        assert np.allclose(L_plug, pbar, atol=1e-9), ("plug-in did not collapse to pbar", t)

    # 4. the FLAT limit: LAMBDA_P = LAMBDA_Z = 0 gives a in {m_t, 1 - m_t} only
    a_flat = agreement_agree(ctx, kappa_agree(ctx, replace(Pa, LAMBDA_P=0.0, LAMBDA_Z=0.0)), h0,
                             replace(Pa, LAMBDA_P=0.0, LAMBDA_Z=0.0))
    for t in TEST_COLS:
        assert len(np.unique(np.round(a_flat[t], 9))) == 2, ("flat kernel should give 2 values", t)

    # 6. RESOLUTION: distinct rho <= 2 * (distinct kernel rows); <= 8 assay-only, <= 16 with the label
    def _levels(P_):
        K_ = kappa_agree(ctx, P_)
        r_ = rho_agree(ctx, K_, h0, P_)
        rows = len(set(_descriptors(TEST_COLS[0])))
        return rows, max(len(np.unique(np.round(r_[t], 6))) for t in TEST_COLS)
    rows_z0, lev_z0 = _levels(replace(Pa, LAMBDA_Z=0.0))
    rows_z1, lev_z1 = _levels(Pa)
    assert lev_z0 <= 2 * rows_z0 and lev_z0 <= 8, (rows_z0, lev_z0)
    assert lev_z1 <= 2 * rows_z1 and lev_z1 <= 16, (rows_z1, lev_z1)

    print("\nanchor-agreement rho_it: a and rho in range, the plug-in collapses to pbar, the flat\n"
          "            kernel gives exactly 2 agreement values, the candidate is excluded, the\n"
          f"            two-sided link SEPARATES same-descriptor anchors at ASYM=0.5 (gap "
          f"{min(v for v in gap_ok.values() if not np.isnan(v)):.3f}) while ASYM=1 collapses\n"
          f"            them to the self-exclusion residual "
          f"({max(v for v in gap_bad.values() if not np.isnan(v)):.4f} against a predicted "
          f"{resid:.4f}),\n"
          f"            and the resolution is {lev_z0} levels assay-only / {lev_z1} with the label "
          "term ✓")

    # ==============================================================================================
    # READ-ACROSS -- the chemical kernel with the bounded link, on the positive rate
    # ==============================================================================================
    Pr = replace(base, LAMBDA_F=5.0, LAMBDA_C=4.0, ALPHA=0.1, LAMBDA_P=1.0, RHO0=4.0, ASYM=0.5)
    Kr = kappa_ra(ctx, Pr)
    hr = h0                                              # the same held-out candidate as above

    # 1. NON-CIRCULARITY: kappa^(t) must not read assay t. Permuting y_{.,t} leaves it unchanged;
    #    permuting any other assay must move it. (Chemistry reads no assay, so this is the LAMBDA_P
    #    term being checked -- exactly as for `kappa_loao` at check 13.)
    rng3 = np.random.default_rng(2)
    for t in TEST_COLS:
        other = [u for u in TEST_COLS if u != t][0]
        for target, expect_same in ((t, True), (other, False)):
            K2 = kappa_ra(replace_ctx_assay(ctx, target, rng3.permutation(ctx.Y[target])), Pr)
            assert np.allclose(K2[t], Kr[t]) == expect_same, ("kappa_ra circularity", t, target)

    # 2. NESTING, exactly. LAMBDA_F = LAMBDA_C = 0 is the assay-only kernel; LAMBDA_P = 0 is the pure
    #    chemical kernel; and kappa_ra delegates to kappa_loao_chem rather than duplicating it.
    P_noc = replace(Pr, LAMBDA_F=0.0, LAMBDA_C=0.0)
    P_nop = replace(Pr, LAMBDA_P=0.0)
    Kchem = chem_kernel(ctx, Pr)
    for t in TEST_COLS:
        assert np.allclose(kappa_ra(ctx, P_noc)[t], kappa_loao(ctx, P_noc)[t]), ("no-chem nesting", t)
        assert np.allclose(kappa_ra(ctx, P_nop)[t], Kchem), ("no-pattern nesting", t)
        assert np.allclose(Kr[t], kappa_loao_chem(ctx, Pr)[t]), ("kappa_ra diverged", t)

    # 3. BOUNDEDNESS, and that it is not cosmetic. rho stays in [-ASYM*RHO0, RHO0] with no clip,
    #    while the logit form on the SAME kernel runs far outside it and hits the EPS clip. Count the
    #    clipped entries rather than asserting the clip matters in prose.
    r_ra = rho_ra(ctx, Kr, hr, Pr)
    r_lg = rho_loao(ctx, Kr, hr, Pr)
    n_clip = 0
    for t in TEST_COLS:
        assert r_ra[t].min() >= -Pr.ASYM * Pr.RHO0 - 1e-12, ("rho_ra below the floor", t)
        assert r_ra[t].max() <= Pr.RHO0 + 1e-12, ("rho_ra above RHO0", t)
        Kh = Kr[t][np.ix_(hr, hr)]
        ap = (Kh @ (ctx.Y[t][hr] == 1).astype(float)) / Kh.sum(1)
        n_clip += int(((ap <= EPS) | (ap >= 1.0 - EPS)).sum())
    span_ra = max(np.abs(r_ra[t]).max() for t in TEST_COLS)
    span_lg = max(np.abs(r_lg[t]).max() for t in TEST_COLS)
    assert span_lg > 2.0 * span_ra, ("the logit form should reach much further", span_lg, span_ra)

    # 4. NOT DEGENERATE AT ASYM = 1 -- the property that separates this model from `rho_it_agree`.
    #    pbar never reads y_{i,t}, so two anchors sharing a kernel row but differing on their own
    #    outcome get L and 1 - L: a gap of |2 sigma(rho/2) - 1|, which is nowhere near zero. The
    #    check exists to stop ASYM = 1 being excluded here by analogy with the agreement model.
    P_lin = replace(Pr, ASYM=1.0)
    r_lin = rho_ra(ctx, Kr, hr, P_lin)
    L_lin = likelihood_ra(ctx, Kr, hr, P_lin)
    gaps = []
    for t in TEST_COLS:
        y = ctx.Y[t][hr]
        s1 = M.sigma(np.ones_like(y), r_lin[t])          # the likelihood an anchor with y_it = 1 gets
        #    L(y=1) = sigma(rho/2) and L(y=0) = 1 - sigma(rho/2), so flipping the anchor's own outcome
        #    moves L by exactly |2 sigma(rho/2) - 1| -- rho itself is untouched, pbar never reads it
        assert np.allclose(L_lin[t], np.where(y == 1, s1, 1.0 - s1)), ("L is not sigma(y, rho)", t)
        gap = float(np.abs(2.0 * s1 - 1.0).mean())
        assert gap > 0.1, ("ASYM=1 must stay case-based here", t, gap)
        gaps.append(gap)

    # 5. RESOLUTION, both directions. The assay-only kernel caps rho at 2^(K-1) = 4 EFFECTIVE levels;
    #    chemistry, being real-valued, removes the cap. This is the model's headline, so it is
    #    asserted rather than claimed.
    #
    #    Counting raw distinct values gives 8, not 4, and the factor 2 is an ARTEFACT: an anchor is
    #    absent from its own neighbourhood, so two anchors sharing a descriptor but differing on
    #    y_{i,t} drop a different neighbour and their pbar differs at O(1/N). Assert the real
    #    statement -- 4 descriptor classes, a within-class spread bounded by the self-exclusion
    #    residual 2 * RHO0 * w / (1 - w), and an across-class spread far larger.
    K_noc = kappa_ra(ctx, P_noc)
    r_noc = rho_ra(ctx, K_noc, hr, P_noc)
    lev_noc = max(len(np.unique(np.round(r_noc[t], 9))) for t in TEST_COLS)
    _Kw = K_noc[TEST_COLS[0]][np.ix_(hr, hr)]
    w_noc = float((_Kw / _Kw.sum(1, keepdims=True)).max())
    resid_noc = 2.0 * P_noc.RHO0 * w_noc / (1.0 - w_noc)
    within, across, classes = 0.0, np.inf, 0
    for t in TEST_COLS:
        others = [u for u in TEST_COLS if u != t]
        desc = np.column_stack([ctx.Y[u][hr] for u in others])
        grp = {}
        for k, d in enumerate(map(tuple, desc)):
            grp.setdefault(d, []).append(k)
        classes = max(classes, len(grp))
        mus = [float(r_noc[t][g].mean()) for g in grp.values()]
        within = max(within, max(float(np.ptp(r_noc[t][g])) for g in grp.values()))
        across = min(across, max(mus) - min(mus))
    assert classes <= 2 ** (len(TEST_COLS) - 1), ("descriptor classes", classes)
    assert lev_noc <= 2 * classes, ("assay-only resolution", lev_noc, classes)
    #    the residual bound is TIGHT -- measured 0.133 against a predicted 0.136 -- so the within-class
    #    assert is exact rather than generous, and the separation is checked against that same derived
    #    quantity (measured 1.3-2.2, i.e. 9-16x it) rather than against a chosen multiplier
    assert within <= resid_noc, ("within-class spread exceeds the residual", within, resid_noc)
    assert across > 5.0 * resid_noc, ("classes should separate beyond the residual", across, resid_noc)
    lev_chem = min(len(np.unique(np.round(r_ra[t], 9))) for t in TEST_COLS)
    assert lev_chem > 100, ("chemistry should break the ceiling", lev_chem)

    # 6. per-assay scales tie and factor out exactly, and the candidate is excluded
    _tied_r = rho_ra(ctx, Kr, hr, Pr)
    _free_r = rho_ra(ctx, Kr, hr, replace(Pr, RHO0_1=Pr.RHO0, RHO0_2=Pr.RHO0, RHO0_3=Pr.RHO0))
    assert all(np.allclose(_tied_r[t], _free_r[t]) for t in TEST_COLS), "RHO0_t tying is not exact"
    _sc = {TEST_COLS[0]: 1.0, TEST_COLS[1]: 8.0, TEST_COLS[2]: 4.0}
    _dif_r = rho_ra(ctx, Kr, hr, replace(Pr, RHO0_1=_sc[TEST_COLS[0]], RHO0_2=_sc[TEST_COLS[1]],
                                         RHO0_3=_sc[TEST_COLS[2]]))
    for t in TEST_COLS:
        assert np.allclose(_dif_r[t], (_sc[t] / Pr.RHO0) * _tied_r[t]), ("RHO0_t does not scale", t)
        assert np.allclose(np.diag(Kr[t]), 0.0), ("kappa_ra has a non-zero diagonal", t)
        assert Kr[t][np.ix_(hr, hr)].shape == (ctx.N - 1, ctx.N - 1)

    print("\nread-across rho_it: kappa^(t) excludes assay t, nests the assay-only and pure-chemical\n"
          f"            kernels exactly, rho is bounded in [-{Pr.ASYM * Pr.RHO0:g}, {Pr.RHO0:g}] "
          f"against the logit form's {span_lg:.1f} (EPS clip binds on {n_clip} entries),\n"
          f"            ASYM=1 stays CASE-BASED here (mean |L(1) - L(0)| = {np.mean(gaps):.3f}) "
          "where the agreement model degenerates,\n"
          f"            and chemistry breaks the resolution ceiling: assay-only gives {classes} "
          f"descriptor classes separated by {across:.2f}\n"
          f"            (the {lev_noc} raw levels are that doubled by self-exclusion, spread "
          f"{within:.4f} <= {resid_noc:.4f}), against {lev_chem} at LAMBDA_F={Pr.LAMBDA_F:g} ✓")

    # ==============================================================================================
    # SEQUENTIAL rho^(k) -- transfer_sequential_rho_it.md, checks 1-7 of its S7
    # ==============================================================================================
    Ps = replace(base, LAMBDA_P=1.5, RHO0=4.0, ASYM=0.5)
    cs = 27
    hs = np.array([j for j in range(ctx.N) if j != cs])
    _SM = same_matrices(ctx)
    _NM = neq_matrices(ctx)
    SAMEh = {t: _SM[t][np.ix_(hs, hs)] for t in TEST_COLS}
    NEQh_s = {t: _NM[t][np.ix_(hs, hs)] for t in TEST_COLS}
    sameh = {t: (ctx.Y[t][hs][:, None] == ctx.Y[t][hs][None, :]) for t in TEST_COLS}
    Ylocs = {t: ctx.Y[t][hs] for t in TEST_COLS}
    O1, O2 = [TEST_COLS[0]], list(TEST_COLS[:2])
    _rown = lambda K: K / K.sum(1, keepdims=True)

    # 1. KERNEL IDENTITY. exp(+LAMBDA_P #agree) and exp(-BETA #disagree) differ by exp(LAMBDA_P|O|),
    #    constant across j for fixed i, so they are the SAME kernel once the row is normalised. This
    #    is what licenses S2 of the spec -- that the kernel is `pairwise_kernel` in disguise.
    for O in ([], O1, O2, list(TEST_COLS)):
        A = kappa_seq(SAMEh, O, Ps)
        B = pairwise_kernel(NEQh_s, O, np.ones(len(hs)), replace(Ps, BETA=Ps.LAMBDA_P))
        assert np.allclose(_rown(A), _rown(B)), ("kappa_seq != pairwise_kernel once normalised", O)

    # 1b. THE KERNEL CACHE IS EXACT. `seq_kernels` zeroes the diagonal on the FULL matrix and the
    #     rollout slices to `hist`; the old path sliced first and zeroed after. Those agree only
    #     because `hist` excludes the candidate, so assert it rather than argue it -- a silent
    #     divergence here would change every number in the notebook.
    _KF = seq_kernels(ctx, Ps)
    for O in ([], O1, O2, list(TEST_COLS)):
        assert np.allclose(_KF[_seq_key(O)][np.ix_(hs, hs)], kappa_seq(SAMEh, O, Ps)), \
            ("the cached kernel differs from the per-candidate one", O)
    assert set(_KF) == {tuple(t for t in TEST_COLS if t in O)
                        for O in ([], O1, O2, list(TEST_COLS))} | set(_KF), "subset keys are wrong"

    # 2. NESTING: LAMBDA_P = 0 is flat at EVERY state (off the zeroed diagonal)
    for O in ([], O1, O2):
        K0 = kappa_seq(SAMEh, O, replace(Ps, LAMBDA_P=0.0))
        assert np.allclose(K0[~np.eye(len(hs), dtype=bool)], 1.0), ("LAMBDA_P=0 is not flat", O)

    # 3. THE CANCELLATION IS BROKEN -- the entire point of the model. Group anchors by their pattern
    #    on the OBSERVED assays (exactly what fixes a kernel row, so it is the S4.1 equivalence class)
    #    and measure the likelihood gap between same-class anchors differing on y_{i,t}. The logit
    #    sends it to the self-exclusion residual; g_ASYM must not.
    def _seq_gap(P_, O, link):
        K_ = kappa_seq(SAMEh, O, P_)
        _, L_ = (rho_and_L1_seq(K_, sameh, Ylocs, P_, max(len(O), 1)) if link == "g"
                 else rho_and_L1_pairwise(K_, sameh, Ylocs, P_.RHO0))
        grp = {}
        for k in range(len(hs)):
            grp.setdefault(tuple(int(ctx.Y[u][hs][k]) for u in O), []).append(k)
        out = {}
        for t in [u for u in TEST_COLS if u not in O]:   # rho is only needed for UNOBSERVED assays
            y = ctx.Y[t][hs]
            gaps = [abs(L_[t][p] - L_[t][q])
                    for gg in grp.values() for p in gg for q in gg if y[p] != y[q]]
            out[t] = max(gaps) if gaps else np.nan
        return out
    #    The floor is not zero and is not a guess: an anchor is absent from its OWN neighbourhood, so
    #    two same-class anchors see slightly different neighbourhoods. That residual is one neighbour's
    #    share w of the row mass propagated through the link, |dL1| ~ sigma'(rho/2) drho/2 = rho0 w / 4.
    #    On this data w = 0.0119 and the bound is 0.0119 -- which is exactly what ASYM = 1 measures.
    #    Assert against THAT, not against a chosen multiple of it.
    gap_g = _seq_gap(Ps, O1, "g")
    gap_lg = _seq_gap(Ps, O1, "logit")
    gap_deg = _seq_gap(replace(Ps, ASYM=1.0), O1, "g")   # gamma_1 = 1 via the ASYM fallback
    _Kw = kappa_seq(SAMEh, O1, Ps)
    resid_seq = 0.25 * Ps.RHO0 * float((_Kw / _Kw.sum(1, keepdims=True)).max())
    for t in gap_g:
        assert gap_deg[t] <= 1.25 * resid_seq, ("ASYM=1 exceeds the self-exclusion residual", t,
                                                gap_deg[t], resid_seq)
        assert gap_g[t] > 5.0 * resid_seq, ("g_ASYM did not break the cancellation", t, gap_g[t],
                                            resid_seq)
        assert gap_lg[t] < 0.4 * min(gap_g.values()), ("the logit should stay near the residual "
                                                       "while g_ASYM escapes it", t, gap_lg[t])

    # 4. RESOLUTION: distinct rho^(k) <= 2^(|O_k|+1), i.e. 2 / 4 / 8 at s_0 / s_1 / s_2
    levels = {}
    for O in ([], O1, O2):
        r_, _ = rho_and_L1_seq(kappa_seq(SAMEh, O, replace(Ps, ASYM0=Ps.ASYM)), sameh, Ylocs,
                               replace(Ps, ASYM0=Ps.ASYM), len(O))
        unob = [u for u in TEST_COLS if u not in O]
        levels[len(O)] = max(len(np.unique(np.round(r_[t], 9))) for t in unob)
        assert levels[len(O)] <= 2 ** (len(O) + 1), ("resolution", O, levels[len(O)])

    # 5. STEP-0 DIRECTION, both halves. With kappa^(0) flat, a^(0) is m_t or 1 - m_t, so it tests
    #    majority membership rather than locality. The DEFECT (S4.2) is that a minority-class anchor
    #    then gets L1 >= 1/2 -- its negative result predicting a positive candidate -- for every
    #    gamma_0 > 0. The FIX is ASYM0 = 0, which mutes it to exactly 1/2 instead.
    #
    #    Assert both. The fix alone would still pass if gamma_0 silently stopped being applied at all,
    #    and the defect alone is what the model no longer does; together they pin the behaviour.
    def _minority_L1(P_):
        _, L0 = rho_and_L1_seq(kappa_seq(SAMEh, [], P_), sameh, Ylocs, P_, 0)
        out = []
        for t in TEST_COLS:
            y = ctx.Y[t][hs]
            minority = (y == 1) if float((y == 1).mean()) < 0.5 else (y == 0)
            out.append(L0[t][minority])
        return out
    #    the fix: ASYM0 pinned to 0 mutes to exactly 1/2, whatever gamma_1 and gamma_2 are doing.
    #    ASYM0 must be set EXPLICITLY -- it inherits ASYM otherwise, which is what the chemically
    #    seeded model wants and what a flat-kappa^(0) model must override.
    for g1, g2 in ((0.0, 0.0), (0.5, 0.0), (0.0, 0.75), (0.75, 0.5)):
        for v in _minority_L1(replace(Ps, ASYM0=0.0, ASYM1=g1, ASYM2=g2)):
            assert np.allclose(v, 0.5), ("ASYM0 = 0 should MUTE a minority anchor at s_0", g1, g2)
    #    the defect, still reproducible -- so the fix cannot be mistaken for the link never firing
    worst = 0.0
    for g0 in (0.25, 0.5, 0.75):
        for v in _minority_L1(replace(Ps, ASYM0=g0)):
            assert (v > 0.5 + 1e-9).all(), ("ASYM0 > 0 should INVERT a minority anchor (S4.2)", g0)
            worst = max(worst, float(v.max()))

    # 5b. THE GAMMAS ACT ON THE RIGHT STATES. Moving gamma_2 must leave s_1 bit-identical, moving
    #     gamma_1 must leave s_2 bit-identical, and moving gamma_0 must leave both. A state-indexing
    #     slip is otherwise invisible -- every table would still look plausible.
    _L = lambda P_, O: rho_and_L1_seq(kappa_seq(SAMEh, O, P_), sameh, Ylocs, P_, len(O))[1]
    base_1, base_2 = _L(Ps, O1), _L(Ps, O2)
    for fld, val, must_hold in (("ASYM2", 0.75, base_1), ("ASYM1", 0.75, base_2),
                                ("ASYM0", 0.60, base_1), ("ASYM0", 0.60, base_2)):
        O = O1 if must_hold is base_1 else O2
        moved = _L(replace(Ps, **{fld: val}), O)
        assert all(np.allclose(moved[t], must_hold[t]) for t in TEST_COLS), \
            (f"{fld} leaked into s_{len(O)}", fld)
    #     and gamma_1 DOES move s_1 -- otherwise the check above passes vacuously
    assert not all(np.allclose(_L(replace(Ps, ASYM1=0.75), O1)[t], base_1[t]) for t in TEST_COLS), \
        "ASYM1 does not affect s_1"

    # 5c. NaN INHERITANCE: ASYM0 / ASYM1 / ASYM2 unset give ONE global gamma; set explicitly, they pin
    assert np.isnan(Ps.ASYM0) and np.isnan(Ps.ASYM1) and np.isnan(Ps.ASYM2), "ASYM0..2 default NaN"
    assert all(asym_at(Ps, k) == Ps.ASYM for k in (0, 1, 2)), "ASYM was not inherited at every state"
    assert asym_at(replace(Ps, ASYM0=0.0), 0) == 0.0, "an explicit ASYM0 was overridden"
    assert asym_at(replace(Ps, ASYM0=0.0), 1) == Ps.ASYM, "pinning ASYM0 leaked into s_1"
    _tie = replace(Ps, ASYM1=Ps.ASYM, ASYM2=Ps.ASYM)
    for O in (O1, O2):
        assert all(np.allclose(_L(_tie, O)[t], _L(Ps, O)[t]) for t in TEST_COLS), ("tying broke", O)

    # 6. NON-CIRCULARITY: kappa^(k) reads the OBSERVED assays only. Permuting an unobserved assay must
    #    leave it untouched; permuting an observed one must move it.
    rng4 = np.random.default_rng(3)
    K_ref = kappa_seq(SAMEh, O1, Ps)
    for target, expect_same in ((TEST_COLS[1], True), (O1[0], False)):
        ctx4 = replace_ctx_assay(ctx, target, rng4.permutation(ctx.Y[target]))
        S4 = {t: same_matrices(ctx4)[t][np.ix_(hs, hs)] for t in TEST_COLS}
        assert np.allclose(kappa_seq(S4, O1, Ps), K_ref) == expect_same, ("seq circularity", target)

    # 7. STATE-DEPENDENCE IS REAL: L1 at s_1 must differ from L1 at s_0, or `rollout_static` would do
    #    and the whole construction is redundant.
    _, L_s0 = rho_and_L1_seq(kappa_seq(SAMEh, [], Ps), sameh, Ylocs, Ps, 0)
    _, L_s1 = rho_and_L1_seq(kappa_seq(SAMEh, O1, Ps), sameh, Ylocs, Ps, 1)
    moved = max(float(np.abs(L_s1[t] - L_s0[t]).max()) for t in TEST_COLS if t not in O1)
    assert moved > 0.05, ("s_1 likelihood barely moved from s_0", moved)

    # ==============================================================================================
    # fold_fit IS leave_one_out at cands = everything, hist_of = all-but-i
    #
    # `fold_fit` duplicates `leave_one_out`'s loop so that the analogue LIBRARY can be restricted for
    # nested CV. Duplication drifts, so assert the identity across a model from every dispatch branch
    # -- including "scalar", where leave_one_out delegates to ra_models and fold_fit does not.
    # ==============================================================================================
    _idx = np.arange(ctx.N)
    _hof = lambda i: np.delete(_idx, i)
    for _m, _Pf in (("scalar", replace(base, RHO=6.0)),
                    ("per_test", replace(base, RHO1=4.0, RHO2=6.0, RHO3=6.0)),
                    ("rho_it_loao_ct", replace(base, LAMBDA_F=5.0, LAMBDA_C=4.0, ALPHA=0.1,
                                               LAMBDA_P=0.0, RHO0=6.0)),
                    ("rho_it_agree", replace(base, LAMBDA_P=1.0, RHO0=4.0, ASYM=0.5)),
                    ("rho_it_ra", replace(base, LAMBDA_F=5.0, LAMBDA_C=4.0, ALPHA=0.1,
                                          LAMBDA_P=1.0, RHO0=4.0, ASYM=0.5)),
                    ("rho_it_seq_ct", replace(base, LAMBDA_F=5.0, LAMBDA_C=4.0, ALPHA=0.1,
                                              LAMBDA_P=0.5, RHO0=8.0, ASYM=0.9))):
        _ref_p, _ref_n = leave_one_out(ctx, _m, _Pf)
        _ff = fold_fit(ctx, _m, _Pf, _idx, _hof)
        assert np.allclose(_ff["post_stop"], _ref_p), ("fold_fit != leave_one_out (post)", _m)
        assert np.array_equal(_ff["n_tests"], _ref_n), ("fold_fit != leave_one_out (n_tests)", _m)
    #    and it REFUSES a candidate that sits inside its own library -- the leak the nested CV exists
    #    to avoid, so it must fail loudly rather than quietly self-predict
    try:
        fold_fit(ctx, "scalar", replace(base, RHO=6.0), [0], lambda i: _idx)
        raise AssertionError("fold_fit accepted a candidate inside its own library")
    except AssertionError as _e:
        assert "inside its own library" in str(_e), _e
    print("\nfold_fit: reproduces leave_one_out exactly on scalar, per_test, loao_ct, agree, ra and\n"
          "            seq_ct, and refuses a candidate that appears in its own analogue library ✓")

    # ==============================================================================================
    # CHEMICALLY SEEDED sequential -- transfer_chem_sequential_rho_it.md, checks 1-7 of its S8
    # ==============================================================================================
    Pc = replace(base, LAMBDA_F=5.0, LAMBDA_C=4.0, ALPHA=0.1, LAMBDA_P=1.5, RHO0=4.0, ASYM=0.5)
    KC = seq_kernels(ctx, Pc, chem=True)

    # 1. s_2 COINCIDENCE. At |O| = K-1 the sequential sum runs over exactly T \ {t_rem}, so the
    #    kernel equals `kappa_loao_chem` for the one remaining assay. This bounds where this model
    #    can differ from `rho_it_loao_ct` at all -- only s_0 and s_1.
    _Kloao = kappa_loao_chem(ctx, Pc)
    for t_rem in TEST_COLS:
        O = tuple(u for u in TEST_COLS if u != t_rem)
        assert np.allclose(KC[O], _Kloao[t_rem]), ("s_2 kernel != kappa_loao_chem", t_rem)

    # 2. NESTING. No chemistry recovers the flat-seed kernel; LAMBDA_P = 0 makes every state's kernel
    #    the same, i.e. STATE-INDEPENDENT -- the nested case that falsifies the sequential mechanism.
    P_nc = replace(Pc, LAMBDA_F=0.0, LAMBDA_C=0.0)
    for O in ([], O1, O2):
        assert np.allclose(seq_kernels(ctx, P_nc, chem=True)[_seq_key(O)], kappa_seq(same_matrices(ctx), O, P_nc)), \
            ("no-chemistry nesting", O)
    _K0 = seq_kernels(ctx, replace(Pc, LAMBDA_P=0.0), chem=True)
    assert all(np.allclose(_K0[_seq_key(O)], _K0[()]) for O in (O1, O2)), \
        "LAMBDA_P = 0 should make the chemical model state-INDEPENDENT"

    # 3. THE S3 PROPOSITION, as a set identity. After t_0 = v the posterior concentrates on
    #    A_v = {i : y_{i,t0} = v}; for every anchor in A_v the LAMBDA_P factor boosts exactly A_v.
    #    So the neighbourhood tracks the posterior's support WITHOUT reading it.
    t0 = TEST_COLS[0]
    for v in (0, 1):
        A_v = set(np.flatnonzero(ctx.Y[t0] == v).tolist())
        for i in list(A_v)[:5]:
            boosted = set(np.flatnonzero(ctx.Y[t0] == ctx.Y[t0][i]).tolist()) - {i}
            assert boosted == A_v - {i}, ("the boosted set is not the posterior's support", v, i)

    # 4. RESOLUTION: the chemical seed makes rho^(0) continuous, against exactly 2 for the flat seed
    _rc, _ = rho_and_L1_seq(KC[()][np.ix_(hs, hs)], sameh, Ylocs, Pc, 0)
    lev_c = min(len(np.unique(np.round(_rc[t], 9))) for t in TEST_COLS)
    _rf, _ = rho_and_L1_seq(kappa_seq(SAMEh, [], Pc), sameh, Ylocs, Pc, 0)
    lev_f = max(len(np.unique(np.round(_rf[t], 9))) for t in TEST_COLS)
    assert lev_c > 100 and lev_f == 2, ("chemistry should break the s_0 ceiling", lev_c, lev_f)

    # 5. CACHE EXACTNESS on the chem path: (chem * kappa)[h,h] == chem[h,h] * kappa[h,h], so the
    #    diagnostics' slice-then-multiply agrees with the engine's multiply-then-slice.
    _chem_h = chem_kernel(ctx, Pc)[np.ix_(hs, hs)]
    for O in ([], O1, O2):
        assert np.allclose(KC[_seq_key(O)][np.ix_(hs, hs)], kappa_seq(SAMEh, O, Pc) * _chem_h), \
            ("the chem cache differs from the per-candidate build", O)

    # 6. NON-CIRCULARITY: chemistry reads no assay, and the LAMBDA_P term reads only the observed set
    rng5 = np.random.default_rng(4)
    for target, expect_same in ((TEST_COLS[1], True), (O1[0], False)):
        ctx5 = replace_ctx_assay(ctx, target, rng5.permutation(ctx.Y[target]))
        assert np.allclose(seq_kernels(ctx5, Pc, chem=True)[_seq_key(O1)],
                           KC[_seq_key(O1)]) == expect_same, ("chem-seq circularity", target)
        assert np.allclose(chem_kernel(ctx5, Pc), chem_kernel(ctx, Pc)), "chemistry read an assay"

    print(f"\nchem-seeded sequential rho_it: the kernel coincides with kappa_loao_chem at s_2 exactly,\n"
          f"            nests the flat seed at LAMBDA_F=LAMBDA_C=0 and goes STATE-INDEPENDENT at\n"
          f"            LAMBDA_P=0, the boosted set equals the posterior's support without reading it,\n"
          f"            chemistry reads no assay, the cache is exact, and rho^(0) resolves to "
          f"{lev_c} levels against the flat seed's {lev_f} ✓")

    print("\nsequential rho_it: the agreement kernel IS pairwise_kernel once normalised, LAMBDA_P=0 is\n"
          "            flat at every state, and kappa^(k) reads only the OBSERVED assays. The BOUNDED\n"
          f"            link breaks the within-class cancellation (gap {min(gap_g.values()):.3f}) "
          f"where the logit ({max(gap_lg.values()):.4f})\n"
          f"            and ASYM=1 ({max(gap_deg.values()):.4f}) collapse to the residual. Resolution "
          f"{levels[0]} / {levels[1]} / {levels[2]} at s_0 / s_1 / s_2 (bounds 2 / 4 / 8),\n"
          f"            L1 moves {moved:.3f} from s_0 to s_1, gamma_1 / gamma_2 act only on their own\n"
          f"            states and inherit ASYM when unset, and ASYM0 = 0 MUTES a minority anchor at\n"
          f"            s_0 to exactly 1/2 where ASYM0 > 0 would invert it (up to {worst:.3f}, S4.2) ✓")
    return flat, pat, dfp, sump


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    _ctx = M.load_context()
    _flat, _pat, _dfp, _sump = verify(_ctx)
    print("\none-sided kernel, flat kappa0 (the literal specification):")
    print(_flat.round(6).to_string(index=False))
    print("\none-sided kernel, pattern kappa0:")
    print(_pat.round(6).to_string(index=False))
    print("\npairwise kernel, flat kappa0 -- structure by (observed class, own outcome):")
    print(_dfp.round(4).to_string(index=False))
    print("\nwhere the likelihood variation lives:")
    print(_sump.round(4).to_string(index=False))
