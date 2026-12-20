"""
models.py -- the read-across models of Chapter "Models", and nothing else.

Three transfer parameterisations, each run under two priors. The prior and the neighbourhood seed are
chosen TOGETHER by `Params.PRIOR`, because the write-up requires them to be: rho_{i,t} must measure
transfer in the same chemical space that the analogue weights live in.

                    rho              rho_t                rho_{i,t}^(k)
                    one scalar       one per NAM          per analogue, per NAM, per state
  PRIOR=uniform     w0 = 1/N         w0 = 1/N             w0 = 1/N,      K_nb = 1
  PRIOR=chem_prior  w0 ~ K_chem      w0 ~ K_chem          w0 ~ K_chem,   K_nb = K_chem

The latent state is an analogue index H in {1..N}. Conditioning on H = i fixes the reference analogue,
and the likelihood asks how well its outcome y_{i,t} transfers to the candidate:

    P(Y_t* = y | H = i, t, s_k)  =  exp(-rho/2 (y - y_{i,t})^2) / sum_ybar exp(-rho/2 (ybar - y_{i,t})^2)
                                 =  sigma(rho/2)      if y = y_{i,t}
                                    1 - sigma(rho/2)  otherwise

Weights update by Bayes on the observed outcome and the toxicity belief is read off as
P(Z* = 1 | s_k) = sum_i z_i w_i^(k). NAMs are chosen greedily by expected-KL information gain and
stopped by the KL rule (Section "Planning").

THE ONLY MODEL THAT IS STATE-DEPENDENT IS rho_{i,t}. Its neighbourhood kappa^(k) sharpens as NAMs are
observed, which moves the agreement, which moves rho. `rho` and `rho_t` build their likelihood table
once per candidate. One rollout serves both: it takes a callable `L(observed) -> {t: L1}` and does not
care whether that callable ignores its argument.

NOTATION. The field names are the write-up's symbols:

    LAMBDA_P  lambda_P   neighbourhood sharpening       RHO0   rho_0   transfer scale
    ETA       eta        below-chance agreement slope   RHO    rho     scalar transfer strength
    GAMMA     gamma      KL STOPPING rule -- not eta    RHO1..3 rho_t  per-NAM transfer strength
"""
import os, sys
import numpy as np
import pandas as pd
from dataclasses import dataclass, replace
from itertools import combinations

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from data import Context, load_context, TEST_COLS, Z_COL, FP_COL, ROOT
from src_case_based import kl_bernoulli, stopping_threshold


# ==================================================================================================
# Hyperparameters
# ==================================================================================================
@dataclass(frozen=True)
class Params:
    # --- K_chem, shared by the prior w^(0) and the neighbourhood seed kappa^(0) ------------------
    LAMBDA_F:  float = 5.0    # weight on Tanimoto distance d_ij
    LAMBDA_C:  float = 4.0    # strength of the mechanistic boost phi_ij
    ALPHA:     float = 0.1    # shared-mechanism weight relative to same-alert
    N_MIN:     int   = 6      # min alert-group size for the full same-alert boost
    # --- rho: one transfer strength for every analogue and every NAM ----------------------------
    RHO:       float = 2.0
    # --- rho_t: one per NAM. NaN INHERITS RHO, so a P carrying only RHO is the rho model exactly.
    RHO1:      float = float("nan")
    RHO2:      float = float("nan")
    RHO3:      float = float("nan")
    # --- rho_{i,t}^(k) ---------------------------------------------------------------------------
    LAMBDA_P:  float = 1.0    # how strongly agreement on observed NAMs sharpens the neighbourhood
    RHO0:      float = 4.0    # transfer scale, rho_{i,t} = RHO0 g_eta(2 a_{i,t} - 1)
    ETA:       float = 0.0    # slope on BELOW-chance agreement. Domain 0 <= ETA < 1; see `g_eta`.
                              # Under ETA_SCALE = "neff" this is eta_max, the CEILING on that slope.
    ETA_SCALE: str   = "const"  # "const"     the write-up's scalar eta
                                # "neff"      eta scaled per anchor by the neighbourhood support
                                # "neff_full" the WHOLE link scaled by it. See `rho_it`.
    TAU:       float = 5.0    # ETA_SCALE = "neff" only: effective neighbours BEYOND THE FIRST needed
                              # for half the ceiling. A stated constant, not a tuned axis.
    # --- the prior AND the neighbourhood seed, chosen together ----------------------------------
    PRIOR:     str   = "uniform"
    # --- planning (Section "Planning") -----------------------------------------------------------
    GAMMA:     float = 0.85   # KL stopping rule (1.0 = run every NAM; < 1 stops earlier)
    THETA:     float = 0.5    # decision threshold for the toxicity call
    MIN_TESTS: int   = 1      # run at least this many NAMs before stopping can fire


MODELS = ("rho", "rho_t", "rho_it")
PRIORS = ("uniform", "chem_prior")
ETA_SCALES = ("const", "neff", "neff_full")


def check(model, P):
    """Reject a model name or a prior name that is not one of the six cells, rather than silently
    falling through to a default."""
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    if P.PRIOR not in PRIORS:
        raise ValueError(f"PRIOR must be one of {PRIORS}, got {P.PRIOR!r}")
    if P.ETA_SCALE not in ETA_SCALES:
        raise ValueError(f"ETA_SCALE must be one of {ETA_SCALES}, got {P.ETA_SCALE!r}")
    if P.ETA_SCALE != "const" and P.TAU <= 0.0:
        raise ValueError(f"TAU must be > 0 under ETA_SCALE={P.ETA_SCALE!r}, got {P.TAU!r}")


# ==================================================================================================
# Chemical similarity -- ONE matrix, serving both the prior and the neighbourhood
# ==================================================================================================
def k_chem(ctx, P):
    """K_chem(b_i, b_j) = exp(-LAMBDA_F d_ij + LAMBDA_C phi_ij), the full N x N matrix, with

        phi_ij = 1      same alert AND that alert has >= N_MIN members
               = ALPHA  shares a broader mechanism (incl. same alert but < N_MIN)
               = 0      otherwise

    Row `cand` restricted to `hist` and renormalised is the prior of Eq (initial_weights); the
    [hist, hist] submatrix with a zeroed diagonal is the neighbourhood seed kappa^(0). Building both
    from ONE matrix is what makes the write-up's consistency requirement structural rather than a
    claim -- `verify` asserts the prior row against `ra_models.prior_tanimoto_mech`.

    The N_MIN gate reads the ROW's alert size. That reproduces the prior's `alert_size[cand]` gate
    exactly on row `cand`, and leaves the matrix symmetric, because same_alert[i,j] implies
    alert_size[i] == alert_size[j]. The diagonal is left in place -- it is zeroed only where the
    matrix is used as a neighbourhood, and the prior never touches it (`cand` is not in `hist`)."""
    strong = ctx.same_alert & (ctx.alert_size[:, None] >= P.N_MIN)
    mech   = ctx.same_alert | ctx.shared_cls
    phi    = strong + P.ALPHA * (mech & ~strong)
    return np.exp(-P.LAMBDA_F * ctx.Tdist + P.LAMBDA_C * phi)


def prior_weights(ctx, cand, hist, P, KC):
    """w_i^(0) over `hist`, the candidate excluded.

        PRIOR = "uniform"     w_i^(0) = 1/N                            Eq (initial_case_weights)
        PRIOR = "chem_prior"  w_i^(0) = K_chem(b*, b_i) / sum_j ...    Eq (initial_weights)

    `KC` is `k_chem(ctx, P)` built once per fit, or None under the uniform prior."""
    w = np.ones(len(hist)) if P.PRIOR == "uniform" else KC[cand, hist]
    return w / w.sum()


# ==================================================================================================
# The sequential neighbourhood kappa^(k)
# ==================================================================================================
def kappa_0(n, P, KC):
    """kappa^(0)_ij ~ K_nb(i,j) over `n` chemicals, with a zeroed diagonal because every sum runs
    over j != i:

        PRIOR = "uniform"     K_nb = 1           the uniform neighbourhood
        PRIOR = "chem_prior"  K_nb = K_chem      the chemically informed neighbourhood

    Left UNNORMALISED. Eq (kappa_0) divides by the row sum, but so does every use of kappa below, so
    the normalisation is applied exactly once, at the point of use, and never accumulates."""
    K = np.ones((n, n)) if P.PRIOR == "uniform" else KC.copy()
    np.fill_diagonal(K, 0.0)
    return K


def neq_matrices(ctx):
    """NEQ[t][i,j] = (y_{i,t} - y_{j,t})^2 = 1{y_{i,t} != y_{j,t}}, the write-up's squared difference
    for binary outcomes. Built once per fit; the exponent of kappa^(k) is then just a sum of these."""
    return {t: (ctx.Y[t][:, None] != ctx.Y[t][None, :]).astype(float) for t in TEST_COLS}


def kappa_at(K0, NEQ, observed, P):
    """kappa^(k), Eq (kappa_update) unrolled over the observed set O_k:

        kappa^(k)_ij  ~  kappa^(0)_ij  prod_{u in O_k} exp(-LAMBDA_P (y_{i,u} - y_{j,u})^2)
                      =  kappa^(0)_ij  exp( -LAMBDA_P  sum_{u in O_k} (y_{i,u} - y_{j,u})^2 )

    O_k empty gives an empty sum, so kappa^(0) is the k = 0 case of the same formula rather than a
    separate rule. The update reads the observed SET only -- never the candidate's outcomes y_u* and
    never the weights -- so kappa measures pairwise compatibility of historical chemicals and nothing
    else, and the weight update stays Bayes."""
    D = np.zeros_like(K0)
    for u in observed:
        D = D + NEQ[u]
    return K0 * np.exp(-P.LAMBDA_P * D)


def obs_key(observed):
    """Kernel key. The exponent is a SUM over O_k, so kappa depends on the observed SET and not on
    the order it was collected in."""
    return tuple(t for t in TEST_COLS if t in observed)


def kappa_cache(ctx, P, KC):
    """{observed set: kappa^(k)} for every subset a rollout can reach -- at most 2^|T| = 8.

    kappa depends only on LAMBDA_P, the seed and O_k: not on RHO0, not on ETA, and not on the
    candidate. Built here it costs 8 matrix builds per fit instead of one per candidate per state."""
    K0, NEQ = kappa_0(ctx.N, P, KC), neq_matrices(ctx)
    return {O: kappa_at(K0, NEQ, O, P)
            for r in range(len(TEST_COLS) + 1) for O in combinations(TEST_COLS, r)}


# ==================================================================================================
# The three transfer parameterisations
# ==================================================================================================
def sigma(y_vec, rho):
    """P(Y_t* = 1 | H = i) from Eq (likelihood), written out for Y_t* in {0,1}:

        sigma(rho/2)      if y_{i,t} = 1
        1 - sigma(rho/2)  if y_{i,t} = 0

    `rho` is a scalar (rho, rho_t) or a per-analogue vector (rho_{i,t})."""
    s = 1.0 / (1.0 + np.exp(-rho / 2.0))
    return np.where(y_vec == 1, s, 1.0 - s)


def rho_per_test(P):
    """{t: rho_t}. NaN inherits RHO, so a P carrying only RHO reproduces the `rho` model exactly and
    the scalar model is the RHO1 = RHO2 = RHO3 slice of the per-NAM one."""
    out = {}
    for t, name in zip(TEST_COLS, ("RHO1", "RHO2", "RHO3")):
        v = float(getattr(P, name))
        out[t] = float(P.RHO) if np.isnan(v) else v
    return out


def agreement(K, same_t):
    """a_{i,t}^(k) = sum_{j != i} kappatilde^(k)_ij 1{y_{j,t} = y_{i,t}}, Eq (agreement).

    kappatilde is the row-normalised kernel, so this is one weighted mean per anchor. The statistic
    conditions on the ANCHOR's own outcome -- it asks "will the candidate reproduce i's result?", not
    "is this region positive?" -- which is what makes eta = 1 degenerate (see `g_eta`).

    No clip: a is a weighted average of indicators, so it is in [0,1] by construction, and `g_eta` is
    bounded, so nothing downstream diverges at a in {0,1}."""
    return (K * same_t).sum(1) / K.sum(1)


def g_eta(x, eta):
    """g_eta(x) = x if x >= 0, else eta * x, for x = abar in [-1, 1].

    eta controls how BELOW-chance agreement is treated: eta = 0 mutes a contradicted anchor to an
    uninformative rho = 0, and eta in (0,1) inverts it at a discount. eta = 1 makes the link odd about
    zero, at which point the sign flip cancels the outcome flip in `sigma` and the likelihood stops
    reading y_{i,t} altogether -- hence the domain 0 <= eta < 1. `verify` asserts that collapse."""
    return np.where(x >= 0.0, x, eta * x)


def n_eff(K):
    """n_eff,i^(k) = 1 / sum_{j != i} (kappatilde^(k)_ij)^2, the participation ratio of the
    row-normalised kernel -- how many neighbours are effectively carrying anchor i's row.

        one neighbour dominates      -> n_eff = 1
        flat over all n neighbours   -> n_eff = n

    The diagonal of kappa is already zeroed by `kappa_0`, so the sum over j != i is the sum over j.
    Depends on the KERNEL only, not on t: one value per anchor per state, shared across the NAMs."""
    Kt = K / K.sum(1, keepdims=True)
    return 1.0 / (Kt ** 2).sum(1)


def _support(ne, tau, gain=1.0):
    """gain * s, where s = (n_eff - 1) / (n_eff - 1 + tau), in [0, 1). SATURATING: s = 0 at
    n_eff = 1, s = 1/2 at n_eff = 1 + tau, s -> 1 thereafter, so tau reads as the effective neighbours
    BEYOND THE FIRST needed for half strength. tau = 1 is exactly 1 - 1/n_eff.

    s does not read n, so it is invariant to the library size -- which differs between the inner and
    outer loops of a nested run (165 vs 166) and would otherwise move the link between them.

    `gain` multiplies the NUMERATOR rather than the quotient. That is not cosmetic: it makes
    `eta_at` reproduce its pre-refactor expression `ETA * (ne-1) / (ne-1+TAU)` bit-for-bit, where
    `ETA * ((ne-1)/(ne-1+TAU))` differs from it by one ulp on about one anchor in eight. gain = 1.0 is
    exact, so `scale_at` is unaffected either way."""
    return gain * (ne - 1.0) / (ne - 1.0 + tau)


def eta_at(K, P):
    """The slope applied to BELOW-chance agreement -- the asymmetry between agreeing and contradicting.

        ETA_SCALE = "const"       eta                     a scalar; the write-up's model
        ETA_SCALE = "neff"        eta * s                 a vector over anchors
        ETA_SCALE = "neff_full"   eta                     a scalar; s moved into `scale_at` instead

    Under "neff" the support is folded into eta, so eta_i < ETA strictly and the eta = 1 degeneracy of
    `g_eta` is unreachable for any ETA <= 1. Under "neff_full" eta_i = ETA exactly, so that guarantee
    is gone and safety rests on the grid stopping below 1 -- `full_chem.verify_fc` check 4 asserts
    whichever of the two applies."""
    if P.ETA_SCALE == "neff":
        return _support(n_eff(K), P.TAU, P.ETA)
    return P.ETA


def scale_at(K, P):
    """The multiplier on RHO0 -- how much anchor i's agreement statistic is trusted AT ALL.

        ETA_SCALE = "const", "neff"   1.0                 a scalar
        ETA_SCALE = "neff_full"       s                   a vector over anchors

    "neff" scales only the contradiction branch, so it is silent wherever a_{i,t} >= 1/2 -- which is
    two thirds of anchor-NAM pairs on this panel. "neff_full" scales BOTH branches, on the reading
    that n_eff measures confidence in a_{i,t} as an ESTIMATE, which has nothing to do with its sign.
    That leaves eta meaning one thing only.

    NOT NESTED: at ETA = 0 "const" and "neff" agree exactly (both mute a contradicted anchor), while
    "neff_full" agrees with neither, because s still scales the positive branch. It collapses to
    "const" only as TAU -> 0, where s -> 1."""
    if P.ETA_SCALE == "neff_full":
        return _support(n_eff(K), P.TAU)
    return 1.0


def rho_it(K, same, P):
    """rho_{i,t}^(k) = RHO0 * scale * g_eta(2 a_{i,t}^(k) - 1, eta), with both factors read off
    `scale_at` and `eta_at`.

    Bounded in [-ETA * RHO0, RHO0] under every scaling, since scale <= 1. `g_eta` is elementwise, so a
    per-anchor eta or scale vector needs no separate code path."""
    eta, scl = eta_at(K, P), scale_at(K, P)
    return {t: P.RHO0 * scl * g_eta(2.0 * agreement(K, same[t]) - 1.0, eta) for t in TEST_COLS}


def likelihood_fn(ctx, model, hist, P, KCACHE):
    """`L(observed) -> {t: L1}` where L1[i] = P(Y_t* = 1 | H = i) over `hist`.

    `rho` and `rho_t` have a state-independent rho, so the table is built once and the closure ignores
    its argument. `rho_it` rebuilds it from the neighbourhood at s_k."""
    Yloc = {t: ctx.Y[t][hist] for t in TEST_COLS}
    if model in ("rho", "rho_t"):
        rho = rho_per_test(P) if model == "rho_t" else {t: float(P.RHO) for t in TEST_COLS}
        L1 = {t: sigma(Yloc[t], rho[t]) for t in TEST_COLS}
        return lambda observed: L1
    same = {t: (Yloc[t][:, None] == Yloc[t][None, :]).astype(float) for t in TEST_COLS}
    def L(observed):
        Kh = KCACHE[obs_key(observed)][np.ix_(hist, hist)]   # candidate excluded from every nbhd
        return {t: sigma(Yloc[t], r) for t, r in rho_it(Kh, same, P).items()}
    return L


# ==================================================================================================
# The engine: greedy max expected-KL NAM choice + KL stopping
# ==================================================================================================
def gains_at(w, z_hist, remaining, L1):
    """Expected-KL information gain of each remaining NAM at the current weights:

        P(Y_t* = 1 | s_k) = sum_i w_i L1_i ,    IG_t = sum_v P(Y_t* = v) D_KL( p(v) || p_k )"""
    p_k = float(w @ z_hist)
    g = {}
    for t in remaining:
        l1 = L1[t]
        l0 = 1.0 - l1
        P1 = float(l1 @ w)
        P0 = float(l0 @ w)
        r1 = w * l1
        r0 = w * l0
        s1, s0 = r1.sum(), r0.sum()
        pz1 = float(r1 @ z_hist) / s1 if s1 > 0 else p_k
        pz0 = float(r0 @ z_hist) / s0 if s0 > 0 else p_k
        g[t] = P1 * kl_bernoulli(pz1, p_k) + P0 * kl_bernoulli(pz0, p_k)
    return g, p_k


def rollout(ctx, cand, hist, w0, z_hist, L, P, gamma, min_tests, force_all=False):
    """One candidate, start to finish: pick the highest-IG NAM, stop if it cannot clear the KL
    threshold, otherwise observe the real outcome and reweight by Bayes.

    `L(observed) -> {t: L1}` supplies the likelihood at the current state. That single argument is the
    whole difference between the state-dependent rho_{i,t} and the two static models -- the loop below
    is identical for all three."""
    w = w0.copy()
    remaining, observed, n = list(TEST_COLS), [], 0
    tests_run, outs = {}, []
    traj = [float(w @ z_hist)]
    L1 = L(observed)                                          # s_0
    eig0 = max(gains_at(w0, z_hist, list(TEST_COLS), L1)[0].values())
    while remaining:
        g, p_k = gains_at(w, z_hist, remaining, L1)
        best = max(remaining, key=lambda t: g[t])
        if not force_all and n >= min_tests and g[best] < stopping_threshold(p_k, gamma, P.THETA):
            break
        v = int(ctx.Y[best][cand])                            # observe the real outcome y_t*
        w = w * (L1[best] if v == 1 else (1.0 - L1[best]))     # Eq (updated_weights)
        s = w.sum()
        assert s > 0.0, f"analogue weight annihilated by {best}={v} (candidate {cand})"
        w = w / s
        observed.append(best); remaining.remove(best); n += 1
        tests_run[best] = v; outs.append(v)
        traj.append(float(w @ z_hist))                        # Eq (posterior_toxicity)
        L1 = L(observed)                                      # rho at the new state s_{k+1}
    return {"post": float(w @ z_hist), "n_tests": n, "w_final": w, "observed": observed,
            "tests_run": tests_run, "outs": outs, "traj": traj, "eig0": eig0}


def fold_fit(ctx, model, P, cands, hist_of, collect=False):
    """Roll out `model` for each candidate in `cands`, using `hist_of(c)` as its analogue library.

    Restricting the library is the point: an inner tuning loop whose analogues include the held-out
    chemicals would leak them. `leave_one_out` is the special case cands = 0..N-1, hist_of(i) =
    everything but i.

    Returns per-candidate arrays in `cands` order, plus dicts keyed by CHEMICAL index (not position)
    so results from several folds pool without re-indexing."""
    check(model, P)
    cands = np.asarray(cands)
    n = len(cands)
    KC = k_chem(ctx, P) if P.PRIOR == "chem_prior" else None
    KCACHE = kappa_cache(ctx, P, KC) if model == "rho_it" else None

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
        w0 = prior_weights(ctx, i, h, P, KC)
        L = likelihood_fn(ctx, model, h, P, KCACHE)
        run = lambda g, mt, fa=False: rollout(ctx, i, h, w0, z_hist, L, P, g, mt, fa)
        rs = run(P.GAMMA, P.MIN_TESTS)
        post_stop[pos] = rs["post"]; n_tests[pos] = rs["n_tests"]
        if collect:
            ra = run(1.0, 0, True)                            # forced-all, for the diagnostics
            prior_p[pos] = float(w0 @ z_hist); post_all[pos] = ra["post"]
            ESS[pos] = 1.0 / float(np.sum(w0 ** 2)); maxw[pos] = float(w0.max())
            ess_stop[pos] = 1.0 / float(np.sum(rs["w_final"] ** 2))
            ess_all[pos] = 1.0 / float(np.sum(ra["w_final"] ** 2))
            eig0[pos] = rs["eig0"]
            w0_list[i] = w0; tests_run[i] = rs["tests_run"]
            traj_all[i] = ra["traj"]; traj_out[i] = ra["outs"]
    out = {"model": model, "P": P, "cands": cands, "post_stop": post_stop, "n_tests": n_tests}
    if collect:
        out.update(prior_p=prior_p, post_all=post_all, ESS=ESS, ess_stop=ess_stop, ess_all=ess_all,
                   maxw=maxw, eig0=eig0, w0_list=w0_list, tests_run=tests_run,
                   traj_all=traj_all, traj_out=traj_out)
    return out


def leave_one_out(ctx, model, P, collect=False):
    """Every chemical held out in turn, scored against the other N-1."""
    idx = np.arange(ctx.N)
    out = fold_fit(ctx, model, P, idx, lambda i: np.delete(idx, i), collect=collect)
    return out if collect else (out["post_stop"], out["n_tests"])


# ==================================================================================================
# Scoring and tuning
# ==================================================================================================
XENT_EPS = 1e-12        # log loss is unbounded, so a saturated prediction has to be clipped


def cross_entropy(post, z, eps=XENT_EPS):
    """Mean negative log predictive density in NATS. Unlike Brier this is unbounded, so it punishes a
    confident error far harder than a hesitant one, and prefers less confident settings."""
    p = np.clip(np.asarray(post, dtype=float), eps, 1.0 - eps)
    zz = np.asarray(z, dtype=float)
    return float(-np.mean(zz * np.log(p) + (1.0 - zz) * np.log1p(-p)))


OBJECTIVES = ("brier", "cross_entropy")


def grid_search(ctx, model, grids, base_P, verbose=True, objective="brier"):
    """Grid over the keys of `grids`, ranked by `objective` ASC then accuracy DESC.

    Brier is the project's criterion: ranking on accuracy alone rewards over-confident settings that a
    proper score penalises. BOTH scores are always computed and returned, so switching the ranking
    never hides what the other would have said."""
    check(model, base_P)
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
    best_P = replace(base_P, **{k: (int(best[k]) if k == "N_MIN" else float(best[k])) for k in keys})
    if verbose:
        print(f"[{model} / {base_P.PRIOR}] grid: {len(res)} settings, "
              f"{objective} asc / accuracy desc\n")
        print(res.head(8).round(4).to_string(index=False))
        print(f"\nbest: {best[keys].to_dict()}  ->  Brier {best.brier:.4f}, "
              f"cross-entropy {best.cross_entropy:.4f}, accuracy {best.accuracy:.3f}, "
              f"avg_tests {best.avg_tests:.2f}")
    return res, best_P


# ==================================================================================================
# The grids -- one per (model, prior) cell
# ==================================================================================================
# The chemical row is copied verbatim from the completed nested run (`nested_out/meta.json`), so the
# tuned settings this module finds are the ones those honest numbers were selected from. The uniform
# row is the same grid with the three prior axes removed: under PRIOR = "uniform" neither w^(0) nor
# kappa^(0) reads LAMBDA_F / LAMBDA_C / ALPHA at all, which `verify` asserts.
#
# Nested special cases, all deliberately INSIDE the grid so the search can fall back to them:
#   RHO1 = RHO2 = RHO3    is the `rho` model, inside the `rho_t` grid
#   LAMBDA_P = 0          uniform seed: flat at every state, so rho_{i,t} has no locality at all
#                         chemical seed: every state's kernel is the same, i.e. STATE-INDEPENDENT --
#                         the nested case that falsifies the sequential mechanism
#   ETA = 0               no inversion; a contradicted anchor is muted rather than reversed
#
# ETA = 1 is deliberately OUTSIDE. The statistic is anchor agreement, which reads y_{i,t}, so at
# eta = 1 the link is odd and the likelihood stops reading it -- see `g_eta`.
_PRIOR_AXES = {"LAMBDA_F": [2, 5, 10, 20], "LAMBDA_C": [1, 4, 8], "ALPHA": [0.1, 0.5]}
_RHO_AXIS   = [0.5, 1, 2, 4, 6, 8, 12]

GRIDS = {
    ("rho",    "uniform"):    {"RHO": _RHO_AXIS},
    ("rho",    "chem_prior"): {**_PRIOR_AXES, "RHO": _RHO_AXIS},
    ("rho_t",  "uniform"):    {"RHO1": _RHO_AXIS, "RHO2": _RHO_AXIS, "RHO3": _RHO_AXIS},
    ("rho_t",  "chem_prior"): {**_PRIOR_AXES,
                               "RHO1": _RHO_AXIS, "RHO2": _RHO_AXIS, "RHO3": _RHO_AXIS},
    ("rho_it", "uniform"):    {"LAMBDA_P": [0, 0.5, 2], "RHO0": [4, 8, 12, 24],
                               "ETA": [0, 0.5, 0.9]},
    ("rho_it", "chem_prior"): {**_PRIOR_AXES, "LAMBDA_P": [0, 0.5, 2], "RHO0": [4, 8, 12, 24],
                               "ETA": [0, 0.5, 0.9]},
}

# Free parameters per cell -- the ladder the optimism comparison is charged against.
N_FREE = {cell: len(g) for cell, g in GRIDS.items()}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ctx = load_context()
    print(f"N = {ctx.N}, toxic = {int(ctx.z_full.sum())}, non-toxic = {int((1-ctx.z_full).sum())}")
    for cell, g in GRIDS.items():
        n = 1
        for v in g.values():
            n *= len(v)
        print(f"  {str(cell):32}  {N_FREE[cell]} free parameters, {n:5d} settings")
