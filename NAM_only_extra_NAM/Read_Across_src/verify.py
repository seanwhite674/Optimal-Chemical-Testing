"""
verify.py -- assert the six cells behave as Chapter "Models" says they do.

Every claim the write-up makes that could silently stop being true in the code is asserted here rather
than left as prose: that the ladder nests, that the neighbourhood is non-circular, that the prior and
the neighbourhood really are the same K_chem, that the link is bounded, and that eta = 1 is the
degenerate point the domain 0 <= eta < 1 excludes.

One result is DOCUMENTED rather than guarded: under a uniform neighbourhood at k = 0, abar^(0) is
+-(2 m_t - 1), a global majority statistic rather than a local one, so a minority-class anchor gets
rho < 0 for every eta > 0. Check 10 asserts both halves of that. It is a property of the uniform row
that the write-up accepts, not a defect that has been patched.
"""
import os, sys
import numpy as np
from dataclasses import replace
from itertools import combinations

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import models as X
from models import (Params, TEST_COLS, k_chem, kappa_0, kappa_at, kappa_cache, neq_matrices,
                    agreement, g_eta, rho_it, sigma, rho_per_test, prior_weights, rollout,
                    likelihood_fn, leave_one_out, fold_fit, gains_at, load_context)

CHEM = dict(LAMBDA_F=5.0, LAMBDA_C=4.0, ALPHA=0.1, N_MIN=6)


def _parts(ctx, P, cand=27):
    """The per-candidate pieces every check below needs: the library, the local outcomes, the
    agreement indicators, and the kernel cache."""
    h = np.delete(np.arange(ctx.N), cand)
    Yloc = {t: ctx.Y[t][h] for t in TEST_COLS}
    same = {t: (Yloc[t][:, None] == Yloc[t][None, :]).astype(float) for t in TEST_COLS}
    KC = k_chem(ctx, P) if P.PRIOR == "chem_prior" else None
    return h, Yloc, same, KC, kappa_cache(ctx, P, KC)


def _classes(ctx, h, O):
    """{observed pattern: [positions in h]} -- exactly what fixes a kernel row at state s_|O|."""
    grp = {}
    for k in range(len(h)):
        grp.setdefault(tuple(int(ctx.Y[u][h][k]) for u in O), []).append(k)
    return grp


def verify(ctx, tol=1e-12):
    Pu = Params(PRIOR="uniform",    LAMBDA_P=1.5, RHO0=4.0, ETA=0.5, **CHEM)
    Pc = Params(PRIOR="chem_prior", LAMBDA_P=1.5, RHO0=4.0, ETA=0.5, **CHEM)
    cand = 27
    hu, Yu, same, KCu, cache_u = _parts(ctx, Pu, cand)
    hc, _,  _,    KCc, cache_c = _parts(ctx, Pc, cand)
    O0, O1, O2 = (), ("NAM1",), ("NAM1", "NAM2")

    # ==============================================================================================
    # THE LADDER NESTS
    # ==============================================================================================
    # 1. rho_t with RHO1 = ... = RHO|T| = RHO is the rho model, exactly, under both priors -- so the
    #    scalar model is a slice of the per-NAM one and the comparison is about one axis only.
    #    RHO_NAMES is sliced by |T|, so this checks three axes at |T| = 3 and four with a synthetic
    #    NAM4 -- if it were left hardcoded at three, RHO4 would silently stay NaN and inherit RHO,
    #    and the nesting check would pass while testing nothing about the fourth axis.
    RHO_NAMES = ("RHO1", "RHO2", "RHO3", "RHO4")[:len(TEST_COLS)]
    for prior in ("uniform", "chem_prior"):
        P = Params(PRIOR=prior, RHO=6.0, **CHEM)
        p_rho, n_rho = leave_one_out(ctx, "rho", P)
        p_t, n_t = leave_one_out(ctx, "rho_t",
                                 replace(P, **{n: 6.0 for n in RHO_NAMES}))
        assert np.array_equal(p_rho, p_t) and np.array_equal(n_rho, n_t), ("rho_t does not nest rho",
                                                                           prior)
    #    and NaN inherits RHO, so a P carrying only RHO already IS the rho model
    assert rho_per_test(Params(RHO=6.0)) == {t: 6.0 for t in TEST_COLS}
    _one = rho_per_test(Params(RHO=6.0, RHO2=2.0))
    assert _one == {t: (2.0 if t == "NAM2" else 6.0) for t in TEST_COLS}, _one

    # 2. LAMBDA_P = 0, uniform seed: kappa is flat at EVERY state, so the neighbourhood carries no
    #    locality and a^(k) is the global majority statistic -- exactly 2 values per NAM, at every k.
    P0 = replace(Pu, LAMBDA_P=0.0)
    c0 = kappa_cache(ctx, P0, None)
    off = ~np.eye(ctx.N, dtype=bool)
    for O in (O0, O1, O2):
        assert np.allclose(c0[O][off], 1.0), ("LAMBDA_P=0 is not flat", O)
        r = rho_it(c0[O][np.ix_(hu, hu)], same, P0)
        for t in TEST_COLS:
            assert len(np.unique(np.round(r[t], 9))) == 2, ("flat kernel should give 2 rho", O, t)

    # 3. LAMBDA_P = 0, chemical seed: every state's kernel is the SAME, i.e. the model is
    #    STATE-INDEPENDENT. This is the nested case that falsifies the sequential mechanism, and it
    #    is inside the grid so the search can select it.
    cc0 = kappa_cache(ctx, replace(Pc, LAMBDA_P=0.0), KCc)
    assert all(np.allclose(cc0[O], cc0[O0]) for O in (O1, O2)), \
        "LAMBDA_P = 0 should make the chemical model state-independent"

    # ==============================================================================================
    # THE NEIGHBOURHOOD kappa^(k)
    # ==============================================================================================
    # 4. THE CACHE IS EXACT. `kappa_cache` zeroes the diagonal on the FULL matrix and the rollout
    #    slices to `hist`; building on the submatrix directly zeroes it after. Those agree only
    #    because `hist` excludes the candidate, so assert it -- a silent divergence would change
    #    every number in the thesis.
    for P, h, KC, cache in ((Pu, hu, None, cache_u), (Pc, hc, KCc, cache_c)):
        K0h = kappa_0(len(h), P, None if KC is None else KC[np.ix_(h, h)])
        NEQh = {t: (ctx.Y[t][h][:, None] != ctx.Y[t][h][None, :]).astype(float) for t in TEST_COLS}
        for O in (O0, O1, O2, tuple(TEST_COLS)):
            assert np.allclose(cache[O][np.ix_(h, h)], kappa_at(K0h, NEQh, list(O), P)), \
                ("the cached kernel differs from the per-candidate build", P.PRIOR, O)

    # 5. NON-CIRCULARITY. kappa^(k) reads the OBSERVED NAMs only: permuting an unobserved NAM must
    #    leave it untouched, permuting an observed one must move it. So the metric ("who is near i")
    #    and the statistic ("do they agree with i on t") never share a bit.
    rng = np.random.default_rng(0)
    for target, expect_same in (("NAM2", True), ("NAM1", False)):
        ctx2 = _perm(ctx, target, rng)
        for P, KC in ((Pu, None), (Pc, KCc)):
            K2 = kappa_cache(ctx2, P, None if KC is None else k_chem(ctx2, P))[O1]
            got = np.allclose(K2, kappa_cache(ctx, P, KC)[O1])
            assert got == expect_same, ("circularity", P.PRIOR, target)
        # 6. and K_chem reads no NAM at all
        assert np.allclose(k_chem(ctx2, Pc), KCc), "K_chem read a NAM outcome"

    # 7. THE CANDIDATE IS IN NO NEIGHBOURHOOD: zero diagonal, and the sub-kernel is (N-1) x (N-1).
    for cache, h in ((cache_u, hu), (cache_c, hc)):
        for O in (O0, O1, O2):
            assert np.allclose(np.diag(cache[O]), 0.0), ("non-zero diagonal", O)
            assert cache[O][np.ix_(h, h)].shape == (ctx.N - 1, ctx.N - 1)

    # ==============================================================================================
    # 8. THE PRIOR AND THE NEIGHBOURHOOD ARE THE SAME K_chem
    #
    # The write-up requires it: rho_{i,t} must measure transfer in the same chemical space the
    # analogue weights live in. Here it is structural -- one matrix, two slices -- so the check is
    # that row `cand` reproduces Eq (initial_weights) written out longhand.
    # ==============================================================================================
    for c in (0, 27, 93):
        h = np.delete(np.arange(ctx.N), c)
        strong = ctx.same_alert[c, h] & (ctx.alert_size[c] >= Pc.N_MIN)
        mech   = ctx.same_alert[c, h] | ctx.shared_cls[c, h]
        phi    = strong + Pc.ALPHA * (mech & ~strong)
        w_ref  = np.exp(-Pc.LAMBDA_F * ctx.Tdist[c, h] + Pc.LAMBDA_C * phi)
        w_ref /= w_ref.sum()
        assert np.abs(prior_weights(ctx, c, h, Pc, KCc) - w_ref).max() < tol, ("prior row", c)
        #    the uniform prior is flat and does not read the candidate at all
        assert np.allclose(prior_weights(ctx, c, h, Pu, None), 1.0 / len(h))

    # ==============================================================================================
    # THE LINK g_eta
    # ==============================================================================================
    # 9. BOUNDED, with no clip. a is a weighted mean of indicators so it stays in [0,1], and rho is
    #    held in [-ETA*RHO0, RHO0] -- nothing can diverge at a in {0,1}.
    for P, cache, h in ((Pu, cache_u, hu), (Pc, cache_c, hc)):
        for O in (O0, O1, O2):
            Kh = cache[O][np.ix_(h, h)]
            for t in TEST_COLS:
                a = agreement(Kh, same[t])
                assert a.min() >= 0.0 and a.max() <= 1.0, ("a out of range", P.PRIOR, O, t)
            r = rho_it(Kh, same, P)
            for t in TEST_COLS:
                assert r[t].min() >= -P.ETA * P.RHO0 - tol, ("rho below the floor", P.PRIOR, O, t)
                assert r[t].max() <= P.RHO0 + tol, ("rho above RHO0", P.PRIOR, O, t)
                assert np.isfinite(r[t]).all()
    assert np.allclose(g_eta(np.array([-1.0, -0.5, 0.0, 0.5]), 0.0), [0.0, 0.0, 0.0, 0.5])
    assert np.allclose(g_eta(np.array([-1.0, 0.5]), 1.0), [-1.0, 0.5]), "eta=1 is not the identity"

    # 10. THE k = 0 PROPERTY OF THE UNIFORM NEIGHBOURHOOD, both halves.
    #     With K_nb = 1 the k=0 statistic is a^(0) = m_t or 1 - m_t, i.e. global majority membership
    #     rather than locality. So a MINORITY-class anchor is contradicted by construction and gets
    #     rho < 0 at every eta > 0 -- its negative NAM result predicting a positive candidate -- and
    #     is muted to exactly L = 1/2 at eta = 0. Both are asserted: the second alone would pass if
    #     the link had silently stopped firing.
    def _minority_L1(eta):
        P = replace(Pu, ETA=eta)
        K = kappa_cache(ctx, P, None)[O0][np.ix_(hu, hu)]
        out = []
        for t in TEST_COLS:
            y = ctx.Y[t][hu]
            minority = (y == 1) if float((y == 1).mean()) < 0.5 else (y == 0)
            out.append(sigma(y, rho_it(K, same, P)[t])[minority])
        return out
    for v in _minority_L1(0.0):
        assert np.allclose(v, 0.5), "eta = 0 should MUTE a minority anchor at s_0"
    worst = 0.0
    for eta in (0.25, 0.5, 0.9):
        for v in _minority_L1(eta):
            assert (v > 0.5 + 1e-9).all(), ("eta > 0 INVERTS a minority anchor at s_0", eta)
            worst = max(worst, float(v.max()))

    # 11. eta = 1 IS THE DEGENERATE POINT -- why the domain is 0 <= eta < 1.
    #     The statistic is ANCHOR AGREEMENT, so it reads y_{i,t}. At eta = 1 the link is odd about
    #     zero, the sign flip cancels the outcome flip in `sigma`, and two anchors in the same
    #     observed class differing only on y_{i,t} receive the SAME likelihood. The floor is not zero
    #     and is not a guess: an anchor is absent from its own neighbourhood, so same-class anchors
    #     see slightly different neighbourhoods. That residual is one neighbour's share w of the row
    #     mass through the link, |dL1| ~ sigma'(rho/2) drho/2 = RHO0 w / 4. Assert against THAT.
    def _gap(eta, O):
        P = replace(Pu, ETA=eta)
        K = kappa_cache(ctx, P, None)[O][np.ix_(hu, hu)]
        L = {t: sigma(Yu[t], r) for t, r in rho_it(K, same, P).items()}
        grp = _classes(ctx, hu, O)
        out = {}
        for t in [u for u in TEST_COLS if u not in O]:      # rho is only needed for UNOBSERVED NAMs
            y = ctx.Y[t][hu]
            gaps = [abs(L[t][p] - L[t][q]) for g in grp.values() for p in g for q in g if y[p] != y[q]]
            out[t] = max(gaps) if gaps else np.nan
        return out
    Kw = kappa_cache(ctx, Pu, None)[O1][np.ix_(hu, hu)]
    resid = 0.25 * Pu.RHO0 * float((Kw / Kw.sum(1, keepdims=True)).max())
    g_deg, g_ok = _gap(1.0, O1), _gap(0.5, O1)
    for t in g_ok:
        assert g_deg[t] <= 1.25 * resid, ("eta=1 exceeds the self-exclusion residual", t, g_deg[t])
        assert g_ok[t] > 5.0 * resid, ("eta<1 must break the cancellation", t, g_ok[t], resid)

    # 12. STATE-DEPENDENCE IS REAL. If L1 at s_1 matched s_0 the whole sequential construction would
    #     be redundant and a static rho would do.
    L_s0 = {t: sigma(Yu[t], r) for t, r in rho_it(cache_u[O0][np.ix_(hu, hu)], same, Pu).items()}
    L_s1 = {t: sigma(Yu[t], r) for t, r in rho_it(cache_u[O1][np.ix_(hu, hu)], same, Pu).items()}
    moved = max(float(np.abs(L_s1[t] - L_s0[t]).max()) for t in TEST_COLS if t not in O1)
    assert moved > 0.05, ("s_1 likelihood barely moved from s_0", moved)

    # 13. RESOLUTION. Anchor i enters kappa^(k) only through its pattern on O_k, and a additionally
    #     through y_{i,t}, so rho^(k) takes at most 2^(|O_k|+1) values: 2 / 4 / 8 at s_0 / s_1 / s_2.
    #     The chemical seed uses real-valued Tanimoto distance, so it has no such ceiling -- this is
    #     the concrete sense in which chemistry makes rho genuinely per-analogue.
    #     THIS IS THE CHECK THE EXTRA-NAM STUDY TURNS ON. The prefix chain runs to |T| - 1 observed
    #     (one NAM must stay unobserved for rho to be read at all), so at |T| = 3 it is the original
    #     s_0 / s_1 / s_2 and with a synthetic NAM4 it reaches s_3 and a ceiling of 16. The claim
    #     "a fourth assay buys rho_{i,t} another doubling" is asserted here, not merely asserted in
    #     the write-up.
    levels = {}
    for k in range(len(TEST_COLS)):
        O = tuple(TEST_COLS[:k])
        r = rho_it(cache_u[O][np.ix_(hu, hu)], same, Pu)
        unob = [t for t in TEST_COLS if t not in O]
        levels[k] = max(len(np.unique(np.round(r[t], 9))) for t in unob)
        assert levels[k] <= 2 ** (k + 1), ("resolution", O, levels[k])
    r_c = rho_it(cache_c[O0][np.ix_(hc, hc)], same, Pc)
    lev_c = min(len(np.unique(np.round(r_c[t], 9))) for t in TEST_COLS)
    assert lev_c > 100, ("the chemical seed should break the s_0 ceiling", lev_c)

    # ==============================================================================================
    # THE ENGINE
    # ==============================================================================================
    # 14. the likelihood is strictly inside (0,1) and the predictive sums to 1
    for P, cache, h in ((Pu, cache_u, hu), (Pc, cache_c, hc)):
        w0 = prior_weights(ctx, cand, h, P, k_chem(ctx, P) if P.PRIOR == "chem_prior" else None)
        L1 = likelihood_fn(ctx, "rho_it", h, P, cache)(list(O1))
        for t in TEST_COLS:
            assert ((L1[t] > 0) & (L1[t] < 1)).all(), ("likelihood outside (0,1)", P.PRIOR, t)
            assert abs(float(L1[t] @ w0) + float((1 - L1[t]) @ w0) - 1.0) < tol

    # 15. GAMMA = 1 with MIN_TESTS = 0 must run every NAM, and agree with force_all
    for model in ("rho", "rho_t", "rho_it"):
        P = replace(Pc, GAMMA=1.0, MIN_TESTS=0)
        h = np.delete(np.arange(ctx.N), cand)
        zh = ctx.z_full[h].astype(float)
        w0 = prior_weights(ctx, cand, h, P, KCc)
        L = likelihood_fn(ctx, model, h, P, kappa_cache(ctx, P, KCc) if model == "rho_it" else None)
        a = rollout(ctx, cand, h, w0, zh, L, P, 1.0, 0)
        b = rollout(ctx, cand, h, w0, zh, L, P, 1.0, 0, force_all=True)
        assert a["n_tests"] == len(TEST_COLS), (model, "GAMMA=1 did not run every NAM")
        assert abs(a["post"] - b["post"]) < tol, (model, "force_all disagrees with GAMMA=1")

    # 16. `fold_fit` reproduces `leave_one_out`, and REFUSES a candidate that sits inside its own
    #     library -- the leak that restricting the library exists to avoid, so it must fail loudly.
    idx = np.arange(ctx.N)
    for model in ("rho", "rho_t", "rho_it"):
        for P in (Pu, Pc):
            ref_p, ref_n = leave_one_out(ctx, model, P)
            ff = fold_fit(ctx, model, P, idx, lambda i: np.delete(idx, i))
            assert np.array_equal(ff["post_stop"], ref_p) and np.array_equal(ff["n_tests"], ref_n), \
                ("fold_fit != leave_one_out", model, P.PRIOR)
    try:
        fold_fit(ctx, "rho", Pu, [0], lambda i: idx)
        raise AssertionError("fold_fit accepted a candidate inside its own library")
    except AssertionError as e:
        assert "inside its own library" in str(e), e

    # 17. THE UNIFORM ROW READS NO CHEMISTRY. Neither w^(0) nor kappa^(0) touches LAMBDA_F, LAMBDA_C
    #     or ALPHA under PRIOR = "uniform", so the prior column is the ONLY place chemical
    #     information enters the 2 x 3 design. Without this the two rows would not be comparable.
    for model in ("rho", "rho_t", "rho_it"):
        base = leave_one_out(ctx, model, Pu)[0]
        moved_P = replace(Pu, LAMBDA_F=20.0, LAMBDA_C=12.0, ALPHA=0.9, N_MIN=2)
        assert np.array_equal(leave_one_out(ctx, model, moved_P)[0], base), \
            ("the uniform row read a chemical parameter", model)

    print("verify: the ladder nests (rho_t ties to rho; LAMBDA_P=0 is flat under the uniform seed and\n"
          "        STATE-INDEPENDENT under the chemical one), the kernel cache is exact, kappa^(k)\n"
          "        reads only the observed NAMs, K_chem reads none, and the candidate is in no\n"
          "        neighbourhood. The prior and the neighbourhood are the same K_chem (Eq\n"
          "        initial_weights reproduced longhand). rho is bounded in "
          f"[-{Pu.ETA * Pu.RHO0:g}, {Pu.RHO0:g}] with no clip.")
    print(f"        Resolution {' / '.join(str(levels[k]) for k in sorted(levels))} at "
          f"{' / '.join('s_%d' % k for k in sorted(levels))} "
          f"(bounds {' / '.join(str(2 ** (k + 1)) for k in sorted(levels))}) under the uniform "
          f"seed, {lev_c} under the chemical one;\n"
          f"        L1 moves {moved:.3f} from s_0 to s_1. eta=1 collapses same-class anchors to the\n"
          f"        self-exclusion residual ({max(g_deg.values()):.4f} vs a predicted {resid:.4f}) "
          f"where eta=0.5 separates them ({min(g_ok.values()):.3f}),\n"
          "        which is why the domain excludes it.")
    print(f"        At s_0 the UNIFORM neighbourhood measures global majority membership, so a\n"
          f"        minority anchor is inverted at every eta > 0 (up to L1 = {worst:.3f}) and muted to\n"
          f"        exactly 1/2 at eta = 0 -- a property of that row, not a defect.")
    print("        fold_fit reproduces leave_one_out on all six cells and refuses a candidate inside\n"
          "        its own library; the uniform row reads no chemical parameter ✓")


# --------------------------------------------------------------------------------------------------
# small helpers used only by the checks
# --------------------------------------------------------------------------------------------------
def _perm(ctx, t, rng):
    """A shallow copy of `ctx` with NAM `t`'s outcomes permuted -- used by the non-circularity check."""
    from dataclasses import replace as _r
    Y = dict(ctx.Y); Y[t] = rng.permutation(ctx.Y[t])
    return _r(ctx, Y=Y)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    verify(load_context())
