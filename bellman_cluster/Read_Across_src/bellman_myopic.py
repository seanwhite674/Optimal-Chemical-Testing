"""
bellman_myopic.py -- the ONE-STEP lookahead policy, as the like-for-like comparator to `bellman.py`.

Comparing the full DP against `models.rollout` changes three things at once: greedy prices an assay
implicitly through a belief-dependent KL threshold (GAMMA) where the DP prices it explicitly in Brier
units (c), and greedy maximises expected-KL information gain about toxicity rather than expected Brier.
A difference between them is therefore "lookahead + a different objective + a different stopping rule",
and there is no way to attribute it.

This module removes all of that. Same reward, same cost, same likelihoods, the SAME TREE, the same
stopping rule and the same tie-break as `bellman.py`. The only difference is whether an acquisition's
value accounts for decisions beyond the next observation:

    Q_M(s,a) = -c + sum_y P(Y_a* = y | s) R_stop(s_{a,y})          <- stop right after the next result
    Q_B(s,a) = -c + sum_y P(Y_a* = y | s) V_B(s_{a,y})             <- may acquire further NAMs

    V_M(s)   = max{ R_stop(s),  max_a Q_M(s,a) }

RECEDING, NOT "ONE ASSAY THEN STOP". The policy is re-solved at every realised state, so
NAM2 -> NAM1 -> NAM3 -> Stop is a perfectly legitimate myopic trajectory: having observed NAM2, the
one-step value of NAM1 is recomputed at the NEW belief and may well clear the cost. What the policy
cannot do is choose an assay BECAUSE a later one will become worthwhile.

WHERE THE TWO POLICIES CAN DIFFER. With one NAM left, the children are leaves and
V_B(leaf) = R_stop(leaf), so Q_B and Q_M are identically equal. Writing k for the number of NAMs
already observed, on a three-NAM panel with MIN_TESTS = 1:

    k = 0    which first NAM to acquire  (Stop is withheld, so nothing else is in play)
    k = 1    whether to stop, and if continuing, which second NAM to acquire
    k = 2    IDENTICAL POLICIES -- one NAM left, its children are leaves
    k = 3    terminal

So the horizon over which lookahead can pay is two decisions deep, and the effect is bounded by that
before any data is seen. `verify` asserts the k = 2 identity rather than leaving it as an argument.

TWO MORE PROPERTIES WORTH KNOWING, both asserted below:

    Q_M <= Q_B pointwise, because V_B >= R_stop everywhere, with the Stop entries exactly equal.
    At c = 0, Q_M(s,a) - R_stop(s) = Var(p') >= 0 -- the same concavity-plus-martingale argument that
    makes free assays weakly dominant for the full DP. It therefore inherits the same saturated-
    posterior rounding failure, and REUSES `bellman.TIE_TOL` rather than re-deriving a tolerance.

`V_myopic` IS NOT A VALUE FUNCTION. It is the max of the one-step action values at that node. It does
not satisfy a Bellman recursion and it is NOT the expected return of following the myopic policy from
that state -- that would need a separate policy-evaluation pass, which is deliberately not implemented
here. Read it as "the best one-step score available at s", nothing more.
"""
import os, sys
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from data import Context, load_context, TEST_COLS
from models import (Params, check, k_chem, prior_weights, kappa_cache, likelihood_fn, obs_key,
                    gains_at, rollout, cross_entropy, stopping_threshold)
from bellman import SUBSETS, TIE_TOL, build, all_nodes, ltab, stop_reward, entropy_reward


# ==================================================================================================
# The one-step backup
# ==================================================================================================
def backup_myopic(node, c, min_tests=1, tie_tol=TIE_TOL, reward_fn=None, cost_fn=None):
    """Q_M(s,a) = -c + sum_y P(y|s,a) R_stop(s_{a,y}), then V_M(s) = max over actions.

    WHY THIS RECURSES AT ALL. The action values need nothing from the children beyond their `p`, so
    the arithmetic here is purely local -- there is no backward induction to do. The recursion exists
    only to assign `best_myopic` at EVERY node, because the policy is receding: after each realised
    outcome the walker arrives at a child and needs that child's own one-step decision waiting for it.
    Descendant values are computed and then deliberately NOT used by the parent; using them is exactly
    what would turn this back into the full DP.

    `reward_fn`/`cost_fn` swap R_stop and the cost for an alternative formulation, exactly as in
    `bellman.backup` -- `None` (the default) reproduces plain `stop_reward` (this module never grew
    `bellman.py`'s `eps` hinge, so its default reward has always been the ONE-argument call) and the
    flat scalar `c`.

    Writes `V_myopic` / `best_myopic` / `action_vals_myopic` and leaves `bellman.backup`'s `V` /
    `best` / `action_vals` untouched, so both policies can be backed up on one tree and compared
    node by node.

    The tie-break is `bellman.backup`'s, unchanged and for the same reason: at c = 0 an informative
    assay cannot hurt a proper score in expectation, so Q_M >= R_stop mathematically -- but under a
    saturated posterior the rounding error in R_stop exceeds the true gap and the comparison inverts.
    See `bellman.TIE_TOL` for the measured magnitudes."""
    rfn = reward_fn if reward_fn is not None else stop_reward
    cfn = cost_fn if cost_fn is not None else (lambda p: c)
    # give every descendant its own one-step decision; their values are NOT read below
    for outs in node["children"].values():
        for info in outs.values():
            backup_myopic(info["node"], c, min_tests, tie_tol, reward_fn, cost_fn)

    action_vals = {}
    for a, outs in node["children"].items():
        ev = 0.0
        for y, info in outs.items():
            # THE one line that differs from the full backup: the child's immediate stopping reward,
            # not the child's optimal value.
            ev += info["P"] * rfn(info["node"]["p"])
        action_vals[a] = -cfn(node["p"]) + ev
    if node["depth"] >= min_tests:
        action_vals["Stop"] = rfn(node["p"])

    vmax = max(action_vals.values())
    if not node["children"]:
        best = "Stop"
    else:
        # Among TESTS, the exact argmax, first-wins in TEST_COLS order -- the tolerance must not
        # reorder tests against each other, only decide Stop against testing.
        best = max(node["children"], key=action_vals.get)
        if action_vals[best] < vmax - tie_tol:
            best = "Stop"
    node["V_myopic"] = vmax
    node["best_myopic"] = best
    node["action_vals_myopic"] = action_vals
    return node["V_myopic"]


def policy_walk_myopic(ctx, cand, root, c, min_tests, tie_tol=TIE_TOL, reward_fn=None, cost_fn=None):
    """Back the tree up myopically, then follow `best_myopic` against the candidate's REAL assay
    results. An assay's outcome is revealed only once the policy has chosen to acquire it.

    Same return dict as `bellman.policy_walk`, so the two policies are interchangeable downstream."""
    backup_myopic(root, c, min_tests, tie_tol, reward_fn, cost_fn)
    node = root
    observed, outs, tests_run = [], [], {}
    traj = [node["p"]]
    while node["best_myopic"] != "Stop":
        a = node["best_myopic"]
        v = int(ctx.Y[a][cand])
        node = node["children"][a][v]["node"]
        observed.append(a); outs.append(v); tests_run[a] = v
        traj.append(node["p"])                                 # Eq (posterior_toxicity)
    return {"post": node["p"], "n_tests": len(observed), "w_final": node["w"],
            "observed": observed, "tests_run": tests_run, "outs": outs, "traj": traj,
            "node": node}


def myopic_rollout(ctx, cand, hist, w0, z_hist, L, P, c, min_tests=None, reward_fn=None,
                   cost_fn=None):
    """One candidate, start to finish. Mirrors `bellman.bellman_rollout`, including returning the
    built tree so a second backup at another cost -- or under the other policy -- is free."""
    root = build(w0, list(TEST_COLS), [], ltab(L), z_hist)
    out = policy_walk_myopic(ctx, cand, root, c, P.MIN_TESTS if min_tests is None else min_tests,
                             reward_fn=reward_fn, cost_fn=cost_fn)
    out["eig0"] = max(gains_at(w0, z_hist, list(TEST_COLS), L([]))[0].values())
    out["root"] = root
    return out


# ==================================================================================================
# Folds and scoring -- the same contract as models.fold_fit and bellman.fold_fit
# ==================================================================================================
def fold_fit(ctx, model, P, cands, hist_of, c, collect=False, reward_fn=None, cost_fn=None):
    """Roll out `model` under the MYOPIC policy for each candidate, using `hist_of(c)` as its library.

    Signature, return keys and library discipline are `bellman.fold_fit`'s, so a driver can swap the
    two policies without changing shape. The tree is discarded once walked."""
    check(model, P)
    cands = np.asarray(cands)
    n = len(cands)
    KC     = k_chem(ctx, P) if P.PRIOR == "chem_prior" else None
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
        L  = likelihood_fn(ctx, model, h, P, KCACHE)
        rs = myopic_rollout(ctx, i, h, w0, z_hist, L, P, c, reward_fn=reward_fn, cost_fn=cost_fn)
        post_stop[pos] = rs["post"]; n_tests[pos] = rs["n_tests"]
        if collect:
            # c = 0 and no MIN_TESTS floor runs every NAM under this policy too: Q_M - R_stop is the
            # variance of the one-step posterior, which is non-negative, so testing weakly dominates.
            ra = policy_walk_myopic(ctx, i, rs["root"], 0.0, 0)
            if ra["n_tests"] < len(TEST_COLS):
                nd = ra["node"]
                gap = (max(nd["action_vals_myopic"][a] for a in nd["children"])
                       - nd["action_vals_myopic"]["Stop"])
                raise AssertionError(
                    f"c = 0 stopped early for candidate {i} at depth {nd['depth']} "
                    f"(observed {nd['observed']}, p = {nd['p']:.9f}); best remaining test scores "
                    f"{gap:+.3e} against Stop. Past TIE_TOL = {TIE_TOL:g} that is not a numerical "
                    f"tie, so backup_myopic or policy_walk_myopic is wrong.")
            prior_p[pos] = float(w0 @ z_hist); post_all[pos] = ra["post"]
            ESS[pos] = 1.0 / float(np.sum(w0 ** 2)); maxw[pos] = float(w0.max())
            ess_stop[pos] = 1.0 / float(np.sum(rs["w_final"] ** 2))
            ess_all[pos] = 1.0 / float(np.sum(ra["w_final"] ** 2))
            eig0[pos] = rs["eig0"]
            w0_list[i] = w0; tests_run[i] = rs["tests_run"]
            traj_all[i] = ra["traj"]; traj_out[i] = ra["outs"]
    out = {"model": model, "P": P, "c": c, "policy": "myopic", "cands": cands,
           "post_stop": post_stop, "n_tests": n_tests}
    if collect:
        out.update(prior_p=prior_p, post_all=post_all, ESS=ESS, ess_stop=ess_stop, ess_all=ess_all,
                   maxw=maxw, eig0=eig0, w0_list=w0_list, tests_run=tests_run,
                   traj_all=traj_all, traj_out=traj_out)
    return out


def leave_one_out(ctx, model, P, c, collect=False, reward_fn=None, cost_fn=None):
    """Every chemical held out in turn, scored against the other N-1."""
    idx = np.arange(ctx.N)
    out = fold_fit(ctx, model, P, idx, lambda i: np.delete(idx, i), c, collect=collect,
                   reward_fn=reward_fn, cost_fn=cost_fn)
    return out if collect else (out["post_stop"], out["n_tests"])


def score(ctx, model, P, c, reward_fn=None, cost_fn=None):
    """Leave-one-out Brier, cross-entropy, accuracy, mean NAMs run, and the confusion counts. Same
    columns as `bellman.score` and `tuned.score`, so the policies tabulate side by side."""
    post, nt = leave_one_out(ctx, model, P, c, reward_fn=reward_fn, cost_fn=cost_fn)
    z = ctx.z_full
    pred = (post >= P.THETA).astype(int)
    return {"brier": float(np.mean((post - z) ** 2)), "xent": cross_entropy(post, z),
            "accuracy": float(np.mean(pred == z)), "avg_tests": float(nt.mean()),
            "FP": int(((pred == 1) & (z == 0)).sum()), "FN": int(((pred == 0) & (z == 1)).sum())}


# ==================================================================================================
# Verification
# ==================================================================================================
import bellman as B                                    # for the side-by-side checks below

CHEM   = dict(LAMBDA_F=5.0, LAMBDA_C=8.0, ALPHA=0.1, N_MIN=6)
PEAKED = dict(LAMBDA_F=20.0, LAMBDA_C=4.0, ALPHA=0.5, N_MIN=6)
CAND_TIE = 97          # the candidate whose saturated posterior exposed the c = 0 rounding tie
C_REF = 0.003


def _parts(ctx, model, P, cand):
    """The per-candidate pieces every check needs, built exactly as `fold_fit` builds them."""
    h = np.delete(np.arange(ctx.N), cand)
    KC = k_chem(ctx, P) if P.PRIOR == "chem_prior" else None
    KCACHE = kappa_cache(ctx, P, KC) if model == "rho_it" else None
    z_hist = ctx.z_full[h].astype(float)
    w0 = prior_weights(ctx, cand, h, P, KC)
    L = likelihood_fn(ctx, model, h, P, KCACHE)
    return h, z_hist, w0, L


def verify(ctx, tol=1e-12):
    """Assert the one-step policy is the write-up's, and that it differs from the full DP in exactly
    the one place it is supposed to."""
    cells = [(m, prior) for m in ("rho", "rho_t", "rho_it") for prior in ("uniform", "chem_prior")]

    def params(model, prior, spec=CHEM):
        P = Params(PRIOR=prior, RHO=6.0, LAMBDA_P=0.5, RHO0=12.0, ETA=0.9, **spec)
        return P if model != "rho_t" else Params(PRIOR=prior, RHO1=4.0, RHO2=6.0, RHO3=8.0,
                                                 LAMBDA_P=0.5, RHO0=12.0, ETA=0.9, **spec)

    cand = 27
    LAST = len(TEST_COLS) - 1        # k = 2: one NAM remaining

    # ==============================================================================================
    # THE ONE-STEP VALUES ARE THE WRITE-UP'S
    # ==============================================================================================
    # 1. Q_M(s,a) = -c + sum_y P(y) R_stop(s_{a,y}), recomputed independently from the tree, and the
    #    Stop entry is the immediate stopping reward. Checked at every node of every cell.
    for model, prior in cells:
        P = params(model, prior)
        h, z_hist, w0, L = _parts(ctx, model, P, cand)
        root = build(w0, list(TEST_COLS), [], ltab(L), z_hist)
        backup_myopic(root, C_REF, P.MIN_TESTS)
        for n in all_nodes(root):
            av = n["action_vals_myopic"]
            for a, outs in n["children"].items():
                q = -C_REF + sum(o["P"] * stop_reward(o["node"]["p"]) for o in outs.values())
                assert abs(av[a] - q) < tol, (model, prior, a, "Q_M is not the one-step formula")
            if "Stop" in av:
                assert av["Stop"] == stop_reward(n["p"])
            assert n["V_myopic"] == max(av.values())

    # ==============================================================================================
    # IT DIFFERS FROM THE FULL DP IN EXACTLY ONE PLACE
    # ==============================================================================================
    # 2. At k = 2 the child of any action is a LEAF, and V_B(leaf) = R_stop(leaf), so Q_B and Q_M are
    #    identically equal and the two policies must agree exactly. This is the structural bound on
    #    how much lookahead can possibly buy on a three-NAM panel: only k = 0 and k = 1 are in play.
    # 3. Q_M <= Q_B everywhere, since V_B >= R_stop, with the Stop entries exactly equal.
    disagree = {0: 0, 1: 0, 2: 0}
    for model, prior in cells:
        P = params(model, prior)
        h, z_hist, w0, L = _parts(ctx, model, P, cand)
        root = build(w0, list(TEST_COLS), [], ltab(L), z_hist)
        B.backup(root, C_REF, P.MIN_TESTS)                 # writes V / best / action_vals
        backup_myopic(root, C_REF, P.MIN_TESTS)            # writes the *_myopic trio
        for n in all_nodes(root):
            if not n["children"]:
                continue
            am, ab = n["action_vals_myopic"], n["action_vals"]
            for a in n["children"]:
                assert am[a] <= ab[a] + tol, (model, prior, n["depth"], a, "Q_M exceeded Q_B")
            if "Stop" in ab:
                assert am["Stop"] == ab["Stop"], (model, prior, "Stop rewards differ")
            if n["depth"] == LAST:
                assert am == ab, (model, prior, "k = 2 action values differ from the full DP")
                assert n["best_myopic"] == n["best"], (model, prior, "k = 2 policies differ")
            elif n["best_myopic"] != n["best"]:
                disagree[n["depth"]] += 1

    # ==============================================================================================
    # THE POLICY
    # ==============================================================================================
    # 4 + 5. c = 0 runs every NAM (Q_M - R_stop is the variance of the one-step posterior, so free
    #    assays weakly dominate here too), and the final belief is then checked against
    #    models.rollout(force_all=True). Run at the PEAKED prior as well as CHEM: that is the
    #    saturated regime where the c = 0 rounding tie lives, and it is why TIE_TOL is inherited.
    #
    #    WHAT IS ASSERTED, PRECISELY. For rho and rho_t the belief is order-free, so the two must agree
    #    EXACTLY whatever order each policy ran the NAMs in. For rho_{i,t} the belief is path-dependent,
    #    so they must agree exactly WHEN THE ORDERS COINCIDE and are free to differ otherwise. Asserting
    #    that rho_{i,t} always disagrees would be wrong: whether the myopic policy happens to pick the
    #    greedy order is a fact about the two policies, not about path dependence -- and it does pick it
    #    for some cells. Path dependence itself is asserted in `bellman.verify` check 3, where it
    #    belongs, because it is a property of the MODEL and not of any policy.
    pathdep = 0.0
    for spec, cc in ((CHEM, cand), (PEAKED, CAND_TIE)):
        for model, prior in cells:
            P = params(model, prior, spec)
            h, z_hist, w0, L = _parts(ctx, model, P, cc)
            rm = myopic_rollout(ctx, cc, h, w0, z_hist, L, P, 0.0, min_tests=0)
            rg = rollout(ctx, cc, h, w0, z_hist, L, P, 1.0, 0, force_all=True)
            assert rm["n_tests"] == len(TEST_COLS), (model, prior, spec["LAMBDA_F"], cc,
                                                     "c = 0 did not run every NAM")
            assert sorted(rm["observed"]) == sorted(rg["observed"])
            d = abs(rm["post"] - rg["post"])
            if model == "rho_it" and rm["observed"] != rg["observed"]:
                pathdep = max(pathdep, d)          # different order on a path-dependent model
            else:
                assert d < tol, (model, prior, spec["LAMBDA_F"],
                                 f"order-free agreement broken by {d:.2e}")

    # 6. The tie-break does not reach c > 0: identical actions with the tolerance and without it.
    margin = np.inf
    for model, prior in cells:
        P = params(model, prior)
        for cc in (cand, CAND_TIE):
            h, z_hist, w0, L = _parts(ctx, model, P, cc)
            T = ltab(L)
            r0 = build(w0, list(TEST_COLS), [], T, z_hist)
            r1 = build(w0, list(TEST_COLS), [], T, z_hist)
            w_tol = policy_walk_myopic(ctx, cc, r0, C_REF, P.MIN_TESTS, tie_tol=TIE_TOL)
            w_raw = policy_walk_myopic(ctx, cc, r1, C_REF, P.MIN_TESTS, tie_tol=0.0)
            assert w_tol["observed"] == w_raw["observed"], (model, prior, cc, "tie-break moved c > 0")
            assert w_tol["post"] == w_raw["post"], (model, prior, cc, "tie-break moved the posterior")
            for n0 in all_nodes(r0):
                av = n0["action_vals_myopic"]
                if "Stop" in av and n0["children"]:
                    margin = min(margin, min(abs(av[a] - av["Stop"]) for a in n0["children"]))
    assert margin > 1e3 * TIE_TOL, f"c > 0 margin {margin:.2e} is close to TIE_TOL {TIE_TOL:g}"

    # ==============================================================================================
    # THE REDUCTION TO GREEDY
    # ==============================================================================================
    # 8. One-step-truncating the entropy-reward / gamma-cost recursion -- this module's own structural
    #    truncation, V(s_{k+1}) = R_stop_entropy(s_{k+1}) -- must reproduce `models.rollout`'s KL
    #    stopping rule EXACTLY: same accept/stop decision AND, when it continues, the same best
    #    action, at every node of every cell. Not an empirical similarity: `bellman.verify` check 14
    #    already proves H(s_k) - E[H(s_{k+1})] == gains_at's g[t] pointwise, so this compares that
    #    SAME quantity against the SAME threshold via two independently-coded paths -- this tree
    #    recursion's action_vals_myopic vs. gains_at's g[t] compared to stopping_threshold directly.
    for model, prior in cells:
        P = params(model, prior)
        h, z_hist, w0, L = _parts(ctx, model, P, cand)
        T = ltab(L)
        root = build(w0, list(TEST_COLS), [], T, z_hist)
        cost_fn = lambda p, P=P: stopping_threshold(p, P.GAMMA, P.THETA)
        backup_myopic(root, 0.0, P.MIN_TESTS, reward_fn=entropy_reward, cost_fn=cost_fn)
        for n in all_nodes(root):
            if not n["children"]:
                continue
            myopic_continues = n["best_myopic"] != "Stop"
            if n["depth"] < P.MIN_TESTS:
                assert myopic_continues, (model, prior, n["depth"], "Stop chosen below MIN_TESTS")
                continue
            g, p_k = gains_at(n["w"], z_hist, list(n["children"]), T[obs_key(n["observed"])])
            assert abs(p_k - n["p"]) < tol, (model, prior, n["depth"], "gains_at read a different p_k")
            best_greedy = max(n["children"], key=lambda t: g[t])
            thresh = stopping_threshold(p_k, P.GAMMA, P.THETA)
            greedy_continues = g[best_greedy] >= thresh     # models.rollout's own `not (g[best]<thr)`
            assert greedy_continues == myopic_continues, (model, prior, n["depth"],
                                                          "accept/stop disagree with greedy")
            if myopic_continues:
                assert n["best_myopic"] == best_greedy, (model, prior, n["depth"],
                                                         "best action disagrees with greedy")

    # 9. REPORTED, NOT ASSERTED. If the two policies happen to agree on every state of this panel that
    #    is a finding about the panel, not a failure -- an assert here would be simply wrong.
    print(f"bellman_myopic.verify: all checks pass (N = {ctx.N}, {len(cells)} cells, tol = {tol:g}, "
          f"smallest c > 0 action margin = {margin:.2e})")
    print(f"  myopic vs full DP over {len(cells)} cells at candidate {cand}: "
          f"{disagree[0]} disagreements at k=0, {disagree[1]} at k=1, "
          f"{disagree[2]} at k=2 (must be 0)")
    print(f"  rho_it, c = 0, myopic order != greedy order: max |dpost| = {pathdep:.3e} "
          f"(0 means the orders coincided in every cell tested)")
    print(f"  entropy-reward / gamma-cost one-step truncation reduces EXACTLY to models.rollout's "
          f"own KL stopping rule: verified over {len(cells)} cells, every node")
    return True


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ctx = load_context()
    verify(ctx)
    P = Params(PRIOR="chem_prior", LAMBDA_F=5.0, LAMBDA_C=8.0, ALPHA=0.1,
               LAMBDA_P=0.5, RHO0=12.0, ETA=0.9)
    s = score(ctx, "rho_it", P, C_REF)
    print(f"rho_it / chem_prior at c = {C_REF} (myopic): " +
          "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in s.items()))
    sb = B.score(ctx, "rho_it", P, C_REF)
    print(f"rho_it / chem_prior at c = {C_REF} (full DP): " +
          "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in sb.items()))
