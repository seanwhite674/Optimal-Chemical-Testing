"""
bellman.py -- the non-myopic policy, and nothing else.

`models.rollout` chooses NAMs GREEDILY: argmax_t IG_t, stopped by the KL rule. Under rho_{i,t} that is
doubly myopic -- `gains_at` prices a NAM using L^(k) at the CURRENT state, but observing that NAM
sharpens kappa^(k) and therefore moves L^(k+1) for the NAMs that remain. Greedy cannot see the
follow-on value of a test.

This module replaces the rule with full backward induction over the belief tree and leaves the MODEL
untouched: every prior, kernel and likelihood is imported from `models`, so a difference in results is
attributable to the policy alone. `verify` asserts that, by walking the tree along the sequence
`models.rollout` actually took and requiring the beliefs to agree to machine precision.

    STATE       s_k = (w^(k), O_k), with O_k the ORDERED list of NAMs already run
    ACTIONS     a in T \\ O_k, plus Stop
    TRANSITION  P(Y_a* = y | s_k) = sum_i w_i^(k) L^(k)_{y,i}, then Bayes -- Eq (updated_weights),
                the same update `models.rollout` applies at models.py:294
    REWARD      every NAM costs a constant c; Stop pays the negative expected Brier of committing to
                the current forecast, -p(1-p) = E[(Z - p)^2] for Z ~ Bern(p)

    V(s_k) = max{ -p_k (1 - p_k),  max_{a not in O_k} [ -c + sum_y P(Y_a* = y | s_k) V(s_{k+1}^{a,y}) ] }

Stop is withheld at k = 0, which is exactly the greedy engine's MIN_TESTS = 1. `c` replaces GAMMA as
the price of a test: GAMMA prices it implicitly through a belief-dependent KL threshold, c prices it
explicitly and in Brier units, so the policy traces a budget frontier instead of one operating point.

WHY THE STATE IS THE ORDERED HISTORY. For rho and rho_t the likelihood is state-independent, so
w^(k) depends on the SET of (NAM, outcome) pairs. For rho_{i,t} the update at step k multiplies by L
evaluated at O_k, and

    w0 * L^{}_{NAM1} * L^{NAM1}_{NAM2}   !=   w0 * L^{}_{NAM2} * L^{NAM2}_{NAM1}

so the belief is PATH-dependent and the tree must be ordered: 24 nodes at depth 2, not 12, and 79 in
total. The KERNEL is not path-dependent -- `obs_key` shows kappa^(k) reads the observed SET only --
so the eight likelihood tables are built once per candidate and reused across all 79 nodes. Check 3
of `verify` asserts both halves of this.

ONE CODE PATH SERVES ALL THREE MODELS. `likelihood_fn` returns a closure that ignores its argument for
rho and rho_t (models.py:244), so `ltab` yields eight references to one table at no cost and `build`
needs no special case. The price is that the ordered tree recomputes each distinct belief about three
times for those two models, where only 27 of the 79 nodes are distinct. That is accepted here for the
single code path; check 3 is what makes the redundancy provable rather than assumed.
"""
import os, sys
import numpy as np
from itertools import combinations

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from data import Context, load_context, TEST_COLS
from models import (Params, check, k_chem, prior_weights, kappa_cache, likelihood_fn, obs_key,
                    gains_at, rollout, cross_entropy, stopping_threshold)

# every observed set a rollout can reach, in TEST_COLS order -- at most 2^|T| = 8
SUBSETS = [O for r in range(len(TEST_COLS) + 1) for O in combinations(TEST_COLS, r)]

# How close two actions must be before they count as EQUALLY optimal. See `backup`.
#
# Calibrated, not guessed. Under the most peaked prior in the grid (LAMBDA_F = 20) the analogue weights
# collapse onto a near-duplicate -- prior ESS 1.0001 -- and the toxicity posterior saturates at
# p ~ 0.9999968. Then V_stop = -p(1-p) ~ -3.2e-06, where (1-p) is formed by cancellation from p and so
# carries ~1e-16 of ABSOLUTE error. A last assay whose true value is Var(p') ~ 3e-18 therefore scores
# NEGATIVE by about -4e-16 once rounded. Measured over the whole rho grid x all 167 candidates the
# worst such deficit is -7.9e-16; at c = 0.003 the smallest genuine |Q_a - V_stop| anywhere is 5.3e-07.
# 1e-12 sits three orders above the noise and five below any real decision.
TIE_TOL = 1e-12


# ==================================================================================================
# The belief tree
# ==================================================================================================
def ltab(L):
    """{observed set: L1 table} for every state the tree can reach.

    `L` is `models.likelihood_fn`'s closure. Keyed by the SET because kappa^(k) is, so this is eight
    evaluations per candidate rather than one per node."""
    return {O: L(list(O)) for O in SUBSETS}


def build(w, remaining, observed, T, z_hist):
    """Forward expansion: a node, then a child for every (NAM, outcome) still available.

    `T[O]` is the likelihood at the state whose observed set is O, so the update below multiplies by L
    at the PRE-observation state and the child then reads L at O + {a} -- the same order of operations
    as models.rollout (reweight by L1, then recompute L1 at s_{k+1}; models.py:294 -> 301)."""
    L1 = T[obs_key(observed)]
    node = {"w": w, "p": float(w @ z_hist), "depth": len(observed),
            "observed": tuple(observed), "children": {}}
    for a in remaining:
        node["children"][a] = {}
        for y in (0, 1):
            lik = L1[a] if y == 1 else 1.0 - L1[a]
            Py  = float(lik @ w)                    # P(Y_a* = y | s_k), the transition probability
            wp  = w * lik                           # Eq (updated_weights)
            s   = wp.sum()
            assert s > 0.0, f"analogue weight annihilated by {a}={y}"
            child = build(wp / s, [t for t in remaining if t != a], observed + [a], T, z_hist)
            node["children"][a][y] = {"P": Py, "node": child}
    return node


def all_nodes(node, out=None):
    """Every node in the tree, root first."""
    out = [] if out is None else out
    out.append(node)
    for outs in node["children"].values():
        for info in outs.values():
            all_nodes(info["node"], out)
    return out


# ==================================================================================================
# Backward induction
# ==================================================================================================
EPS_REF = 0.09      # the reference confidence target: p(1-p) <= 0.09  <=>  p <= 0.1 or p >= 0.9


def stop_reward(p, eps=0.0):
    """-max(p(1-p) - eps, 0): the expected Brier of committing to forecast p when Z ~ Bern(p), with
    NO CREDIT for sharpening the belief once it is already confident enough.

    eps = 0 gives -p(1-p) exactly (the variance is non-negative, so the max never binds), so this is a
    strict generalisation and every result computed before eps existed is its eps = 0 point.

    THE CONFIDENCE TARGET. p(1-p) <= eps is a band on the belief: at eps = 0.09 it is exactly
    p <= 0.1 or p >= 0.9. Inside the confident region the reward is flat, so the policy has nothing to
    gain by pushing p further toward 0 or 1 -- which is the read-across position, where past some point
    the call is made and more confidence is worthless.

    WHAT THIS COSTS, AND IT IS NOT COSMETIC. -p(1-p) is CONVEX in p, and p is a martingale under the
    model's own predictive, so E[R_stop(p')] >= R_stop(p): a free assay can never hurt. That is what
    makes `c = 0 => run every NAM` an invariant. The hinge is a convex function clipped at zero, and
    clipping destroys convexity -- from a state already outside the band (R_stop = 0) an assay can only
    move the belief INTO it, so testing becomes strictly worse than stopping. That is the intended
    behaviour, but it means the c = 0 invariant, and the "free assays weakly dominate" half of the
    TIE_TOL rationale, hold at eps = 0 ONLY. `verify` exhibits a state where a free assay strictly
    hurts, rather than leaving that to be discovered."""
    return -max(p * (1.0 - p) - eps, 0.0)


def entropy_reward(p):
    """-H(Bern(p)) in NATS: the negative Shannon entropy of committing to forecast p when Z ~ Bern(p).

    R_stop for the ENTROPY-OBJECTIVE reformulation of this policy. Paired with
    cost_fn = lambda p: stopping_threshold(p, P.GAMMA, P.THETA) (the greedy engine's own KL stopping
    threshold, read as a state-dependent acquisition cost instead of a threshold on EIG), one-step
    truncating this recursion reduces EXACTLY to `models.rollout`'s own accept/stop rule -- `verify`
    check 14 proves the identity H(s_k) - E_y[H(s_{k+1})] == `gains_at`'s g[t], pointwise.

    Clamped the same way `kl_bernoulli` is (src_case_based.py), so H(0) = H(1) = 0 exactly rather
    than nan."""
    eps = 1e-12
    q = min(max(p, eps), 1.0 - eps)
    return q * np.log(q) + (1.0 - q) * np.log(1.0 - q)


def backup(node, c, min_tests=1, tie_tol=TIE_TOL, eps=0.0, reward_fn=None, cost_fn=None):
    """V(s), written straight out. Post-order: value the children, then the node.

    `min_tests` withholds `Stop` at depth 0, reproducing MIN_TESTS = 1; at depth |T| there are no
    children, so `Stop` is the only action and the leaf is terminal by construction.

    `reward_fn`/`cost_fn` swap the Stop reward and the acquisition cost for an alternative
    formulation (e.g. `entropy_reward` / a state-dependent `stopping_threshold`-based cost) without
    touching the recursion itself. `None` (the default) reproduces today's exact formulas --
    `stop_reward(p, eps)` and the flat scalar `c` -- so every existing call site and every pinned
    reference number is untouched by construction, not by a separate code path.

    TIE-BREAKING is a CONVENTION, not policy: when a test is within `tie_tol` of the optimum the two
    actions are equally optimal and this prefers TESTING -- matching the greedy rule, which continues
    whenever IG >= threshold. `V` keeps the EXACT Bellman optimum and only `best` is tie-broken, so the
    convention cannot change what the DP is worth, only which of two equally optimal actions it names.

    The tolerance is load-bearing rather than cosmetic. At c = 0 an informative assay can never hurt a
    proper score in expectation, so mathematically max_t Q(s,t) >= V_stop(s) always -- but under a
    saturated posterior the rounding error in V_stop exceeds the true gap and the comparison inverts.
    Ordering the dict so `max` prefers tests fixes only EXACT ties, which is not the failure mode; see
    TIE_TOL for the measured magnitudes."""
    rfn = reward_fn if reward_fn is not None else (lambda p: stop_reward(p, eps))
    cfn = cost_fn if cost_fn is not None else (lambda p: c)
    action_vals = {}
    for a, outs in node["children"].items():
        ev = 0.0
        for y, info in outs.items():
            # child, already backed up
            info["V"] = backup(info["node"], c, min_tests, tie_tol, eps, reward_fn, cost_fn)
            ev += info["P"] * info["V"]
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
    node["V"], node["best"], node["action_vals"] = vmax, best, action_vals
    return node["V"]


def policy_walk(ctx, cand, root, c, min_tests, tie_tol=TIE_TOL, eps=0.0, reward_fn=None,
                cost_fn=None):
    """Back the tree up at cost c, then follow the optimal action against the candidate's REAL assay
    results -- the same observation step as models.py:293.

    Returns the fields `models.rollout` returns, plus the terminal `node` so a caller can report the
    state it stopped in, so the two engines are interchangeable downstream."""
    backup(root, c, min_tests, tie_tol, eps, reward_fn, cost_fn)
    node = root
    observed, outs, tests_run = [], [], {}
    traj = [node["p"]]
    while node["best"] != "Stop":
        a = node["best"]
        v = int(ctx.Y[a][cand])
        node = node["children"][a][v]["node"]
        observed.append(a); outs.append(v); tests_run[a] = v
        traj.append(node["p"])                                 # Eq (posterior_toxicity)
    return {"post": node["p"], "n_tests": len(observed), "w_final": node["w"],
            "observed": observed, "tests_run": tests_run, "outs": outs, "traj": traj,
            "node": node}


def bellman_rollout(ctx, cand, hist, w0, z_hist, L, P, c, min_tests=None, eps=0.0, reward_fn=None,
                    cost_fn=None):
    """One candidate, start to finish. Signature mirrors `models.rollout`, with the cost c in place of
    (gamma, force_all), and the built tree returned so a second backup at another cost -- or another
    confidence target -- is free."""
    root = build(w0, list(TEST_COLS), [], ltab(L), z_hist)
    out = policy_walk(ctx, cand, root, c, P.MIN_TESTS if min_tests is None else min_tests, eps=eps,
                      reward_fn=reward_fn, cost_fn=cost_fn)
    out["eig0"] = max(gains_at(w0, z_hist, list(TEST_COLS), L([]))[0].values())
    out["root"] = root
    return out


# ==================================================================================================
# Folds and scoring -- the same contract as models.fold_fit
# ==================================================================================================
def fold_fit(ctx, model, P, cands, hist_of, c, collect=False, eps=0.0, reward_fn=None,
            cost_fn=None):
    """Roll out `model` under the Bellman policy for each candidate in `cands`, using `hist_of(c)` as
    its analogue library.

    Signature, return keys and library discipline are `models.fold_fit`'s (models.py:306) with one
    extra argument, the cost c, so a nested-CV driver can swap the two engines without changing shape.
    Restricting the library is the point: an inner tuning loop whose analogues include the held-out
    chemicals would leak them.

    The tree is DISCARDED once walked. A grid search runs this thousands of times and 167 retained
    trees are ~17 MB each time."""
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
        rs = bellman_rollout(ctx, i, h, w0, z_hist, L, P, c, eps=eps, reward_fn=reward_fn,
                             cost_fn=cost_fn)
        post_stop[pos] = rs["post"]; n_tests[pos] = rs["n_tests"]
        if collect:
            # c = 0 and no MIN_TESTS floor runs every NAM: more information cannot hurt a proper
            # score in expectation, so testing weakly dominates and the tie-break favours it. Reuses
            # the tree already built, so the forced-all baseline is one extra backup.
            #
            # PINNED AT eps = 0 / stop_reward, whatever the enclosing policy's reward_fn/cost_fn.
            # `post_all` is a property of the BELIEF -- "what would the posterior be having run
            # everything" -- not of the policy, and the weak-dominance argument that makes it well
            # defined holds for both -p(1-p) and -H(p) (both convex, p a martingale), but which ORDER
            # the walk takes to exhaust every NAM can differ between the two rewards under rho_{i,t}
            # (path-dependent), so switching the diagnostic's reward per-mode would make post_all mean
            # a different fixed order depending on the policy -- one fixed reference walk keeps it
            # comparable across reward_fn/cost_fn choices for the SAME candidate.
            ra = policy_walk(ctx, i, rs["root"], 0.0, 0, eps=0.0)
            if ra["n_tests"] < len(TEST_COLS):
                # Past TIE_TOL this cannot be the numerical tie that a saturated posterior produces,
                # so it means a free assay with real value is being skipped -- a bug in `backup` or
                # `policy_walk`, not a property of the problem. Report the state, not just the fact.
                nd = ra["node"]
                gap = max(nd["action_vals"][a] for a in nd["children"]) - nd["action_vals"]["Stop"]
                raise AssertionError(
                    f"c = 0 stopped early for candidate {i} at depth {nd['depth']} "
                    f"(observed {nd['observed']}, p = {nd['p']:.9f}); best remaining test scores "
                    f"{gap:+.3e} against Stop. Past TIE_TOL = {TIE_TOL:g} that is not a numerical "
                    f"tie, so backup or policy_walk is wrong.")
            prior_p[pos] = float(w0 @ z_hist); post_all[pos] = ra["post"]
            ESS[pos] = 1.0 / float(np.sum(w0 ** 2)); maxw[pos] = float(w0.max())
            ess_stop[pos] = 1.0 / float(np.sum(rs["w_final"] ** 2))
            ess_all[pos] = 1.0 / float(np.sum(ra["w_final"] ** 2))
            eig0[pos] = rs["eig0"]
            w0_list[i] = w0; tests_run[i] = rs["tests_run"]
            traj_all[i] = ra["traj"]; traj_out[i] = ra["outs"]
    out = {"model": model, "P": P, "c": c, "eps": eps, "cands": cands,
           "post_stop": post_stop, "n_tests": n_tests}
    if collect:
        out.update(prior_p=prior_p, post_all=post_all, ESS=ESS, ess_stop=ess_stop, ess_all=ess_all,
                   maxw=maxw, eig0=eig0, w0_list=w0_list, tests_run=tests_run,
                   traj_all=traj_all, traj_out=traj_out)
    return out


def leave_one_out(ctx, model, P, c, collect=False, eps=0.0, reward_fn=None, cost_fn=None):
    """Every chemical held out in turn, scored against the other N-1."""
    idx = np.arange(ctx.N)
    out = fold_fit(ctx, model, P, idx, lambda i: np.delete(idx, i), c, collect=collect, eps=eps,
                   reward_fn=reward_fn, cost_fn=cost_fn)
    return out if collect else (out["post_stop"], out["n_tests"])


def score(ctx, model, P, c, eps=0.0, reward_fn=None, cost_fn=None):
    """Leave-one-out Brier, cross-entropy, accuracy, mean NAMs run, and the confusion counts. Same
    columns as `tuned.score`, so the two policies tabulate side by side."""
    post, nt = leave_one_out(ctx, model, P, c, eps=eps, reward_fn=reward_fn, cost_fn=cost_fn)
    z = ctx.z_full
    pred = (post >= P.THETA).astype(int)
    return {"brier": float(np.mean((post - z) ** 2)), "xent": cross_entropy(post, z),
            "accuracy": float(np.mean(pred == z)), "avg_tests": float(nt.mean()),
            "FP": int(((pred == 1) & (z == 0)).sum()), "FN": int(((pred == 0) & (z == 1)).sum())}


# ==================================================================================================
# Verification
# ==================================================================================================
CHEM = dict(LAMBDA_F=5.0, LAMBDA_C=8.0, ALPHA=0.1, N_MIN=6)
C_REF = 0.003          # the reference cost; nothing below depends on its value except check 5

# The PEAKED cell, and the candidate that exposed the c = 0 tie. LAMBDA_F = 20 is the top of the grid
# and collapses the prior onto a near-duplicate (ESS 1.0001), which saturates the posterior and makes
# V_stop's rounding error exceed the last assay's true value. Checks 4, 7 and 8 run here as well as at
# CHEM, because at CHEM the regime is never entered and the bug hid for a full grid search.
PEAKED = dict(LAMBDA_F=20.0, LAMBDA_C=4.0, ALPHA=0.5, N_MIN=6)
CAND_TIE = 97


def _parts(ctx, model, P, cand):
    """The per-candidate pieces every check needs, built exactly as `fold_fit` builds them."""
    h = np.delete(np.arange(ctx.N), cand)
    KC = k_chem(ctx, P) if P.PRIOR == "chem_prior" else None
    KCACHE = kappa_cache(ctx, P, KC) if model == "rho_it" else None
    z_hist = ctx.z_full[h].astype(float)
    w0 = prior_weights(ctx, cand, h, P, KC)
    L = likelihood_fn(ctx, model, h, P, KCACHE)
    return h, z_hist, w0, L


def _at(root, path, outs):
    """The node reached by running `path` and observing `outs`."""
    node = root
    for a, v in zip(path, outs):
        node = node["children"][a][v]["node"]
    return node


def _exhaustive_value(node):
    """Value of running EVERY remaining NAM in TEST_COLS order, taken straight off the tree:

        V_all(s) = -sum_over_leaves P(path | s) p_leaf (1 - p_leaf)

    This is a statement about VALUE, and it holds whatever the tie-break does -- which is what makes
    it the right c = 0 invariant. The path-length version it replaces was true only by convention.

    ONE ORDER, not all of them. For rho and rho_t the belief is order-free, so this is THE exhaustive
    value and V(root) at c = 0 must equal it exactly. For rho_{i,t} the belief is path-dependent, so
    different orders have different values and this particular one is only a LOWER bound on V(root)
    -- which is still a real check, because the DP is free to be better but never worse."""
    if not node["children"]:
        return stop_reward(node["p"])
    a = next(iter(node["children"]))              # TEST_COLS order: `build` inserts in that order
    return sum(info["P"] * _exhaustive_value(info["node"])
               for info in node["children"][a].values())


def verify(ctx, tol=1e-12):
    """Assert the policy is the write-up's, and that the model underneath it is untouched.

    Checks 3 and 4 are the structural ones: they assert that path dependence is a property of
    rho_{i,t} ALONE, so the ordered tree is necessary exactly where the write-up says it is and
    degenerate everywhere else."""
    cells = [(m, prior) for m in ("rho", "rho_t", "rho_it") for prior in ("uniform", "chem_prior")]

    def params(model, prior, spec=CHEM):
        P = Params(PRIOR=prior, RHO=6.0, LAMBDA_P=0.5, RHO0=12.0, ETA=0.9, **spec)
        return P if model != "rho_t" else Params(PRIOR=prior, RHO1=4.0, RHO2=6.0, RHO3=8.0,
                                                 LAMBDA_P=0.5, RHO0=12.0, ETA=0.9, **spec)

    cand = 27

    # ==============================================================================================
    # THE TREE IS THE WRITE-UP'S TREE
    # ==============================================================================================
    # 1. Shape and normalisation. 24 nodes at depth 2 rather than 12 is what makes the state the
    #    ORDERED history; 79 in total. Every belief is a distribution and every action's outcome
    #    probabilities sum to one, at every node.
    for model, prior in cells:
        P = params(model, prior)
        h, z_hist, w0, L = _parts(ctx, model, P, cand)
        root = build(w0, list(TEST_COLS), [], ltab(L), z_hist)
        nodes = all_nodes(root)
        depths = {}
        for n in nodes:
            depths[n["depth"]] = depths.get(n["depth"], 0) + 1
        assert depths == {0: 1, 1: 6, 2: 24, 3: 48}, (model, prior, depths)
        assert len(nodes) == 79
        for n in nodes:
            assert abs(n["w"].sum() - 1.0) < tol, (model, prior, "weights not normalised")
            assert len(n["w"]) == ctx.N - 1
            for outs in n["children"].values():
                assert abs(outs[0]["P"] + outs[1]["P"] - 1.0) < tol, (model, prior, "P(y) sums != 1")

    # 2. THE MODEL IS UNTOUCHED. Walk the tree along the exact NAM sequence and outcomes that
    #    `models.rollout` produced and the node beliefs must reproduce its trajectory. If this holds,
    #    every difference between the two engines is the POLICY and nothing else.
    for model, prior in cells:
        P = params(model, prior)
        for c in (cand, 0, 103):
            h, z_hist, w0, L = _parts(ctx, model, P, c)
            rs = rollout(ctx, c, h, w0, z_hist, L, P, P.GAMMA, P.MIN_TESTS)
            root = build(w0, list(TEST_COLS), [], ltab(L), z_hist)
            assert abs(root["p"] - rs["traj"][0]) < tol, (model, prior, "prior belief differs")
            node = root
            for k, (a, v) in enumerate(zip(rs["observed"], rs["outs"]), start=1):
                node = node["children"][a][v]["node"]
                assert abs(node["p"] - rs["traj"][k]) < tol, (model, prior, c, k, "belief differs")

    # ==============================================================================================
    # PATH DEPENDENCE BELONGS TO rho_{i,t} ALONE
    # ==============================================================================================
    # 3. The kernel reads the observed SET, so the likelihood tables are order-free for every model.
    #    The WEIGHTS are order-free only for rho and rho_t: running NAM1 then NAM2 and observing
    #    (1, 0) must land on the same belief as NAM2 then NAM1 observing (0, 1) -- unless the
    #    likelihood itself moved with the state, which happens only under rho_{i,t}.
    for model, prior in cells:
        P = params(model, prior)
        h, z_hist, w0, L = _parts(ctx, model, P, cand)
        T = ltab(L)
        for O in SUBSETS:                       # the kernel is keyed by the set, for every model
            assert obs_key(list(O)) == O
        root = build(w0, list(TEST_COLS), [], T, z_hist)
        gap = 0.0
        for (a, b) in (("NAM1", "NAM2"), ("NAM1", "NAM3"), ("NAM2", "NAM3")):
            for va in (0, 1):
                for vb in (0, 1):
                    fwd = _at(root, (a, b), (va, vb))["w"]
                    rev = _at(root, (b, a), (vb, va))["w"]
                    gap = max(gap, float(np.abs(fwd - rev).max()))
        if model == "rho_it":
            assert gap > 1e-6, (prior, "rho_it beliefs are order-INdependent -- ordered tree is "
                                       "not doing anything, so the sequential mechanism is inert")
        else:
            assert gap < tol, (model, prior, f"static model became order-dependent, gap {gap:.2e}")

    # 4. c = 0 runs every NAM, and for the static models the DP's final belief must therefore equal
    #    `models.rollout(force_all=True)` EXACTLY -- same evidence, and order cannot matter. For
    #    rho_{i,t} the two run the NAMs in different orders, so they must NOT agree; that gap is the
    #    concrete size of the path dependence check 3 asserts.
    #
    #    RUN AT THE PEAKED PRIOR TOO. At CHEM the posterior never saturates, so the numerical tie that
    #    broke a whole grid search is never reached and this check passed while the code was wrong.
    for spec, cc in ((CHEM, cand), (PEAKED, CAND_TIE)):
        for model, prior in cells:
            P = params(model, prior, spec)
            h, z_hist, w0, L = _parts(ctx, model, P, cc)
            rb = bellman_rollout(ctx, cc, h, w0, z_hist, L, P, 0.0, min_tests=0)
            rg = rollout(ctx, cc, h, w0, z_hist, L, P, 1.0, 0, force_all=True)
            assert rb["n_tests"] == len(TEST_COLS), (model, prior, spec["LAMBDA_F"], cc,
                                                     "c = 0 did not run every NAM")
            assert sorted(rb["observed"]) == sorted(rg["observed"])
            d = abs(rb["post"] - rg["post"])
            if model == "rho_it":
                assert d > 1e-9, (prior, "rho_it agreed with the greedy order -- path dependence lost")
            else:
                assert d < tol, (model, prior, f"static model disagrees with force_all by {d:.2e}")

    # ==============================================================================================
    # THE POLICY
    # ==============================================================================================
    # 5. The cost is the only brake. c = 0 runs every NAM (a proper score cannot be hurt in
    #    expectation by more information, and the tie-break favours testing); a prohibitive c falls
    #    back on the MIN_TESTS floor and never below it. Between them the budget is monotone.
    P = params("rho_it", "chem_prior")
    idx = np.arange(ctx.N)[:40]                              # a slice: this check is about the policy
    prev = np.inf
    for c in (0.0, C_REF, 0.05, 1.0):
        r = fold_fit(ctx, "rho_it", P, idx, lambda i: np.delete(np.arange(ctx.N), i), c)
        m = float(r["n_tests"].mean())
        assert m <= prev + tol, f"avg_tests rose from {prev} to {m} when c rose to {c}"
        prev = m
        if c == 0.0:
            assert m == float(len(TEST_COLS)), f"c = 0 gave {m} NAMs"
        if c == 1.0:
            assert m == float(P.MIN_TESTS), f"c = 1 gave {m} NAMs, floor is {P.MIN_TESTS}"

    # 6. Leaves are terminal: no children, so Stop is the only action and V is the stop reward.
    h, z_hist, w0, L = _parts(ctx, "rho_it", P, cand)
    root = build(w0, list(TEST_COLS), [], ltab(L), z_hist)
    backup(root, C_REF, P.MIN_TESTS)
    for n in all_nodes(root):
        if n["depth"] == len(TEST_COLS):
            assert not n["children"] and n["best"] == "Stop"
            assert abs(n["V"] - stop_reward(n["p"])) < 1e-15
    #    and Stop is withheld at the root, so MIN_TESTS = 1 is enforced by the action set itself
    assert "Stop" not in root["action_vals"], "Stop was available at depth 0 under MIN_TESTS = 1"

    # ==============================================================================================
    # THE TIE-BREAK IS A CONVENTION, AND IT PAYS FOR ITSELF ONLY AT c = 0
    # ==============================================================================================
    # 7. THE c = 0 VALUE INVARIANT. Free tests weakly dominate, so V(root) at c = 0 must equal the
    #    value of running everything. This is what the old "n_tests == 3" assertion was standing in
    #    for, stated about VALUE instead of path length -- so it holds whatever the tie-break does.
    #    Equality for the static models; for rho_{i,t} one fixed order is only a lower bound, because
    #    the DP may pick a better-valued ordering.
    for spec, cc in ((CHEM, cand), (PEAKED, CAND_TIE)):
        for model, prior in cells:
            Pv = params(model, prior, spec)
            h, z_hist, w0, L = _parts(ctx, model, Pv, cc)
            root = build(w0, list(TEST_COLS), [], ltab(L), z_hist)
            v = backup(root, 0.0, 0)
            vall = _exhaustive_value(root)
            if model == "rho_it":
                assert v >= vall - tol, (model, prior, f"V(root) {v:.3e} below one exhaustive "
                                                       f"ordering {vall:.3e} at c = 0")
            else:
                assert abs(v - vall) < tol, (model, prior, spec["LAMBDA_F"],
                                             f"V(root) {v:.3e} != exhaustive {vall:.3e} at c = 0")

    # 8. THE TIE-BREAK DOES NOT REACH c > 0. Back the same trees up with the tolerance and without it
    #    and require every action and every posterior to be identical -- so no published number can
    #    depend on the convention. The margin is reported because it is the reason: the smallest real
    #    |Q_a - V_stop| at C_REF is ~5e-07, five orders above TIE_TOL.
    margin = np.inf
    for model, prior in cells:
        Pv = params(model, prior)
        for cc in (cand, CAND_TIE):
            h, z_hist, w0, L = _parts(ctx, model, Pv, cc)
            T = ltab(L)
            r0 = build(w0, list(TEST_COLS), [], T, z_hist)
            r1 = build(w0, list(TEST_COLS), [], T, z_hist)
            w_tol = policy_walk(ctx, cc, r0, C_REF, Pv.MIN_TESTS, tie_tol=TIE_TOL)
            w_raw = policy_walk(ctx, cc, r1, C_REF, Pv.MIN_TESTS, tie_tol=0.0)
            assert w_tol["observed"] == w_raw["observed"], (model, prior, cc,
                                                            "tie-break changed the c > 0 path")
            assert w_tol["post"] == w_raw["post"], (model, prior, cc,
                                                    "tie-break changed the c > 0 posterior")
            for n0, n1 in zip(all_nodes(r0), all_nodes(r1)):
                assert n0["best"] == n1["best"], (model, prior, "tie-break changed an action")
                av = n0["action_vals"]
                if "Stop" in av and n0["children"]:
                    margin = min(margin, min(abs(av[a] - av["Stop"]) for a in n0["children"]))
    assert margin > 1e3 * TIE_TOL, f"c > 0 margin {margin:.2e} is close to TIE_TOL {TIE_TOL:g}"

    # ==============================================================================================
    # THE CONFIDENCE TARGET eps -- a strict generalisation, and what it costs
    # ==============================================================================================
    # 9. eps = 0 IS the old reward, pointwise, so nothing computed before eps existed can have moved.
    grid = np.linspace(0.0, 1.0, 1001)
    assert all(stop_reward(float(p), 0.0) == -float(p) * (1.0 - float(p)) for p in grid)

    # 10. The hinge is what it claims: flat at zero inside the confident band, and -(var - eps)
    #     outside it. At EPS_REF the band is exactly p in (0.1, 0.9), which is the quotable form.
    for p in grid:
        p = float(p)
        v = p * (1.0 - p)
        r = stop_reward(p, EPS_REF)
        assert (r == 0.0) if v <= EPS_REF else abs(r + (v - EPS_REF)) < tol
    #     The band edges solve p(1-p) = eps, i.e. p = (1 +- sqrt(1 - 4 eps)) / 2. Stated analytically
    #     rather than scanned off `grid`: at eps = 0.09 the roots are 0.1 and 0.9 exactly, but
    #     0.1 * 0.9 evaluates to 0.09000000000000001, so p = 0.1 sits a rounding step OUTSIDE the
    #     band and a grid scan would put the edge at 0.099 and look like a real discrepancy.
    lo = (1.0 - np.sqrt(1.0 - 4.0 * EPS_REF)) / 2.0
    assert abs(lo - 0.1) < 1e-12 and abs((1.0 - lo) - 0.9) < 1e-12
    assert stop_reward(lo - 1e-9, EPS_REF) == 0.0 and stop_reward(1.0 - lo + 1e-9, EPS_REF) == 0.0
    assert stop_reward(0.5, EPS_REF) < 0.0

    # 11. CONVEXITY IS LOST, and the consequence is real rather than theoretical. -p(1-p) is convex
    #     and p is a martingale, so a free assay can never hurt -- which is what makes `c = 0 runs
    #     every NAM` an invariant. Clipping at zero breaks that: from a state already outside the
    #     band, an assay can only move the belief INTO it. Exhibit such a state rather than asserting
    #     the possibility in prose, because it is exactly why the c = 0 checks are pinned to eps = 0.
    hurt = None
    P = params("rho_it", "chem_prior")
    for cc in range(ctx.N):
        h, z_hist, w0, L = _parts(ctx, "rho_it", P, cc)
        root = build(w0, list(TEST_COLS), [], ltab(L), z_hist)
        for n in all_nodes(root):
            rs_now = stop_reward(n["p"], EPS_REF)
            for a, outs in n["children"].items():
                ev = sum(o["P"] * stop_reward(o["node"]["p"], EPS_REF) for o in outs.values())
                if ev < rs_now - 1e-9:
                    hurt = (cc, n["depth"], a, n["p"], rs_now, ev, n)
                    break
            if hurt:
                break
        if hurt:
            break
    assert hurt is not None, ("no state found where a free assay strictly hurts at eps = EPS_REF -- "
                             "either the hinge is not binding or the panel changed")
    cc, dep, a, pp, r0, ev, node_hurt = hurt
    #    and at eps = 0 that SAME state must obey weak dominance -- the contrast is the whole point
    ev0 = sum(o["P"] * stop_reward(o["node"]["p"], 0.0) for o in node_hurt["children"][a].values())
    assert ev0 >= stop_reward(pp, 0.0) - tol, "weak dominance failed at eps = 0, which cannot happen"

    # ==============================================================================================
    # THE ENTROPY REWARD AND THE gamma-COST -- a different objective, not a hinge on this one
    # ==============================================================================================
    # 12. entropy_reward(p) IS -H(Bern(p)) IN NATS, pointwise, including the boundary values.
    for p in grid:
        p = float(p)
        if 0.0 < p < 1.0:
            want = p * np.log(p) + (1.0 - p) * np.log(1.0 - p)
            assert abs(entropy_reward(p) - want) < tol, (p, "entropy_reward is not -H(p)")
        else:
            assert abs(entropy_reward(p)) < 1e-9, (p, "H(0) or H(1) should be 0")
    assert abs(entropy_reward(0.5) - (-np.log(2.0))) < tol, "H(1/2) should be exactly ln 2 nats"

    # 13. cost_fn WIRING. Once cost_fn is supplied, c must be provably dead -- changing it must not
    #     move a single action_vals entry -- and cost_fn must actually vary with the belief, not be a
    #     disguised constant, or checks 14/bellman_myopic check 8 would be vacuous.
    Pv = params("rho_it", "chem_prior")
    h, z_hist, w0, L = _parts(ctx, "rho_it", Pv, cand)
    root = build(w0, list(TEST_COLS), [], ltab(L), z_hist)
    cost_fn = lambda p: stopping_threshold(p, Pv.GAMMA, Pv.THETA)
    backup(root, 0.0, Pv.MIN_TESTS, cost_fn=cost_fn, reward_fn=entropy_reward)
    av0 = {id(n): dict(n["action_vals"]) for n in all_nodes(root)}
    backup(root, 999.0, Pv.MIN_TESTS, cost_fn=cost_fn, reward_fn=entropy_reward)
    for n in all_nodes(root):
        assert n["action_vals"] == av0[id(n)], "c changed the result although cost_fn was supplied"
    ps = sorted({round(n["p"], 9) for n in all_nodes(root) if n["children"]})
    costs = {round(cost_fn(p), 12) for p in ps}
    assert len(costs) > 1, "cost_fn gave the same cost at every distinct belief -- not state-dependent"

    # 14. THE MUTUAL INFORMATION IDENTITY. H(Z*|s_k) - E_{Y_t}[H(Z*|s_{k+1})] == gains_at's g[t],
    #     EXACTLY -- both are I(Z*;Y_t|s_k), via two independently-coded formulas (entropy drop off
    #     the tree here, KL-to-prior in gains_at). This is the algebraic fact that makes the
    #     entropy-reward / gamma-cost one-step truncation reduce to the greedy engine's own KL
    #     stopping rule (bellman_myopic.verify check 8 exercises that reduction directly). A GENERAL
    #     identity, not a property of this mixture model, so it is checked to `tol`, not treated as
    #     approximate.
    for model, prior in cells:
        Pv = params(model, prior)
        h, z_hist, w0, L = _parts(ctx, model, Pv, cand)
        T = ltab(L)
        root = build(w0, list(TEST_COLS), [], T, z_hist)
        for n in all_nodes(root):
            if not n["children"]:
                continue
            g, p_k = gains_at(n["w"], z_hist, list(n["children"]), T[obs_key(n["observed"])])
            assert abs(p_k - n["p"]) < tol, (model, prior, n["depth"], "gains_at read a different p_k")
            for act, outs in n["children"].items():
                ig = (sum(o["P"] * entropy_reward(o["node"]["p"]) for o in outs.values())
                     - entropy_reward(n["p"]))
                assert abs(ig - g[act]) < tol, (model, prior, n["depth"], act, "MI identity failed")

    print(f"bellman.verify: all checks pass (N = {ctx.N}, {len(cells)} cells, tol = {tol:g}, "
          f"TIE_TOL = {TIE_TOL:g}, smallest c > 0 action margin = {margin:.2e})")
    print(f"  eps = 0 reproduces -p(1-p) pointwise; eps = {EPS_REF:g} <=> confident outside "
          f"p in (0.1, 0.9)")
    print(f"  convexity loss is real: candidate {cc}, k={dep}, running {a} at eps={EPS_REF:g} scores "
          f"{ev:.5f} against Stop's {r0:.5f} (a FREE assay that strictly hurts; at eps=0 it does not)")
    print(f"  entropy_reward = -H(p) pointwise; gamma-cost is state-dependent; "
          f"H(s_k) - E[H(s_k+1)] == gains_at's g[t] to {tol:g} at every node of every cell")
    return True


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ctx = load_context()
    verify(ctx)
    P = Params(PRIOR="chem_prior", LAMBDA_F=5.0, LAMBDA_C=8.0, ALPHA=0.1,
               LAMBDA_P=0.5, RHO0=12.0, ETA=0.9)
    s = score(ctx, "rho_it", P, C_REF)
    print(f"rho_it / chem_prior at c = {C_REF}: " +
          "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in s.items()))
