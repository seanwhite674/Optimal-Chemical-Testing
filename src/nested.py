"""
nested.py -- honest nested cross-validation of the hyperparameter choice, POLICY-AGNOSTIC.

Adapted from `bellman_cluster/Read_Across_src/bellman_nested.py`, which is this file with the policy
hard-wired. The procedure is unchanged and is `Read_Across_Results/tmc_nested.py`'s, deliberately and
in detail, so a protocol difference can never be mistaken for a model or policy difference:

  1. K fixed outer folds -- `loo_folds(N)`, one chemical each, or `outer_folds(z, K)` stratified
  2. per fold, tune on the training chemicals by inner LOO OVER THOSE ONLY, every setting in the grid
  3. take the setting with the lowest inner score; strict <, so ties keep the LOWEST index
  4. predict the untouched outer chemicals with it, using ONLY the training set as the library
  5. pool the outer predictions and compute every downstream result from them

THE POLICY IS AN ARGUMENT, NOT A HARD-WIRING. Every engine call goes through `_fit` / `_loo`:

    greedy    models.fold_fit      -- argmax_t IG_t, stopped by the KL rule at GAMMA
    bellman   bellman.fold_fit     -- backward induction, cost c, confidence target eps

`bellman` is imported LAZILY, inside the branch, so a greedy run has no dependency on
`bellman_cluster/` at all and this folder stands on `Read_Across_src/models.py` alone.

WHY THE LIBRARY RESTRICTION IS THE WHOLE POINT. The analogue library IS the training data here, so an
inner LOO whose analogues include the held-out chemicals leaks them even when the hyperparameter choice
is otherwise honest. Both libraries are therefore built from `tr` alone:

    inner LOO on a training fold   cands = tr,  hist_of(i) = tr \\ {i}      (165 under LOO)
    outer prediction               cands = te,  hist_of(c) = tr            (166 under LOO)

That is why this costs a full inner LOO per fold rather than a lookup into a precomputed matrix.

ONE LEAK IS LEFT ON BY DEFAULT, AND IN THIS STUDY IT IS REAL. `ctx.alert_size` counts alert members
over all N chemicals and gates the N_MIN boost inside phi, so aggregate structure from the held-out
fold reaches the model. `strict_ctx` removes it by recounting over the training set only.

This is the one row of the ladder where that matters. `NAM_only_cluster/` reads no chemical quantity at
all, and `Fingerprint_only_cluster/` runs at LAMBDA_C = 0 where phi is multiplied by zero -- in both,
`strict` changes nothing and is asserted to. Here LAMBDA_C > 0 across the whole grid, so the flag is
live and the two settings give different numbers.

`--strict` is nevertheless OFF by default, for one reason: the completed chemical runs in
`Read_Across_Results/` were made with it off, and a comparison that changed the protocol at the same
time as the link would confound the two. Run it BOTH ways and report the gap -- `RUNBOOK.md` step 5
says how, and the gap is a result about how much the alert-size aggregate was worth, not a nuisance.
"""
import os, sys, time
import numpy as np
import pandas as pd
from dataclasses import replace

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:                     # the bundle is self-contained: models.py, data.py,
    sys.path.insert(0, _HERE)                 # bellman.py and grids.py all sit beside this file

from data import load_context, TEST_COLS
from models import Params, GRIDS, cross_entropy
import models as M

POLICIES = ("greedy", "bellman")


# ==================================================================================================
# Outer folds
# ==================================================================================================
def stratified_folds(z, K, rng):
    """Fold labels, stratified on z. Copied from `Read_Across_Results/ra_holdout.py` so this package
    does not depend on the legacy stack. Only 33 of 167 chemicals are non-toxic, so an unstratified
    split would leave folds with no negatives at all -- and the policies differ mostly on false
    positives."""
    fold = np.empty(len(z), dtype=int)
    for grp in (np.where(z == 1)[0], np.where(z == 0)[0]):
        g = rng.permutation(grp)
        fold[g] = np.arange(len(g)) % K
    return fold


def outer_folds(z, K=5, seed=0):
    """One FIXED stratified partition: an integer fold label per chemical."""
    z = np.asarray(z)
    n_neg = int((z == 0).sum())
    if K > n_neg:
        raise ValueError(f"K={K} exceeds the {n_neg} non-toxic chemicals, so some fold must be "
                         f"all-toxic. Use loo_folds(N), or K <= {n_neg}.")
    fold = stratified_folds(z, K, np.random.default_rng(seed))
    for k in range(K):
        assert (fold == k).any(), f"fold {k} is empty"
        assert (z[fold == k] == 0).any(), f"fold {k} has no non-toxic chemical"
        assert (z[fold == k] == 1).any(), f"fold {k} has no toxic chemical"
    return fold


def loo_folds(N):
    """Every chemical its own fold. Deterministic, so two runs are paired without sharing a file."""
    return np.arange(int(N))


def is_loo(fold):
    fold = np.asarray(fold)
    return len(np.unique(fold)) == len(fold)


def fold_table(fold, z):
    fold, z = np.asarray(fold), np.asarray(z)
    return pd.DataFrame([{"fold": k, "n": int((fold == k).sum()),
                          "toxic": int((z[fold == k] == 1).sum()),
                          "non-toxic": int((z[fold == k] == 0).sum())}
                         for k in range(int(fold.max()) + 1)])


def strict_ctx(ctx, tr):
    """`ctx` with alert_size recomputed over the training set only -- see the module docstring. Off by
    default; kept so the leak can be measured rather than only described."""
    from dataclasses import replace as _replace
    return _replace(ctx, alert_size=ctx.same_alert[:, np.asarray(tr)].sum(1))


# ==================================================================================================
# The grid
# ==================================================================================================
def _combos(grid):
    """(keys, [setting dicts]) with the FIRST key varying slowest -- the same enumeration order as
    `models.grid_search`, so a tie broken by index breaks the same way in both."""
    keys = list(grid)
    out = []

    def rec(i, acc):
        if i == len(keys):
            out.append(dict(acc)); return
        for v in grid[keys[i]]:
            acc[keys[i]] = v
            rec(i + 1, acc)
    rec(0, {})
    return keys, out


# ==================================================================================================
# The engine -- the ONLY place a policy is named
# ==================================================================================================
def _bellman():
    """Import bellman.py on first use, so a greedy run never loads the Bellman engine at all.
    `models` is already in sys.modules by now, so bellman's own `from models import ...` binds to the
    module this driver is using rather than re-importing it."""
    import bellman as B
    return B


def _fit(policy, ctx, model, P, cands, hist_of, c=0.0, eps=0.0, collect=False):
    """One fold_fit under `policy`. Same return dict either way -- `bellman.fold_fit` is documented as
    carrying `models.fold_fit`'s signature and keys with the cost added."""
    if policy == "bellman":
        return _bellman().fold_fit(ctx, model, P, cands, hist_of, c, collect=collect, eps=eps)
    return M.fold_fit(ctx, model, P, cands, hist_of, collect=collect)


def _loo(policy, ctx, model, P, c=0.0, eps=0.0):
    """Full-panel leave-one-out under `policy`. Returns (post_stop, n_tests)."""
    if policy == "bellman":
        return _bellman().leave_one_out(ctx, model, P, c, eps=eps)
    return M.leave_one_out(ctx, model, P)


# ==================================================================================================
# The inner search, parallel over (fold, setting)
# ==================================================================================================
_W = {}


def _worker_init(model, base_P, combos, keys, fold, objective, c, strict, eps, policy):
    """Workers REBUILD the Context rather than receive it -- it carries several N x N matrices and
    pickling them to every worker costs more than the two spreadsheet reads."""
    _W.update(ctx=load_context(), model=model, base_P=base_P, combos=combos, keys=keys,
              fold=np.asarray(fold), objective=objective, c=float(c), strict=strict,
              eps=float(eps), policy=policy)


def _inner_score(task):
    """Inner-LOO score of one setting on one fold's training chemicals. A pure function of `task` and
    the worker globals -- no shared mutable state, so worker ordering cannot change the result."""
    k, a = task
    ctx, fold = _W["ctx"], _W["fold"]
    tr = np.flatnonzero(fold != k)
    cx = strict_ctx(ctx, tr) if _W["strict"] else ctx
    P = replace(_W["base_P"], **{key: float(v) for key, v in _W["combos"][a].items()})
    r = _fit(_W["policy"], cx, _W["model"], P, tr,
             lambda i: np.array([j for j in tr if j != i]), _W["c"], _W["eps"])
    zt = ctx.z_full.astype(float)[tr]
    return (float(np.mean((r["post_stop"] - zt) ** 2)) if _W["objective"] == "brier"
            else cross_entropy(r["post_stop"], zt))


_WT = {}


def _tuned_init(model, base_P, combos, c, objective, eps, policy):
    _WT.update(ctx=load_context(), model=model, base_P=base_P, combos=combos, c=float(c),
               objective=objective, eps=float(eps), policy=policy)


def _tuned_score(a):
    ctx = _WT["ctx"]
    P = replace(_WT["base_P"], **{k: float(v) for k, v in _WT["combos"][a].items()})
    post, _ = _loo(_WT["policy"], ctx, _WT["model"], P, _WT["c"], _WT["eps"])
    z = ctx.z_full.astype(float)
    return (float(np.mean((post - z) ** 2)) if _WT["objective"] == "brier"
            else cross_entropy(post, z))


def loo_tuned(ctx, model, grid, base_P, c=0.0, objective="brier", n_jobs=1, eps=0.0,
              policy="greedy"):
    """The full-panel LOO-TUNED score: the number the nested one is charged against.

    Costs one fold-equivalent per model, i.e. 1/K of the nested run in core-time -- but it must be
    parallel too, or for the 8232-setting rho_t grid it becomes ~40 min of wall clock with every
    worker but one idle. `argmin` keeps the lowest index, the same tie-break the inner search uses."""
    keys, combos = _combos(grid)
    if n_jobs and n_jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=n_jobs, initializer=_tuned_init,
                                 initargs=(model, base_P, combos, c, objective, eps,
                                           policy)) as ex:
            scores = list(ex.map(_tuned_score, range(len(combos)),
                                 chunksize=max(1, len(combos) // 32)))
    else:
        z = ctx.z_full.astype(float)
        scores = []
        for s in combos:
            P = replace(base_P, **{k: float(v) for k, v in s.items()})
            post, _ = _loo(policy, ctx, model, P, c, eps)
            scores.append(float(np.mean((post - z) ** 2)) if objective == "brier"
                          else cross_entropy(post, z))
    a = int(np.argmin(scores))
    return float(scores[a]), combos[a]


def nested_run(ctx, model, grid, base_P, fold, c=0.0, objective="brier", strict=False,
               verbose=True, n_jobs=1, eps=0.0, policy="greedy"):
    """The five-step procedure. Returns the same result dict shape `tmc_nested.nested_run` returns, so
    the two runs tabulate and pool identically."""
    keys, combos = _combos(grid)
    fold = np.asarray(fold)
    Ks = int(fold.max()) + 1
    z = ctx.z_full.astype(float)
    N = ctx.N

    post = np.full(N, np.nan); nt = np.zeros(N, dtype=int)
    prior_p = np.full(N, np.nan); post_all = np.full(N, np.nan)
    ESS = np.full(N, np.nan); ess_stop = np.full(N, np.nan); ess_all = np.full(N, np.nan)
    maxw = np.full(N, np.nan); eig0 = np.full(N, np.nan)
    w0_list, tests_run, traj_all, traj_out = {}, {}, {}, {}
    chosen, rows = [], []

    # ---- the inner search, optionally in parallel; ORDER IS PRESERVED so ties break identically ---
    inner, inner_seconds = None, None
    if n_jobs and n_jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        tasks = [(k, a) for k in range(Ks) for a in range(len(combos))]
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=n_jobs, initializer=_worker_init,
                                 initargs=(model, base_P, combos, keys, fold, objective, c,
                                           strict, eps, policy)) as ex:
            flat = list(ex.map(_inner_score, tasks, chunksize=max(1, len(combos) // 32)))
        inner = np.asarray(flat, dtype=float).reshape(Ks, len(combos))
        inner_seconds = time.time() - t0
        if verbose:
            print(f"  inner search: {len(tasks)} (fold, setting) fits on {n_jobs} workers in "
                  f"{inner_seconds:.0f}s  ({inner_seconds * n_jobs / len(tasks):.3f} core-s/fit)",
                  flush=True)

    for k in range(Ks):
        t0 = time.time()
        te = np.flatnonzero(fold == k)
        tr = np.flatnonzero(fold != k)
        cx = strict_ctx(ctx, tr) if strict else ctx
        tr_set = set(tr.tolist())

        # ---- 2 + 3: tune on the training chemicals ONLY, by inner LOO over just those ------------
        if inner is not None:
            best_a = int(np.argmin(inner[k])); best_s = float(inner[k][best_a])
        else:
            inner_hist = lambda i: np.array([j for j in tr if j != i])
            best_a, best_s = None, np.inf
            for a, s in enumerate(combos):
                P = replace(base_P, **{key: float(v) for key, v in s.items()})
                r = _fit(policy, cx, model, P, tr, inner_hist, c, eps)
                zt = z[tr]
                sc = (float(np.mean((r["post_stop"] - zt) ** 2)) if objective == "brier"
                      else cross_entropy(r["post_stop"], zt))
                if sc < best_s:                    # strict <, so ties keep the LOWEST index --
                    best_a, best_s = a, sc         # matches np.argmin above
        P_k = replace(base_P, **{key: float(v) for key, v in combos[best_a].items()})

        # ---- 4: predict the untouched outer chemicals, library = tr ------------------------------
        outer_hist = lambda cand: tr
        assert not (set(te.tolist()) & tr_set), "train and test folds overlap"
        rr = _fit(policy, cx, model, P_k, te, outer_hist, c, eps, collect=True)
        post[te] = rr["post_stop"]; nt[te] = rr["n_tests"]
        prior_p[te] = rr["prior_p"]; post_all[te] = rr["post_all"]
        ESS[te] = rr["ESS"]; ess_stop[te] = rr["ess_stop"]; ess_all[te] = rr["ess_all"]
        maxw[te] = rr["maxw"]; eig0[te] = rr["eig0"]
        w0_list.update(rr["w0_list"]); tests_run.update(rr["tests_run"])
        traj_all.update(rr["traj_all"]); traj_out.update(rr["traj_out"])

        chosen.append({key: float(getattr(P_k, key)) for key in keys})
        rows.append({"fold": k, "n test": len(te), "n train": len(tr),
                     f"inner {objective}": best_s,
                     "outer brier": float(np.mean((post[te] - z[te]) ** 2)),
                     "outer acc": float(np.mean((post[te] >= base_P.THETA) == z[te])),
                     "outer assays": float(nt[te].mean()), "seconds": time.time() - t0})
        if verbose:
            print(f"  fold {k}: {len(te):3d} test / {len(tr):3d} train   inner {objective} "
                  f"{best_s:.4f}   outer brier {rows[-1]['outer brier']:.4f}   "
                  f"{rows[-1]['seconds']:5.1f}s   {chosen[-1]}", flush=True)

    assert not np.isnan(post).any(), "a chemical was never predicted"
    assert (nt >= base_P.MIN_TESTS).all(), "a chemical ran fewer NAMs than MIN_TESTS"

    res = {"model": model, "policy": policy, "c": float(c), "eps": float(eps), "keys": keys,
           "n_settings": len(combos), "fold": fold, "chosen": chosen,
           "per_fold": pd.DataFrame(rows), "objective": objective,
           "post_stop": post, "n_tests": nt, "prior_p": prior_p, "post_all": post_all,
           "ESS": ESS, "ess_stop": ess_stop, "ess_all": ess_all, "maxw": maxw, "eig0": eig0,
           "w0_list": w0_list, "tests_run": tests_run, "traj_all": traj_all, "traj_out": traj_out,
           "inner_seconds": inner_seconds, "n_jobs": n_jobs,
           "brier": float(np.mean((post - z) ** 2)),
           "cross_entropy": cross_entropy(post, ctx.z_full),
           "accuracy": float(np.mean((post >= base_P.THETA) == z)),
           "avg_tests": float(nt.mean())}
    res["P_modal"] = modal_setting(res, base_P)
    return res


# ==================================================================================================
# Reading the result
# ==================================================================================================
def modal_setting(res, base_P):
    """The setting most folds picked. A single winner means the objective surface has a real optimum;
    a thin spread means it is flat and any one-shot 'tuned' value was arbitrary."""
    keys = res["keys"]
    counts = {}
    for ch in res["chosen"]:
        counts[tuple(ch[k] for k in keys)] = counts.get(tuple(ch[k] for k in keys), 0) + 1
    top = max(counts, key=counts.get)
    return replace(base_P, **{k: float(v) for k, v in zip(keys, top)})


def chosen_table(res):
    t = pd.DataFrame(res["chosen"])
    t.insert(0, "fold", range(len(t)))
    t["distinct settings across folds"] = len({tuple(c[k] for k in res["keys"])
                                               for c in res["chosen"]})
    return t


def chosen_summary(res):
    keys = res["keys"]
    t = pd.DataFrame(res["chosen"]).groupby(keys).size().reset_index(name="folds")
    t["share"] = t["folds"] / len(res["chosen"])
    return t.sort_values("folds", ascending=False).reset_index(drop=True)


def optimism_table(res_by_model, loo_brier):
    """Same columns as the greedy run's optimism.csv, so the two stack without re-indexing."""
    rows = []
    for m, r in res_by_model.items():
        rows.append({"model": m, "settings searched": r["n_settings"],
                     "LOO-tuned brier": loo_brier.get(m, np.nan),
                     "nested brier": r["brier"],
                     "optimism": r["brier"] - loo_brier.get(m, np.nan),
                     "nested xent": r["cross_entropy"], "nested acc": r["accuracy"],
                     "nested assays": r["avg_tests"],
                     "distinct fold settings": len({tuple(c[k] for k in r["keys"])
                                                    for c in r["chosen"]})})
    return pd.DataFrame(rows)


def predictions_frame(ctx, res_by_model, fold):
    """row, z, fold, then post/ntests/brier per model -- the greedy run's schema, so the two
    prediction files join on `row` for the paired test."""
    out = pd.DataFrame({"row": np.arange(ctx.N), "z": ctx.z_full, "fold": np.asarray(fold)})
    for m, r in res_by_model.items():
        out[f"post_{m}"] = r["post_stop"]
        out[f"ntests_{m}"] = r["n_tests"]
        out[f"brier_{m}"] = (r["post_stop"] - ctx.z_full) ** 2
    return out


# ==================================================================================================
# Persistence -- one pickle per model, written as each FINISHES
# ==================================================================================================
def result_path(out_dir, model):
    return os.path.join(out_dir, f"nested_{model}.pkl")


def save_result(out_dir, res):
    """Write-then-rename, so a killed job cannot leave a half-written file, and a crash in the last
    and slowest model does not discard the hours already spent on the earlier ones."""
    import pickle
    os.makedirs(out_dir, exist_ok=True)
    p = result_path(out_dir, res["model"])
    tmp = p + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, p)
    return p


def load_results(out_dir, models):
    import pickle
    out = {}
    for m in models:
        p = result_path(out_dir, m)
        if os.path.exists(p):
            with open(p, "rb") as f:
                out[m] = pickle.load(f)
    return out
