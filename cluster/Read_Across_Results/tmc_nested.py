"""
tmc_nested.py -- honest nested cross-validation of the hyperparameter choice.

Every number in the tmc notebooks selects hyperparameters by leave-one-out Brier over all 167
chemicals and then reports that same LOO Brier, so the reported minimum is optimistically biased by
the search. This module re-derives the results from OUT-OF-FOLD predictions:

  1. K fixed outer folds -- `outer_folds(z, K)` stratified, or `loo_folds(N)` for one chemical each
  2. per fold, tune on the training chemicals by inner LOO OVER THOSE ONLY, every setting in the grid
  3. take the setting with the lowest inner LOO Brier
  4. predict the untouched outer chemicals with it, using ONLY the training set as the library
  5. pool the outer predictions and compute every downstream result from them

K = N (`loo_folds`) is the strongest form: each chemical is predicted from the full remaining N-1, so
the only bias left is the inner libraries being N-2 rather than N-1. It is also the dearest -- cost
scales as sum_k n_train(k) * (n_train(k) - 1), making LOO 9.1x a 20-fold run.

WHY THIS IS NOT `ra_holdout.nested_cv`. That function selects over a precomputed (n_settings x N)
matrix of FULL-panel LOO predictions -- so its inner predictions use all 166 other chemicals as
analogues, including the ones held out. The choice of hyperparameter is then honest but the analogue
LIBRARY is not. Restricting the library means re-running the inner LOO per fold, which is why this
costs ~60 min for a 864-setting grid rather than seconds. That is the price of the stricter claim.

`tmc_models.fold_fit` is what makes it possible: it takes an arbitrary candidate set and an arbitrary
library per candidate, and `verify()` asserts it reproduces `leave_one_out` exactly at
cands = everything, hist = all-but-i.

THE POOLED BUNDLE is the other design choice. `pooled_bundle` assembles a `ra_models.Bundle` from the
out-of-fold predictions, so every Bundle-based diagnostic -- belief_table, summary_table, calibration,
stopping_uncertainty, separation_stats, capture_band, two_of_three -- works unchanged on them, with no
duplicated diagnostic code. Its `.P` is the MODAL fold setting and is descriptive only: under nested CV
there is no single tuned setting, there is one per fold. `chosen` carries all of them.
"""
import itertools
import os
import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import ra_models as M
import ra_holdout as H
import tmc_models as T
from ra_models import Bundle


# ==================================================================================================
# Folds
# ==================================================================================================
def outer_folds(z, K=5, seed=0):
    """One FIXED stratified partition: an integer fold label per chemical.

    Stratified on z because there are only 33 non-toxic chemicals in 167 -- about 6.6 per fold -- so
    an unstratified split can hand a fold no negatives at all, which would make its Brier and every
    rate computed from it meaningless. Asserted rather than hoped for.

    For the LEAVE-ONE-OUT outer loop use `loo_folds` instead: singleton folds cannot contain both
    classes, so the assertions below are not merely inconvenient there, they are inapplicable."""
    z = np.asarray(z)
    n_neg = int((z == 0).sum())
    if K > n_neg:
        raise ValueError(
            f"K={K} exceeds the {n_neg} non-toxic chemicals, so some fold must be all-toxic. "
            f"Use loo_folds(N) for the leave-one-out outer loop, or K <= {n_neg}.")
    fold = H.stratified_folds(z, K, np.random.default_rng(seed))
    for k in range(K):
        assert (fold == k).any(), f"fold {k} is empty"
        assert (z[fold == k] == 0).any(), f"fold {k} has no non-toxic chemical"
        assert (z[fold == k] == 1).any(), f"fold {k} has no toxic chemical"
    return fold


def loo_folds(N):
    """The LEAVE-ONE-OUT outer loop: every chemical is its own fold.

    `nested_run` then does exactly what a prospective assessment would: for chemical c, tune the whole
    grid on the other N-1 by inner LOO (libraries of N-2), then predict c from the full N-1 library.
    No stratification question arises -- there is nothing to balance in a fold of one -- and no
    partition seed, so the result is deterministic rather than one draw among many.

    This is the strongest outer loop available on this panel, and the most expensive: cost scales as
    sum_k n_train(k) * (n_train(k) - 1), which makes it 9.1x a 20-fold run, not 8.4x."""
    return np.arange(int(N))


def is_loo(fold):
    """True when every fold holds exactly one chemical."""
    fold = np.asarray(fold)
    return len(fold) == len(np.unique(fold))


def fold_table(fold, z):
    """Sizes and class balance per fold -- printed so a lopsided partition is visible up front.

    One row per fold, so unusable past ~20 folds; use `fold_digest` for the LOO case."""
    return pd.DataFrame([{"fold": k, "n": int((fold == k).sum()),
                          "toxic": int((np.asarray(z)[fold == k] == 1).sum()),
                          "non-toxic": int((np.asarray(z)[fold == k] == 0).sum())}
                         for k in range(fold.max() + 1)])


def fold_digest(fold, z):
    """`fold_table` collapsed to one line -- the only readable form at 167 folds."""
    t = fold_table(fold, z)
    K = len(t)
    if is_loo(fold):
        return (f"LEAVE-ONE-OUT: {K} folds of 1 chemical, each predicted from the other {K - 1}. "
                "No stratification and no seed -- deterministic.")
    return (f"{K} folds  |  test size {t['n'].min()}-{t['n'].max()}  |  "
            f"non-toxic per fold {t['non-toxic'].min()}-{t['non-toxic'].max()}  |  "
            f"train size {len(fold) - t['n'].max()}-{len(fold) - t['n'].min()}")


def strict_ctx(ctx, tr):
    """`ctx` with `alert_size` recomputed over the training set only.

    `ra_models.load_context` sets alert_size = same_alert.sum(1) over all 167 chemicals, and it gates
    the N_MIN boost in BOTH the prior and the chemical kernel. Under nested CV that leaks aggregate
    structure from the held-out folds: how many panel members share an alert is not something a
    genuinely prospective assessment would know. Recomputing it on `tr` removes the leak.

    Off by default in the notebook, because the LOO notebooks it is compared against use the
    full-panel value -- switching both at once would confound the tuning optimism with a context
    change. Turn it on to measure the leak's size on its own."""
    tr = np.asarray(tr)
    return replace(ctx, alert_size=ctx.same_alert[:, tr].sum(1))


# ==================================================================================================
# The nested run
# ==================================================================================================
def _combos(grid):
    keys = list(grid)
    return keys, [dict(zip(keys, v)) for v in itertools.product(*[grid[k] for k in keys])]


# --------------------------------------------------------------------------------------------------
# The inner search is embarrassingly parallel over (fold, setting), which is the whole reason to put
# this on a cluster. `nested_run(n_jobs=...)` farms those out; everything else -- the outer
# predictions, the pooling, the tie-breaking -- stays serial and identical, so a parallel run and a
# serial run return the same numbers. `run_nested.py` asserts that on a small grid.
#
# Workers get `ctx` by rebuilding it once each in the initializer rather than pickling it per task:
# it carries several 167 x 167 matrices, and shipping those 17,280 times would cost more than the
# search. Everything else passed in is small and picklable (strings, dicts, a frozen dataclass).
# --------------------------------------------------------------------------------------------------
_W = {}


def _worker_init(model, base_P, combos, keys, fold, objective, strict):
    _W.update(ctx=M.load_context(), model=model, base_P=base_P, combos=combos, keys=keys,
              fold=np.asarray(fold), objective=objective, strict=strict)


def _inner_score(task):
    """Inner-LOO score of one setting on one fold's training chemicals. Must stay a pure function of
    `task` and the worker globals -- no shared mutable state, so ordering cannot change the result."""
    k, a = task
    ctx, model, fold = _W["ctx"], _W["model"], _W["fold"]
    tr = np.flatnonzero(fold != k)
    cx = strict_ctx(ctx, tr) if _W["strict"] else ctx
    P = replace(_W["base_P"], **{key: float(v) for key, v in _W["combos"][a].items()})
    r = T.fold_fit(cx, model, P, tr, lambda i: np.array([j for j in tr if j != i]))
    zt = ctx.z_full.astype(float)[tr]
    return (float(np.mean((r["post_stop"] - zt) ** 2)) if _W["objective"] == "brier"
            else T.cross_entropy(r["post_stop"], zt))


def nested_run(ctx, model, grid, base_P, fold, objective="brier", strict=False, verbose=True,
               n_jobs=1):
    """The five-step procedure. Returns a dict of pooled per-chemical arrays plus per-fold detail.

    `objective` ranks the INNER selection: "brier" or "cross_entropy", both computed on the inner LOO
    predictions of the training chemicals only. `strict` recomputes alert_size per fold (`strict_ctx`).
    `n_jobs > 1` parallelises the inner search over (fold, setting) and changes nothing else."""
    if objective not in T.OBJECTIVES:
        raise ValueError(f"objective must be one of {T.OBJECTIVES}, got {objective!r}")
    z = ctx.z_full.astype(float)
    N = ctx.N
    keys, combos = _combos(grid)
    Ks = int(fold.max()) + 1

    # ---- the inner search, optionally in parallel; ORDER IS PRESERVED so ties break identically ---
    inner, inner_seconds = None, None
    if n_jobs and n_jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        tasks = [(k, a) for k in range(Ks) for a in range(len(combos))]
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=n_jobs, initializer=_worker_init,
                                 initargs=(model, base_P, combos, keys, np.asarray(fold),
                                           objective, strict)) as ex:
            flat = list(ex.map(_inner_score, tasks, chunksize=max(1, len(combos) // 32)))
        inner = np.asarray(flat, dtype=float).reshape(Ks, len(combos))
        inner_seconds = time.time() - t0
        if verbose:
            print(f"  inner search: {len(tasks)} (fold, setting) fits on {n_jobs} workers in "
                  f"{inner_seconds:.0f}s  ({inner_seconds * n_jobs / len(tasks):.3f} core-s/fit)",
                  flush=True)

    post = np.full(N, np.nan); nt = np.full(N, -1, dtype=int)
    prior_p = np.full(N, np.nan); post_all = np.full(N, np.nan)
    ESS = np.full(N, np.nan); ess_stop = np.full(N, np.nan); ess_all = np.full(N, np.nan)
    maxw = np.full(N, np.nan); eig0 = np.full(N, np.nan)
    w0_list, tests_run, traj_all, traj_out = {}, {}, {}, {}
    chosen, rows = [], []

    for k in range(Ks):
        t0 = time.time()
        te = np.flatnonzero(fold == k)
        tr = np.flatnonzero(fold != k)
        cx = strict_ctx(ctx, tr) if strict else ctx

        # ---- 2 + 3: tune on the training chemicals ONLY, by inner LOO over just those ------------
        tr_set = set(tr.tolist())
        if inner is not None:
            best_a = int(np.argmin(inner[k])); best_s = float(inner[k][best_a])
        else:
            inner_hist = lambda i: np.array([j for j in tr if j != i])
            best_a, best_s = None, np.inf
            for a, s in enumerate(combos):
                P = replace(base_P, **{key: float(v) for key, v in s.items()})
                r = T.fold_fit(cx, model, P, tr, inner_hist)
                zt = z[tr]
                sc = (float(np.mean((r["post_stop"] - zt) ** 2)) if objective == "brier"
                      else T.cross_entropy(r["post_stop"], zt))
                if sc < best_s:                    # strict <, so ties keep the LOWEST index --
                    best_a, best_s = a, sc         # matches np.argmin above
        P_k = replace(base_P, **{key: float(v) for key, v in combos[best_a].items()})

        # ---- 4: predict the untouched outer chemicals, library = tr ------------------------------
        outer_hist = lambda c: tr
        assert not (set(te.tolist()) & tr_set), "train and test folds overlap"
        rr = T.fold_fit(cx, model, P_k, te, outer_hist, collect=True)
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
                  f"{rows[-1]['seconds']:5.1f}s   {chosen[-1]}")

    # ---- 5: everything is pooled, and every chemical is predicted exactly once -------------------
    assert not np.isnan(post).any(), "a chemical was never predicted"
    assert (nt >= 1).all(), "a chemical has no assay count"
    res = {"model": model, "keys": keys, "n_settings": len(combos), "fold": fold,
           "chosen": chosen, "per_fold": pd.DataFrame(rows), "objective": objective,
           "post_stop": post, "n_tests": nt, "prior_p": prior_p, "post_all": post_all,
           "ESS": ESS, "ess_stop": ess_stop, "ess_all": ess_all, "maxw": maxw, "eig0": eig0,
           "w0_list": w0_list, "tests_run": tests_run, "traj_all": traj_all, "traj_out": traj_out,
           "inner_seconds": inner_seconds, "n_jobs": n_jobs,
           "brier": float(np.mean((post - z) ** 2)),
           "cross_entropy": T.cross_entropy(post, ctx.z_full),
           "accuracy": float(np.mean((post >= base_P.THETA) == z)),
           "avg_tests": float(nt.mean())}
    res["P_modal"] = modal_setting(res, base_P)
    return res


def modal_setting(res, base_P):
    """The setting the most folds chose, as a Params. DESCRIPTIVE ONLY -- under nested CV there is no
    single tuned setting. Ties break toward the earliest fold, which is arbitrary and harmless
    because nothing quantitative is read off it."""
    tup = [tuple(c[k] for k in res["keys"]) for c in res["chosen"]]
    win = max(set(tup), key=tup.count)
    return replace(base_P, **dict(zip(res["keys"], win)))


def chosen_table(res):
    """One row per fold: what it picked. The spread IS the result -- a flat objective surface shows
    up here as five different settings, and that instability is what nested CV charges for.

    One row per fold, so use `chosen_summary` past ~20 folds."""
    df = pd.DataFrame(res["chosen"]); df.insert(0, "fold", range(len(df)))
    tup = [tuple(c[k] for k in res["keys"]) for c in res["chosen"]]
    df["distinct settings across folds"] = [len(set(tup))] * len(df)
    return df


def chosen_summary(res):
    """Each distinct chosen setting and how many folds picked it, commonest first.

    The useful view at any K and the only usable one at 167. Read the top row's share as the
    stability of the selection: if one setting wins most folds the objective surface has a real
    optimum; if the count is spread thin, the surface is flat and any single 'tuned' value from a
    one-shot search was arbitrary."""
    keys = res["keys"]
    df = pd.DataFrame(res["chosen"])
    out = (df.groupby(keys, sort=False).size().rename("folds").reset_index()
             .sort_values("folds", ascending=False).reset_index(drop=True))
    n = len(res["chosen"])
    out["share"] = (out["folds"] / n).round(3)
    return out


# ==================================================================================================
# The pooled Bundle
# ==================================================================================================
def pooled_bundle(ctx, res):
    """A `ra_models.Bundle` built from the out-of-fold predictions.

    `.P` is the modal fold setting and must not be read as "the tuned setting"; GAMMA / THETA /
    MIN_TESTS are the same in every fold, so the fields the belief-table captions read are correct.

    `w0_list` entries are length len(tr) (~134), not N-1 (~166), because that is what the library
    actually was. Any diagnostic that assumes N-1 will be wrong -- none of the ones used here index
    it, but check before adding one."""
    n = ctx.N
    order = lambda d: [d[i] for i in range(n)]
    return Bundle(res["model"], ctx.z_full.copy(), res["P_modal"],
                  res["prior_p"], res["post_stop"], res["post_all"], res["n_tests"],
                  res["ESS"], res["ess_stop"], res["ess_all"], res["maxw"], res["eig0"],
                  order(res["w0_list"]), res["tests_run"], res["traj_all"], res["traj_out"],
                  ctx=ctx)


# ==================================================================================================
# Persistence -- so the expensive search runs once, on a cluster, and the notebook only plots
# ==================================================================================================
def result_path(out_dir, model):
    return os.path.join(out_dir, f"nested_{model}.pkl")


def save_result(out_dir, res):
    """Pickle one model's result. Called as each model FINISHES, so a crash in the last and slowest
    model does not discard the hours already spent on the earlier ones -- `load_results` then picks up
    whatever completed and the driver skips it."""
    import pickle
    os.makedirs(out_dir, exist_ok=True)
    p = result_path(out_dir, res["model"])
    tmp = p + ".tmp"                     # write-then-rename: a killed job cannot leave a half file
    with open(tmp, "wb") as f:
        pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, p)
    return p


def load_results(out_dir, models):
    """{model: res} for whichever models have a saved result. Missing ones are simply absent, which is
    what makes a run resumable and lets the notebook load instead of recompute."""
    import pickle
    out = {}
    for m in models:
        p = result_path(out_dir, m)
        if os.path.exists(p):
            with open(p, "rb") as f:
                out[m] = pickle.load(f)
    return out


def predictions_frame(ctx, res_by_model, fold):
    """Per-chemical out-of-fold predictions, one row per chemical -- the human-readable artefact.

    Everything downstream can be rebuilt from this plus the pickles, and it is the file to look at
    first if a number in the notebook looks wrong."""
    df = pd.DataFrame({"row": np.arange(ctx.N), "z": ctx.z_full.astype(int),
                       "fold": np.asarray(fold).astype(int)})
    for m, r in res_by_model.items():
        df[f"post_{m}"] = r["post_stop"]
        df[f"ntests_{m}"] = r["n_tests"]
        df[f"brier_{m}"] = (r["post_stop"] - ctx.z_full) ** 2
    return df


def optimism_table(res_by_model, loo_brier):
    """Pooled out-of-fold score against the LOO-tuned score the other notebooks report.

    `loo_brier` is {model: the number from the LOO notebook}. The difference is the optimism of
    selecting and reporting on the same 167 chemicals, and it should be LARGER for the models that
    searched more settings."""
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


def compare_table(runs, loo_brier):
    """Several nested runs stacked into one frame. `runs` = {label: {model: res}}.

    The point of keeping more than one artefact directory: k=20 predicts each chemical from a
    158-chemical library while LOO uses the full 166, so comparing them says whether the outer fold
    size was doing any of the work. The `folds` column carries K so the two are never confused."""
    frames = []
    for lab, rbm in runs.items():
        t = optimism_table(rbm, loo_brier)
        t.insert(0, "run", lab)
        t.insert(1, "folds", [int(np.asarray(r["fold"]).max()) + 1 for r in rbm.values()])
        frames.append(t)
    return pd.concat(frames, ignore_index=True)


def paired_delta(res_a, res_b, ctx, label_a=None, label_b=None, n_boot=20000, seed=0):
    """Paired comparison of two models' OUT-OF-FOLD predictions. Positive favours `res_a`.

    On out-of-fold predictions this is finally the correct test: the selection bias that made the
    leave-one-out version meaningless is gone, so the only remaining question is sampling noise on
    167 chemicals. Reports the paired t alongside the SIGN counts and the share of the gap carried by
    the single largest chemical, because a mean Brier difference on a panel this size can be one
    compound -- which is exactly what happened under LOO tuning, where row 103 supplied 90% of the
    gap. Quote `top1 share` next to the gap or the reader cannot tell the two situations apart."""
    from scipy import stats
    z = ctx.z_full.astype(float)
    n = len(z)
    Ba = (res_a["post_stop"] - z) ** 2
    Bb = (res_b["post_stop"] - z) ** 2
    d = Bb - Ba                                   # > 0 where a is better
    se = float(d.std(ddof=1) / np.sqrt(n))
    rng = np.random.default_rng(seed)
    boot = np.array([d[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    i = int(np.abs(d).argmax())
    keep = np.ones(n, bool); keep[i] = False
    dk = d[keep]
    return {
        "a": label_a or res_a["model"], "b": label_b or res_b["model"],
        "brier a": float(Ba.mean()), "brier b": float(Bb.mean()),
        "gap": float(d.mean()), "paired se": se, "t": float(d.mean() / se) if se else np.nan,
        "ci lo": float(d.mean() - 1.96 * se), "ci hi": float(d.mean() + 1.96 * se),
        "boot lo": float(np.percentile(boot, 2.5)), "boot hi": float(np.percentile(boot, 97.5)),
        "P(a better)": float((boot > 0).mean()),
        "a better on": int((d > 0).sum()), "b better on": int((d < 0).sum()),
        "sign p": float(stats.binomtest(int((d > 0).sum()), n, 0.5).pvalue),
        "top1 row": i, "top1 share": float(d[i] / d.sum()) if d.sum() else np.nan,
        "gap without top1": float(dk.mean()),
        "t without top1": float(dk.mean() / (dk.std(ddof=1) / np.sqrt(keep.sum()))),
        "median brier a": float(np.median(Ba)), "median brier b": float(np.median(Bb)),
    }


def paired_report(res_by_model, ctx, focus="rho_it_seq_ct"):
    """`focus` against every other model, one row each -- the table to put in the write-up."""
    rows = [paired_delta(res_by_model[focus], res_by_model[m], ctx, focus, m)
            for m in res_by_model if m != focus]
    return pd.DataFrame(rows)
