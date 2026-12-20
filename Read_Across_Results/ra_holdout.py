"""
ra_holdout.py -- honest numbers for section 1.1.

The Brier figures the grid search reports were themselves THE OBJECTIVE of that grid search: 7
settings for `uniform`, 500 for `chem_prior`. Both are therefore optimistic, and unevenly so -- the
chemical prior had 71x more chances to exploit noise. That matters here more than anywhere, because
the whole claim of section 1.1 is a 0.0085 Brier improvement, and `chem_prior`'s selection bias
elsewhere in the project is +0.0120. The section cannot quote the tuned numbers alone.

What needs holding out is the TUNING STEP, not the database. There is no "training" in this system --
the historical labels are genuinely known at deployment, and the model's job is "given 166 known
chemicals, predict the 167th". So the hyperparameter vector is the only fitted quantity. Outer folds
protect it; every candidate is still scored against the other 166, exactly as in deployment and
exactly comparable with the published numbers.

That gives the mechanic this module is built on: POST[i] does not depend on i's fold, so each grid is
run ONCE into a (settings x 167) matrix and the nested cross-validation is free post-processing.

    for each setting theta:  POST[theta], NT[theta] = leave_one_out(ctx, theta)
    repeat R times:
        stratified K-fold assignment of the 167 chemicals
        for each fold k:
            theta_k = argmin over theta of mean squared error on the TRAINING chemicals only
            fold k's predictions are read from POST[theta_k], its depths from NT[theta_k]
"""
import os, sys
import numpy as np
import pandas as pd
from dataclasses import replace, asdict

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import ra_models as M
from ra_models import TEST_COLS

MODELS = ("uniform", "chem_prior")


# ==================================================================================================
# Caching one grid into a (settings x 167) matrix
# ==================================================================================================
def settings(grids):
    """Every parameter combination, in the same nesting order `grid_search` uses."""
    keys = list(grids)
    def combos(ks):
        if not ks:
            yield {}; return
        for v in grids[ks[0]]:
            for rest in combos(ks[1:]):
                yield {ks[0]: v, **rest}
    return list(combos(keys))


def _loo(ctx, model, P, collect=False):
    return M.leave_one_out(ctx, M.MODELS[model], P, collect=collect)


def _grid_key(model, grids, base_P):
    return repr((model, sorted((k, list(v)) for k, v in grids.items()),
                 sorted(asdict(base_P).items())))


def cache_grid(ctx, model, grids, base_P, verbose=True, cache_dir=None, loo=None):
    """Run every setting once, keeping the per-candidate posteriors and stopping depths.

    Returns (S, POST, NT) with POST[a, i] = P(Z*=1 | s_stop) for candidate i at setting S[a]. Nothing
    here depends on a fold assignment, which is what makes the nested CV below free. `cache_dir`
    memoises to disk keyed on (model, grid, base params); the hash is in the FILENAME so two grids for
    one model cannot silently overwrite each other.

    `loo` overrides the leave-one-out function, signature (ctx, model, P) -> (post, n_tests), so another
    module's models can reuse this caching and the nested CV below without being registered in
    `ra_models.MODELS`. Defaults to the local `_loo`."""
    _run = loo or _loo
    S = settings(grids)
    path = None
    if cache_dir is not None:
        import hashlib
        os.makedirs(cache_dir, exist_ok=True)
        h = hashlib.sha1(_grid_key(model, grids, base_P).encode()).hexdigest()[:10]
        path = os.path.join(cache_dir, f"_gridcache_{model}_{h}.npz")
        if os.path.exists(path):
            d = np.load(path, allow_pickle=False)
            if str(d["key"]) == _grid_key(model, grids, base_P) and d["POST"].shape[0] == len(S):
                if verbose:
                    print(f"[{model}] loaded {len(S)} cached settings from {path}")
                return S, d["POST"], d["NT"]
            if verbose:
                print(f"[{model}] cache at {path} is stale (grid or base params changed) -> recomputing")

    POST = np.empty((len(S), ctx.N)); NT = np.empty((len(S), ctx.N))
    for a, s in enumerate(S):
        post, nt = _run(ctx, model, replace(base_P, **s))
        POST[a] = post; NT[a] = nt
    if verbose:
        print(f"[{model}] computed {len(S)} settings x {ctx.N} candidates "
              f"({(POST.nbytes + NT.nbytes) / 1e6:.1f} MB)")
    if path is not None:
        np.savez_compressed(path, POST=POST, NT=NT, key=_grid_key(model, grids, base_P))
    return S, POST, NT


def cache_policy_grid(ctx, model, grids, base_P, verbose=True, cache_dir=None):
    """As `cache_grid`, plus the per-candidate test-selection metrics at every setting:
    REG[a, i] the value-based regret of the first assay chosen, AUL[a, i] the ordering AULC.

    Section 1.1's strongest claim is about the POLICY, so regret and AULC must be nested-cross-
    validated too rather than quoted at the tuned optimum -- otherwise they carry exactly the
    selection bias the belief numbers are being corrected for. Costs about 3x `cache_grid` (a
    forced-all rollout and the three single-assay posteriors per candidate), so roughly one minute
    for 500 settings."""
    import ra_diagnostics as D
    S = settings(grids)
    path = None
    if cache_dir is not None:
        import hashlib
        os.makedirs(cache_dir, exist_ok=True)
        h = hashlib.sha1(_grid_key(model, grids, base_P).encode()).hexdigest()[:10]
        path = os.path.join(cache_dir, f"_policycache_{model}_{h}.npz")
        if os.path.exists(path):
            d = np.load(path, allow_pickle=False)
            if str(d["key"]) == _grid_key(model, grids, base_P) and d["POST"].shape[0] == len(S):
                if verbose:
                    print(f"[{model}] loaded {len(S)} cached policy settings from {path}")
                return S, d["POST"], d["NT"], d["REG"], d["AUL"]
            if verbose:
                print(f"[{model}] policy cache at {path} is stale -> recomputing")

    POST = np.empty((len(S), ctx.N)); NT = np.empty((len(S), ctx.N))
    REG  = np.empty((len(S), ctx.N)); AUL = np.empty((len(S), ctx.N))
    for a, s in enumerate(S):
        b = _loo(ctx, model, replace(base_P, **s), collect=True)
        df = D.test_selection_metrics(b)
        POST[a] = b.post_stop; NT[a] = b.n_tests
        REG[a] = df["regret"].to_numpy(); AUL[a] = df["aulc"].to_numpy()
    if verbose:
        print(f"[{model}] computed {len(S)} settings x {ctx.N} candidates with policy metrics")
    if path is not None:
        np.savez_compressed(path, POST=POST, NT=NT, REG=REG, AUL=AUL,
                            key=_grid_key(model, grids, base_P))
    return S, POST, NT, REG, AUL


# ==================================================================================================
# Nested cross-validation of the tuning step
# ==================================================================================================
def _ece(p, z, bins=10):
    """Expected calibration error, equal-width bins."""
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any():
            e += m.mean() * abs(p[m].mean() - z[m].mean())
    return float(e)


def stratified_folds(z, K, rng):
    """Fold labels, stratified on z. Only 33 of 167 chemicals are non-toxic, so an unstratified split
    would leave folds with no negatives at all -- and the two models differ mostly on false positives."""
    fold = np.empty(len(z), dtype=int)
    for grp in (np.where(z == 1)[0], np.where(z == 0)[0]):
        g = rng.permutation(grp)
        fold[g] = np.arange(len(g)) % K
    return fold


def nested_cv(POST, NT, z, K=10, reps=200, seed=0, theta=0.5):
    """Repeated stratified K-fold nested CV of the hyperparameter choice.

    Returns (per_repeat DataFrame, out). `out` carries the first repeat's predictions, depths, folds
    and chosen setting indices -- used for the failure tables so they match the Brier figures beside
    them -- plus PRED/NTS over every repeat. Point estimates should come from those, not from a single
    partition, or they will disagree with the repeat-averaged Brier reported alongside."""
    SE = (POST - z) ** 2
    rng = np.random.default_rng(seed)
    rows, canonical = [], None
    PRED = np.empty((reps, len(z))); NTS = np.empty((reps, len(z)))
    for r in range(reps):
        fold = stratified_folds(z, K, rng)
        assert all((z[fold == k] == 0).any() for k in range(K)), "a fold has no non-toxic chemical"
        pred = np.empty(len(z)); nt = np.empty(len(z)); chosen = np.empty(K, dtype=int)
        for k in range(K):
            te = fold == k
            a = int(SE[:, ~te].mean(1).argmin())         # tuned WITHOUT the test chemicals
            pred[te] = POST[a, te]; nt[te] = NT[a, te]; chosen[k] = a
        rows.append({"brier": float(np.mean((pred - z) ** 2)),
                     "accuracy": float(np.mean((pred >= theta) == z)),
                     "ece": _ece(pred, z), "avg_tests": float(nt.mean())})
        PRED[r] = pred; NTS[r] = nt
        if r == 0:
            canonical = {"pred": pred, "n_tests": nt, "fold": fold, "chosen": chosen}
    return pd.DataFrame(rows), {**canonical, "PRED": PRED, "NTS": NTS}


def nested_cv_policy(POST, NT, REG, AUL, z, K=10, reps=200, seed=0, theta=0.5):
    """Nested CV of the tuning step, reporting the POLICY metrics as well as the belief.

    The hyperparameters are still selected by leave-one-out Brier on the TRAINING chemicals -- that is
    the project's stated criterion, and changing it here would be a different model -- but regret and
    AULC are then read off for the held-out chemicals of that fold. So the policy numbers are charged
    for the search exactly as the Brier is.

    Returns (per_repeat DataFrame, per-chemical repeat-averaged {se, regret, aulc}) -- the second is
    what to feed `paired_delta` for an honest head-to-head."""
    SE = (POST - z) ** 2
    rng = np.random.default_rng(seed)
    rows = []
    ACC = {"se": np.empty((reps, len(z))), "regret": np.empty((reps, len(z))),
           "aulc": np.empty((reps, len(z)))}
    for r in range(reps):
        fold = stratified_folds(z, K, rng)
        pred = np.empty(len(z)); nt = np.empty(len(z))
        reg = np.empty(len(z)); aul = np.empty(len(z))
        for k in range(K):
            te = fold == k
            a = int(SE[:, ~te].mean(1).argmin())      # still tuned on Brier, still without the test set
            pred[te] = POST[a, te]; nt[te] = NT[a, te]
            reg[te] = REG[a, te]; aul[te] = AUL[a, te]
        rows.append({"brier": float(np.mean((pred - z) ** 2)),
                     "accuracy": float(np.mean((pred >= theta) == z)),
                     "ece": _ece(pred, z), "regret": float(reg.mean()),
                     "aulc": float(aul.mean()), "avg_tests": float(nt.mean())})
        ACC["se"][r] = (pred - z) ** 2; ACC["regret"][r] = reg; ACC["aulc"][r] = aul
    return pd.DataFrame(rows), {k: v.mean(0) for k, v in ACC.items()}


def mean_se(PRED, z):
    """Per-chemical squared error averaged over the repeats -- removes partition noise from the point
    estimate while leaving the chemical-level variability a bootstrap should sample."""
    return ((PRED - z) ** 2).mean(0)


def optimism(POST, z, per_repeat, theta=0.5):
    """The tuned number (chosen on all 167) beside the honest one, and the gap between them."""
    SE = (POST - z) ** 2
    a = int(SE.mean(1).argmin())
    return {"tuned_argmin": a, "brier_tuned": float(SE[a].mean()),
            "brier_nested": float(per_repeat["brier"].mean()),
            "optimism": float(per_repeat["brier"].mean() - SE[a].mean()),
            "accuracy_tuned": float(np.mean((POST[a] >= theta) == z)),
            "accuracy_nested": float(per_repeat["accuracy"].mean()),
            "ece_tuned": _ece(POST[a], z), "ece_nested": float(per_repeat["ece"].mean())}


def achievable_spread(POST, z):
    """What drives optimism is the SPREAD of achievable scores inside the grid, not the number of
    settings: a wide grid spanning bad and good regions lets the argmin exploit noise, a tight grid
    where every setting scores about the same has little noise left to exploit."""
    g = ((POST - z) ** 2).mean(1)
    return {"n_settings": int(len(g)), "min": float(g.min()), "median": float(np.median(g)),
            "max": float(g.max()), "sd": float(g.std())}


# ==================================================================================================
# Precision of the whole exercise
# ==================================================================================================
def single_holdout_spread(se, n=10, reps=2000, seed=1):
    """What a single n-chemical holdout would have told you, over `reps` random draws of the n."""
    rng = np.random.default_rng(seed)
    draws = np.array([se[rng.choice(len(se), n, replace=False)].mean() for _ in range(reps)])
    p5, p95 = np.percentile(draws, [5, 95])
    return {"n": n, "p5": float(p5), "median": float(np.median(draws)), "p95": float(p95),
            "ratio_p95_p5": float(p95 / max(p5, 1e-12))}


def power_table(se_by_model, ns=(10, 20, 33, 50, 167)):
    """SE of a Brier estimate at each holdout size, from the observed per-case spread."""
    sd = float(np.concatenate(list(se_by_model.values())).std(ddof=1))
    return pd.DataFrame([{"holdout n": n, "SE(Brier)": sd / np.sqrt(n),
                          "95% CI half-width": 1.96 * sd / np.sqrt(n)} for n in ns])


# ==================================================================================================
# Operational tables
# ==================================================================================================
def failure_by_depth(pred, n_tests, z, post_all, theta=0.5):
    """One row per number of assays run. `post_all` is the belief the same parameters would have
    reached with all three assays forced, so `caused by stopping` isolates the errors the stopping rule
    is responsible for, as opposed to cases the assays cannot resolve at all."""
    ok     = (pred >= theta) == z
    ok_all = (post_all >= theta) == z
    fp     = (pred >= theta) & (z == 0)
    fn     = (pred < theta) & (z == 1)
    rows = []
    for k in sorted(set(n_tests.astype(int))):
        m = n_tests.astype(int) == k
        n = int(m.sum()); err = int((~ok[m]).sum())
        rows.append({"stopped after": k, "n": n, "correct": int(ok[m].sum()),
                     "FP": int(fp[m].sum()), "FN": int(fn[m].sum()),
                     "error rate": err / n if n else np.nan,
                     "caused by stopping": int((~ok[m] & ok_all[m]).sum()),
                     "mean Brier": float(np.mean((pred[m] - z[m]) ** 2))})
    tot = {"stopped after": "all", "n": len(z), "correct": int(ok.sum()),
           "FP": int(fp.sum()), "FN": int(fn.sum()), "error rate": float((~ok).mean()),
           "caused by stopping": int((~ok & ok_all).sum()),
           "mean Brier": float(np.mean((pred - z) ** 2))}
    return pd.DataFrame(rows + [tot])


def testing_effect(pred, prior_p, post_all, n_tests, z, theta=0.5):
    """Does running assays actually help? The call the model would have made at the PRIOR (no assays)
    against the call it makes at its stopping point, and after all three. `created by testing` counts
    chemicals correct before any assay and wrong afterwards -- the number that says whether the assay
    policy is earning its keep."""
    ok_p = (np.asarray(prior_p) >= theta) == z
    ok_s = (np.asarray(pred) >= theta) == z
    ok_a = (np.asarray(post_all) >= theta) == z
    nt = np.asarray(n_tests).astype(int)
    rows = []
    for k in list(sorted(set(nt))) + ["all"]:
        m = np.ones(len(z), bool) if k == "all" else nt == k
        created = int((ok_p[m] & ~ok_s[m]).sum()); fixed = int((~ok_p[m] & ok_s[m]).sum())
        rows.append({"stopped after": k, "n": int(m.sum()),
                     "correct @ prior": int(ok_p[m].sum()), "correct @ stop": int(ok_s[m].sum()),
                     "correct @ all 3": int(ok_a[m].sum()),
                     "fixed by testing": fixed, "created by testing": created,
                     "net": fixed - created})
    return pd.DataFrame(rows)


def fold_params(model, S, base_P, canonical, cand):
    """The parameters the fold containing `cand` selected -- i.e. chosen without ever seeing it."""
    k = int(canonical["fold"][cand])
    return replace(base_P, **S[int(canonical["chosen"][k])])


def fold_field(ctx, model, S, base_P, canonical, fields=("prior_p", "post_all")):
    """Bundle fields gathered per candidate at the setting that candidate's OWN fold selected. Only the
    few distinct settings a partition picks are re-run, so this costs a couple of seconds."""
    n = len(canonical["pred"])
    out = {f: np.empty(n) for f in fields}
    for a in sorted(set(int(c) for c in canonical["chosen"])):
        b = _loo(ctx, model, replace(base_P, **S[a]), collect=True)
        for k, ak in enumerate(canonical["chosen"]):
            if int(ak) != a:
                continue
            m = canonical["fold"] == k
            for f in fields:
                out[f][m] = np.asarray(getattr(b, f))[m]
    return out


def gamma_curve(ctx, model, P, gammas=(0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0), theta=0.5):
    """Brier, assays used and the depth-1 error rate as GAMMA varies at FIXED hyperparameters."""
    z = ctx.z_full.astype(float)
    rows = []
    for g in gammas:
        post, nt = _loo(ctx, model, replace(P, GAMMA=float(g)))
        ok = (post >= theta) == z
        m1 = nt.astype(int) == 1
        rows.append({"gamma": g, "brier": float(np.mean((post - z) ** 2)),
                     "accuracy": float(ok.mean()), "avg_tests": float(nt.mean()),
                     "stopped at 1": int(m1.sum()),
                     "err rate | stopped at 1": float((~ok[m1]).mean()) if m1.any() else np.nan,
                     "FN": int(((post < theta) & (z == 1)).sum())})
    return pd.DataFrame(rows)


# ==================================================================================================
# Self-check
# ==================================================================================================
def verify(ctx, model, S, POST, NT, base_P, published_brier, rng_seed=0, loo=None):
    """The cached matrix must equal the live model, and its argmin must reproduce the tuned Brier."""
    _run = loo or _loo
    z = ctx.z_full.astype(float)
    rng = np.random.default_rng(rng_seed)
    for a in rng.choice(len(S), size=min(3, len(S)), replace=False):
        post, nt = _run(ctx, model, replace(base_P, **S[int(a)]))
        assert np.abs(POST[int(a)] - post).max() < 1e-12, (model, int(a))
        assert (NT[int(a)] == nt).all(), (model, int(a))
    brier = float(((POST - z) ** 2).mean(1).min())
    assert abs(brier - published_brier) < 5e-5, (model, brier, published_brier)
    print(f"[{model}] cache matches the live model; argmin Brier {brier:.4f} "
          f"reproduces the tuned {published_brier:.4f} ✓")
