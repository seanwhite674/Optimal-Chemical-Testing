"""Diagnostics for the `src/` read-across model tree.

Provides single-candidate replay utilities, expected information gain traces,
the OECD 2-of-3 sequential baseline, binary stopping entropy, and selective
uncertainty-review ranking helpers.
"""

import dataclasses
import os
import sys
from contextlib import contextmanager

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import models as SM


# ==================================================================================================
# Single-candidate replay, for the case studies
# --------------------------------------------------------------------------------------------------
# `predictions.csv` records only the endpoint. To draw a belief path, or to look inside the
# analogue library, the rollout has to be run again -- and the caller should assert the replayed
# posterior against `predictions.csv` before drawing anything, which is what makes the figure the
# run rather than a re-derivation of it.
# ==================================================================================================
def params_for(model, row):
    """`models.Params` from one row of a `chosen_<model>.csv`, for the chem_prior read-across runs.

    `row` is the pandas Series for that fold. The rho_it file names its sixth axis `ASYM` where the
    Bellman and NAM-only runs call it `ETA`; rename before calling, or pass a row carrying `ETA`."""
    kw = dict(PRIOR="chem_prior", N_MIN=6, LAMBDA_F=float(row.LAMBDA_F),
              LAMBDA_C=float(row.LAMBDA_C), ALPHA=float(row.ALPHA))
    if model == "rho":
        kw["RHO"] = float(row.RHO)
    elif model == "rho_t":
        kw.update(RHO1=float(row.RHO1), RHO2=float(row.RHO2), RHO3=float(row.RHO3))
    else:
        kw.update(LAMBDA_P=float(row.LAMBDA_P), RHO0=float(row.RHO0), ETA=float(row.ETA))
    return SM.Params(**kw)


def replay(ctx, model, cand, P):
    """Re-run one candidate's leave-one-out rollout at its own fold's setting.

    Returns `SM.rollout`'s dict -- `post`, `n_tests`, `observed`, `outs`, `traj`, ... -- plus the
    prior weights `w0`, the library `hist`, and the kappa cache, which the analogue view needs."""
    h = np.delete(np.arange(ctx.N), cand)              # the other N-1 chemicals
    z_hist = ctx.z_full[h].astype(float)
    KC = SM.k_chem(ctx, P) if P.PRIOR == "chem_prior" else None
    KCACHE = SM.kappa_cache(ctx, P, KC) if model == "rho_it" else None
    w0 = SM.prior_weights(ctx, cand, h, P, KC)
    L = SM.likelihood_fn(ctx, model, h, P, KCACHE)
    out = SM.rollout(ctx, cand, h, w0, z_hist, L, P, P.GAMMA, P.MIN_TESTS)
    out.update(P=P, hist=h, w0=w0, KCACHE=KCACHE)
    return out


def analogue_frame(ctx, cand, nam, P, step=0):
    """One row per analogue, at state s_`step`, for `rho_it`: how relevant the weights say it is
    and how far its result is expected to transfer.

        w0     w_i^(k), the analogue's weight at s_step -- the PRIOR only when step = 0
        rho    rho_{i,t} for the NAM about to be run. NEGATIVE means the model expects the
               candidate to CONTRADICT that analogue -- a stance rho and rho_t cannot take, since
               they hand every analogue the same number
        lik    P(observe Y_t* = v | H = i), the factor that reweights that analogue
        w1     the weights after that one observation
        y      the analogue's own recorded result y_{i,t} on that NAM
        z      the analogue's toxicity label

    `nam` must be the NAM the rollout actually ran at `step`, which is asserted -- otherwise the
    weights shown are not the ones that were in force when this rho was applied. To reach s_step
    the rollout is replayed in its own testing order, observing the real outcomes, so `w0` is the
    engine's filtered weight vector rather than a re-derivation of it.

    rho is recovered by inverting `sigma` on the engine's own likelihood table at that state,
    L1 = sigma(y, rho), rather than rebuilding the kernel here. The two agree to floating point at
    s_0, and at later states this cannot drift from what the model actually used.

    The one Bayes update for the candidate's actual outcome is carried out here and returned in
    full, rather than only summarised as `post_belief`, so a figure of the update draws these
    arrays instead of rebuilding the arithmetic beside them."""
    h = np.delete(np.arange(ctx.N), cand)
    z_hist = ctx.z_full[h].astype(float)
    KC = SM.k_chem(ctx, P) if P.PRIOR == "chem_prior" else None
    KCACHE = SM.kappa_cache(ctx, P, KC)
    L = SM.likelihood_fn(ctx, "rho_it", h, P, KCACHE)
    w = SM.prior_weights(ctx, cand, h, P, KC).copy()

    order = SM.rollout(ctx, cand, h, w.copy(), z_hist, L, P, P.GAMMA, P.MIN_TESTS)["observed"]
    assert step < len(order), f"candidate {cand} ran {len(order)} NAMs, so there is no s_{step}"
    assert order[step] == nam, f"at s_{step} the rollout ran {order[step]}, not {nam}"
    observed = []
    for t in order[:step]:                                     # walk to s_step, Bayes at each step
        L1 = L(observed)
        u = int(ctx.Y[t][cand])
        w = w * (L1[t] if u == 1 else (1.0 - L1[t]))
        w = w / w.sum()
        observed.append(t)

    Yl = {u: ctx.Y[u][h] for u in SM.TEST_COLS}
    l1 = L(observed)[nam]                                      # the engine's table at s_step
    pm = np.clip(np.where(Yl[nam] == 1, l1, 1.0 - l1), 1e-15, 1.0 - 1e-15)   # P(Y_t* = y_it | H=i)
    rho = 2.0 * np.log(pm / (1.0 - pm))                        # invert sigma(rho / 2)
    v = int(ctx.Y[nam][cand])                                  # what the candidate returned
    lik = np.where(Yl[nam] == v, pm, 1.0 - pm)
    w1 = w * lik
    w1 = w1 / w1.sum()
    return {"cand": cand, "nam": nam, "step": step, "hist": h, "observed": tuple(observed),
            "w0": w, "w1": w1, "lik": lik, "rho": rho, "pm": pm, "y": Yl[nam], "z": z_hist,
            "v": v, "unif": 1.0 / len(h), "ESS": float(1.0 / np.sum(w ** 2)),
            "ESS_post": float(1.0 / np.sum(w1 ** 2)),
            "prior_belief": float(w @ z_hist),
            "post_belief": float(w1 @ z_hist), "P": P}


def stop_trace(ctx, model, cand, P):
    """One candidate's rollout with the STOPPING DECISION written down: at every state it reaches,
    the expected information gain of each remaining NAM and the KL threshold that gain must clear.

    `SM.rollout` computes both inside its loop and keeps neither -- it returns the belief path and
    the tests run, not the arithmetic that chose them. This is that same loop with the decision
    recorded, so a figure of the stopping rule shows the rule's own numbers.

    It reaches ONE state further than the other traces here, and that state is the point: `ig_trace`
    forces the panel to run out and `path_ig_trace` ends where the path ends, so neither records the
    state at which testing STOPPED -- which is the only one that explains the stop.

    Returns `(frame, n_tests)`. `n_tests` must match the run's, and the caller should assert it."""
    SM.check(model, P)
    h = np.delete(np.arange(ctx.N), cand)
    z_hist = ctx.z_full[h].astype(float)
    KC = SM.k_chem(ctx, P) if P.PRIOR == "chem_prior" else None
    KCACHE = SM.kappa_cache(ctx, P, KC) if model == "rho_it" else None
    w = SM.prior_weights(ctx, cand, h, P, KC).copy()
    L = SM.likelihood_fn(ctx, model, h, P, KCACHE)

    observed, remaining, k, rows = [], list(SM.TEST_COLS), 0, []
    L1 = L(observed)                                           # s_0
    while remaining:
        g, p_k = SM.gains_at(w, z_hist, remaining, L1)
        best = max(remaining, key=lambda t: g[t])
        thr = SM.stopping_threshold(p_k, P.GAMMA, P.THETA)
        # MIN_TESTS overrides the rule: below it the gain is not consulted at all, which is how a
        # candidate can run a NAM whose gain never cleared the bar
        stop = k >= P.MIN_TESTS and g[best] < thr
        for t in remaining:
            rows.append({"step": k, "assay": t, "ig": g[t], "thr": thr, "p_k": p_k,
                         "best": t == best, "ran": (t == best) and not stop, "stopped_here": stop,
                         "forced": (not stop) and k < P.MIN_TESTS and g[best] < thr})
        if stop:
            break
        v = int(ctx.Y[best][cand])                             # observe the real outcome y_t*
        w = w * (L1[best] if v == 1 else (1.0 - L1[best]))
        sw = w.sum()
        assert sw > 0.0, f"analogue weight annihilated by {best}={v} (candidate {cand})"
        w = w / sw
        observed.append(best); remaining.remove(best); k += 1
        L1 = L(observed)
    return pd.DataFrame(rows), k


def ig_trace(ctx, model, P):
    """One row per (candidate, state, still-remaining assay), of a FORCED-ALL greedy rollout.

    Columns `i, step, assay, ig, chosen, p_k, thr, max_ig, stop_step` -- the same schema as
    `tmc_diagnostics.ig_trace`, so the same figure code draws either tree.

    Forced-all, deliberately: under the stopping rule only a shrinking subset of chemicals ever
    reaches s_2, so conditioning on the survivors would make the later states a biased subsample.
    Every candidate therefore appears at every state, and `stop_step` records where the KL rule
    WOULD have fired.

    `stop_step` need not reproduce a nested run's out-of-fold `n_tests`. This walks the rollout at
    ONE setting (the modal fold setting) with the FULL-PANEL library, where the run tuned per fold
    and held its candidate out; the trace is descriptive of that single setting, not out-of-fold.

    Under `PRIOR = "uniform"` the prior weights are 1/|hist| for every candidate, so at s_0 the
    only thing separating one chemical from another is WHICH single chemical is held out of the
    library. The 167 information gains therefore take a handful of distinct values (4-5 on this
    panel) rather than a spread. That is not a plotting artefact -- it is the uniform prior having
    almost no case-specificity before any assay is observed, and the spread at s_1 and s_2 is
    bought entirely by the observations."""
    SM.check(model, P)
    # both are ignored under the uniform prior -- `prior_weights` and `kappa_0` branch on P.PRIOR --
    # so a NAM-only trace touches no chemistry at all, which is the point of that study
    KC = SM.k_chem(ctx, P) if P.PRIOR == "chem_prior" else None
    KCACHE = SM.kappa_cache(ctx, P, KC) if model == "rho_it" else None

    rows = []
    for i in range(ctx.N):
        start = len(rows)                                   # this candidate's slice of `rows`
        h = np.array([j for j in range(ctx.N) if j != i])
        z_hist = ctx.z_full[h].astype(float)
        L = SM.likelihood_fn(ctx, model, h, P, KCACHE)      # closure over the observed set
        w = SM.prior_weights(ctx, i, h, P, KC).copy()
        observed, remaining, k, stop_step = [], list(SM.TEST_COLS), 0, None
        L1 = L(observed)                                    # s_0
        while remaining:
            g, p_k = SM.gains_at(w, z_hist, remaining, L1)
            best = max(remaining, key=lambda t: g[t])
            thr = SM.stopping_threshold(p_k, P.GAMMA, P.THETA)
            if stop_step is None and k >= P.MIN_TESTS and g[best] < thr:
                stop_step = k                               # where the rule would fire; not obeyed
            for t in remaining:
                rows.append({"i": i, "step": k, "assay": t, "ig": g[t], "chosen": t == best,
                             "p_k": p_k, "thr": thr, "max_ig": g[best]})
            v = int(ctx.Y[best][i])                         # observe the real outcome y_t*
            w = w * (L1[best] if v == 1 else (1.0 - L1[best]))
            s = w.sum()
            assert s > 0.0, f"analogue weight annihilated by {best}={v} (candidate {i})"
            w = w / s
            observed.append(best); remaining.remove(best); k += 1
            L1 = L(observed)                                # rho at the new state s_{k+1}
        n_i = len(SM.TEST_COLS) if stop_step is None else stop_step
        for r in rows[start:]:
            r["stop_step"] = n_i
    return pd.DataFrame(rows)


def path_ig_trace(ctx, model, P, paths):
    """`ig_trace` along a GIVEN sequence of assays per candidate, stopping where that sequence
    stops. Same columns, minus `stop_step` -- the path already ends where the run ended.

    For a run whose policy is NOT greedy. `ig_trace` picks the highest-gain assay at every state,
    which is the greedy rule; a lookahead policy will often choose otherwise, so the greedy trace
    would draw a path that run never took. `paths[i]` is the ordered list of assays candidate `i`
    actually ran -- for a nested run that is `res["tests_run"][i]`, whose insertion order is the
    testing order.

    Because the path is the real one, rows exist only for states that actually occurred: candidates
    that stopped early contribute nothing at the later steps, so the trace thins with depth and
    shows the stopping directly rather than through a separate `stop_step` column.

    PROVENANCE. Only the ORDERING comes from the run. Outcomes are read from `ctx.Y`, and the gains
    are recomputed here at `P` -- normally the modal fold setting, with the full-panel library --
    so the values carry the same caveat as `ig_trace`: descriptive of one setting, not out-of-fold.
    Assert `tests_run` against `ctx.Y` before calling if that matters to the caller."""
    SM.check(model, P)
    KC = SM.k_chem(ctx, P) if P.PRIOR == "chem_prior" else None
    KCACHE = SM.kappa_cache(ctx, P, KC) if model == "rho_it" else None

    rows = []
    for i in range(ctx.N):
        h = np.array([j for j in range(ctx.N) if j != i])
        z_hist = ctx.z_full[h].astype(float)
        L = SM.likelihood_fn(ctx, model, h, P, KCACHE)
        w = SM.prior_weights(ctx, i, h, P, KC).copy()
        observed, remaining = [], list(SM.TEST_COLS)
        L1 = L(observed)                                       # s_0
        for k, took in enumerate(paths[i]):
            assert took in remaining, f"candidate {i} ran {took} twice"
            g, p_k = SM.gains_at(w, z_hist, remaining, L1)
            thr = SM.stopping_threshold(p_k, P.GAMMA, P.THETA)
            for t in remaining:
                rows.append({"i": i, "step": k, "assay": t, "ig": g[t], "chosen": t == took,
                             "p_k": p_k, "thr": thr, "max_ig": g[max(remaining, key=lambda u: g[u])],
                             "n_tests": len(paths[i])})
            v = int(ctx.Y[took][i])                            # the real outcome, from the data
            w = w * (L1[took] if v == 1 else (1.0 - L1[took]))
            s = w.sum()
            assert s > 0.0, f"analogue weight annihilated by {took}={v} (candidate {i})"
            w = w / s
            observed.append(took); remaining.remove(took)
            L1 = L(observed)
    return pd.DataFrame(rows)


# ==================================================================================================
# Runs on a WIDER NAM panel than `models.py` was written for
# --------------------------------------------------------------------------------------------------
# `data.TEST_COLS` is a module-level three-element list and `models.rho_per_test` zips it against a
# hard-coded ("RHO1", "RHO2", "RHO3"), which TRUNCATES rather than fails on a longer panel. A run
# fitted on four assays therefore cannot be replayed here without widening both. Neither is edited
# in place: `models.py` is the fitted experiment's source, and a permanent swap would silently
# corrupt every three-assay section that follows in the notebook.
# ==================================================================================================
@contextmanager
def panel(test_cols):
    """Temporarily widen `models.py`'s NAM panel to `test_cols`, restoring it on the way out.

    Only the two three-assay assumptions are overridden -- everything else in `models.py` already
    reads `len(TEST_COLS)` -- so inside the block the module behaves as if it had been written for
    this panel, and outside it nothing has changed. Use it around `path_ig_trace` and friends:

        with SD.panel(["NAM1", "NAM2", "NAM3", "NAM4"]):
            TR = {m: SD.path_ig_trace(ctx4, m, P[m], paths[m]) for m in MODELS}

    The per-NAM strengths come off `P` as RHO1..RHO|T|. `Params` declares only RHO1..RHO3, but a
    `P_modal` unpickled from a wider run carries the extra fields as instance attributes, so
    `getattr` finds them; a P that genuinely lacks one raises rather than defaulting."""
    old_cols, old_rpt = SM.TEST_COLS, SM.rho_per_test
    names = tuple(f"RHO{k}" for k in range(1, len(test_cols) + 1))

    def rho_per_test(P):
        out = {}
        for t, name in zip(SM.TEST_COLS, names):
            v = float(getattr(P, name))                 # AttributeError here is the right failure
            out[t] = float(P.RHO) if np.isnan(v) else v
        return out

    SM.TEST_COLS, SM.rho_per_test = list(test_cols), rho_per_test
    try:
        yield
    finally:
        SM.TEST_COLS, SM.rho_per_test = old_cols, old_rpt


def context_from_run(ctx, results, test_cols):
    """`ctx` widened to `test_cols`, recovering any assay it lacks from the runs' `tests_run`.

    A run on a synthetic or otherwise external assay leaves no column in the spreadsheet, so the
    only record of it is the outcome stored beside each test the rollout actually ran. Taking the
    union over the models usually covers the whole panel, because different models test different
    chemicals.

    Three things are asserted, and together they are what makes this a recovery rather than a
    guess: every chemical is covered; no two models disagree about the same chemical's outcome;
    and on the assays `ctx` ALREADY has, the same union reproduces `ctx.Y` exactly. The third is
    the real check -- it tests the recovery procedure against known values before it is trusted
    with unknown ones.

    Returns a NEW Context; `ctx` is left alone."""
    known = {t: {} for t in test_cols}
    for m, res in results.items():
        for i in range(ctx.N):
            for t, v in res["tests_run"][i].items():
                assert t in known, f"{m}: candidate {i} ran {t}, which is not in {test_cols}"
                prev = known[t].get(i)
                assert prev is None or prev == int(v),                     f"models disagree on {t} for candidate {i}: {prev} vs {int(v)}"
                known[t][i] = int(v)

    Y = dict(ctx.Y)
    for t in test_cols:
        if t in ctx.Y:                                  # a real assay: check, do not overwrite
            bad = sum(1 for i, v in known[t].items() if int(ctx.Y[t][i]) != v)
            assert bad == 0, f"{t}: {bad} recorded outcomes disagree with the data"
            continue
        missing = [i for i in range(ctx.N) if i not in known[t]]
        assert not missing, f"{t}: no chemical ran it in any model at rows {missing[:10]} "                             f"({len(missing)} of {ctx.N}) -- cannot be recovered"
        Y[t] = np.array([known[t][i] for i in range(ctx.N)], dtype=int)
    return dataclasses.replace(ctx, Y=Y)


# ==================================================================================================
# Sequential 2-of-3 baseline, stopping entropy, and uncertainty-review helpers
# ==================================================================================================
H_MAX = float(np.log(2.0))  # 0.6931 nats: a belief of exactly 1/2


def two_of_three(nam):
    """Exact sequential OECD 2-of-3 rule.

    Run two of the three assays uniformly at random; if they agree, stop and classify on that value;
    otherwise run the third and classify by majority. Returns ``(pred, e_tests, unanimous)``.
    """
    nam = np.asarray(nam, dtype=int)
    s = nam.sum(1)
    n = nam.shape[1]
    unanimous = (s == 0) | (s == n)
    pred = (s >= 2).astype(int)
    e_tests = np.where(unanimous, 2.0, 8.0 / 3.0)
    return pred, e_tests, unanimous


def simulate_two_of_three(nam, reps=20000, seed=0):
    """Monte Carlo cross-check of ``two_of_three`` expected assay counts."""
    from itertools import combinations

    nam = np.asarray(nam, dtype=int)
    pairs = list(combinations(range(nam.shape[1]), 2))
    rng = np.random.default_rng(seed)
    pred_ref = (nam.sum(1) >= 2).astype(int)
    counts, agree_all = [], []
    for _ in range(reps):
        k = rng.integers(0, len(pairs), len(nam))
        a = nam[np.arange(len(nam)), [pairs[i][0] for i in k]]
        b = nam[np.arange(len(nam)), [pairs[i][1] for i in k]]
        agree = a == b
        third = nam.sum(1) - a - b
        pred = np.where(agree, a, third)
        assert (pred == pred_ref).all(), "sequential 2-of-3 disagreed with the majority vote"
        counts.append(np.where(agree, 2, 3).mean())
        agree_all.append(agree.mean())
    return {
        "mean assays (simulated)": float(np.mean(counts)),
        "P(pair agrees)": float(np.mean(agree_all)),
    }


def verify_two_of_three(nam):
    """Exhaustively assert that every pair ordering matches the 2-of-3 majority vote."""
    from itertools import combinations

    nam = np.asarray(nam, dtype=int)
    pred, _, _ = two_of_three(nam)
    for i, j in combinations(range(nam.shape[1]), 2):
        a, b = nam[:, i], nam[:, j]
        third = nam.sum(1) - a - b
        seq = np.where(a == b, a, third)
        assert (seq == pred).all(), (i, j)


def binary_entropy(p, eps=1e-12):
    """Binary entropy ``H(p) = -p ln p - (1-p) ln(1-p)`` in nats."""
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return -(p * np.log(p) + (1.0 - p) * np.log1p(-p))


def stopping_uncertainty(b):
    """Per-chemical stopping-belief uncertainty summary table."""
    z = b.z_true.astype(float)
    H_prior = binary_entropy(b.prior_p)
    H_stop = binary_entropy(b.post_stop)
    df = pd.DataFrame({
        "row": np.arange(b.N),
        "ID": b.ctx.data["ID"].to_numpy() if b.ctx is not None else np.arange(b.N),
        "z": z.astype(int),
        "pred": b.pred,
        "cat": b.cat,
        "correct": b.pred == b.z_true,
        "n_tests": b.n_tests.astype(int),
        "ess_prior": b.ESS,
        "ess_stop": b.ess_stop,
        "prior_p": b.prior_p,
        "post_stop": b.post_stop,
        "H_prior": H_prior,
        "H_stop": H_stop,
        "dH": H_prior - H_stop,
        "margin": np.abs(b.post_stop - b.P.THETA),
        "abs_err": np.abs(b.post_stop - z),
    })
    df.insert(0, "model", b.name)
    return df


def ecdf_xy(v):
    """Step coordinates for an empirical CDF, ``F(x) = P(V <= x)``."""
    x = np.sort(np.asarray(v, dtype=float))
    y = np.arange(1, len(x) + 1) / len(x)
    return x, y


def capture_band(h, is_fail):
    """Fraction of failures captured vs fraction reviewed when sorting by descending entropy.

    Returns ``(frac_reviewed, best, worst)``, bounding arbitrary tie-breaking orderings.
    """
    h = np.asarray(h, dtype=float)
    f = np.asarray(is_fail, dtype=bool)
    n, nf = len(h), int(f.sum())
    frac = np.arange(1, n + 1) / n
    best = np.cumsum(f[np.lexsort((~f, -h))]) / nf
    worst = np.cumsum(f[np.lexsort((f, -h))]) / nf
    return frac, best, worst


def separation_stats(dfs, review=(0.10, 0.20, 0.30, 0.50)):
    """Rank-separation statistics (Mann-Whitney AUC, KS, review-budget capture) for stopping entropy."""
    from scipy.stats import mannwhitneyu, ks_2samp

    rows, caps = [], []
    for lab, d in dfs.items():
        hc = d.loc[d.correct, "H_stop"].to_numpy()
        hf = d.loc[~d.correct, "H_stop"].to_numpy()
        u1 = mannwhitneyu(hf, hc, alternative="greater")
        u2 = mannwhitneyu(hf, hc, alternative="two-sided")
        ks = ks_2samp(hf, hc)
        frac, best, worst = capture_band(d["H_stop"].to_numpy(), ~d["correct"].to_numpy())
        gap = float(np.abs(best - worst).max())
        rows.append({
            "model": lab,
            "n correct": len(hc),
            "n failures": len(hf),
            "mean H correct": hc.mean(),
            "mean H failures": hf.mean(),
            "delta": hf.mean() - hc.mean(),
            "AUC": u1.statistic / (len(hf) * len(hc)),
            "KS": ks.statistic,
            "p (one-sided)": u1.pvalue,
            "p (two-sided)": u2.pvalue,
            "distinct H": len(np.unique(np.round(d["H_stop"].to_numpy(), 9))),
            "shared H (correct vs fail)": int(
                len(set(np.round(hc, 9)) & set(np.round(hf, 9)))
            ),
            "capture tie slack": gap,
        })
        for r in review:
            i = int(np.ceil(r * len(d))) - 1
            caps.append({
                "model": lab,
                "reviewed": f"{r:.0%} ({i + 1} of {len(d)})",
                "failures caught": best[i],
                "tie-order slack": worst[i] - best[i],
            })
    return pd.DataFrame(rows)
