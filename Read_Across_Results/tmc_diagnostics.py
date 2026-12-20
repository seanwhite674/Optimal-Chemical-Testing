"""
tmc_diagnostics.py -- the likelihood-dependent diagnostic panels, for the tmc models.

Most of the battery in `ra_diagnostics` / `ra_prior_compare` reads only `Bundle` arrays and so is correct
for any model: `belief_table`, `summary_table`, `calibration`, `failure_table`, `prior_vs_posterior`,
`stopping_uncertainty`, `pattern_rate`, `attribution`, `prior_value_ladder`, `uncertainty_report`,
`separation_stats`, `decay_stats`, `paired_delta`. Those are reused untouched.

Three panels are NOT model-agnostic -- `selection_dependence`, `ig_trace` and `ig_table` all compute
information gain, and the versions in `ra_prior_compare` / `ra_diagnostics` call `ra_models.gains_at`,
which hard-codes a single scalar `P.RHO`. Run on a per-assay or per-analogue model they would return
silently wrong numbers, the same trap `cgr_rho_it` documents for `cgr_diagnostics`. They are reimplemented
here against the model's own likelihood.

Most tmc models have a STATE-INDEPENDENT likelihood -- scalar, per-assay, every leave-one-assay-out
variant, anchor agreement and read-across alike -- so one dispatcher covers them and the traces below
build L1 once per candidate.

`rho_it_seq` is the EXCEPTION and the reason these functions take an `observed` argument. Its kernel is
resharpened after every assay, so its likelihood moves with the state; built once, it would be the s_0
table reported for the whole rollout. What keeps the retrofit cheap is that the kernel reads the
observed SET only -- never the outcomes, never the weights -- so L1 is a pure function of `observed`,
with at most 2^K distinct tables, and no filtering state object is needed.
"""
import os, sys
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import ra_models as M
import ra_diagnostics as D
import tmc_models as T
from ra_models import TEST_COLS
from src_case_based import stopping_threshold


def _seq_parts(ctx, hist):
    """The three per-`hist` matrices `rho_and_L1_seq` needs. Cheap enough to rebuild per call."""
    SM = T.same_matrices(ctx)
    return ({t: SM[t][np.ix_(hist, hist)] for t in TEST_COLS},
            {t: (ctx.Y[t][hist][:, None] == ctx.Y[t][hist][None, :]) for t in TEST_COLS},
            {t: ctx.Y[t][hist] for t in TEST_COLS})


def _seq_kernel(ctx, hist, model, P, observed):
    """kappa^(k) over `hist` for a sequential model, chemically seeded for `rho_it_seq_ct`.

    Slicing the chemical factor to `hist` and multiplying is identical to multiplying on the full
    matrix and then slicing -- (chem * kappa)[h,h] = chem[h,h] * kappa[h,h] -- so this agrees with
    the engine's cached `seq_kernels` path exactly. `verify()` asserts it for both models."""
    SAMEh, _, _ = _seq_parts(ctx, hist)
    K = T.kappa_seq(SAMEh, list(observed), P)
    if model in T._SEQ_CHEM:
        K = K * T.chem_kernel(ctx, P)[np.ix_(hist, hist)]
    return K


def L1_table(ctx, hist, model, P, K=None, observed=()):
    """L1[t][i] = P(Y_t* = 1 | H = i) over `hist`, for any tmc model. `K` lets a caller pass a
    precomputed loao kernel.

    `observed` is the set of assays run so far. Every model except `rho_it_seq` has a
    state-independent likelihood and ignores it; for `rho_it_seq` it selects the state, and the
    default () is s_0."""
    if model in T._SEQ:
        if not observed and P.S0_MODE == "scalar":       # the RHO_S0 fallback, matching rollout_seq
            return {t: M.sigma(ctx.Y[t][hist], P.RHO_S0) for t in TEST_COLS}
        _, same, Yloc = _seq_parts(ctx, hist)
        return T.rho_and_L1_seq(_seq_kernel(ctx, hist, model, P, observed), same, Yloc, P,
                                len(observed))[1]
    if model == "scalar":
        return {t: M.sigma(ctx.Y[t][hist], P.RHO) for t in TEST_COLS}
    if model == "per_test":
        return T.likelihood_per_test(ctx, hist, P)
    if model in T._LOAO:                      # rho_it_loao, its per-assay scale, and the chem kernel
        return T.likelihood_loao(ctx, K if K is not None else T.kappa_for(ctx, model, P), hist, P)
    if model in T._AGREE:                     # anchor agreement through the two-sided link
        return T.likelihood_agree(ctx, K if K is not None else T.kappa_for(ctx, model, P), hist, P)
    if model in T._RA:                        # read-across: chemical kernel, positive rate, bounded link
        return T.likelihood_ra(ctx, K if K is not None else T.kappa_for(ctx, model, P), hist, P)
    raise ValueError(f"L1_table does not cover model {model!r}")


def _kernel_for(ctx, model, P):
    return T.kappa_for(ctx, model, P) if model in T._LOAO + T._AGREE + T._RA else None


# ==================================================================================================
# How much does the step-0 assay valuation depend on WHICH chemical is the candidate?
# ==================================================================================================
def selection_dependence(ctx, model, P):
    """Step-0 information gain of each assay for every held-out candidate, plus a summary.

    Same quantity and columns as `ra_prior_compare.selection_dependence`, so the two are directly
    comparable; only the likelihood differs."""
    K = _kernel_for(ctx, model, P)
    rows = []
    for i in range(ctx.N):
        h = np.array([j for j in range(ctx.N) if j != i])
        z_hist = ctx.z_full[h].astype(float)
        w0 = T.prior_of(P)(ctx, i, h, P)
        L1 = L1_table(ctx, h, model, P, K)
        g, p_k = T.gains_at(w0, z_hist, list(TEST_COLS), L1)
        rows.append({"i": i, "p_k": p_k, **g, "argmax": max(g, key=g.get)})
    df = pd.DataFrame(rows)
    counts = df["argmax"].value_counts()
    summary = {"model": model, "distinct first assays": int(df["argmax"].nunique()),
               "modal first assay": counts.index[0],
               "modal share": float(counts.iloc[0] / len(df)),
               "prior belief sd": float(df["p_k"].std()),
               **{f"IG {t} cv": float(df[t].std() / df[t].mean()) for t in TEST_COLS}}
    return df, summary


def compare_selection_dependence(ctx, models):
    """`models` = {label: (model_name, P)}. Prints the side-by-side and the first-assay counts."""
    out, frames = [], {}
    for lab, (m, P) in models.items():
        df, s = selection_dependence(ctx, m, P)
        frames[lab] = df; out.append({**s, "model": lab})
    print(pd.DataFrame(out).round(4).to_string(index=False))
    print("\ncv = sd / mean of the step-0 information gain across the candidates: how much the value of")
    print("an assay depends on WHICH chemical is being assessed.\n")
    for lab, df in frames.items():
        c = df["argmax"].value_counts().reindex(TEST_COLS).fillna(0).astype(int)
        print(f"  {lab:14} first assay chosen: " + "  ".join(f"{t} {c[t]:3d}" for t in TEST_COLS))
    return frames


# ==================================================================================================
# The value of every remaining assay at every state of a forced-all rollout
# ==================================================================================================
def ig_trace(ctx, model, P, n_tests_check=None):
    """One row per (candidate, state, still-remaining assay), with the same columns as
    `ra_prior_compare.ig_trace` so `decay_stats` works on it unchanged.

    Forced-all, so every candidate appears at every state -- under the stopping rule the later states
    would otherwise be a biased subsample. `stop_step` records where the KL rule WOULD fire, and
    min(stop_step, 3) must equal the stopping bundle's n_tests: testing the rule changes neither w nor
    L1, so the forced-all path is a prefix-extension of the stopping path. For the state-independent
    models that is a corollary of the likelihood being fixed; for `rho_it_seq` it is a genuine
    empirical check, which is what `n_tests_check` is for.

    `rho_it_seq` rebuilds L1 after every observation. Skipping that would report its s_0 table for the
    whole rollout -- the trap this module's header warns about."""
    K = _kernel_for(ctx, model, P)
    seq = model in T._SEQ
    rows = []
    for i in range(ctx.N):
        start = len(rows)
        h = np.array([j for j in range(ctx.N) if j != i])
        z_hist = ctx.z_full[h].astype(float)
        observed = []
        L1 = L1_table(ctx, h, model, P, K)
        w = T.prior_of(P)(ctx, i, h, P).copy()
        remaining, k, stop_step = list(TEST_COLS), 0, None
        while remaining:
            g, p_k = T.gains_at(w, z_hist, remaining, L1)
            best = max(remaining, key=lambda t: g[t])
            thr = stopping_threshold(p_k, P.GAMMA, P.THETA)
            if stop_step is None and k >= P.MIN_TESTS and g[best] < thr:
                stop_step = k
            for t in remaining:
                rows.append({"i": i, "step": k, "assay": t, "ig": g[t], "chosen": t == best,
                             "p_k": p_k, "thr": thr, "max_ig": g[best]})
            v = int(ctx.Y[best][i])
            w = w * (L1[best] if v == 1 else (1.0 - L1[best]))
            s = w.sum()
            assert s > 0.0, f"analogue weight annihilated by {best}={v} (candidate {i})"
            w = w / s
            remaining.remove(best); k += 1
            if seq:
                observed.append(best)
                L1 = L1_table(ctx, h, model, P, K, observed=observed)   # rho at the new state
        n_i = len(TEST_COLS) if stop_step is None else stop_step
        for r in rows[start:]:
            r["stop_step"] = n_i
        if n_tests_check is not None:
            assert n_i == int(n_tests_check[i]), (i, n_i, int(n_tests_check[i]))
    return pd.DataFrame(rows)


def path_ig_trace(ctx, model, P, paths):
    """`ig_trace` along a GIVEN sequence of assays per candidate, stopping where that sequence stops.

    Same columns minus `stop_step` -- the path already ends where the run ended -- plus `n_tests`.
    The twin of `src_diagnostics.path_ig_trace`, for the tmc tree.

    `paths[i]` is the ordered list of assays candidate `i` actually ran; for a nested run that is
    `res["tests_run"][i]`, whose insertion order is the testing order. Rows exist only for states
    that actually occurred, so the trace thins with depth and shows the stopping directly instead of
    through a separate `stop_step` column.

    Two things this does NOT assume. It does not assume the path is greedy, so a lookahead run is
    drawn correctly; and it does not assume the path matches the greedy argmax AT THIS `P`, which a
    per-fold-tuned run's need not, so `chosen` marks what the run ran and `max_ig` records what the
    highest-gain assay was worth. Compare the two to see how often they part.

    PROVENANCE. Only the ORDERING comes from the run. Outcomes are read from `ctx.Y`, and the gains
    are recomputed here at `P` -- normally the modal fold setting, with the FULL-PANEL library -- so
    the heights carry the same caveat as `ig_trace`: descriptive of one setting, not out-of-fold."""
    K = _kernel_for(ctx, model, P)
    seq = model in T._SEQ
    rows = []
    for i in range(ctx.N):
        h = np.array([j for j in range(ctx.N) if j != i])
        z_hist = ctx.z_full[h].astype(float)
        observed = []
        L1 = L1_table(ctx, h, model, P, K)
        w = T.prior_of(P)(ctx, i, h, P).copy()
        remaining = list(TEST_COLS)
        for k, took in enumerate(paths[i]):
            assert took in remaining, f"candidate {i} ran {took} twice"
            g, p_k = T.gains_at(w, z_hist, remaining, L1)
            thr = stopping_threshold(p_k, P.GAMMA, P.THETA)
            for t in remaining:
                rows.append({"i": i, "step": k, "assay": t, "ig": g[t], "chosen": t == took,
                             "p_k": p_k, "thr": thr, "max_ig": g[max(remaining, key=lambda u: g[u])],
                             "n_tests": len(paths[i])})
            v = int(ctx.Y[took][i])                        # the real outcome, from the data
            w = w * (L1[took] if v == 1 else (1.0 - L1[took]))
            s = w.sum()
            assert s > 0.0, f"analogue weight annihilated by {took}={v} (candidate {i})"
            w = w / s
            remaining.remove(took)
            if seq:
                observed.append(took)
                L1 = L1_table(ctx, h, model, P, K, observed=observed)   # rho at the new state
    return pd.DataFrame(rows)


# ==================================================================================================
# Induced assay value per mechanism, against the expert reference
# ==================================================================================================
def ig_table(ctx, model, P):
    """The model's mean step-0 information gain per assay, grouped by mechanism (IG* = argmax). Same
    shape as `ra_diagnostics.ig_table`, so `expert_alignment` consumes it unchanged."""
    K = _kernel_for(ctx, model, P)
    IG = []
    for i in range(ctx.N):
        h = np.array([j for j in range(ctx.N) if j != i])
        z_hist = ctx.z_full[h].astype(float)
        g, _ = T.gains_at(T.prior_of(P)(ctx, i, h, P), z_hist, list(TEST_COLS),
                          L1_table(ctx, h, model, P, K))
        IG.append(g)
    rows = []
    for tok in D.MECH_TOKENS:
        mem = [i for i in range(ctx.N) if tok in ctx.class_sets[i]]
        if not mem:
            continue
        gt = {t: float(np.mean([IG[i][t] for i in mem])) for t in TEST_COLS}
        rows.append({"mechanism": tok, **{t: round(gt[t], 4) for t in TEST_COLS},
                     "IG*": max(gt, key=gt.get)})
    return pd.DataFrame(rows)


def rho_summary(ctx, model, P, observed=()):
    """What rho actually looks like per assay: the mean, the spread across analogues, the number of
    DISTINCT values it takes, the mean split by the anchor's own outcome, and the share of analogues
    whose outcome transfers FLIPPED (rho < 0), also split by outcome. Only the per-analogue models can
    produce a spread at all; for scalar and per-assay these are constants.

    The by-outcome split is the diagnostic for whether the panel's positive bias is driving rho rather
    than local structure: on a majority-positive panel `a_{i,t}` is systematically higher for positive
    anchors, so a large gap between the two `mean rho | y_it` columns is a base-rate artefact, not
    evidence of local reliability. `distinct rho` is the achieved resolution, to be read against the
    2^(K-1) (or 2^K with the label term) ceiling.

    `observed` selects the state for `rho_it_seq`, whose rho moves as assays are run; the default ()
    is s_0. Every other model ignores it. Running this at (), then at one assay, then at two, is how
    the 2 / 4 / 8 resolution ladder of transfer_sequential_rho_it.md S4.1 gets reported."""
    K = _kernel_for(ctx, model, P)
    keys = ("mean", "sd", "nuniq", "mean0", "mean1", "neg0", "neg1")
    acc = {t: {k: [] for k in keys} for t in TEST_COLS}
    for i in range(ctx.N):
        h = np.array([j for j in range(ctx.N) if j != i])
        if model in T._LOAO:          # every loao variant, whichever kernel and scale it uses
            rho = T.rho_loao(ctx, K, h, P)
        elif model in T._AGREE:       # anchor agreement through the two-sided link
            rho = T.rho_agree(ctx, K, h, P)
        elif model in T._RA:          # read-across: positive rate through the bounded link
            rho = T.rho_ra(ctx, K, h, P)
        elif model in T._SEQ:         # sequential: anchor agreement at the requested state
            _, same, Yloc = _seq_parts(ctx, h)
            rho, _ = T.rho_and_L1_seq(_seq_kernel(ctx, h, model, P, observed), same, Yloc, P,
                                      len(observed))
        elif model == "per_test":
            rt = T.rho_per_test(P); rho = {t: np.full(len(h), rt[t]) for t in TEST_COLS}
        else:
            rho = {t: np.full(len(h), float(P.RHO)) for t in TEST_COLS}
        for t in TEST_COLS:
            y = ctx.Y[t][h]
            acc[t]["mean"].append(rho[t].mean()); acc[t]["sd"].append(rho[t].std())
            # cluster at 9 dp: distinct DECISION values, not float noise
            acc[t]["nuniq"].append(len(np.unique(np.round(rho[t], 9))))
            for v, mkey, nkey in ((0, "mean0", "neg0"), (1, "mean1", "neg1")):
                m = y == v
                acc[t][mkey].append(float(rho[t][m].mean()) if m.any() else np.nan)
                acc[t][nkey].append(float((rho[t][m] < 0).mean()) if m.any() else np.nan)
    return pd.DataFrame([{"assay": t, "mean rho": float(np.mean(acc[t]["mean"])),
                          "sd rho across analogues": float(np.mean(acc[t]["sd"])),
                          "distinct rho": float(np.mean(acc[t]["nuniq"])),
                          "mean rho | y_it=0": float(np.nanmean(acc[t]["mean0"])),
                          "mean rho | y_it=1": float(np.nanmean(acc[t]["mean1"])),
                          "% rho<0 | y_it=0": 100 * float(np.nanmean(acc[t]["neg0"])),
                          "% rho<0 | y_it=1": 100 * float(np.nanmean(acc[t]["neg1"]))}
                         for t in TEST_COLS])
