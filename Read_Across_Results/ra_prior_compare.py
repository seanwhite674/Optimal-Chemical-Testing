"""
ra_prior_compare.py -- the two-model comparison that section 1.1 argues from.

`ra_diagnostics` scores each model on its own. This module compares them, and it is built around one
methodological constraint:

    A uniform prior is not a NEUTRAL baseline in weight space, it is the MAXIMALLY SPREAD one.
    Its ESS is N-1 for every chemical and its prior belief is the base rate for every chemical, both
    by construction. So any statistic of the weights (spread, concentration, ESS, max w_i) ranks the
    two models before a single chemical is looked at -- that is a definition, not a finding.

    A uniform prior IS a legitimate baseline in belief space and in policy space, because there the
    yardstick is external (the held-out truth). So: compare on OUTCOMES, and use the weights only to
    explain individual cases.

`ess_is_definitional` states that constraint with the numbers attached; everything else here obeys it.

The comparison therefore has three parts:

  Claim A  belief     -- Brier / ECE / FP / FN, via ra_diagnostics
  Claim B  policy     -- regret, ordering AULC, assays spent, PAIRED over the same chemicals
  Claim C  mechanism  -- `selection_dependence`: under a uniform prior every quantity in `gains_at`
                         is a mean over `hist`, so the assay valuation barely depends on which
                         chemical is the candidate. The read-across prior is what makes the testing
                         protocol case-specific at all.

and one attribution layer. `pattern_rate` gives the empirical P(toxic | exact assay pattern) -- the
read-out of the assays with no chemistry in it -- and the uniform model tracks it closely, which
`pattern_check` verifies. With that reference in place every failure splits three ways: the assays
pointed the right way and the chemical prior overrode them (the prior cost the case), the assays
pointed the wrong way and the prior rescued it (the prior earned its keep), or neither could have
got it (misleading data).
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import ra_models as M
import ra_diagnostics as D
from ra_models import TEST_COLS
from src_case_based import kl_bernoulli, stopping_threshold

BLUE, RED, GREY = "#4C72B0", "#C44E52", "0.45"


# ==================================================================================================
# The fairness constraint, stated with numbers
# ==================================================================================================
def ess_is_definitional(b_u, b_c):
    """Why section 1.1 does NOT compare the spread of the prior weights between the two models."""
    print("prior weights, by construction:")
    print(pd.DataFrame([
        {"model": b.name, "prior ESS (mean)": float(np.mean(b.ESS)),
         "prior ESS (sd)": float(np.std(b.ESS)), "max w_i (mean)": float(np.mean(b.maxw)),
         "prior belief (sd)": float(np.std(b.prior_p))}
        for b in (b_u, b_c)]).round(4).to_string(index=False))
    print(f"\nthe uniform prior has ESS = {b_u.ESS[0]:.1f} and prior belief = "
          f"{b_u.prior_p.mean():.4f} for EVERY chemical (sd {np.std(b_u.prior_p):.2e}) -- it is the\n"
          "maximally spread prior, so it loses any spread comparison before the data is seen.\n"
          "Ranking the models on weight spread would restate the definition. The comparisons below\n"
          "are all against the held-out truth instead; the weights appear only to explain single cases.")


# ==================================================================================================
# Claim C -- how much does the assay CHOICE depend on which chemical is the candidate?
# ==================================================================================================
def selection_dependence(ctx, spec, P):
    """Step-0 information gain of each assay, for every held-out candidate.

    Under the uniform prior every quantity in `gains_at` is a mean over `hist`:
      p_k = mean(z_hist),  P(Y_t = 1) = mean(l1),  and both hypothetical posteriors are ratios of
    such means. The candidate enters ONLY by removing one row of N, so the ranking -- and therefore
    the first assay, which is exactly argmax IG at s_0 since MIN_TESTS >= 1 -- is nearly the same for
    every chemical. The chemically-informed prior reweights `hist` per candidate, so its ranking is
    genuinely case-specific.

    Returns (per-candidate IG DataFrame, summary dict)."""
    rows = []
    for i in range(ctx.N):
        h = np.array([j for j in range(ctx.N) if j != i])
        z_hist = ctx.z_full[h].astype(float)
        Yloc = {t: ctx.Y[t][h] for t in TEST_COLS}
        w0 = spec.prior(ctx, i, h, P)
        g, p_k = M.gains_at(w0, z_hist, list(TEST_COLS), Yloc, P)
        rows.append({"i": i, "p_k": p_k, **g, "argmax": max(g, key=g.get)})
    df = pd.DataFrame(rows)
    counts = df["argmax"].value_counts()
    summary = {"model": spec.name, "distinct first assays": int(df["argmax"].nunique()),
               "modal first assay": counts.index[0],
               "modal share": float(counts.iloc[0] / len(df)),
               "prior belief sd": float(df["p_k"].std()),
               **{f"IG {t} cv": float(df[t].std() / df[t].mean()) for t in TEST_COLS}}
    return df, summary


def ig_trace(ctx, spec, P, n_tests_check=None):
    """The value of every REMAINING assay at every state of a FORCED-ALL rollout.

    `selection_dependence` above reports step 0 only, because step 0 is where the first assay is chosen.
    This walks the whole rollout, so the question "does the case-specificity survive the first
    observation, or does it wash out once evidence arrives?" can be answered.

    Forced-all, deliberately. Under the stopping rule only 68 of 167 chemicals (uniform) and 61
    (chem_prior) ever reach s_2, so conditioning on the survivors would make the later steps a biased
    subsample of a shrinking population. Forcing all three assays keeps all 167 in every panel -- the
    same device the ordering AULC already uses -- and `stop_step` records where the KL rule WOULD first
    have fired, so the honest stopping point can still be marked.

    Returns one row per (candidate, step, still-remaining assay):

      i step assay  ig  chosen  p_k  thr  max_ig  stop_step

    with `thr` the KL stopping threshold at that state (it depends on p_k, so it is per candidate and
    per step), `max_ig` the step's best IG repeated across its rows, and `stop_step` in {1, 2, 3}.

    `n_tests_check` -- pass a stopping bundle's `n_tests` to assert the trace agrees with it. Up to the
    stopping point the forced and stopping rollouts are bit-identical, because testing the stopping rule
    does not change the update, so min(stop_step, 3) must equal n_tests exactly."""
    rows = []
    for i in range(ctx.N):
        start = len(rows)                                      # this candidate's slice of `rows`
        h = np.array([j for j in range(ctx.N) if j != i])
        z_hist = ctx.z_full[h].astype(float)
        Yloc = {t: ctx.Y[t][h] for t in TEST_COLS}
        w = spec.prior(ctx, i, h, P).copy()
        remaining, k, stop_step = list(TEST_COLS), 0, None
        while remaining:
            g, p_k = M.gains_at(w, z_hist, remaining, Yloc, P)
            best = max(remaining, key=lambda t: g[t])
            thr = stopping_threshold(p_k, P.GAMMA, P.THETA)
            if stop_step is None and k >= P.MIN_TESTS and g[best] < thr:
                stop_step = k                                  # where the rule would fire; not obeyed
            for t in remaining:
                rows.append({"i": i, "step": k, "assay": t, "ig": g[t], "chosen": t == best,
                             "p_k": p_k, "thr": thr, "max_ig": g[best]})
            v = int(ctx.Y[best][i])                            # observe, exactly as M.rollout does
            l1 = M.sigma(Yloc[best], P.RHO)
            w = w * (l1 if v == 1 else (1.0 - l1))
            s = w.sum()
            assert s > 0.0, f"analogue weight annihilated by {best}={v} (candidate {i})"
            w = w / s
            remaining.remove(best); k += 1
        n_i = len(TEST_COLS) if stop_step is None else stop_step
        for r in rows[start:]:
            r["stop_step"] = n_i
        if n_tests_check is not None:
            assert n_i == int(n_tests_check[i]), (i, n_i, int(n_tests_check[i]))
    return pd.DataFrame(rows)


def _band(ax, df, value, col, label, lo=10, hi=90):
    """Per-chemical lines at low alpha, plus the median and a 10-90th percentile band. 167 raw lines
    per model is spaghetti; the band is what actually carries a comparison."""
    steps = sorted(df["step"].unique())
    wide = df.pivot_table(index="i", columns="step", values=value)
    for _, row in wide.iterrows():
        ax.plot(steps, row.to_numpy(), "-", color=col, lw=0.5, alpha=0.08, zorder=1)
    med = [wide[s].median() for s in steps]
    ax.fill_between(steps, [np.percentile(wide[s], lo) for s in steps],
                    [np.percentile(wide[s], hi) for s in steps], color=col, alpha=0.16, zorder=2)
    ax.plot(steps, med, "-o", color=col, lw=2.2, markersize=6, label=label, zorder=4,
            markeredgecolor="white", markeredgewidth=0.8)
    return wide


def decay_stats(traces, ctx=None, floor=1e-8):
    """The numbers behind the per-state decay figure. The figure itself is drawn in the notebook, so its
    layout stays editable there; only the analysis lives here.

    Per model and state: the median value of the best remaining assay, the p10-p90 spread in decades,
    the number of DISTINCT valuations across the candidates, and which assay was selected how often.

    The spread is the per-state analogue of the IG cv in `selection_dependence`: how much the value of
    the next assay depends on which chemical is being assessed. The distinct-value count is the sharper
    statistic -- under a flat prior the rollout is a deterministic function of the held-out chemical's
    (z_i, y_i1, y_i2, y_i3) profile, so it collapses onto one class per profile (see `n_profiles`)."""
    steps = sorted(traces[list(traces)[0]]["step"].unique())
    stats, chosen = {}, []
    for lab, df in traces.items():
        wide = df.drop_duplicates(["i", "step"]).pivot(index="i", columns="step", values="max_ig")
        stats[lab] = {f"s_{s}": {
            "median": float(wide[s].median()),
            "p10-p90 decades": float(np.log10(np.percentile(wide[s], 90) /
                                              max(np.percentile(wide[s], 10), floor))),
            # distinct DECISION STATES, not float noise: cluster at 3 decimals of log10
            "distinct values": float(len(np.unique(
                np.round(np.log10(np.clip(wide[s].to_numpy(), floor, None)), 3))))} for s in steps}
        sel = df[df["chosen"]]
        for s in steps:
            c = sel[sel["step"] == s]["assay"].value_counts()
            chosen.append({"model": lab, "state": f"s_{s}",
                           **{t: int(c.get(t, 0)) for t in TEST_COLS}})
    print(pd.DataFrame({lab: {f"{s} {k}": v for s, d in st.items() for k, v in d.items()}
                        for lab, st in stats.items()}).round(4).to_string())
    print("\n'p10-p90 decades' is the spread in orders of magnitude: how much the value of the next")
    print("assay depends on WHICH chemical is being assessed, at that state.")
    print("\n'distinct values' is how many different valuations the model produces across the "
          f"{len(traces[list(traces)[0]]['i'].unique())} chemicals.")
    if ctx is not None:
        print("Under a flat prior the rollout is a deterministic function of the held-out chemical's")
        print(f"(z_i, y_i1, y_i2, y_i3) profile -- of which this data has {n_profiles(ctx)} -- so the "
              "whole protocol")
        print("collapses onto one class per profile rather than one strategy per chemical.")
    print("\nassay selected at each state (this is what the figure's colour shows):")
    print(pd.DataFrame(chosen).to_string(index=False))
    return stats


def uncertainty_report(dfs, confident=0.25):
    """The numbers behind the stopping-uncertainty figures. `dfs` = {label: stopping_uncertainty(b)}.

    The question worth answering is not "how uncertain is the model" in the abstract but **whether its
    own uncertainty is a usable triage signal**: if it stops with visibly higher entropy on the cases it
    gets wrong, low-confidence calls can be flagged for follow-up and the failures are at least
    self-announcing. If failures are as confident as successes, the model is confidently wrong and its
    uncertainty carries no operational warning.

    `confident` is the margin |p - THETA| beyond which a call counts as confident, so a failure past it
    is a CONFIDENTLY WRONG one (0.25 => belief below 0.25 or above 0.75)."""
    from scipy.stats import mannwhitneyu
    all_df = pd.concat(dfs.values(), ignore_index=True)

    def block(d):
        h = d["H_stop"].to_numpy()
        return {"n": len(d), "mean H": h.mean(), "median H": float(np.median(h)),
                "sd H": h.std(ddof=1) if len(d) > 1 else np.nan,
                "min H": h.min(), "max H": h.max(),
                "mean |err|": d["abs_err"].mean(), "mean assays": d["n_tests"].mean(),
                "mean ESS_stop": d["ess_stop"].mean()}

    print(f"entropy of the stopping belief, H(p) in nats  (max = ln 2 = {D.H_MAX:.4f} at p = 0.5)\n")
    rows = []
    for lab, d in dfs.items():
        for grp, sub in (("all", d), ("correct", d[d.correct]), ("failures", d[~d.correct]),
                         ("  FP", d[d.cat == "FP"]), ("  FN", d[d.cat == "FN"])):
            if len(sub):
                rows.append({"model": lab, "group": grp, **block(sub)})
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    print("\nis the model's own uncertainty a usable warning? (failures vs correct calls)")
    out = []
    for lab, d in dfs.items():
        hc = d.loc[d.correct, "H_stop"].to_numpy(); hf = d.loc[~d.correct, "H_stop"].to_numpy()
        p = float(mannwhitneyu(hf, hc, alternative="two-sided").pvalue) if len(hf) and len(hc) else np.nan
        conf_wrong = int((d.loc[~d.correct, "margin"] > confident).sum())
        out.append({"model": lab, "mean H correct": hc.mean(), "mean H failures": hf.mean(),
                    "delta": hf.mean() - hc.mean(), "mann-whitney p": p,
                    f"failures with margin > {confident}": conf_wrong,
                    "of failures": len(hf),
                    "confidently wrong %": 100.0 * conf_wrong / max(len(hf), 1)})
    print(pd.DataFrame(out).round(4).to_string(index=False))
    print("\ndelta > 0 means the model stops LESS certain on the cases it gets wrong -- i.e. its own")
    print("uncertainty flags its failures, and a confidence threshold could triage them for follow-up.")

    print("\nhow much uncertainty the assays actually removed (nats):")
    print(pd.DataFrame([{"model": lab, "group": grp,
                         "H prior": sub["H_prior"].mean(), "H stop": sub["H_stop"].mean(),
                         "dH": sub["dH"].mean(),
                         "% of prior H removed": 100.0 * sub["dH"].mean() / sub["H_prior"].mean()}
                        for lab, d in dfs.items()
                        for grp, sub in (("all", d), ("correct", d[d.correct]),
                                         ("failures", d[~d.correct])) if len(sub)]
                      ).round(4).to_string(index=False))

    print("\nevery failure, most confident first (these are the ones that need defending):")
    f = all_df[~all_df.correct].sort_values(["model", "H_stop"])
    print(f[["model", "row", "ID", "z", "cat", "n_tests", "prior_p", "post_stop",
             "H_stop", "margin", "abs_err", "ess_stop"]].round(3).to_string(index=False))
    return all_df


def ecdf_xy(v):
    """Step coordinates for an empirical CDF, F(x) = fraction of v at or below x. Plotted with
    `drawstyle="steps-post"`, which is exact under ties -- a flat prior produces only a handful of
    distinct entropies, and the visible steps are the honest rendering of that."""
    x = np.sort(np.asarray(v, dtype=float))
    y = np.arange(1, len(x) + 1) / len(x)
    return x, y


def capture_band(h, is_fail):
    """Fraction of failures caught against fraction of the panel reviewed, flagging the most uncertain
    chemicals first.

    Returned as bounds rather than one curve, because `H` is heavily tied under a flat prior (5 distinct
    values across 167 chemicals) and in general the flagging order within a tie group is arbitrary. The
    two extreme orderings -- failures first and failures last within each group -- bound every possible
    ordering.

    On this data the bounds COINCIDE exactly (max gap 0.0): no entropy value is shared between a correct
    call and a failure, so every tie group is homogeneous and its internal order cannot change the
    capture. For the flat prior that follows from the profile determinism of Claim C -- a profile fixes
    both `H` and the outcome, so a tied group is all-correct or all-wrong; for the read-across prior `H`
    is effectively continuous (163 distinct values of 167) so exact cross-group ties do not arise. The
    bounds are kept because that is a property of this dataset, not a guarantee.

    Returns (frac_reviewed, best, worst)."""
    h = np.asarray(h, dtype=float); f = np.asarray(is_fail, dtype=bool)
    n, nf = len(h), int(f.sum())
    frac = np.arange(1, n + 1) / n
    best = np.cumsum(f[np.lexsort((~f, -h))]) / nf      # within a tie group, failures flagged first
    worst = np.cumsum(f[np.lexsort((f, -h))]) / nf      # within a tie group, failures flagged last
    return frac, best, worst


def separation_stats(dfs, review=(0.10, 0.20, 0.30, 0.50)):
    """The numbers behind the separation figure: how well the stopping entropy tells failures from
    correct calls.

    AUC is the headline. It is P(a random failure is more uncertain than a random correct call), it is
    the Mann-Whitney U statistic normalised -- so it is the effect size behind the p-value rather than a
    separate quantity -- and 0.5 means no signal at all. It needs no reference to the entropy scale,
    which makes it the number to quote.

    `review` gives the operational reading: flag that fraction of the panel, most uncertain first, and
    catch this share of the model's failures (as bounds, because of the ties)."""
    from scipy.stats import mannwhitneyu, ks_2samp
    rows, caps = [], []
    for lab, d in dfs.items():
        hc = d.loc[d.correct, "H_stop"].to_numpy(); hf = d.loc[~d.correct, "H_stop"].to_numpy()
        u1 = mannwhitneyu(hf, hc, alternative="greater")
        u2 = mannwhitneyu(hf, hc, alternative="two-sided")
        ks = ks_2samp(hf, hc)
        rows.append({"model": lab, "n correct": len(hc), "n failures": len(hf),
                     "mean H correct": hc.mean(), "mean H failures": hf.mean(),
                     "delta": hf.mean() - hc.mean(),
                     "AUC": u1.statistic / (len(hf) * len(hc)),
                     "KS": ks.statistic, "p (one-sided)": u1.pvalue, "p (two-sided)": u2.pvalue,
                     "distinct H": len(np.unique(np.round(d["H_stop"].to_numpy(), 9)))})
        frac, best, worst = capture_band(d["H_stop"].to_numpy(), ~d["correct"].to_numpy())
        gap = float(np.abs(best - worst).max())
        for r in review:
            i = int(np.ceil(r * len(d))) - 1
            caps.append({"model": lab, "reviewed": f"{r:.0%} ({i + 1} of {len(d)})",
                         "failures caught": best[i],
                         "tie-order slack": worst[i] - best[i]})
        rows[-1]["shared H (correct vs fail)"] = int(
            len(set(np.round(hc, 9)) & set(np.round(hf, 9))))
        rows[-1]["capture tie slack"] = gap
    print("does the stopping entropy separate failures from correct calls?\n")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print("\nAUC = P(a random failure is more uncertain than a random correct call); 0.5 = no signal.")
    print("It is the Mann-Whitney statistic normalised, so it IS the effect size behind the p-value.")
    print("\noperational reading -- flag the most uncertain chemicals for follow-up:")
    print(pd.DataFrame(caps).round(3).to_string(index=False))
    print("\n'tie-order slack' is 0 everywhere and 'shared H' is 0 for both models: no entropy value is")
    print("shared between a correct call and a failure, so every tied group is homogeneous and the")
    print("capture curve is exactly determined rather than an artefact of the sort order. (For the flat")
    print("prior that follows from the profile determinism of Claim C; for the read-across prior H is")
    print("effectively continuous.) The bounds are still computed, since that is a property of this")
    print("dataset and not a guarantee.")
    return pd.DataFrame(rows)


def n_profiles(ctx):
    """The number of distinct (z_i, y_i1, y_i2, y_i3) profiles in the data. This is the exact ceiling on
    how many different testing strategies a FLAT prior can express: with uniform weights the only thing
    distinguishing one held-out candidate from another is which row was removed from the historical
    set, so two candidates with the same profile get the same protocol."""
    return len(set(zip(ctx.z_full.tolist(), *[ctx.Y[t].tolist() for t in TEST_COLS])))


def plot_stopping_margin(traces, n_tests=None, show=True):
    """Panel (b) -- the same trace against the KL stopping boundary. HELD FOR THE STOPPING-RULE SECTION.

    The threshold `thr` depends on p_k, so it is different for every chemical at every step and
    overlaying it as a second cloud is unreadable. Plotted as the MARGIN

        log10( max_t IG_t / thr )

    a single horizontal line at 0 is the stopping boundary: above it the rule continues, below it the
    rule fires. The marker on each line is where that chemical actually stopped."""
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    allv = []
    n_models = len(traces)
    for j, ((lab, df), col) in enumerate(zip(traces.items(), (GREY, BLUE, RED, "#DD8452"))):
        d = df.copy()
        d["v"] = np.log10(np.clip(d["max_ig"], 1e-12, None) / np.clip(d["thr"], 1e-12, None))
        allv.append(d["v"].to_numpy())
        wide = _band(ax, d, "v", col, lab)
        # stop_step = k is the state s_k at which the rule fired, and k assays had been run by then, so
        # the marker sits at x = stop_step. A chemical that ran all three never fired and gets no marker.
        # Each model's markers are staggered in x, or the grey ones vanish under the grey median line.
        dx = 0.10 * (j - (n_models - 1) / 2) + 0.10
        first = d.drop_duplicates("i").set_index("i")
        pts = [(int(r.stop_step), wide.loc[i, int(r.stop_step)])
               for i, r in first.iterrows() if int(r.stop_step) in wide.columns]
        ax.scatter([p[0] + dx for p in pts], [p[1] for p in pts], s=20, color=col, alpha=0.75,
                   zorder=6, marker="x", linewidths=1.1)
    # outliers run to +6 decades and would compress the boundary region to invisibility
    v = np.concatenate(allv)
    lo, hi = np.percentile(v, 1), np.percentile(v, 99)
    pad = 0.12 * (hi - lo)
    ax.set_ylim(min(lo - pad, -0.6), hi + pad)
    ax.axhline(0.0, color="0.35", ls="--", lw=1.2, zorder=5)
    ax.text(0.015, 0.10, "CONTINUE", fontsize=8, color="0.35", va="bottom",
            transform=ax.get_yaxis_transform())
    ax.text(0.015, -0.10, "STOP", fontsize=8, color="0.35", va="top",
            transform=ax.get_yaxis_transform())
    steps = sorted(traces[list(traces)[0]]["step"].unique())
    ax.set_xticks(steps); ax.set_xticklabels([f"$s_{s}$" for s in steps])
    ax.set_xlabel("state (assays already observed)")
    ax.set_ylabel(r"$\log_{10}\left(\max_t \mathrm{IG}_t \,/\, \mathrm{threshold}\right)$")
    ax.set_title("distance from the KL stopping boundary\n"
                 "(0 = the rule fires;  × = where that chemical actually stopped)", fontsize=10)
    ax.legend(frameon=False, loc="upper right"); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    if show:
        plt.show()
    rows = []
    for lab, df in traces.items():
        d = df.drop_duplicates(["i", "step"])
        r = {"model": lab}
        for s in steps:
            sub = d[d["step"] == s]
            r[f"below boundary @ s_{s}"] = int((sub["max_ig"] < sub["thr"]).sum())
        r["stopped at 1"] = int((df.drop_duplicates("i")["stop_step"] == 1).sum())
        rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nMIN_TESTS = 1, so the rule cannot fire at s_0 however small the gain: 'below boundary @ s_0'")
    print("is counted but never acted on. 'below boundary @ s_1' is what determines 'stopped at 1', and")
    print("it must reconcile with the failure-by-depth table.")
    return pd.DataFrame(rows)


def compare_selection_dependence(ctx, models):
    """`models` = {label: (spec, P)}. Prints the side-by-side and the per-assay IG spread."""
    out, frames = [], {}
    for lab, (spec, P) in models.items():
        df, s = selection_dependence(ctx, spec, P)
        frames[lab] = df; out.append({**s, "model": lab})
    print(pd.DataFrame(out).round(4).to_string(index=False))
    print("\ncv = sd / mean of the step-0 information gain across the 167 candidates: how much the")
    print("value of an assay depends on WHICH chemical is being assessed.\n")
    for lab, df in frames.items():
        c = df["argmax"].value_counts().reindex(TEST_COLS).fillna(0).astype(int)
        print(f"  {lab:11} first assay chosen: " + "  ".join(f"{t} {c[t]:3d}" for t in TEST_COLS))
    return frames


# ==================================================================================================
# The assays-alone reference: P(toxic | exact assay pattern)
# ==================================================================================================
def pattern_rate(ctx):
    """For each chemical, the toxic fraction of the OTHER chemicals sharing its exact
    (NAM1, NAM2, NAM3) pattern -- leave-one-out, so it is comparable with the models.

    This is the empirical read-out of the assays with no chemistry in it, and it is the reference the
    attribution below uses for 'did the assays point the right way'."""
    Y = np.column_stack([ctx.Y[t] for t in TEST_COLS])
    z = ctx.z_full.astype(float)
    rate = np.full(ctx.N, np.nan); n_exact = np.zeros(ctx.N, dtype=int)
    for i in range(ctx.N):
        m = (Y == Y[i]).all(1)
        m[i] = False                                        # leave the candidate out of its own rate
        n_exact[i] = int(m.sum())
        if m.any():
            rate[i] = float(z[m].mean())
    return rate, n_exact


def pattern_table(ctx):
    """One row per observed assay pattern: how many chemicals carry it and what fraction are toxic."""
    Y = np.column_stack([ctx.Y[t] for t in TEST_COLS])
    z = ctx.z_full.astype(float)
    rows = []
    for pat in sorted({tuple(r) for r in Y}):
        m = (Y == np.array(pat)).all(1)
        rows.append({"pattern": "".join(map(str, pat)), "n": int(m.sum()),
                     "toxic": int(z[m].sum()), "P(toxic|pattern)": float(z[m].mean())})
    df = pd.DataFrame(rows).sort_values("P(toxic|pattern)", ascending=False).reset_index(drop=True)
    return df


def pattern_check(b_u, rate):
    """Is the uniform model really 'what the assays alone say'? Correlate its belief with the
    empirical pattern rate. `post_all` is the honest comparison -- it has seen all three assays, which
    is what defines a pattern -- and `post_stop` is reported beside it for context."""
    ok = ~np.isnan(rate)
    rows = []
    for lab, p in (("post_all (all 3 assays)", b_u.post_all), ("post_stop (stopping rule)", b_u.post_stop)):
        rows.append({"belief": lab, "corr with P(toxic|pattern)": float(np.corrcoef(p[ok], rate[ok])[0, 1]),
                     "mean |diff|": float(np.mean(np.abs(p[ok] - rate[ok])))})
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print("\n-> a flat prior really does just read the assays, so it is the reference for what the")
    print("   assay evidence alone supports about a chemical.")


# ==================================================================================================
# Attribution: what did the chemical prior DO to each chemical?
# ==================================================================================================
def attribution(ctx, b_u, b_c, rate, theta=0.5):
    """Every chemical labelled by the effect of the prior, using the pattern rate as the
    'assays alone' reference.

      prior RESCUED    uniform wrong, chem_prior right
      prior COST       uniform right, chem_prior wrong
      both right / both wrong

    and each of the last three split by whether the assay evidence itself pointed the right way
    (`assays_ok`): a 'prior COST' case with assays_ok = True is one where the answer was readily
    available and the chemical prior discarded it -- the hardest kind of failure to defend. A 'both
    wrong' case with assays_ok = False is genuinely misleading data and nobody's fault.

    Returns (per-chemical DataFrame, counts DataFrame)."""
    z = b_u.z_true
    u_ok = b_u.pred == z
    c_ok = b_c.pred == z
    a_ok = (rate >= theta).astype(int) == z
    eff = np.where(~u_ok & c_ok, "prior RESCUED",
          np.where(u_ok & ~c_ok, "prior COST",
          np.where(u_ok & c_ok, "both right", "both wrong")))
    df = pd.DataFrame({"row": np.arange(ctx.N), "ID": ctx.data["ID"].to_numpy(), "z": z,
                       "pattern": ["".join(str(int(ctx.Y[t][i])) for t in TEST_COLS)
                                   for i in range(ctx.N)],
                       "P(tox|pat)": rate.round(3), "n_exact": pattern_rate(ctx)[1],
                       "uniform": b_u.post_stop.round(3), "u_ok": u_ok,
                       "chem_prior": b_c.post_stop.round(3), "c_ok": c_ok,
                       "assays_ok": a_ok, "effect": eff})
    counts = (df.groupby(["effect", "assays_ok"]).size().rename("n").reset_index()
                .pivot(index="effect", columns="assays_ok", values="n").fillna(0).astype(int))
    counts.columns = ["assays pointed WRONG", "assays pointed RIGHT"][:len(counts.columns)] \
        if list(counts.columns) == [False, True] else counts.columns
    counts["total"] = counts.sum(1)
    print("agreement between the uniform model and the raw pattern rate: "
          f"{float((u_ok == a_ok).mean()):.3f} of chemicals "
          f"({int((u_ok == a_ok).sum())}/{ctx.N})   <- validates using it as the 'assays alone' proxy\n")
    print(counts.to_string())
    print(f"\nnet effect of the chemical prior on the CALL: "
          f"rescued {int((eff == 'prior RESCUED').sum())}, cost {int((eff == 'prior COST').sum())}, "
          f"net {int((eff == 'prior RESCUED').sum()) - int((eff == 'prior COST').sum()):+d}")
    return df, counts


def prior_value_ladder(b_u, b_c, rate, theta=0.5):
    """Where the value comes from: the trivial baselines, the two priors with no assays at all, and
    each model at its stopping point. The row that matters is 'chem_prior, zero assays' -- the
    read-across prior on its own, with no testing."""
    z = b_u.z_true
    const = np.full(len(z), float(z.mean()))
    ok = ~np.isnan(rate)
    rows = [
        ("constant p = base rate (always toxic)", const),
        ("2-of-3 majority vote", None),
        ("P(toxic | assay pattern), all 3 assays", rate),
        ("uniform prior alone, zero assays", b_u.prior_p),
        ("read-across prior alone, zero assays", b_c.prior_p),
        ("uniform at its stopping point", b_u.post_stop),
        ("read-across at its stopping point", b_c.post_stop),
    ]
    out = []
    nam = np.column_stack([b_u.ctx.Y[t] for t in TEST_COLS])
    for lab, p in rows:
        if p is None:
            p = (nam.sum(1) >= 2).astype(float)
        m = ~np.isnan(p)
        out.append({"belief": lab, "Brier": float(np.mean((p[m] - z[m]) ** 2)),
                    "accuracy": float(np.mean((p[m] >= theta).astype(int) == z[m])),
                    "correct": f"{int(((p[m] >= theta).astype(int) == z[m]).sum())}/{int(m.sum())}"})
    return pd.DataFrame(out)


# ==================================================================================================
# Paired comparison -- the same chemicals under both models
# ==================================================================================================
def paired_delta(a, b, reps=10000, seed=0):
    """Paired comparison of two per-chemical loss vectors. Positive delta => `b` is better. Bootstrap
    CI over CHEMICALS (the relevant uncertainty for 'would this replicate on new chemicals'), plus
    Wilcoxon and the n needed for 80% power."""
    from scipy.stats import wilcoxon
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    diff = a - b
    rng = np.random.default_rng(seed)
    boot = diff[rng.integers(0, len(diff), (reps, len(diff)))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    dm, ds = float(diff.mean()), float(diff.std(ddof=1))
    n_needed = (2.80 * ds / abs(dm)) ** 2 if dm != 0 else np.inf     # z_.975 + z_.80 = 2.80
    p = float(wilcoxon(a, b).pvalue) if not np.allclose(a, b) else 1.0
    better = int((diff > 1e-9).sum()); worse = int((diff < -1e-9).sum())
    return {"delta": dm, "ci_lo": float(lo), "ci_hi": float(hi), "wilcoxon_p": p,
            "better": better, "tie": len(diff) - better - worse, "worse": worse,
            "sd_paired": ds, "n_for_80pct_power": float(n_needed),
            "ci_excludes_zero": bool(lo > 0 or hi < 0)}


def paired_table(b_u, b_c, ts_u, ts_c):
    """Claims A and B in one table, all paired over the same 167 chemicals. Positive delta means the
    chemical prior improves. `ts_*` are the DataFrames from ra_diagnostics.test_selection."""
    z = b_u.z_true
    metrics = {
        "Brier (belief)":     ((b_u.post_stop - z) ** 2, (b_c.post_stop - z) ** 2),
        "regret (first pick)": (ts_u["regret"].to_numpy(), ts_c["regret"].to_numpy()),
        "AULC (ordering)":    (ts_u["aulc"].to_numpy(), ts_c["aulc"].to_numpy()),
    }
    rows = []
    for lab, (a, c) in metrics.items():
        d = paired_delta(a, c)
        rows.append({"metric": lab, "uniform": float(np.mean(a)), "chem_prior": float(np.mean(c)),
                     "delta": d["delta"], "95% CI": f"[{d['ci_lo']:+.4f}, {d['ci_hi']:+.4f}]",
                     "better/tie/worse": f"{d['better']}/{d['tie']}/{d['worse']}",
                     "wilcoxon p": d["wilcoxon_p"]})
    df = pd.DataFrame(rows)
    print(df.round(4).to_string(index=False))
    print("\ndelta > 0 means the chemically-informed prior improves; better/tie/worse counts chemicals.")
    print("regret is zero-inflated (ties are cases where both models picked a value-optimal assay).")
    return df


def decision_flips(ctx, b_u, b_c, rate):
    """The chemicals where the two models make DIFFERENT calls, with the pattern rate beside them.
    Printed before any case study, so six hand-picked cases cannot be mistaken for the aggregate."""
    z = b_u.z_true
    u_ok = b_u.pred == z; c_ok = b_c.pred == z
    dse = (b_u.post_stop - z) ** 2 - (b_c.post_stop - z) ** 2       # > 0 where chem_prior is better
    tbl = pd.DataFrame({"row": np.arange(ctx.N), "ID": ctx.data["ID"].to_numpy(), "z": z,
                        "pattern": ["".join(str(int(ctx.Y[t][i])) for t in TEST_COLS)
                                    for i in range(ctx.N)],
                        "P(tox|pat)": rate.round(3),
                        "u_nt": b_u.n_tests, "u_post": b_u.post_stop.round(3), "u_ok": u_ok,
                        "c_nt": b_c.n_tests, "c_post": b_c.post_stop.round(3), "c_ok": c_ok,
                        "dSE": dse.round(4)})
    win  = tbl[~tbl.u_ok & tbl.c_ok].sort_values("dSE", ascending=False)
    lose = tbl[tbl.u_ok & ~tbl.c_ok].sort_values("dSE")
    print(f"decision flips:  chem_prior right where uniform wrong = {len(win)}   |   "
          f"the reverse = {len(lose)}")
    who = ("neither -- the count is a TIE" if len(win) == len(lose)
           else "chem_prior" if len(win) > len(lose) else "uniform")
    print(f"net on the CALL: {who} ({len(win)} vs {len(lose)});  sum dSE "
          f"{dse[~u_ok & c_ok].sum():+.3f} (chem_prior's wins) vs "
          f"{dse[u_ok & ~c_ok].sum():+.3f} (its losses)")
    print(f"different first assay on {int(sum(next(iter(b_u.tests_run[i]), None) != next(iter(b_c.tests_run[i]), None) for i in range(ctx.N)))}"
          f"/{ctx.N} chemicals; different stopping depth on {int((b_u.n_tests != b_c.n_tests).sum())}")
    if len(win):
        print("\nchem_prior right, uniform wrong:"); print(win.to_string(index=False))
    if len(lose):
        print("\nuniform right, chem_prior wrong:"); print(lose.to_string(index=False))
    return win, lose


# ==================================================================================================
# Single-chemical case study -- both models are scalar-rho, so one engine covers both
# ==================================================================================================
def case_study(ctx, cand, P_u, P_c, rate=None, n_exact=None, top_k=6, show=True):
    """Side-by-side of the two models on one candidate: what each assay is worth to them at s_0, how
    the chemical prior rates the heaviest analogues, and where the belief ends up.

    The uniform model's analogue weights are all 1/(N-1), so there is nothing to rank for it -- its
    belief is the assay evidence, which is why the pattern rate is printed instead."""
    z    = ctx.z_full.astype(float)
    ID   = ctx.data["ID"].to_numpy()
    hist = np.array([j for j in range(ctx.N) if j != cand])
    zh   = z[hist]
    Yl   = {t: ctx.Y[t][hist] for t in TEST_COLS}
    pat  = "".join(str(int(ctx.Y[t][cand])) for t in TEST_COLS)

    print(f"candidate row {cand}  ID {ID[cand]}   held-out z* = {int(z[cand])}   "
          f"true assays { {t: int(ctx.Y[t][cand]) for t in TEST_COLS} }  (pattern {pat})")
    print(f"  alert {ctx.alerts[cand]} (group size {ctx.alert_size[cand]}), "
          f"mechanism {sorted(ctx.class_sets[cand]) or '-'}")
    if rate is not None:
        print(f"  assays alone:  P(toxic | pattern {pat}) = {rate[cand]:.3f}"
              f"   over {n_exact[cand] if n_exact is not None else '?'} other chemicals")
    print()

    w_u = M.prior_uniform(ctx, cand, hist, P_u)
    g_u, p_u = M.gains_at(w_u, zh, list(TEST_COLS), Yl, P_u)
    r_u = M.rollout(ctx, cand, hist, w_u, zh, P_u, P_u.GAMMA, P_u.MIN_TESTS)

    w_c = M.prior_tanimoto_mech(ctx, cand, hist, P_c)
    g_c, p_c = M.gains_at(w_c, zh, list(TEST_COLS), Yl, P_c)
    r_c = M.rollout(ctx, cand, hist, w_c, zh, P_c, P_c.GAMMA, P_c.MIN_TESTS)

    truth = z[cand] == 1
    def call(p, P):
        ok = (p >= P.THETA) == truth
        return f"{p:.4f} -> {'TOXIC' if p >= P.THETA else 'NON-TOXIC':10s} " \
               f"({'correct' if ok else 'WRONG'})", ok
    s_u0, ok_u0 = call(p_u, P_u); s_c0, ok_c0 = call(p_c, P_c)
    s_u1, ok_u1 = call(r_u["post"], P_u); s_c1, ok_c1 = call(r_c["post"], P_c)

    print("call from the PRIOR alone (no assays):")
    print(f"  uniform     {s_u0}   (= the base rate; no chemistry)")
    print(f"  chem_prior  {s_c0}")

    ig = pd.DataFrame([{"assay": t, "IG uniform": g_u[t], "IG chem_prior": g_c[t]}
                       for t in TEST_COLS])
    print("\nwhat each assay is worth at s_0:")
    print(ig.round(5).to_string(index=False))
    print(f"  -> uniform picks {max(TEST_COLS, key=lambda t: g_u[t])},  "
          f"chem_prior picks {max(TEST_COLS, key=lambda t: g_c[t])}")

    print(f"\nheaviest analogues under the chemical prior (uniform gives every one "
          f"{w_u[0]:.4f}):")
    o = np.argsort(-w_c)[:top_k]
    print(pd.DataFrame([{"ID": ID[hist[r]], "z_i": int(zh[r]), "d_i": ctx.Tdist[cand, hist[r]],
                         "same_alert": bool(ctx.same_alert[cand, hist[r]]),
                         "w_i": w_c[r], **{f"y_{t}": int(Yl[t][r]) for t in TEST_COLS}}
                        for r in o]).round(3).to_string(index=False))
    print(f"top-{top_k} carry {w_c[o].sum():.3f} of the prior mass; "
          f"weight on non-toxic analogues = {float(w_c[zh == 0].sum()):.3f}")

    print()
    for nm, r, s1, ok0, ok1 in (("uniform", r_u, s_u1, ok_u0, ok_u1),
                                ("chem_prior", r_c, s_c1, ok_c0, ok_c1)):
        effect = ("testing HELPED" if ok1 and not ok0 else
                  "testing BROKE it" if ok0 and not ok1 else "no change in the call")
        print(f"{nm:11} ran {str(r['tests_run']):34}  ->  {s1}   [{effect}]")

    if show:
        fig, ax = plt.subplots(figsize=(6.6, 3.8))
        for nm, r, c, mk, dy in (("uniform", r_u, GREY, "s", 0.015),
                                 ("chem_prior", r_c, BLUE, "o", 0.055)):
            traj = r["traj"]
            ax.plot(range(len(traj)), traj, "-", color=c, lw=1.6, zorder=2)
            ax.plot(range(len(traj)), traj, mk, color=c, markersize=6, label=nm, zorder=3,
                    markeredgecolor="white", markeredgewidth=0.6)
            for k, (t, v) in enumerate(r["tests_run"].items()):
                ax.annotate(f"{t}={v}", (k + 0.5, (traj[k] + traj[k + 1]) / 2 + dy), fontsize=7.5,
                            ha="center", va="bottom", color=c)
        ax.axhline(P_c.THETA, color="lightgrey", zorder=0)
        ax.text(0.02, P_c.THETA + 0.02, r"$\theta$", color="0.5", fontsize=9)
        ax.axhline(z[cand], color="0.6", ls="--", zorder=0)
        ax.text(0.02, z[cand] - 0.07 if z[cand] == 1 else z[cand] + 0.02, "$z^\\star$ (held out)",
                color="0.5", fontsize=9)
        ax.set_xlabel("assays run"); ax.set_ylabel(r"$\mathbb{P}(Z^\star=1\mid s_k)$")
        ax.set_ylim(-0.05, 1.05)
        ax.set_xticks(range(max(len(r_u["traj"]), len(r_c["traj"]))))
        right = [nm for nm, r in (("uniform", r_u), ("chem_prior", r_c))
                 if (r["post"] >= P_c.THETA) == (z[cand] == 1)] or ["neither"]
        ax.set_title(f"row {cand} (ID {ID[cand]}), $z^\\star$={int(z[cand])} — correct: "
                     f"{', '.join(right)}", fontsize=10)
        ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout(); plt.show()

    first = lambda r: next(iter(r["tests_run"]), None)
    return {"ig": ig, "uniform": r_u, "chem_prior": r_c,
            "summary": {"row": cand, "ID": int(ID[cand]), "z": int(z[cand]), "pattern": pat,
                        "P(tox|pat)": None if rate is None else round(float(rate[cand]), 3),
                        "u_first": first(r_u), "u_nt": r_u["n_tests"],
                        "u_post": round(r_u["post"], 3), "u_prior_ok": ok_u0, "u_ok": ok_u1,
                        "c_first": first(r_c), "c_nt": r_c["n_tests"],
                        "c_post": round(r_c["post"], 3), "c_prior_ok": ok_c0, "c_ok": ok_c1}}


def disagreement_plot(ctx, rows, b_u, b_c, rate):
    """The disagreement cases as distance from the truth, so one line separates right from wrong:
    inside the shaded band means the call is correct."""
    z = b_u.z_true
    ID = ctx.data["ID"].to_numpy()
    xs = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    for i, c in enumerate(rows):
        lo, hi = (0.5, 1.0) if z[c] == 1 else (0.0, 0.5)
        ax.add_patch(plt.Rectangle((i - 0.42, lo), 0.84, hi - lo, color="#55A868", alpha=0.10,
                                   zorder=0))
    ax.scatter(xs, [rate[c] for c in rows], color=GREY, marker="s", s=80, zorder=3,
               label="P(toxic | assay pattern)", edgecolor="white", linewidth=0.7)
    ax.scatter(xs, [b_u.post_stop[c] for c in rows], color=RED, marker="^", s=80, zorder=3,
               label="uniform", edgecolor="white", linewidth=0.7)
    ax.scatter(xs, [b_c.post_stop[c] for c in rows], color=BLUE, marker="o", s=80, zorder=3,
               label="chem_prior", edgecolor="white", linewidth=0.7)
    ax.axhline(0.5, color="0.7", ls="--", lw=1, zorder=1)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"ID {ID[c]}\n$z^\\star$={int(z[c])}" for c in rows], fontsize=8)
    ax.set_ylabel(r"$\mathbb{P}(Z^\star=1\mid s_{stop})$"); ax.set_ylim(-0.05, 1.05)
    ax.set_title("the chemicals where the two priors disagree  (shaded = the correct side of "
                 r"$\theta$)", fontsize=10)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.show()
