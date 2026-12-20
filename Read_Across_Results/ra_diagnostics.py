"""
ra_diagnostics.py -- per-model diagnostics for an ra_models.Bundle.

Self-contained port of the model-agnostic panels used elsewhere in the project (summary vs 2-of-3,
calibration / ECE, prior -> posterior movement, ESS, FP / FN failure tables and trajectories), so this
folder reaches into no sibling directory. The Youden-hardwired Bayes-factor panel is dropped -- these
models have no Youden reliability to decompose.

Adds the panels section 1.1 actually argues from:

  * `youden_table`     -- expert per-mechanism Youden J (data-derived, model-independent reference)
  * `ig_table`         -- the model's mean step-0 information gain per assay, by mechanism
  * `first_test_table` -- which assay each model actually runs first, by mechanism
  * `expert_alignment` -- does the model's IG* agree with the expert's J*, weighted by |J*|
  * `test_selection`   -- value-based regret and ordering AULC (see `notes.md` for the definitions)
  * `weight_grid`      -- all N-1 analogue weights for one candidate, as a shaded grid
"""
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import ra_models as M
from ra_models import TEST_COLS

COL    = {"TP": "#55A868", "TN": "#4C72B0", "FP": "#C44E52", "FN": "#DD8452"}
OUTCOL = {0: "#4C72B0", 1: "#C44E52"}                 # negative / positive assay result
BLUE, RED = "#4C72B0", "#C44E52"
MECH_TOKENS = ["MA", "Schiff base", "free radical generator", "SN2"]
GRID_COLS = 14                                        # 166 analogues -> a 12 x 14 grid


def _nam(b):
    df = b.ctx.data if b.ctx is not None else b.data_df
    return df[TEST_COLS].to_numpy().astype(int)


# ==================================================================================================
# The 2-of-3 reference rule, in its two forms
# ==================================================================================================
def two_of_three(nam):
    """The REAL sequential 2-of-3 rule: run two of the three assays, chosen at random; if they agree,
    stop and classify on that value; if they disagree, run the third and classify by majority.

    The DECISION is identical to the all-three majority vote, always. If the drawn pair agrees, that
    value already holds two of the three votes and IS the majority; if the pair disagrees the votes are
    1-1 and the third assay both breaks the tie and IS the majority. So the sequential rule changes only
    the COST of reaching the call, never the call itself -- accuracy and Brier are untouched, and the
    two rows differ in `avg_tests` alone. `verify_two_of_three` checks this exhaustively.

    The cost is exact and needs no simulation. If all three assays agree then every pair agrees, so the
    rule always stops at 2. If they split 2-1 then exactly one of the three pairs agrees, so it stops at
    2 with probability 1/3 and runs all 3 with probability 2/3:

        E[assays] = 2                    (unanimous)
                  = 1/3 * 2 + 2/3 * 3 = 8/3    (2-1 split)

    Returns (pred, e_tests, unanimous)."""
    nam = np.asarray(nam, dtype=int)
    s = nam.sum(1)
    n = nam.shape[1]
    unanimous = (s == 0) | (s == n)
    pred = (s >= 2).astype(int)                     # = the majority call, and also the sequential call
    e_tests = np.where(unanimous, 2.0, 8.0 / 3.0)
    return pred, e_tests, unanimous


def simulate_two_of_three(nam, reps=20000, seed=0):
    """Realised assay counts for the sequential rule, drawing the pair uniformly at random. Only a check
    on `two_of_three`'s exact expectation -- the decision never depends on the draw."""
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
        pred = np.where(agree, a, third)             # tie broken by the third assay
        assert (pred == pred_ref).all(), "sequential 2-of-3 disagreed with the majority vote"
        counts.append(np.where(agree, 2, 3).mean()); agree_all.append(agree.mean())
    return {"mean assays (simulated)": float(np.mean(counts)),
            "P(pair agrees)": float(np.mean(agree_all))}


def verify_two_of_three(nam):
    """Exhaustive check of the claim that the sequential rule and the majority vote never disagree:
    every chemical, every one of the three possible pairs."""
    from itertools import combinations
    nam = np.asarray(nam, dtype=int)
    pred, e_tests, unanimous = two_of_three(nam)
    for i, j in combinations(range(nam.shape[1]), 2):
        a, b = nam[:, i], nam[:, j]
        third = nam.sum(1) - a - b
        seq = np.where(a == b, a, third)
        assert (seq == pred).all(), (i, j)
        assert (np.where(a == b, 2, 3) >= 2).all()
        # a unanimous chemical must stop at 2 for EVERY pair; a split one for exactly one pair
        assert (a[unanimous] == b[unanimous]).all()
    n_agree = sum((nam[:, i] == nam[:, j]).astype(int) for i, j in combinations(range(3), 2))
    assert (n_agree[unanimous] == 3).all() and (n_agree[~unanimous] == 1).all()
    assert np.allclose(e_tests, np.where(unanimous, 2.0, 8.0 / 3.0))
    print(f"two_of_three: sequential call == majority call for all {len(nam)} chemicals and all 3 "
          f"pairs ✓\n  {int(unanimous.sum())} unanimous (stop at 2 always), "
          f"{int((~unanimous).sum())} split (stop at 2 with prob 1/3)"
          f"  ->  E[assays] = {e_tests.mean():.4f}")


# ==================================================================================================
# Summary vs the industry-standard 2-of-3 rule
# ==================================================================================================
def summary_table(b):
    z, N, theta, n_assays = b.z_true, b.N, b.P.THETA, len(TEST_COLS)

    def stats(pred, tests_used, score):
        tp = int(((pred == 1) & (z == 1)).sum()); tn = int(((pred == 0) & (z == 0)).sum())
        fp = int(((pred == 1) & (z == 0)).sum()); fn = int(((pred == 0) & (z == 1)).sum())
        return {"correct": tp + tn, "incorrect": fp + fn, "accuracy": (tp + tn) / N,
                "TP": tp, "FP": fp, "TN": tn, "FN": fn,
                "avg_tests": float(np.mean(tests_used)),
                # rounded, not truncated: the sequential 2-of-3 row's total is an expectation (388.67)
                "total_tests": int(round(float(np.sum(tests_used)))),
                "brier": float(np.mean((score - z) ** 2))}

    nam = _nam(b)
    pred_23, e_tests_23, unanimous_23 = two_of_three(nam)
    summary = pd.DataFrame({
        f"stopping (gamma={b.P.GAMMA:g})": stats(b.pred, b.n_tests, b.post_stop),
        "all assays":       stats((b.post_all >= theta).astype(int), np.full(N, n_assays), b.post_all),
        # the reference rule in both forms: run all three and take the majority, or run two at random
        # and only run the third to break a tie. Identical calls, different cost -- see `two_of_three`.
        "2-of-3 (all 3 run)":  stats(pred_23, np.full(N, n_assays), pred_23),
        "2-of-3 (sequential)": stats(pred_23, e_tests_23,           pred_23),
    }).T[["correct", "incorrect", "accuracy", "avg_tests", "total_tests",
          "TP", "FP", "TN", "FN", "brier"]]
    print(f"[{b.name}]  tuned params: {b.P}\n")
    print(summary.round(3).to_string())
    print(f"\nthe two 2-of-3 rows make the SAME call on every chemical by construction (a drawn pair "
          f"that\nagrees is already the majority; a pair that disagrees is broken by the third assay, "
          f"which is\nthe majority) -- so they differ in cost alone: "
          f"{n_assays:.2f} assays against {e_tests_23.mean():.2f} expected.\n"
          f"{int(unanimous_23.sum())} chemicals have all three assays agreeing and stop at 2 for any "
          f"draw; the other\n{int((~unanimous_23).sum())} split 2-1 and stop at 2 only for the one "
          f"agreeing pair in three (E = 8/3).")
    saved = 1 - b.n_tests.sum() / (N * n_assays)
    print(f"\nassays run: {int(b.n_tests.sum())} / {N * n_assays}  ({saved:.0%} fewer than all)")
    print(f"stopped before all assays: {int((b.n_tests < n_assays).sum())} / {N}")
    print(pd.Series(b.n_tests).value_counts().sort_index()
          .rename_axis("n_tests").rename("chemicals").to_string())
    return summary


# ==================================================================================================
# Calibration -- the panel that exposes over-confidence (the reason for tuning on Brier)
# ==================================================================================================
def belief_row(b):
    """One row of the Claim A table: the belief-space scores for a single model. Brier and accuracy on
    the stopping belief, ECE from `calibration`, the FP/FN split and the assays spent."""
    z, p, pred = b.z_true, b.post_stop, b.pred
    pc = np.clip(p, 1e-12, 1 - 1e-12)                 # log loss is unbounded; clip a saturated call
    return {"model": b.name, "Brier": float(np.mean((p - z) ** 2)),
            "cross_ent": float(-np.mean(z * np.log(pc) + (1 - z) * np.log1p(-pc))),
            "accuracy": float(np.mean(pred == z)),
            "correct": f"{int((pred == z).sum())}/{b.N}",
            "ECE": calibration(b, show=False)["ece"],
            "FP": int(((pred == 1) & (z == 0)).sum()),
            "FN": int(((pred == 0) & (z == 1)).sum()),
            "avg assays": float(b.n_tests.mean())}


def belief_table(bundles):
    """The Claim A table: one row per model, printed and returned."""
    df = pd.DataFrame([belief_row(b) for b in bundles])
    print(df.round(4).to_string(index=False))
    return df


def calibration(b, n_bins=10, show=True):
    p, z = b.post_stop, b.z_true
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
    conf, acc, cnt = [], [], []
    ece = 0.0
    for k in range(n_bins):
        m = idx == k
        if not m.any():
            continue
        c = p[m].mean(); a = z[m].mean(); w = m.mean()
        conf.append(c); acc.append(a); cnt.append(int(m.sum()))
        ece += w * abs(c - a)
    brier = float(np.mean((p - z) ** 2))
    print(f"[{b.name}] ECE = {ece:.3f} | Brier = {brier:.3f} | mean confidence = {p.mean():.3f} "
          f"| base rate = {z.mean():.3f}")
    if show:
        fig, ax = plt.subplots(figsize=(5.2, 5))
        ax.plot([0, 1], [0, 1], "--", color="0.6", lw=1, label="perfectly calibrated")
        ax.plot(conf, acc, "-o", color=BLUE, label="model")
        for c, a, n in zip(conf, acc, cnt):
            ax.annotate(str(n), (c, a), fontsize=7, color="0.4",
                        xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("mean predicted P(z=1)"); ax.set_ylabel("empirical P(z=1)")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_title(f"{b.name}: reliability (ECE={ece:.3f}, Brier={brier:.3f})")
        ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout(); plt.show()
    # the per-bin arrays are returned as well so a caller can draw its own reliability diagram without
    # re-implementing the binning (that duplication is how the two versions drift apart)
    return {"ece": ece, "brier": brier, "mean_conf": float(p.mean()),
            "conf": np.array(conf), "acc": np.array(acc), "count": np.array(cnt)}


# ==================================================================================================
# A. does testing move the belief?
# ==================================================================================================
def prior_vs_posterior(b, show=True):
    prior_p, post_stop, cat = b.prior_p, b.post_stop, b.cat
    delta = post_stop - prior_p
    print(f"median |delta| (stopping) = {np.median(np.abs(delta)):.3f}; "
          f"belief moved < 0.01 for {(np.abs(delta) < 0.01).mean():.0%} of chemicals")
    if show:
        fig, (ax, axh) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.6, 1]})
        for c in ["TP", "TN", "FP", "FN"]:
            m = cat == c
            ax.scatter(prior_p[m], post_stop[m], s=22, color=COL[c], alpha=0.8,
                       label=f"{c} ({int(m.sum())})")
        ax.plot([0, 1], [0, 1], "--", color="0.6", lw=1)
        ax.axhline(b.P.THETA, color="lightgrey", lw=1); ax.axvline(b.P.THETA, color="lightgrey", lw=1)
        ax.set_xlabel(r"$P(z=1\mid s_0)$"); ax.set_ylabel(r"$P(z=1\mid s_{stop})$")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_title(f"{b.name}: prior vs posterior")
        ax.legend(frameon=False, loc="lower right")
        axh.hist(np.abs(delta), bins=30, color="0.6")
        axh.set_xlabel(r"$|$posterior $-$ prior$|$"); axh.set_ylabel("chemicals")
        axh.set_title("belief shift")
        for sp in (ax, axh): sp.spines[["top", "right"]].set_visible(False)
        plt.tight_layout(); plt.show()
    return delta


# ==================================================================================================
# B. is a peaked prior the cause? belief shift & assays-run vs prior concentration (ESS)
# ==================================================================================================
def ess_analysis(b, show=True):
    """NOTE for section 1.1: the uniform prior has ESS = N-1 for every chemical by construction, so
    this panel is only interpretable WITHIN a model, never as a between-model comparison. See
    `ra_prior_compare` for the comparison that is fair."""
    if not b.has_weights:
        print(f"[{b.name}] no analogue weights -> ESS diagnostics skipped")
        return
    ESS, nt, delta = b.ESS, b.n_tests, b.post_stop - b.prior_p
    if np.ptp(ESS) < 1e-9:
        print(f"[{b.name}] prior ESS is constant at {ESS[0]:.1f} (flat prior) "
              f"-> no variation to correlate against; panel skipped")
        return
    correct = b.pred == b.z_true
    if show:
        rng = np.random.default_rng(0)
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
        for lab, mask, col in [("correct", correct, BLUE), ("incorrect", ~correct, RED)]:
            axs[0].scatter(ESS[mask], np.abs(delta)[mask], s=20, color=col, alpha=0.7, label=lab)
            axs[1].scatter(ESS[mask], nt[mask] + rng.uniform(-0.15, 0.15, mask.sum()),
                           s=20, color=col, alpha=0.7, label=lab)
        axs[0].set_ylabel(r"$|$posterior $-$ prior$|$")
        axs[0].set_title("B1. belief shift vs prior concentration")
        axs[1].set_ylabel("assays run (jittered)"); axs[1].set_yticks([1, 2, 3])
        axs[1].set_title("B2. assays run vs prior concentration")
        for ax in axs:
            ax.set_xlabel(r"prior ESS $= 1/\sum_i w_i^2$"); ax.set_xscale("log")
            ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout(); plt.show()
    print(f"corr(log ESS, |delta|)     = {np.corrcoef(np.log(ESS), np.abs(delta))[0,1]:+.2f}")
    print(f"corr(log ESS, assays run)  = {np.corrcoef(np.log(ESS), nt)[0,1]:+.2f}")
    if b.eig0 is not None and not np.isnan(b.eig0).all():
        print(f"corr(log ESS, max EIG@0)   = {np.corrcoef(np.log(ESS), b.eig0)[0,1]:+.2f}")


# ==================================================================================================
# C / E. failure tables and forced-rollout trajectories
# ==================================================================================================
def failure_table(b, which="FP", show=True):
    assert which in ("FP", "FN")
    idx = np.where(b.cat == which)[0]
    theta = b.P.THETA
    edge = COL[which]
    if len(idx) == 0:
        print(f"[{b.name}] no {which}s"); return None
    if show:
        fig, ax = plt.subplots(figsize=(6.2, 6.2))
        for j in idx:
            ax.annotate("", xy=(b.prior_p[j], b.post_all[j]), xytext=(b.prior_p[j], b.prior_p[j]),
                        arrowprops=dict(arrowstyle="->", color="0.7", lw=0.8))
        ax.scatter(b.prior_p[idx], b.post_stop[idx], s=45, facecolors="none", edgecolors=edge,
                   label="stopping")
        ax.scatter(b.prior_p[idx], b.post_all[idx], s=45, color=edge, label="forced all 3 assays")
        ax.plot([0, 1], [0, 1], "--", color="0.6", lw=1); ax.axhline(theta, color="lightgrey", lw=1)
        ax.set_xlabel(r"prior $P(z=1\mid s_0)$"); ax.set_ylabel(r"posterior $P(z=1)$")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_title(f"{b.name}: {len(idx)} {which}s — does forcing all assays rescue them?")
        ax.legend(frameon=False, loc="lower right"); ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout(); plt.show()

    AB = {"NAM1": "A", "NAM2": "B", "NAM3": "C"}
    n_pos_assay = _nam(b).sum(axis=1)
    if which == "FP":
        stuck = int((b.post_all[idx] >= theta).sum())
        print(f"of {len(idx)} FPs: {stuck} remain >= theta even after forcing all 3 assays")
    else:
        stuck = int((b.post_all[idx] < theta).sum())
        print(f"of {len(idx)} FNs: {stuck} remain < theta even after forcing all 3 assays")
    cols = {"row": idx, "ID": b.ctx.data["ID"].to_numpy()[idx] if b.ctx is not None else idx,
            "prior": b.prior_p[idx].round(3), "post_stop": b.post_stop[idx].round(3),
            "post_all": b.post_all[idx].round(3), "n_tests": b.n_tests[idx],
            "assays_ran": [{AB[k]: v for k, v in b.tests_run[i].items()} for i in idx],
            "pos_assays": n_pos_assay[idx]}
    if b.ctx is not None:
        cols["alert"] = [b.ctx.alerts[i] for i in idx]
    if b.has_weights:
        cols["ESS_prior"] = b.ESS[idx].round(1); cols["ESS_stop"] = b.ess_stop[idx].round(1)
    tbl = pd.DataFrame(cols).sort_values("prior", ascending=(which == "FN"))
    print(f"\n{which}s (sorted by prior):"); print(tbl.to_string(index=False))
    return tbl


def trajectories(b, which="FP", show=True):
    idx = np.where(b.cat == which)[0]
    theta = b.P.THETA
    if len(idx) == 0:
        print(f"[{b.name}] no {which}s"); return
    if show:
        rng = np.random.default_rng(1 if which == "FP" else 2)
        fig, ax = plt.subplots(figsize=(8, 5))
        for j in idx:
            y = b.traj_all[j]; outs = b.traj_out[j]
            xs = np.arange(len(y)) + rng.uniform(-0.08, 0.08)
            ax.plot(xs, y, "-", color="0.85", lw=1, zorder=1)
            for k in range(1, len(y)):
                ax.plot(xs[k-1:k+1], y[k-1:k+1], "-", color=OUTCOL[outs[k-1]], lw=1.8,
                        alpha=0.75, zorder=2)
                ax.scatter(xs[k], y[k], s=28, color=OUTCOL[outs[k-1]], zorder=3)
            ax.scatter(xs[0], y[0], s=18, color="0.5", zorder=3)
        ax.axhline(theta, color="lightgrey", ls="--", lw=1)
        ax.set_xlabel("assays run"); ax.set_ylabel(r"$P(z=1)$")
        ax.set_xticks([0, 1, 2, 3]); ax.set_ylim(0, 1)
        ax.set_title(f"{b.name}: {which} belief trajectories")
        ax.legend(handles=[Line2D([0], [0], marker="o", color="w", markerfacecolor=OUTCOL[1],
                                  label="positive assay"),
                           Line2D([0], [0], marker="o", color="w", markerfacecolor=OUTCOL[0],
                                  label="negative assay"),
                           Line2D([0], [0], marker="o", color="w", markerfacecolor="0.5",
                                  label="prior")],
                  frameon=False, loc="lower right" if which == "FP" else "upper right")
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout(); plt.show()
    first = np.array([b.traj_all[j][0] for j in idx]); last = np.array([b.traj_all[j][-1] for j in idx])
    wrong = (lambda v: v >= theta) if which == "FP" else (lambda v: v < theta)
    print(f"{which}s on the wrong side at step 0: {int(wrong(first).sum())}/{len(idx)}; "
          f"after 3 forced assays: {int(wrong(last).sum())}/{len(idx)}")


# ==================================================================================================
# Stopping uncertainty -- what the model knew at the moment it decided to stop
# ==================================================================================================
def binary_entropy(p, eps=1e-12):
    """H(p) = -p ln p - (1-p) ln(1-p), in NATS.

    Maximal at p = 1/2 (ln 2 = 0.6931), zero at p = 0 or 1. Nats rather than bits deliberately: the
    expected-KL information gain and the KL stopping threshold that drive this model are both in nats,
    so the uncertainty a model stops with is directly comparable with the information it judged not
    worth acquiring.

    Note H is SYMMETRIC about 1/2, so with THETA = 0.5 it is a strictly monotone function of the margin
    |p - THETA| and carries the same ordering. It says how unsure the model was, never which way it
    leaned or whether it was right -- `abs_err` below is what sees that."""
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return -(p * np.log(p) + (1.0 - p) * np.log1p(-p))


H_MAX = float(np.log(2.0))          # 0.6931 nats: a belief of exactly 1/2


def stopping_uncertainty(b):
    """Per chemical, what the model knew when it stopped.

      n_tests, ess_prior, ess_stop   assays run, and how concentrated the analogue weights were
      prior_p, post_stop             belief before any assay, and at the stopping point
      H_prior, H_stop, dH            binary entropy of each (nats) and the reduction the assays bought
      margin                         |post_stop - THETA|, distance from the decision boundary
      abs_err                        |post_stop - z|, how WRONG it was (entropy cannot see this)
      cat, correct                   TP / TN / FP / FN, and whether the call was right
    """
    z = b.z_true.astype(float)
    H_prior = binary_entropy(b.prior_p)
    H_stop = binary_entropy(b.post_stop)
    df = pd.DataFrame({
        "row": np.arange(b.N),
        "ID": b.ctx.data["ID"].to_numpy() if b.ctx is not None else np.arange(b.N),
        "z": z.astype(int), "pred": b.pred, "cat": b.cat, "correct": b.pred == b.z_true,
        "n_tests": b.n_tests.astype(int),
        "ess_prior": b.ESS, "ess_stop": b.ess_stop,
        "prior_p": b.prior_p, "post_stop": b.post_stop,
        "H_prior": H_prior, "H_stop": H_stop, "dH": H_prior - H_stop,
        "margin": np.abs(b.post_stop - b.P.THETA),
        "abs_err": np.abs(b.post_stop - z),
    })
    df.insert(0, "model", b.name)
    return df


# ==================================================================================================
# Expert reference and induced assay value
# ==================================================================================================
def youden_table(ctx):
    """Expert per-mechanism Youden J = sensitivity + specificity - 1 (data-derived, model-independent).
    The reference section 1.1 reads the models' assay choices against."""
    rows = []
    for tok in MECH_TOKENS:
        mem = np.array([i for i in range(ctx.N) if tok in ctx.class_sets[i]])
        if len(mem) == 0:
            continue
        zz = ctx.z_full[mem]
        J = {}
        for t in TEST_COLS:
            yy = ctx.Y[t][mem]
            se = yy[zz == 1].mean()
            sp = 1 - yy[zz == 0].mean() if (zz == 0).any() else np.nan
            J[t] = se + sp - 1
        rows.append({"mechanism": tok, "n": len(mem),
                     **{t: round(J[t], 2) for t in TEST_COLS}, "J*": max(J, key=J.get)})
    return pd.DataFrame(rows)


def ig_table(b):
    """The model's mean step-0 information gain per assay, grouped by mechanism (IG* = argmax)."""
    ctx = b.ctx
    IG = []
    for i in range(ctx.N):
        h = np.array([j for j in range(ctx.N) if j != i])
        z_hist = ctx.z_full[h].astype(float)
        Yloc = {t: ctx.Y[t][h] for t in TEST_COLS}
        g, _ = M.gains_at(b.w0_list[i], z_hist, list(TEST_COLS), Yloc, b.P)
        IG.append(g)
    rows = []
    for tok in MECH_TOKENS:
        mem = [i for i in range(ctx.N) if tok in ctx.class_sets[i]]
        if not mem:
            continue
        gt = {t: float(np.mean([IG[i][t] for i in mem])) for t in TEST_COLS}
        rows.append({"mechanism": tok, **{t: round(gt[t], 4) for t in TEST_COLS},
                     "IG*": max(gt, key=gt.get)})
    return pd.DataFrame(rows)


def first_test_table(b):
    """How many times each assay is chosen FIRST, grouped by mechanism (from the stopping rollout)."""
    ctx = b.ctx
    rows = []
    for tok in MECH_TOKENS:
        mem = [i for i in range(ctx.N) if tok in ctx.class_sets[i]]
        firsts = [next(iter(b.tests_run[i])) for i in mem if b.tests_run[i]]
        if not firsts:
            continue
        rows.append({"mechanism": tok, "n": len(mem),
                     **{t: firsts.count(t) for t in TEST_COLS},
                     "modal": max(TEST_COLS, key=firsts.count)})
    return pd.DataFrame(rows)


def expert_alignment(youden_df, ig_df):
    """Do the model's REASONS for valuing an assay match domain knowledge? Compare the model's most
    informative assay per mechanism (IG*) against the expert's most discriminative one (J*). Weighted
    by |J*| so matching a clear signal (MA, J=0.93) counts more than a near-flat one (Schiff base,
    0.55). Returns (per-mechanism table, agreement score in [0,1])."""
    m = youden_df.merge(ig_df[["mechanism", "IG*"]], on="mechanism", suffixes=("", "_ig"))
    m["Jstar_val"] = m[list(TEST_COLS)].max(axis=1)
    m["match"] = (m["J*"] == m["IG*"]).astype(int)
    w = m["Jstar_val"].clip(lower=0.0)
    score = float((m["match"] * w).sum() / w.sum()) if w.sum() > 0 else float("nan")
    return m[["mechanism", "n", "J*", "IG*", "Jstar_val", "match"]], score


# ==================================================================================================
# Test-selection quality: value-based regret and ordering AULC
# --------------------------------------------------------------------------------------------------
# There is no observed "best assay" label, so the reference is built from the data:
#
#   regret : score each assay by the Brier reduction TOWARD THE TRUTH it would cause if run alone
#            from the prior,  v_i(t) = (prior_p_i - z_i)^2 - (post_after_t - z_i)^2.  The oracle best
#            is t* = argmax_t v_i(t) and regret_i = v_i(t*) - v_i(first chosen) >= 0. Continuous and
#            tie-robust, so it gives partial credit where brittle first-assay accuracy does not.
#   AULC   : mean per-step Brier over the FORCED full rollout, so it measures only the ORDER assays
#            are run in -- front-loading the informative assay drops Brier sooner => lower area.
#            Independent of the stopping rule, which Brier@stop and avg-tests already capture.
# ==================================================================================================
def single_test_post(b):
    """S[i][t] = the toxicity belief after observing ONLY assay t's real outcome, from the prior
    weights. Uses the model's own likelihood, so regret isolates the SELECTION rule from the belief
    model: given this model's beliefs, did it pick the assay it would most have benefited from?"""
    ctx = b.ctx
    S = {}
    for i in range(ctx.N):
        h = np.array([j for j in range(ctx.N) if j != i])
        z_hist = ctx.z_full[h].astype(float)
        w0 = b.w0_list[i]; Si = {}
        for t in TEST_COLS:
            yh = ctx.Y[t][h]
            l1 = M.sigma(yh, b.P.RHO)
            v = int(ctx.Y[t][i])                                  # the case's real outcome
            w = w0 * (l1 if v == 1 else 1.0 - l1); w = w / w.sum()
            Si[t] = float(w @ z_hist)
        S[i] = Si
    return S


def test_selection_metrics(b):
    """Per held-out case: first assay chosen, oracle-best single assay t*, regret, ordering AULC."""
    ctx = b.ctx; z = b.z_true
    S = single_test_post(b)
    rows = []
    for i in range(ctx.N):
        prior_br = (b.prior_p[i] - z[i]) ** 2
        val = {t: prior_br - (S[i][t] - z[i]) ** 2 for t in TEST_COLS}
        t_star = max(val, key=val.get)
        first = next(iter(b.tests_run[i])) if b.tests_run.get(i) else None
        regret = (val[t_star] - val[first]) if first is not None else np.nan
        traj = np.array(b.traj_all[i])                             # forced-all trajectory
        aulc = float(np.mean((traj - z[i]) ** 2))
        rows.append({"i": i, "z": int(z[i]), "first": first, "t_star": t_star,
                     "val_first": (val[first] if first is not None else np.nan),
                     "val_star": val[t_star], "regret": regret, "aulc": aulc,
                     "n_tests": int(b.n_tests[i]),
                     "brier_stop": float((b.post_stop[i] - z[i]) ** 2)})
    return pd.DataFrame(rows)


def _save_testsel(name, df):
    os.makedirs(M.RESULTS_DIR, exist_ok=True)
    path = os.path.join(M.RESULTS_DIR, name + "_testsel.json")
    payload = {"name": name, "regret": df["regret"].tolist(), "aulc": df["aulc"].tolist(),
               "brier_stop": df["brier_stop"].tolist(), "n_tests": df["n_tests"].tolist(),
               "z": df["z"].tolist()}
    with open(path, "w") as f:
        json.dump(payload, f)
    return path


def test_selection(b, save=True, show_df=False):
    """Mean value-based regret, optimal-first rate, ordering AULC, Brier@stop / avg-assays, overall
    and by mechanism. Caches per-case metrics so the two models can be compared paired."""
    if not b.has_weights or not b.tests_run or b.ctx is None:
        print(f"[{b.name}] no analogue weights / rollouts -> test-selection panel skipped")
        return None
    df = test_selection_metrics(b)
    reg = df["regret"].to_numpy(); aul = df["aulc"].to_numpy()
    hit = float(np.mean(reg <= 1e-9))
    print(f"[{b.name}]")
    print(f"  mean regret          {reg.mean():.4f}   (0 = a value-optimal first assay was chosen)")
    print(f"  optimal-first rate   {hit:.3f}   ({int(round(hit * len(df)))}/{len(df)} cases, "
          f"ties count as optimal)")
    print(f"  mean ordering AULC   {aul.mean():.4f}   (mean per-step Brier, forced full rollout; "
          f"lower = informative assay run earlier)")
    print(f"  mean Brier@stop      {df['brier_stop'].mean():.4f}   at avg "
          f"{df['n_tests'].mean():.2f} assays")
    rows = []
    for tok in MECH_TOKENS:
        mem = [i for i in range(b.ctx.N) if tok in b.ctx.class_sets[i]]
        if not mem:
            continue
        sub = df[df["i"].isin(mem)]
        rows.append({"mechanism": tok, "n": len(mem),
                     "mean_regret": round(float(sub["regret"].mean()), 4),
                     "mean_aulc": round(float(sub["aulc"].mean()), 4)})
    print("\n  by mechanism:")
    print(pd.DataFrame(rows).to_string(index=False))
    if save:
        _save_testsel(b.name, df)
    return df


# ==================================================================================================
# The analogue weights themselves -- used once, to illustrate a single failure
# ==================================================================================================
def weight_grid(ctx, cand, w, title, vmax=None, annotate=True):
    """One square per historical chemical, shaded by its weight, in a fixed row-major layout so the
    same chemical always sits in the same cell. Grey border = toxic, red border = non-toxic (only 33
    of 167 are non-toxic, and a heavy z=0 analogue is exactly what needs noticing)."""
    hist   = np.array([j for j in range(ctx.N) if j != cand])
    z_hist = ctx.z_full[hist].astype(float)
    ID     = ctx.data["ID"].to_numpy()
    n      = len(w)
    nrow   = int(np.ceil(n / GRID_COLS))
    G      = np.full(nrow * GRID_COLS, np.nan)
    G[:n]  = w
    vmax   = float(w.max()) if vmax is None else float(vmax)
    belief = float(w @ z_hist); n_eff = 1.0 / float(np.sum(w ** 2))

    fig, ax = plt.subplots(figsize=(1.05 * GRID_COLS, 0.85 * nrow))
    im = ax.imshow(G.reshape(nrow, GRID_COLS), cmap="Blues", vmin=0.0, vmax=vmax)
    for k in range(n):
        r, c = divmod(k, GRID_COLS)
        if annotate:
            dark = w[k] > 0.55 * vmax
            ax.text(c, r - 0.20, f"{ID[hist[k]]}", ha="center", va="center", fontsize=6.5,
                    color="white" if dark else "0.35")
            ax.text(c, r + 0.22, f"{w[k]:.3f}", ha="center", va="center", fontsize=6.5,
                    color="white" if dark else "black")
        ax.add_patch(plt.Rectangle((c - 0.42, r - 0.42), 0.84, 0.84, fill=False,
                                   edgecolor="0.35" if z_hist[k] == 1 else RED,
                                   linewidth=0.7 if z_hist[k] == 1 else 1.8))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{title}          $p$ = {belief:.3f}    $n_{{\\rm eff}}$ = {n_eff:.1f}    "
                 f"max $w_i$ = {w.max():.3f}", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.018, pad=0.01, label="$w_i$")
    plt.tight_layout(); plt.show()


def top_weights(ctx, cand, w, P, k=6):
    """Top-k analogues with the prior weight decomposed into its two exponent terms, so it is visible
    whether a chemical is weighted for its structure, its mechanism, or both."""
    hist   = np.array([j for j in range(ctx.N) if j != cand])
    z_hist = ctx.z_full[hist]
    ID     = ctx.data["ID"].to_numpy()
    d      = ctx.Tdist[cand, hist]
    same   = ctx.same_alert[cand, hist]; shared = ctx.shared_cls[cand, hist]
    strong = same & (ctx.alert_size[cand] >= P.N_MIN)
    phi    = strong + P.ALPHA * ((same | shared) & ~strong)
    rows = []
    for r in np.argsort(-w)[:k]:
        row = {"ID": ID[hist[r]], "T": 1 - d[r], "d_i": d[r], "same_alert": bool(same[r]),
               "shares_mech": bool(shared[r]), "phi_i": phi[r],
               "-lf*d_i": -P.LAMBDA_F * d[r], "+lc*phi_i": P.LAMBDA_C * phi[r],
               "w_i": w[r], "z_i": int(z_hist[r])}
        for t in TEST_COLS:
            row[t] = int(ctx.Y[t][hist][r])
        rows.append(row)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(f"\ntop-{k} share of the total weight = {np.sort(w)[-k:].sum():.4f}"
          f"        weight on toxic analogues (= the belief) = {float(w @ z_hist):.4f}")


# ==================================================================================================
# Full battery for one model
# ==================================================================================================
def run_diagnostics(b, show=True):
    print("=" * 78, f"\nDIAGNOSTICS -- {b.name}\n" + "=" * 78)
    print("\n--- summary vs 2-of-3 ---");                 summary_table(b)
    print("\n--- calibration ---");                       calibration(b, show=show)
    print("\n--- A. prior -> posterior movement ---");    prior_vs_posterior(b, show=show)
    print("\n--- B. belief shift vs prior concentration (ESS) ---"); ess_analysis(b, show=show)
    for which in ("FP", "FN"):
        print(f"\n--- C. {which} failure table ---");      failure_table(b, which, show=show)
        print(f"\n--- E. {which} trajectories ---");       trajectories(b, which, show=show)
