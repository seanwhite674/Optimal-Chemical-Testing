"""
Error diagnostics for a leave-one-out `Bundle` (see cg_models.py).

`run_full_diagnostics(bundle)` runs the whole battery in order:
  summary vs 2-of-3, calibration (reliability + ECE), prior->posterior movement, belief-shift vs
  prior concentration (ESS), the FP / FN failure tables and trajectories, and the per-failure
  Bayes-factor decomposition (prior odds vs assay evidence).

Weight-based panels (ESS, Bayes factor) self-skip for any bundle without analogue weights. All
plots follow the styling of the original notebooks.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from cg_models import TEST_COLS, Z_COL, assay_likelihood

COL    = {"TP": "#55A868", "TN": "#4C72B0", "FP": "#C44E52", "FN": "#DD8452"}
OUTCOL = {0: "#4C72B0", 1: "#C44E52"}     # negative / positive assay result


def _nam(b):
    df = b.ctx.data if b.ctx is not None else b.data_df
    return df[TEST_COLS].to_numpy().astype(int)


# ----------------------------------------------------------------------------------------------
# Summary vs the industry-standard 2-of-3 rule
# ----------------------------------------------------------------------------------------------
def summary_table(b):
    z, N, theta, n_assays = b.z_true, b.N, b.P.THETA, len(TEST_COLS)

    def stats(pred, tests_used, score):
        tp = int(((pred == 1) & (z == 1)).sum()); tn = int(((pred == 0) & (z == 0)).sum())
        fp = int(((pred == 1) & (z == 0)).sum()); fn = int(((pred == 0) & (z == 1)).sum())
        return {"correct": tp + tn, "incorrect": fp + fn, "accuracy": (tp + tn) / N,
                "TP": tp, "FP": fp, "TN": tn, "FN": fn,
                "avg_tests": float(np.mean(tests_used)), "total_tests": int(np.sum(tests_used)),
                "brier": float(np.mean((score - z) ** 2))}

    pred_23 = (_nam(b).sum(axis=1) >= 2).astype(int)
    summary = pd.DataFrame({
        f"stopping (gamma={b.P.GAMMA:g})": stats(b.pred, b.n_tests, b.post_stop),
        "all tests":       stats((b.post_all >= theta).astype(int), np.full(N, n_assays), b.post_all),
        "2-of-3 majority": stats(pred_23,                           np.full(N, n_assays), pred_23),
    }).T[["correct", "incorrect", "accuracy", "avg_tests", "total_tests", "TP", "FP", "TN", "FN", "brier"]]
    print(f"[{b.name}]  tuned params: {b.P}\n")
    print(summary.round(3).to_string())
    saved = 1 - b.n_tests.sum() / (N * n_assays)
    print(f"\ntests run: {int(b.n_tests.sum())} / {N * n_assays}  ({saved:.0%} fewer than all)")
    print(f"stopped before all tests: {int((b.n_tests < n_assays).sum())} / {N}")
    print(pd.Series(b.n_tests).value_counts().sort_index().rename_axis("n_tests").rename("chemicals").to_string())
    return summary


# ----------------------------------------------------------------------------------------------
# Calibration -- the panel that exposes over-confidence (the reason for optimising Brier not accuracy)
# ----------------------------------------------------------------------------------------------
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
        ax.plot(conf, acc, "-o", color="#4C72B0", label="model")
        for c, a, n in zip(conf, acc, cnt):
            ax.annotate(str(n), (c, a), fontsize=7, color="0.4",
                        xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("mean predicted P(z=1)"); ax.set_ylabel("empirical P(z=1)")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_title(f"{b.name}: reliability (ECE={ece:.3f}, Brier={brier:.3f})")
        ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout(); plt.show()
    return {"ece": ece, "brier": brier, "mean_conf": float(p.mean())}


# ----------------------------------------------------------------------------------------------
# A. does testing move the belief? prior vs posterior + |delta| histogram
# ----------------------------------------------------------------------------------------------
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
        axh.set_xlabel(r"$|$posterior $-$ prior$|$"); axh.set_ylabel("chemicals"); axh.set_title("belief shift")
        for sp in (ax, axh): sp.spines[["top", "right"]].set_visible(False)
        plt.tight_layout(); plt.show()
    return delta


# ----------------------------------------------------------------------------------------------
# B. is a peaked prior the cause? belief shift & tests-run vs prior concentration (ESS)
# ----------------------------------------------------------------------------------------------
def ess_analysis(b, show=True):
    if not b.has_weights:
        print(f"[{b.name}] no analogue weights -> ESS diagnostics skipped")
        return
    ESS, nt, delta = b.ESS, b.n_tests, b.post_stop - b.prior_p
    correct = b.pred == b.z_true
    if show:
        rng = np.random.default_rng(0)
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
        for lab, mask, col in [("correct", correct, "#4C72B0"), ("incorrect", ~correct, "#C44E52")]:
            axs[0].scatter(ESS[mask], np.abs(delta)[mask], s=20, color=col, alpha=0.7, label=lab)
            axs[1].scatter(ESS[mask], nt[mask] + rng.uniform(-0.15, 0.15, mask.sum()),
                           s=20, color=col, alpha=0.7, label=lab)
        axs[0].set_ylabel(r"$|$posterior $-$ prior$|$"); axs[0].set_title("B1. belief shift vs prior concentration")
        axs[1].set_ylabel("tests run (jittered)"); axs[1].set_yticks([1, 2, 3])
        axs[1].set_title("B2. tests run vs prior concentration")
        for ax in axs:
            ax.set_xlabel(r"prior ESS $= 1/\sum_i w_i^2$"); ax.set_xscale("log")
            ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout(); plt.show()
    print(f"corr(log ESS, |delta|)   = {np.corrcoef(np.log(ESS), np.abs(delta))[0,1]:+.2f}")
    print(f"corr(log ESS, tests run) = {np.corrcoef(np.log(ESS), nt)[0,1]:+.2f}")
    if b.eig0 is not None and not np.isnan(b.eig0).all():
        print(f"corr(log ESS, max EIG@0) = {np.corrcoef(np.log(ESS), b.eig0)[0,1]:+.2f}")


# ----------------------------------------------------------------------------------------------
# C. failure tables + forced-all "rescue" scatter, for FP and FN
# ----------------------------------------------------------------------------------------------
def failure_table(b, which="FP", show=True):
    assert which in ("FP", "FN")
    idx = np.where(b.cat == which)[0]
    theta = b.P.THETA
    edge = COL[which]
    if show:
        fig, ax = plt.subplots(figsize=(6.2, 6.2))
        for j in idx:
            ax.annotate("", xy=(b.prior_p[j], b.post_all[j]), xytext=(b.prior_p[j], b.prior_p[j]),
                        arrowprops=dict(arrowstyle="->", color="0.7", lw=0.8))
        ax.scatter(b.prior_p[idx], b.post_stop[idx], s=45, facecolors="none", edgecolors=edge, label="stopping")
        ax.scatter(b.prior_p[idx], b.post_all[idx],  s=45, color=edge, label="forced all 3 tests")
        ax.plot([0, 1], [0, 1], "--", color="0.6", lw=1); ax.axhline(theta, color="lightgrey", lw=1)
        ax.set_xlabel(r"prior $P(z=1\mid s_0)$"); ax.set_ylabel(r"posterior $P(z=1)$")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_title(f"{b.name}: {len(idx)} {which}s — does forcing all tests rescue them?")
        ax.legend(frameon=False, loc="lower right"); ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout(); plt.show()

    AB = {"NAM1": "A", "NAM2": "B", "NAM3": "C"}
    n_pos_assay = _nam(b).sum(axis=1)
    if which == "FP":
        stuck = int((b.post_all[idx] >= theta).sum())
        print(f"of {len(idx)} FPs: {stuck} remain >= theta even after forcing all 3 tests")
    else:
        stuck = int((b.post_all[idx] < theta).sum())
        print(f"of {len(idx)} FNs: {stuck} remain < theta even after forcing all 3 tests")
    cols = {"row": idx,
            "prior": b.prior_p[idx].round(3), "post_stop": b.post_stop[idx].round(3),
            "post_all": b.post_all[idx].round(3), "n_tests": b.n_tests[idx],
            "tests_ran": [{AB[k]: v for k, v in b.tests_run[i].items()} for i in idx],
            "pos_assays": n_pos_assay[idx]}
    if b.ctx is not None:
        cols["alert"] = [b.ctx.alerts[i] for i in idx]
    if b.has_weights:
        cols["ESS_prior"] = b.ESS[idx].round(1); cols["ESS_stop"] = b.ess_stop[idx].round(1)
    tbl = pd.DataFrame(cols).sort_values("prior", ascending=(which == "FN"))
    print(f"\n{which}s (sorted by prior):"); print(tbl.to_string(index=False))
    return tbl


# ----------------------------------------------------------------------------------------------
# E. belief trajectories under FORCED testing, coloured by each test's result
# ----------------------------------------------------------------------------------------------
def trajectories(b, which="FP", show=True):
    idx = np.where(b.cat == which)[0]
    theta = b.P.THETA
    if show:
        rng = np.random.default_rng(1 if which == "FP" else 2)
        fig, ax = plt.subplots(figsize=(8, 5))
        for j in idx:
            y = b.traj_all[j]; outs = b.traj_out[j]
            xs = np.arange(len(y)) + rng.uniform(-0.08, 0.08)
            ax.plot(xs, y, "-", color="0.85", lw=1, zorder=1)
            for k in range(1, len(y)):
                ax.plot(xs[k-1:k+1], y[k-1:k+1], "-", color=OUTCOL[outs[k-1]], lw=1.8, alpha=0.75, zorder=2)
                ax.scatter(xs[k], y[k], s=28, color=OUTCOL[outs[k-1]], zorder=3)
            ax.scatter(xs[0], y[0], s=18, color="0.5", zorder=3)
        ax.axhline(theta, color="lightgrey", ls="--", lw=1)
        ax.set_xlabel("tests run"); ax.set_ylabel(r"$P(z=1)$")
        ax.set_xticks([0, 1, 2, 3]); ax.set_ylim(0, 1); ax.set_title(f"{b.name}: {which} belief trajectories")
        ax.legend(handles=[Line2D([0], [0], marker="o", color="w", markerfacecolor=OUTCOL[1], label="positive assay"),
                           Line2D([0], [0], marker="o", color="w", markerfacecolor=OUTCOL[0], label="negative assay"),
                           Line2D([0], [0], marker="o", color="w", markerfacecolor="0.5", label="prior")],
                  frameon=False, loc="lower right" if which == "FP" else "upper right")
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout(); plt.show()
    start = int((np.array([b.traj_all[j][0] for j in idx]) >= theta).sum()) if which == "FP" \
            else int((np.array([b.traj_all[j][0] for j in idx]) < theta).sum())
    end   = int((np.array([b.traj_all[j][-1] for j in idx]) >= theta).sum()) if which == "FP" \
            else int((np.array([b.traj_all[j][-1] for j in idx]) < theta).sum())
    print(f"{which}s on the wrong side at step 0: {start}/{len(idx)}; after 3 forced tests: {end}/{len(idx)}")


# ----------------------------------------------------------------------------------------------
# F. Bayes-factor decomposition per failure case: prior log-odds vs cumulative assay logLR
# ----------------------------------------------------------------------------------------------
def bayes_factor(b):
    if not b.has_weights:
        print(f"[{b.name}] no analogue weights -> Bayes-factor decomposition skipped")
        return
    ctx = b.ctx
    def case(cand):
        hist = [j for j in range(ctx.N) if j != cand]
        z_hist = ctx.z_full[np.array(hist)]
        w0 = b.w0_list[cand]
        pred_c = int(b.post_stop[cand] >= b.P.THETA); true_c = int(b.z_true[cand])
        i_loc = np.where(z_hist == pred_c)[0][np.argmax(w0[z_hist == pred_c])]
        j_loc = np.where(z_hist == true_c)[0][np.argmax(w0[z_hist == true_c])]
        i_row, j_row = hist[i_loc], hist[j_loc]
        prior_lo = float(np.log(w0[j_loc] / w0[i_loc]))
        assay_lo = 0.0
        for r, v in b.tests_run[cand].items():
            Lj = assay_likelihood(v, int(ctx.data.loc[j_row, r]), b.P.RHO0 * ctx.RHO[r])
            Li = assay_likelihood(v, int(ctx.data.loc[i_row, r]), b.P.RHO0 * ctx.RHO[r])
            assay_lo += float(np.log(Lj / Li))
        return {"row": cand, "pred": pred_c, "true": true_c,
                "w_right_share": float(w0[z_hist == true_c].sum()),
                "prior_logodds": prior_lo, "assay_logLR": assay_lo, "total": prior_lo + assay_lo}

    for lab, arr in [("FALSE POSITIVES", np.where(b.cat == "FP")[0]),
                     ("FALSE NEGATIVES", np.where(b.cat == "FN")[0])]:
        if len(arr) == 0:
            print(f"=== {lab} === none\n"); continue
        tb = pd.DataFrame([case(c) for c in arr])
        tb["dominates"] = np.where(tb.prior_logodds.abs() > tb.assay_logLR.abs(), "PRIOR", "assay")
        print(f"=== {lab} ==="); print(tb.round(3).to_string(index=False))
        mp, ma = tb.prior_logodds.abs().median(), tb.assay_logLR.abs().median()
        ratio = f"{mp/ma:.1f}x" if ma > 1e-9 else "inf"
        print(f"median |prior log-odds| {mp:.2f} vs median |assay logLR| {ma:.2f}  -> prior is {ratio} the assay\n")


# ----------------------------------------------------------------------------------------------
# Full battery
# ----------------------------------------------------------------------------------------------
def run_full_diagnostics(b, show=True):
    print("=" * 70, f"\nDIAGNOSTICS — {b.name}\n" + "=" * 70)
    print("\n--- summary vs 2-of-3 ---")
    summary_table(b)
    print("\n--- calibration ---")
    calibration(b, show=show)
    print("\n--- A. prior -> posterior movement ---")
    prior_vs_posterior(b, show=show)
    print("\n--- B. belief shift vs prior concentration (ESS) ---")
    ess_analysis(b, show=show)
    for which in ("FP", "FN"):
        print(f"\n--- C. {which} failure table ---")
        failure_table(b, which, show=show)
        print(f"\n--- E. {which} trajectories ---")
        trajectories(b, which, show=show)
    print("\n--- F. Bayes-factor decomposition ---")
    bayes_factor(b)
