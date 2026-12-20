"""
run_nested.py -- nested LOO cross-validation of rho_{i,t} under the FULL CHEMICAL prior, with eta
scaled by the effective neighbourhood size.

ONE MODEL, ONE POLICY, ONE MODE. This folder answers a single question, so `--models`, `--policy` and
the LOO layout are fixed rather than optional: a typo cannot launch a different experiment.

THE PRIOR is `K_chem` at full strength -- Tanimoto distance AND the expert alert / mechanism boost --
so this is the rung `NAM_only_cluster/` (uniform) and `Fingerprint_only_cluster/` (LAMBDA_C = 0) are
measured against.

THE LINK is what is new. eta governs a CONTRADICTED anchor, one whose neighbourhood disagrees with its
own outcome (a_{i,t} < 1/2). The write-up's model applies one scalar eta to every such anchor. Here:

    n_eff,i^(k) = 1 / sum_{j != i} (kappatilde^(k)_ij)^2      participation ratio of the anchor's row
    s_i^(k)     = (n_eff - 1) / (n_eff - 1 + TAU)             saturating support, in [0, 1)
    eta_i^(k)   = ETA * s_i^(k)                               ETA is a CEILING, eta_max

    rho_{i,t}^(k) = RHO0 * g(2 a_{i,t}^(k) - 1 ; eta_i^(k))

A contradiction seen through effectively one chemical is weak evidence and is muted; the same
contradiction averaged over many comparably weighted neighbours is real and is allowed to invert.

TAU IS DECLARED PER RUN AND NEVER FITTED -- `grids.verify()` refuses any grid that frees it, so "no new
hyperparameter" stays literally true. `--tau` picks the variant:

    TAU = 1   s = 1 - 1/n_eff exactly     an anchor with n_eff of 2/5/9/40 keeps .50/.80/.89/.975
    TAU = 5   s = (n_eff-1)/(n_eff-1+5)   the default; the same anchors keep .17/.44/.62/.89

Both are the same one-parameter family, not two links -- `full_chem.verify_fc` check 0 asserts the
TAU = 1 identity rather than arguing it. TAU = 1 is much the gentler correction: at the tuned setting
it moves the posterior 0.097 from the constant link, against 0.326 at TAU = 5.

NOT NESTED IN THE WRITE-UP'S MODEL. No setting of ETA reproduces the constant link. ETA = 0 is pure
muting under both, which is the one edge they share. Say which link produced any quoted number.

    grid: 4 x 3 x 2 x 3 x 4 x 5 = 1440 settings   (the chemical row, ETA widened 3 -> 5)

WATCH `--strict`. This is the ONE rung of the ladder where the alert-size aggregate leak is live: it
gates the N_MIN boost inside phi, and here phi is switched on. Off by default for parity with
`Read_Across_Results/`; run it both ways and report the gap. See `nested.py`'s docstring.

USAGE
    python grids.py                                              # the grid gate
    python full_chem.py --fast                                   # the link gate
    python run_nested.py --grid tiny --workers 4  --out ../fc_smoke_out
    python run_nested.py --grid full --workers 64 --threads 1 --resume              # TAU = 5
    python run_nested.py --grid full --workers 64 --threads 1 --tau 1 --resume      # TAU = 1
    python run_nested.py --grid full --workers 64 --threads 1 --strict --resume

The outer loop is always 167 LOO folds, so predictions.csv joins to `Read_Across_Results/loo_out/`,
`NAM_only_tests/` and `Fingerprint_only_tests/` on `row`, and the rungs pair chemical by chemical.
"""
import argparse
import os
import sys
import time

# ------------------------------------------------------------------------------------------------
# BLAS thread caps must be set BEFORE numpy is imported, or they are ignored. So argparse runs at
# import time, exactly as `Read_Across_Results/run_nested.py` does.
# ------------------------------------------------------------------------------------------------
_ap = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--workers", type=int, default=1, help="processes for the inner search")
_ap.add_argument("--threads", type=int, default=1, help="BLAS threads per process")
_ap.add_argument("--objective", default="brier", choices=("brier", "cross_entropy"))
_ap.add_argument("--models", nargs="+", default=["rho_it"], choices=("rho_it",),
                 help="fixed: this folder is the rho_{i,t} study. rho and rho_t have no eta and so no "
                      "link to scale.")
_ap.add_argument("--policy", default="greedy", choices=("greedy",),
                 help="fixed: argmax_t IG_t with the KL stopping rule (models.fold_fit). Backward "
                      "induction lives in bellman_cluster/ and is not vendored here.")
_ap.add_argument("--grid", default="full", choices=("full", "tiny"),
                 help="full is the 1440-setting search and self-checks against full_chem.SCORES; "
                      "tiny is the deterministic smoke gate. See grids.py.")
_ap.add_argument("--eta-scale", dest="eta_scale", default="neff",
                 choices=("const", "neff", "neff_full"),
                 help="which link. rho = RHO0 * scale * g(2a-1 ; eta), s = (n_eff-1)/(n_eff-1+TAU). "
                      "const: scale 1, eta = ETA -- the write-up model. neff: scale 1, eta = ETA*s, "
                      "so s discounts CONTRADICTIONS only and is silent on two thirds of "
                      "anchor-NAM pairs. neff_full: scale = s, eta = ETA, so s discounts the WHOLE "
                      "transfer -- the only one that reaches an anchor whose neighbourhood AGREES "
                      "with it, which is where the worst failures of the neff run sit.")
_ap.add_argument("--tau", type=float, default=5.0,
                 help="the support half-point: s = (n_eff-1)/(n_eff-1+TAU), so TAU is the number "
                      "of effective neighbours BEYOND THE FIRST needed for half the eta ceiling. "
                      "TAU = 1 is exactly s = 1 - 1/n_eff, the gentlest correction (an anchor with "
                      "n_eff of 2/5/9/40 keeps 0.50/0.80/0.89/0.975 of eta). TAU = 5 is the "
                      "default. DECLARED PER RUN, never fitted -- grids.py refuses it as an axis. "
                      "Only 1 and 5 carry a pinned reference for the --grid full self-check.")
_ap.add_argument("--out", default=None,
                 help="default ../fc_greedy_{grid}_tau{tau}_out, + _strict under --strict, so two "
                      "TAU can never overwrite each other")
_ap.add_argument("--resume", action="store_true")
_ap.add_argument("--strict", action="store_true",
                 help="recompute alert_size per fold, removing the panel-wide aggregate leak. OFF by "
                      "default for parity with Read_Across_Results/. UNLIKE the other two rungs this "
                      "flag is LIVE here, because phi is switched on -- run it both ways.")
args = _ap.parse_args()
if args.out is None:
    args.out = os.path.join("..", f"fc_greedy_{args.grid}_{args.eta_scale}_tau{args.tau:g}_out" + ("_strict" if args.strict else ""))

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = str(args.threads)

os.environ.setdefault("MPLBACKEND", "Agg")

for _s in (sys.stdout, sys.stderr):          # Windows consoles default to cp1252
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

_HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(_HERE)                       # so --out is relative to this package, as in run_nested.py
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import json
import numpy as np
import pandas as pd

import nested as NS
from data import load_context
import full_chem as FC
import grids as G


def main():
    t_start = time.time()
    os.makedirs(args.out, exist_ok=True)
    log_lines = []

    def say(s=""):
        print(s, flush=True)
        log_lines.append(str(s))

    ctx = load_context()
    BASE = FC.fc_base(args.eta_scale, args.tau)   # the model for THIS run -- see full_chem.py
    G.verify()
    GR = {m: G.CHOICES[args.grid][m] for m in args.models}

    # ---- assert the experiment rather than trusting the flags ------------------------------------
    # A run that had silently reverted to the write-up's constant link would look entirely plausible
    # and would simply be the existing chemical study again, so every route to that is closed here.
    assert BASE.PRIOR == "chem_prior", f"the prior is not the full chemical one: {BASE.PRIOR}"
    assert BASE.ETA_SCALE == args.eta_scale in FC.ETA_SCALES, f"the link did not reach the base params: {BASE.ETA_SCALE}"
    assert BASE.TAU == args.tau > 0.0, f"TAU did not reach the base params: {BASE.TAU}"
    for m in args.models:
        bad = [k for k in GR[m] if k in FC.BANNED]
        assert not bad, f"{m} grid frees {bad}, which are stated constants of this model"
        assert "ETA" in GR[m], f"{m} grid does not free ETA"

    # The eight structural checks, inline, before a single fit: n_eff is 1 on a point mass and n on a
    # flat row and stays in [1, n] everywhere; the support hits 0 and 1/2 where it should; eta_i < 1
    # over the WHOLE grid so the degenerate point is unreachable; ETA = 0 agrees with the constant
    # link exactly; and two controls -- at ETA > 0 the links must DIFFER, and TAU must move the model.
    say("link gate (full_chem.verify_fc)")
    FC.verify_fc(ctx)
    say()

    fold = NS.loo_folds(ctx.N)
    ft = NS.fold_table(fold, ctx.z_full)
    np.save(os.path.join(args.out, "fold.npy"), fold)

    say("=" * 100)
    say(f"FULL-CHEM rho_(i,t), eta scaled by n_eff   N = {ctx.N}   folds = {int(ft.shape[0])}   LOO")
    say(f"  policy {args.policy}   prior {BASE.PRIOR}   ETA_SCALE {BASE.ETA_SCALE}"
        f"   TAU {BASE.TAU:g}   grid {args.grid}   objective {args.objective}"
        f"   strict {args.strict}   workers {args.workers}")
    if args.eta_scale == "const":
        say("  support: none -- eta is the write-up's scalar and TAU is inert")
    else:
        s = "s = 1 - 1/n_eff" if args.tau == 1.0 else f"s = (n_eff-1)/(n_eff-1+{args.tau:g})"
        where = "the WHOLE link" if args.eta_scale == "neff_full" else "the contradiction branch"
        say(f"  support: {s}, applied to {where}")
    if args.strict:
        say("  STRICT: alert_size recomputed per fold. NOT the protocol Read_Across_Results/ used.")
    say(f"  settings: " + ", ".join(f"{m} {len(NS._combos(GR[m])[1])}" for m in args.models))
    say(f"  library: inner tr\\{{i}}, outer tr  -> {ctx.N - 2} / {ctx.N - 1} analogues")
    say()

    # ---- the LOO-TUNED reference, computed rather than hardcoded ---------------------------------
    say("LOO-tuned reference (full-panel grid search, the number nesting is charged against)")
    held = {}
    for m in args.models:
        t0 = time.time()
        best_b, best_s = NS.loo_tuned(ctx, m, GR[m], BASE, 0.0, objective=args.objective,
                                      n_jobs=args.workers, eps=0.0, policy=args.policy)
        held[m] = best_b
        say(f"  {m:8} {len(NS._combos(GR[m])[1]):5d} settings -> {args.objective} {best_b:.4f}"
            f"   {best_s}   [{time.time() - t0:.0f}s]")

    # The full grid is exactly what full_chem.py already recorded, so this is the end-to-end proof
    # that this driver is the same engine. Asserted, not eyeballed. Skipped under --strict, which
    # changes the protocol, and at any TAU with no pinned reference -- announced either way, so a
    # missing self-check can never be mistaken for a passing one.
    _pinned = args.grid == "full" and args.objective == "brier" and not args.strict
    if _pinned and (args.eta_scale, args.tau) in FC.SCORES:
        for m in args.models:
            want = FC.SCORES[(args.eta_scale, args.tau)]["brier"]
            assert abs(held[m] - want) < 5e-5, (m, held[m], want)
        say(f"  = full_chem.py SCORES[{args.eta_scale}, TAU {args.tau:g}] ✓")
    elif _pinned:
        say(f"  NO PINNED REFERENCE for ({args.eta_scale}, TAU {args.tau:g}) (pinned: "
            + ", ".join(f"{a}/{b:g}" for a, b in sorted(FC.SCORES)) + "), self-check SKIPPED")
    say()

    # ---- the nested run --------------------------------------------------------------------------
    done = NS.load_results(args.out, args.models) if args.resume else {}
    if done:
        say(f"resuming: already have {', '.join(done)}\n")
    NRES, timings, failed = dict(done), {}, {}
    for m in args.models:
        if m in NRES:
            continue
        say(f"{m}  ({len(NS._combos(GR[m])[1])} settings x {int(ft.shape[0])} folds)")
        t0 = time.time()
        try:
            NRES[m] = NS.nested_run(ctx, m, GR[m], BASE, fold, 0.0, objective=args.objective,
                                    strict=args.strict, verbose=True, n_jobs=args.workers,
                                    eps=0.0, policy=args.policy)
        except Exception as e:
            failed[m] = f"{type(e).__name__}: {e}"
            say(f"  FAILED: {failed[m]}")
            continue
        timings[m] = time.time() - t0
        p = NS.save_result(args.out, NRES[m])
        r = NRES[m]
        isec = r.get("inner_seconds")
        if isec:
            nfit = len(NS._combos(GR[m])[1]) * int(ft.shape[0])
            say(f"  inner search {isec:.0f}s of {timings[m]:.0f}s total "
                f"({isec / timings[m]:.0%} compute, rest is worker startup and assembly); "
                f"{isec * args.workers / nfit:.3f} core-s per fit")
        say(f"  -> brier {r['brier']:.4f}  xent {r['cross_entropy']:.4f}  "
            f"acc {r['accuracy']:.4f}  assays {r['avg_tests']:.4f}   "
            f"[{timings[m]:.0f}s]  saved {os.path.basename(p)}")
        say()

    if not NRES:
        say("no model completed")
        return 1

    # ---- the tables ------------------------------------------------------------------------------
    opt = NS.optimism_table(NRES, held)
    opt.to_csv(os.path.join(args.out, "optimism.csv"), index=False)
    say("=" * 100)
    say("OPTIMISM -- pooled out-of-fold against this run's own LOO-tuned number. Positive means the")
    say("LOO number was flattering; expect it to grow with the number of settings searched, and this")
    say("grid searches 1440 against the chemical row's 864, so it is charged more.")
    say()
    say(opt.round(4).to_string(index=False))

    for m, r in NRES.items():
        NS.chosen_table(r).to_csv(os.path.join(args.out, f"chosen_{m}.csv"), index=False)
        r["per_fold"].to_csv(os.path.join(args.out, f"per_fold_{m}.csv"), index=False)

    NS.predictions_frame(ctx, NRES, fold).to_csv(os.path.join(args.out, "predictions.csv"),
                                                 index=False)

    say("\n" + "=" * 100)
    say("CHOSEN SETTINGS, commonest first. Watch ETA in particular: it is the ceiling on inversion,")
    say("and a spread across it says the folds disagree about how far a contradicted anchor should be")
    say("trusted -- which is the quantity this whole parameterisation is about.\n")
    for m, r in NRES.items():
        cs = NS.chosen_summary(r)
        say(f"{m}  ({len(cs)} distinct settings over {len(r['chosen'])} folds; "
            f"top setting took {cs['share'].iloc[0]:.0%})")
        say(cs.head(8).to_string(index=False))
        say()

    say("PER-FOLD outer Brier is NOT MEANINGFUL under leave-one-out: each fold holds one chemical,")
    say("so its 'Brier' is that chemical's squared error. Read the pooled number.")

    meta = {"argv": sys.argv, **vars(args), "N": int(ctx.N),
            "study": "full_chem_neff", "prior": BASE.PRIOR, "eta_scale": BASE.ETA_SCALE,
            "tau": float(BASE.TAU), "lambda_c_free": True,
            "mode": "loo", "K": int(ft.shape[0]),
            "n_settings": {m: len(NS._combos(GR[m])[1]) for m in args.models},
            "grids": {m: {k: list(map(float, v)) for k, v in GR[m].items()} for m in args.models},
            "held_best": held, "fold_sizes": ft.to_dict("records"), "seconds": timings,
            "total_seconds": time.time() - t_start, "failed": failed,
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                         "pandas": pd.__version__}}
    # Assert the identifying facts reached the file rather than trusting them: a meta.json naming the
    # wrong link would be read as the wrong experiment for as long as it existed.
    assert meta["eta_scale"] == args.eta_scale, "eta_scale did not reach meta.json"
    assert meta["tau"] == args.tau, "tau did not reach meta.json"
    assert all(r["P_modal"].TAU == args.tau for r in NRES.values()), "a fold moved TAU"
    assert all(r["P_modal"].ETA_SCALE == args.eta_scale for r in NRES.values()), \
        "a fold moved the link"
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)

    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")

    say(f"\ndone in {time.time() - t_start:.0f}s -> {args.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
