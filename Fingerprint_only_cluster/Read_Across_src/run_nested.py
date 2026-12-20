"""
run_nested.py -- nested cross-validation of rho / rho_t / rho_{i,t} with FINGERPRINTS ONLY.

Structural similarity and nothing else: no expert alerts, no mechanism classes. That is
`fingerprint_only.FP_BASE` -- `PRIOR = "chem_prior"` with `LAMBDA_C = 0`, which collapses

    K_chem(b_i, b_j) = exp(-LAMBDA_F d_ij + LAMBDA_C phi_ij)   ->   exp(-LAMBDA_F d_ij)

Because `models.fold_fit` builds ONE K_chem and hands it to both the prior w^(0) and the neighbourhood
seed kappa^(0), that single parameter strips the mechanistic term from BOTH. Nothing is excluded from
kappa by hand. `fingerprint_only.verify_fp` asserts it, and asserts the control -- at LAMBDA_C = 4 the
same test fails -- so the claim is measured rather than commented.

    model    narrow   wide      what changes
    rho          28     63      LAMBDA_F, RHO
    rho_t      1372   3087      LAMBDA_F, RHO1 / RHO2 / RHO3
    rho_it      144   2520      LAMBDA_F, LAMBDA_P / RHO0 / ETA   <- widened; see grids.py

LAMBDA_F IS FREE ON EVERY RUNG, including scalar rho. The ablation re-optimises the prior rather than
inheriting `tuned.py`'s LAMBDA_F, which was chosen in the presence of the phi boost this model no
longer has. So every rung here carries one tuned prior parameter more than the corresponding
NAM-only rung, and the optimism column is charged for it.

THE MIDDLE RUNG OF A LADDER. Leave-one-out Brier at the tuned setting:

    rung        uniform      fingerprint only      fingerprint + expert
    rho          0.1115           0.1055                  0.1030
    rho_t        0.1115           0.1046                  0.1021
    rho_it       0.1057           0.1041                  0.0931

Those are LOO-tuned and flattering. This job produces the honest, out-of-fold version of the middle
column, to be read against `NAM_only_tests/` and `Read_Across_Results/`.

THE LINK on rho_it is `--eta-scale`/`--tau`, DEFAULTING TO "const" -- the write-up's plain scalar eta,
which is what every existing output in this folder was run under and reproduces byte for byte. rho and
rho_t have no eta/kappa at all, so both flags are silent no-ops on them. Pass `--eta-scale neff_full
--tau 5` to match the setting used for the myopic-vs-non-myopic comparison (see
Read_Across_Full_Chem_cluster/, which studies the same link under the full chemical prior); the
narrow-grid self-check against `fingerprint_only.SCORES` only has a pinned reference for "const" and is
announced as SKIPPED otherwise, rather than silently passing.

USAGE
    python grids.py                                              # the grid gate
    python fingerprint_only.py                                   # the no-alerts gate
    python run_nested.py --loo --grid tiny  --workers 4  --out ../fp_only_smoke_out
    python run_nested.py --loo --grid small --workers 16 --out ../fp_only_greedy_small_out
    python run_nested.py --loo --grid wide  --workers 64 --threads 1 --resume

    # the neff_full/tau=5 comparison rung
    python run_nested.py --loo --grid wide --models rho_it --eta-scale neff_full --tau 5 \
           --workers 64 --threads 1 --out ../fp_only_greedy_wide_neff_full_tau5_out --resume

`--loo` gives 167 folds of one chemical, deterministic, so predictions.csv joins to
`Read_Across_Results/loo_out/predictions.csv` and `NAM_only_tests/*/predictions.csv` on `row`, and the
three priors pair chemical by chemical without sharing a fold file.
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
_ap.add_argument("--k", type=int, default=5, help="outer folds; ignored when --loo is set")
_ap.add_argument("--loo", action="store_true",
                 help="LEAVE-ONE-OUT outer loop: every chemical its own fold, predicted from the "
                      "full remaining N-1. Matches Read_Across_Results/loo_out/.")
_ap.add_argument("--seed", type=int, default=0, help="fold partition seed (ignored under --loo)")
_ap.add_argument("--workers", type=int, default=1, help="processes for the inner search")
_ap.add_argument("--threads", type=int, default=1, help="BLAS threads per process")
_ap.add_argument("--objective", default="brier", choices=("brier", "cross_entropy"))
_ap.add_argument("--models", nargs="+", default=["rho", "rho_t", "rho_it"])
_ap.add_argument("--prior", default="chem_prior", choices=("chem_prior",),
                 help="fixed: this folder is the fingerprint-only study, so the prior is K_chem with "
                      "LAMBDA_C = 0. The uniform row lives in NAM_only_cluster/.")
_ap.add_argument("--policy", default="greedy", choices=("greedy", "bellman"),
                 help="greedy = argmax IG with the KL stopping rule (models.fold_fit). bellman = "
                      "backward induction (bellman.fold_fit), which also honours --cost and --eps.")
_ap.add_argument("--cost", type=float, default=0.003,
                 help="acquisition cost c, in Brier units. A CONSTANT of the decision problem, not a "
                      "tuned parameter: minimising Brier + c*tests over c is degenerate.")
_ap.add_argument("--eps", type=float, default=0.0,
                 help="confidence target in the stop reward, -max(p(1-p) - eps, 0). eps = 0 is the "
                      "plain -p(1-p) and reproduces every earlier run. eps = 0.09 means 'confident "
                      "once p <= 0.1 or p >= 0.9'. Like --cost this is a stated constant of the "
                      "decision problem rather than a tuned axis. Inert under --policy greedy.")
_ap.add_argument("--grid", default="narrow", choices=("narrow", "wide", "tiny", "small"),
                 help="narrow keeps settings-count parity with the chem_prior runs and self-checks "
                      "against fingerprint_only.SCORES; wide extends LAMBDA_F and rho_it; small is "
                      "the notebook placeholder; tiny is the smoke gate. See grids.py.")
_ap.add_argument("--eta-scale", dest="eta_scale", default="const",
                 choices=("const", "neff", "neff_full"),
                 help="which link rho_it's ETA is read under (models.rho_it). const = the write-up's "
                      "plain scalar eta -- the DEFAULT, and what every existing output in this folder "
                      "was run under. neff / neff_full additionally scale eta by the anchor's "
                      "effective neighbourhood size n_eff; neff_full is the setting used for the "
                      "myopic-vs-non-myopic comparison. rho and rho_t have no eta/kappa, so this is a "
                      "silent no-op on them.")
_ap.add_argument("--tau", type=float, default=5.0,
                 help="ETA_SCALE != const only: the support half-point (models.rho_it). Inert under "
                      "the default --eta-scale const. Declared per run, never fitted -- it is never an "
                      "axis inside any grid here.")
_ap.add_argument("--out", default=None,
                 help="default ../fp_only_{policy}_{grid}_out, + _{eta_scale}_tau{tau} when "
                      "--eta-scale is not const, so the two links can never overwrite each other")
_ap.add_argument("--resume", action="store_true")
_ap.add_argument("--strict", action="store_true",
                 help="recompute alert_size per fold. OFF by default, for parity with the greedy run "
                      "-- and INERT here: alert_size enters only through phi, which LAMBDA_C = 0 "
                      "removes. fingerprint_only.verify_fp check 5 asserts that.")
args = _ap.parse_args()
if args.out is None:
    _suffix = "" if args.eta_scale == "const" else f"_{args.eta_scale}_tau{args.tau:g}"
    args.out = os.path.join("..", f"fp_only_{args.policy}_{args.grid}{_suffix}_out")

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
from dataclasses import replace

import nested as NS
from data import load_context, TEST_COLS
from models import Params, cross_entropy
import fingerprint_only as FP
import grids as G


def build_grids(kind, models):
    """The grids come from `grids.py`, which imports the narrow one from `fingerprint_only.py` and
    owns only the widening. `G.verify()` asserts WIDE contains NARROW, that every grid frees LAMBDA_F,
    and that none frees an axis that is dead at LAMBDA_C = 0."""
    G.verify()
    return {m: G.CHOICES[kind][m] for m in models}


def main():
    t_start = time.time()
    os.makedirs(args.out, exist_ok=True)
    log_lines = []

    def say(s=""):
        print(s, flush=True)
        log_lines.append(str(s))

    ctx = load_context()
    z = ctx.z_full.astype(float)
    # FP.fp_params, not FP_BASE directly or replace(FP_BASE, ...) -- it refuses anything in FP.BANNED,
    # so a stray LAMBDA_C could never sneak back in through this call. ETA_SCALE/TAU are not banned.
    BASE = FP.fp_params(ETA_SCALE=args.eta_scale, TAU=args.tau)
    GR = build_grids(args.grid, args.models)

    # ---- the folder is fingerprint-only: assert it rather than trusting the flag ------------------
    # A run that silently picked up LAMBDA_C > 0 would look entirely plausible and would simply be the
    # chemical study again, so every route by which that could happen is closed here.
    assert args.prior == "chem_prior", "Fingerprint_only runs the chemical prior with LAMBDA_C = 0"
    assert BASE.PRIOR == "chem_prior" and BASE.LAMBDA_C == 0.0, ("FP_BASE is not the fingerprint-only "
                                                                 f"model: {BASE}")
    assert BASE.ETA_SCALE == args.eta_scale, "eta_scale did not reach BASE"
    assert BASE.TAU == args.tau, "tau did not reach BASE"
    for m in args.models:
        bad = [k for k in GR[m] if k in FP.BANNED]
        assert not bad, f"{m} grid frees {bad}, which would override LAMBDA_C = 0"
        assert "LAMBDA_F" in GR[m], f"{m} grid does not free LAMBDA_F, the only prior axis"
    if args.grid == "narrow":
        for m in args.models:
            assert GR[m] == FP.GRIDS[m], f"{m} narrow grid is not fingerprint_only.GRIDS"

    # The six invariances, inline, before a single fit: K_chem is exactly exp(-LAMBDA_F d); the prior
    # AND the neighbourhood are both invariant to ALPHA / N_MIN; no prediction moves; the panel-wide
    # alert_size reaches nothing; and the control at LAMBDA_C = 4 fails. ~15 leave-one-out passes.
    say("no-alerts gate (fingerprint_only.verify_fp)")
    FP.verify_fp(ctx)
    say()

    if args.loo:
        fold = NS.loo_folds(ctx.N)
        if "--k" in sys.argv:
            say("  NOTE: --k is ignored because --loo was given.")
    else:
        fold = NS.outer_folds(z, K=args.k, seed=args.seed)
    ft = NS.fold_table(fold, ctx.z_full)
    np.save(os.path.join(args.out, "fold.npy"), fold)

    say("=" * 100)
    say(f"FINGERPRINT-ONLY nested CV   N = {ctx.N}   folds = {int(ft.shape[0])}"
        f"   {'LOO' if NS.is_loo(fold) else f'{args.k}-fold stratified'}")
    say(f"  policy {args.policy}   prior {args.prior} with LAMBDA_C = {BASE.LAMBDA_C:g}"
        f"   grid {args.grid}   objective {args.objective}   strict {args.strict}"
        f"   workers {args.workers}")
    if args.eta_scale == "const":
        say("  link: const -- rho_it's write-up scalar eta (TAU inert)")
    else:
        say(f"  link: {args.eta_scale}, TAU {args.tau:g} -- rho_it's eta additionally scaled by "
            f"n_eff (rho, rho_t unaffected)")
    if args.policy == "bellman":
        say(f"  cost c = {args.cost}   eps = {args.eps}")
    if args.policy == "bellman" and args.eps > 0:
        say(f"  stop reward -max(p(1-p) - {args.eps:g}, 0): confident once "
            f"p <= {(1 - np.sqrt(max(1 - 4*args.eps, 0)))/2:.4f} or "
            f"p >= {1 - (1 - np.sqrt(max(1 - 4*args.eps, 0)))/2:.4f}")
    say(f"  settings: " + ", ".join(f"{m} {len(NS._combos(GR[m])[1])}" for m in args.models))
    say(f"  library: inner tr\\{{i}}, outer tr  -> "
        f"{ctx.N - 2 if NS.is_loo(fold) else '~'} / {ctx.N - 1 if NS.is_loo(fold) else '~'} analogues")
    say()

    # ---- the LOO-TUNED reference, computed rather than hardcoded ---------------------------------
    say("LOO-tuned reference (full-panel grid search, the number nesting is charged against)")
    held = {}
    for m in args.models:
        t0 = time.time()
        best_b, best_s = NS.loo_tuned(ctx, m, GR[m], BASE, args.cost,
                                      objective=args.objective, n_jobs=args.workers, eps=args.eps,
                                      policy=args.policy)
        held[m] = best_b
        say(f"  {m:8} {len(NS._combos(GR[m])[1]):5d} settings -> {args.objective} {best_b:.4f}"
            f"   {best_s}   [{time.time() - t0:.0f}s]")

    # The narrow greedy cell is exactly what fingerprint_only.py already recorded, so it is the
    # end-to-end proof that this driver is the same engine. Asserted, not eyeballed.
    # fingerprint_only.SCORES only pins the const link, so this can only fire there -- a
    # neff/neff_full run has no pinned reference and says so instead of silently skipping.
    _pinned = (args.policy == "greedy" and args.grid == "narrow" and args.objective == "brier"
              and args.eta_scale == "const")
    if _pinned:
        for m in args.models:
            want = FP.SCORES[m]["brier"]
            assert abs(held[m] - want) < 5e-5, (m, held[m], want)
        say(f"  = Read_Across_src/fingerprint_only.py SCORES, all {len(args.models)} models ✓")
    elif args.policy == "greedy" and args.grid == "narrow" and args.objective == "brier":
        say(f"  NO PINNED REFERENCE at --eta-scale {args.eta_scale} (TAU {args.tau:g}): "
            f"fingerprint_only.py only pins the const link. self-check SKIPPED.")
    say()

    # ---- the nested run, one model at a time, each saved as it completes --------------------------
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
            NRES[m] = NS.nested_run(ctx, m, GR[m], BASE, fold, args.cost,
                                    objective=args.objective, strict=args.strict,
                                    verbose=True, n_jobs=args.workers, eps=args.eps,
                                    policy=args.policy)
        except Exception as e:                    # one model failing must not lose the others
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
    say("LOO number was flattering; expect it to grow with the number of settings searched.")
    say()
    say(opt.round(4).to_string(index=False))

    for m, r in NRES.items():
        NS.chosen_table(r).to_csv(os.path.join(args.out, f"chosen_{m}.csv"), index=False)
        r["per_fold"].to_csv(os.path.join(args.out, f"per_fold_{m}.csv"), index=False)

    NS.predictions_frame(ctx, NRES, fold).to_csv(os.path.join(args.out, "predictions.csv"),
                                                 index=False)

    say("\n" + "=" * 100)
    say("CHOSEN SETTINGS, commonest first. A single setting winning most folds means the objective")
    say("surface has a real optimum; a thin spread means it is flat and any one-shot 'tuned' value")
    say("was arbitrary. Watch LAMBDA_F in particular -- it is the only prior axis, so a wide spread")
    say("there says the fingerprint scale is barely identified.\n")
    for m, r in NRES.items():
        cs = NS.chosen_summary(r)
        say(f"{m}  ({len(cs)} distinct settings over {len(r['chosen'])} folds; "
            f"top setting took {cs['share'].iloc[0]:.0%})")
        say(cs.head(6).to_string(index=False))
        say()

    if NS.is_loo(fold):
        say("PER-FOLD outer Brier is NOT MEANINGFUL under leave-one-out: each fold holds one")
        say("chemical, so its 'Brier' is that chemical's squared error. Read the pooled number.")

    meta = {"argv": sys.argv, **vars(args), "N": int(ctx.N),
            "study": "fingerprint_only", "lambda_c": float(BASE.LAMBDA_C),
            "policy": args.policy, "mode": "loo" if args.loo else "kfold", "K": int(ft.shape[0]),
            "n_settings": {m: len(NS._combos(GR[m])[1]) for m in args.models},
            "grids": {m: {k: list(map(float, v)) for k, v in GR[m].items()} for m in args.models},
            "held_best": held, "fold_sizes": ft.to_dict("records"), "seconds": timings,
            "total_seconds": time.time() - t_start, "failed": failed,
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                         "pandas": pd.__version__}}
    # Assert the identifying facts reached the file rather than trusting them: a run whose meta.json
    # said the wrong LAMBDA_C would be read as the wrong experiment for as long as it existed.
    assert meta["eps"] == args.eps, "eps did not reach meta.json"
    assert meta["lambda_c"] == 0.0, "lambda_c did not reach meta.json"
    assert meta["eta_scale"] == args.eta_scale, "eta_scale did not reach meta.json"
    assert meta["tau"] == args.tau, "tau did not reach meta.json"
    assert all(r["eps"] == args.eps for r in NRES.values()), "eps did not reach the engine"
    assert all(r["policy"] == args.policy for r in NRES.values()), "policy did not reach the engine"
    assert all(r["P_modal"].LAMBDA_C == 0.0 for r in NRES.values()), \
        "a fold chose a setting with LAMBDA_C != 0"
    assert all(r["P_modal"].ETA_SCALE == args.eta_scale for r in NRES.values()), \
        "a fold moved the link"
    assert all(r["P_modal"].TAU == args.tau for r in NRES.values()), "a fold moved TAU"
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)

    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")

    say(f"\ndone in {time.time() - t_start:.0f}s -> {args.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
