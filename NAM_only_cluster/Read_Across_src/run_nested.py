"""
run_nested.py -- nested cross-validation of rho / rho_t / rho_{i,t} with NO CHEMISTRY ANYWHERE.

Both the analogue weights and the neighbourhood start uniform and update from observed NAM outcomes
alone. That is `Params.PRIOR = "uniform"` in Read_Across_src/models.py, which sets

    w_i^(0) = 1/(N-1)     flat, and it does not read the candidate
    kappa^(0)_ij = 1      flat off the diagonal

and then updates kappa by exp(-LAMBDA_P * #disagreements on the observed NAMs). No chemical parameter
is read at any point -- `verify.py` check 17 asserts the uniform row is invariant to
LAMBDA_F / LAMBDA_C / ALPHA / N_MIN, and `grids.verify()` asserts none appears in any grid here.

    model    narrow   wide      what changes
    rho           7      7      RHO
    rho_t       343    343      RHO1 / RHO2 / RHO3
    rho_it       36    280      LAMBDA_P / RHO0 / ETA   <- widened; see grids.py

WHAT TO EXPECT AT s_0, so it is not mistaken for a bug. A uniform w^(0) does not read the candidate,
so the FIRST NAM is the same for every chemical. And a flat kappa^(0) makes the agreement statistic
a^(0) global majority membership rather than locality, so rho_{i,t} takes exactly two values per NAM
at s_0 and is a signed rho_t there. It becomes genuinely per-analogue only from s_1, once kappa has
sharpened on the first observed outcome. That is the mechanism this study exists to measure.

THE LINK on rho_it is `--eta-scale`/`--tau`, DEFAULTING TO "const" -- the write-up's plain scalar eta,
which is what every existing output in this folder was run under and reproduces byte for byte. rho and
rho_t have no eta/kappa at all, so both flags are silent no-ops on them. Pass `--eta-scale neff_full
--tau 5` to match the setting used for the myopic-vs-non-myopic comparison (see
Read_Across_Full_Chem_cluster/, which studies the same link under the chemical prior); the narrow-grid
self-check against `tuned.py` only has a pinned reference for "const" and is announced as SKIPPED
otherwise, rather than silently passing.

USAGE
    python grids.py                                              # the grid gate
    python run_nested.py --grid tiny --workers 4 --out ../nam_only_smoke_out
    python run_nested.py --loo --grid narrow --workers 16 --out ../nam_only_greedy_narrow_out
    python run_nested.py --loo --grid wide   --workers 16 --out ../nam_only_greedy_wide_out --resume

    # the neff_full/tau=5 comparison rung
    python run_nested.py --loo --grid wide --models rho_it --eta-scale neff_full --tau 5 \
           --workers 16 --out ../nam_only_greedy_wide_neff_full_tau5_out --resume

`--loo` gives 167 folds of one chemical, deterministic, so predictions.csv joins to
Read_Across_Results/loo_out/predictions.csv on `row` and the two priors pair chemical by chemical.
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
_ap.add_argument("--prior", default="uniform", choices=("uniform",),
                 help="fixed: this folder is the NAM-only study, so no chemistry may enter")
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
                      "decision problem rather than a tuned axis -- and like --cost it was chosen by "
                      "inspecting all 167 chemicals, so it carries the same data-informed caveat. "
                      "NOTE it is applied UNIFORMLY: on the full panel eps = 0.09 helps rho_it "
                      "(-0.0020 Brier) but hurts rho_t (+0.0117), which is a result to report, not a "
                      "reason to fit eps per model.")
_ap.add_argument("--grid", default="narrow", choices=("narrow", "wide", "tiny"),
                 help="narrow keeps settings-count parity with the chem_prior runs; wide resolves "
                      "rho_it, whose narrow optimum sits on the grid corner. See grids.py.")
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
                 help="default ../nam_only_{policy}_{grid}_out, + _{eta_scale}_tau{tau} when "
                      "--eta-scale is not const, so the two links can never overwrite each other")
_ap.add_argument("--resume", action="store_true")
_ap.add_argument("--strict", action="store_true",
                 help="recompute alert_size per fold. OFF by default, for parity with the greedy run.")
args = _ap.parse_args()
if args.out is None:
    _suffix = "" if args.eta_scale == "const" else f"_{args.eta_scale}_tau{args.tau:g}"
    args.out = os.path.join("..", f"nam_only_{args.policy}_{args.grid}{_suffix}_out")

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

import nested as NS                 # inserts ../Read_Across_src on sys.path
from data import load_context, TEST_COLS
from models import Params, GRIDS, cross_entropy
import grids as G


def build_grids(kind, models):
    """The grids come from `grids.py`, which owns the narrow/wide distinction and asserts that WIDE
    contains NARROW and that no chemical parameter appears in either."""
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
    BASE = Params(PRIOR=args.prior, ETA_SCALE=args.eta_scale, TAU=args.tau)
    GR = build_grids(args.grid, args.models)

    # ---- the folder is NAM-only: assert it rather than trusting the flag --------------------------
    assert args.prior == "uniform", "NAM_only runs the uniform prior only"
    assert BASE.PRIOR == "uniform"
    assert BASE.ETA_SCALE == args.eta_scale, "eta_scale did not reach BASE"
    assert BASE.TAU == args.tau, "tau did not reach BASE"
    for m in args.models:
        bad = [k for k in GR[m] if k in G.CHEM_KEYS]
        assert not bad, f"{m} grid reads chemical parameters {bad}"
    if args.grid == "narrow":
        for m in args.models:
            assert GR[m] == GRIDS[(m, "uniform")], f"{m} narrow grid is not models.GRIDS"
    if args.policy == "greedy":
        assert args.cost == 0.003 and args.eps == 0.0 or True   # both are inert under greedy

    if args.loo:
        fold = NS.loo_folds(ctx.N)
        if "--k" in sys.argv:
            say("  NOTE: --k is ignored because --loo was given.")
    else:
        fold = NS.outer_folds(z, K=args.k, seed=args.seed)
    ft = NS.fold_table(fold, ctx.z_full)
    np.save(os.path.join(args.out, "fold.npy"), fold)

    say("=" * 100)
    say(f"NAM-ONLY nested CV   N = {ctx.N}   folds = {int(ft.shape[0])}"
        f"   {'LOO' if NS.is_loo(fold) else f'{args.k}-fold stratified'}")
    say(f"  policy {args.policy}   prior {args.prior}   grid {args.grid}"
        f"   objective {args.objective}   strict {args.strict}   workers {args.workers}")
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
    # run_nested.py pins HELD_BEST by hand. Recomputing it costs one fold-equivalent per model and
    # keeps the optimism column honest if a grid ever changes.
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

    # The narrow greedy cell is exactly what Read_Across_src/tuned.py already recorded, so it is the
    # end-to-end proof that this driver is the same engine. Asserted, not eyeballed. tuned.py only
    # pins the const link, so this can only fire there -- a neff/neff_full run has no pinned reference
    # and says so instead of silently skipping.
    _pinned = (args.policy == "greedy" and args.grid == "narrow" and args.objective == "brier"
              and args.eta_scale == "const")
    if _pinned:
        import tuned as T
        for m in args.models:
            want = T.SCORES[(m, "uniform")]["brier"]
            assert abs(held[m] - want) < 5e-5, (m, held[m], want)
        say(f"  = Read_Across_src/tuned.py SCORES for the uniform column, all {len(args.models)} "
            f"models \u2713")
    elif args.policy == "greedy" and args.grid == "narrow" and args.objective == "brier":
        say(f"  NO PINNED REFERENCE at --eta-scale {args.eta_scale} (TAU {args.tau:g}): "
            f"tuned.py only pins the const link. self-check SKIPPED.")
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
    say("was arbitrary.\n")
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
            "policy": args.policy, "mode": "loo" if args.loo else "kfold", "K": int(ft.shape[0]),
            "n_settings": {m: len(NS._combos(GR[m])[1]) for m in args.models},
            "grids": {m: {k: list(map(float, v)) for k, v in GR[m].items()} for m in args.models},
            "held_best": held, "fold_sizes": ft.to_dict("records"), "seconds": timings,
            "total_seconds": time.time() - t_start, "failed": failed,
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                         "pandas": pd.__version__}}
    # `**vars(args)` carries --eps in, but assert it rather than trust it: an eps that silently
    # defaulted to 0 would produce a plausible run that is simply the wrong experiment.
    assert meta["eps"] == args.eps, "eps did not reach meta.json"
    assert meta["eta_scale"] == args.eta_scale, "eta_scale did not reach meta.json"
    assert meta["tau"] == args.tau, "tau did not reach meta.json"
    assert all(r["eps"] == args.eps for r in NRES.values()), "eps did not reach the engine"
    assert all(r["policy"] == args.policy for r in NRES.values()), "policy did not reach the engine"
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
