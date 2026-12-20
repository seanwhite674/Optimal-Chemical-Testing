"""
run_bellman_nested.py -- nested cross-validation of rho / rho_t / rho_{i,t} under the BELLMAN policy.

Produces the missing column of the comparison. `Read_Across_Results/loo_out/` already holds the greedy
side of the same experiment -- 167 leave-one-out folds, chem_prior, Brier objective, the same grids:

    model                       grid    LOO-tuned    nested     optimism
    scalar         (rho)         168      0.1030     0.1205      +0.0175
    per_test       (rho_t)      8232      0.1025     0.1506      +0.0481
    rho_it_seq_ct  (rho_it)      864      0.0990     0.0971      -0.0019

so the number a Bellman run has to beat is 0.0971, NOT the 0.0923 the notebook reports -- that one is
leave-one-out TUNED and is the analogue of greedy's 0.0990.

The folds are `np.arange(N)` under --loo, which is deterministic, so this run is paired with that one
chemical-by-chemical without either sharing a fold file. Join the two predictions.csv on `row`.

USAGE
    python run_bellman_nested.py --grid tiny --workers 4 --out ../smoke_out     # correctness gate
    python run_bellman_nested.py --loo --workers 64 --threads 1 --out ../bellman_out --resume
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
_ap.add_argument("--prior", default="chem_prior", choices=("chem_prior", "uniform"),
                 help="chem_prior is the only cell the greedy nested run covers")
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
_ap.add_argument("--grid", default="full", choices=("full", "tiny"))
_ap.add_argument("--out", default="bellman_out")
_ap.add_argument("--resume", action="store_true")
_ap.add_argument("--strict", action="store_true",
                 help="recompute alert_size per fold. OFF by default, for parity with the greedy run.")
args = _ap.parse_args()

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = str(args.threads)

os.environ.setdefault("MPLBACKEND", "Agg")

_HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(_HERE)                       # so --out is relative to this package, as in run_nested.py
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import json
import numpy as np
import pandas as pd
from dataclasses import replace

from data import load_context, TEST_COLS
from models import Params, GRIDS, cross_entropy
import bellman as B
import bellman_nested as NS


def build_grids(kind, prior, models):
    """The grids, IMPORTED from models.GRIDS rather than retyped.

    models.GRIDS[("rho_it","chem_prior")] is the greedy cluster job's `rho_it_seq_ct` grid with ASYM
    renamed ETA and identical values, so grid parity with loo_out/ holds by construction:
    168 / 8232 / 864 settings."""
    if kind == "full":
        return {m: GRIDS[(m, prior)] for m in models}
    tiny = {                                   # 2-4 settings per model: a deterministic smoke gate
        "rho":    {"LAMBDA_F": [5], "LAMBDA_C": [4], "ALPHA": [0.1], "RHO": [2, 4]},
        "rho_t":  {"LAMBDA_F": [5], "LAMBDA_C": [4], "ALPHA": [0.1],
                   "RHO1": [2], "RHO2": [6], "RHO3": [2, 4]},
        "rho_it": {"LAMBDA_F": [5], "LAMBDA_C": [4], "ALPHA": [0.1],
                   "LAMBDA_P": [0, 0.5], "RHO0": [8], "ETA": [0.9]},
    }
    if prior == "uniform":                     # the prior axes are inert under a uniform prior
        tiny = {m: {k: v for k, v in g.items() if k not in ("LAMBDA_F", "LAMBDA_C", "ALPHA")}
                for m, g in tiny.items()}
    return {m: tiny[m] for m in models}


def main():
    t_start = time.time()
    os.makedirs(args.out, exist_ok=True)
    log_lines = []

    def say(s=""):
        print(s, flush=True)
        log_lines.append(str(s))

    ctx = load_context()
    z = ctx.z_full.astype(float)
    BASE = Params(PRIOR=args.prior)
    GR = build_grids(args.grid, args.prior, args.models)

    # ---- parity with the greedy run, asserted rather than assumed --------------------------------
    assert args.objective == "brier" or args.grid == "tiny", "greedy loo_out/ used the Brier objective"
    if args.grid == "full":
        for m in args.models:
            assert GR[m] is GRIDS[(m, args.prior)], f"{m} grid is not models.GRIDS"

    if args.loo:
        fold = NS.loo_folds(ctx.N)
        if "--k" in sys.argv:
            say("  NOTE: --k is ignored because --loo was given.")
    else:
        fold = NS.outer_folds(z, K=args.k, seed=args.seed)
    ft = NS.fold_table(fold, ctx.z_full)
    np.save(os.path.join(args.out, "fold.npy"), fold)

    say("=" * 100)
    say(f"BELLMAN nested CV   N = {ctx.N}   folds = {int(ft.shape[0])}"
        f"   {'LOO' if NS.is_loo(fold) else f'{args.k}-fold stratified'}")
    say(f"  prior {args.prior}   objective {args.objective}   cost c = {args.cost}"
        f"   eps = {args.eps}   strict {args.strict}   workers {args.workers}")
    if args.eps > 0:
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
                                      objective=args.objective, n_jobs=args.workers, eps=args.eps)
        held[m] = best_b
        say(f"  {m:8} {len(NS._combos(GR[m])[1]):5d} settings -> {args.objective} {best_b:.4f}"
            f"   {best_s}   [{time.time() - t0:.0f}s]")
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
                                    verbose=True, n_jobs=args.workers, eps=args.eps)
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
            "policy": "bellman", "mode": "loo" if args.loo else "kfold", "K": int(ft.shape[0]),
            "n_settings": {m: len(NS._combos(GR[m])[1]) for m in args.models},
            "grids": {m: {k: list(map(float, v)) for k, v in GR[m].items()} for m in args.models},
            "held_best": held, "fold_sizes": ft.to_dict("records"), "seconds": timings,
            "total_seconds": time.time() - t_start, "failed": failed,
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                         "pandas": pd.__version__}}
    # `**vars(args)` carries --eps in, but assert it rather than trust it: an eps that silently
    # defaulted to 0 would produce a plausible run that is simply the wrong experiment.
    assert meta["eps"] == args.eps, "eps did not reach meta.json"
    assert all(r["eps"] == args.eps for r in NRES.values()), "eps did not reach the engine"
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)

    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")

    say(f"\ndone in {time.time() - t_start:.0f}s -> {args.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
