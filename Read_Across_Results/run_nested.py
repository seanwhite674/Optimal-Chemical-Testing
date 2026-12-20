#!/usr/bin/env python
"""
run_nested.py -- the expensive half of transfer_chem_sequential_nested.ipynb, as a batch job.

Runs the nested cross-validation and writes every artefact the notebook needs, so the search happens
once on a cluster and the notebook only loads and plots.

    python run_nested.py --k 20 --workers 32 --out nested_out     # 20-fold, ~21 min on 64 cores
    python run_nested.py --loo  --workers 64 --out loo_out        # leave-one-out, ~3h10m

    --k         outer folds (5, 10, 20 ...). Cost is NOT linear in k: it scales as
                sum_k n_train(k) * (n_train(k) - 1), because larger k means larger training folds
                too. Measured on this panel: k=5 is 1.0x, k=10 is 2.5x, k=20 is 5.6x, LOO is 9.1x.
    --workers   processes for the inner (fold, setting) search. 1 = serial. The search is
                embarrassingly parallel and is ~99% of the runtime, so this is the knob that matters.
    --threads   BLAS threads per process (default 1). Leave at 1 when --workers > 1 or the
                processes fight each other for cores and it gets SLOWER, not faster.
    --models    subset, e.g. --models scalar rho_it_seq_ct
    --grid      full | tiny. `tiny` is a 2-setting smoke test -- run it first on the cluster to
                check the environment before committing hours.
    --resume    skip models that already have a saved result in --out
    --strict    recompute alert_size per fold (see tmc_nested.strict_ctx)

Outputs, all in --out:

    meta.json                  every argument, grid sizes, per-model timings, versions
    fold.npy                   the fold label per chemical
    nested_<model>.pkl         the full result dict -- what the notebook loads
    optimism.csv               pooled out-of-fold vs the LOO-tuned numbers
    chosen_<model>.csv         the setting each fold picked
    per_fold_<model>.csv       per-fold inner score, outer Brier, accuracy, assays, seconds
    predictions.csv            per-chemical: z, fold, and each model's posterior / depth / Brier
    summary.txt               the headline tables as printed

Written to be safe for an unattended run: each model is saved the moment it finishes (write-then-
rename, so a killed job cannot leave a truncated file), --resume picks up where it stopped, and a
failure in one model does not lose the others.
"""
import argparse
import os
import sys
import time

# BLAS thread caps must be set BEFORE numpy is imported, or they are ignored.
_ap = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--k", type=int, default=5, help="outer folds; ignored when --loo is set")
_ap.add_argument("--loo", action="store_true",
                 help="LEAVE-ONE-OUT outer loop: every chemical its own fold, predicted from the "
                      "full remaining N-1. The strongest and most expensive option -- 9.1x a "
                      "20-fold run, about 3h10m for all three models on 64 workers.")
_ap.add_argument("--seed", type=int, default=0, help="fold partition seed (fixed partition)")
_ap.add_argument("--workers", type=int, default=1, help="processes for the inner search")
_ap.add_argument("--threads", type=int, default=1, help="BLAS threads per process")
_ap.add_argument("--objective", default="brier", choices=("brier", "cross_entropy"))
_ap.add_argument("--models", nargs="+",
                 default=["scalar", "per_test", "rho_it_seq_ct"])
_ap.add_argument("--grid", default="full", choices=("full", "tiny"))
_ap.add_argument("--out", default="nested_out")
_ap.add_argument("--resume", action="store_true")
_ap.add_argument("--strict", action="store_true", help="recompute alert_size per fold")
args = _ap.parse_args()

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = str(args.threads)

# This job never plots, but `src_case_based` imports matplotlib.pyplot at module level and
# `tmc_models` imports from it, so matplotlib is pulled in transitively. Force a headless backend
# before that happens or a compute node with no display can fail on import.
os.environ.setdefault("MPLBACKEND", "Agg")

_HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(_HERE)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import json
import numpy as np
import pandas as pd
import ra_models as M
import tmc_models as T
import tmc_nested as NS


# ==================================================================================================
# The grids -- kept identical to the notebook's, so the artefacts and the notebook agree
# ==================================================================================================
def build_grids(kind):
    CHEM = {"LAMBDA_F": [2, 5, 10, 20], "LAMBDA_C": [1, 4, 8], "ALPHA": [0.1, 0.5]}
    RHO7 = [0.5, 1, 2, 4, 6, 8, 12]
    G = {"scalar":        {**CHEM, "RHO": RHO7},
         "per_test":      {**CHEM, "RHO1": RHO7, "RHO2": RHO7, "RHO3": RHO7},
         "rho_it_seq_ct": {**CHEM, "LAMBDA_P": [0, 0.5, 2], "RHO0": [4, 8, 12, 24],
                           "ASYM": [0, 0.5, 0.9]}}
    if kind == "tiny":                      # smoke test: 2 settings per model
        CH = {"LAMBDA_F": [5], "LAMBDA_C": [4], "ALPHA": [0.1]}
        G = {"scalar":        {**CH, "RHO": [2, 4]},
             "per_test":      {**CH, "RHO1": [2], "RHO2": [6], "RHO3": [2, 4]},
             "rho_it_seq_ct": {**CH, "LAMBDA_P": [0, 0.5], "RHO0": [8], "ASYM": [0.9]}}
    return G


# what the LOO notebook reported, for the optimism column
HELD_BEST = {"scalar": 0.1030, "per_test": 0.1025, "rho_it_seq_ct": 0.0990}


def main():
    t_start = time.time()
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "summary.txt")
    log_lines = []

    def say(s=""):
        print(s, flush=True)
        log_lines.append(str(s))

    ctx = M.load_context()
    z = ctx.z_full.astype(float)
    _tu = M.TUNED["chem_prior"]
    BASE = T.ParamsT(N_MIN=_tu.N_MIN, LAMBDA_F=_tu.LAMBDA_F, LAMBDA_C=_tu.LAMBDA_C,
                     ALPHA=_tu.ALPHA, PRIOR="chem_prior")
    GRIDS = build_grids(args.grid)

    say(f"run_nested.py   {time.strftime('%Y-%m-%d %H:%M:%S')}")
    say(f"  python {sys.version.split()[0]}  numpy {np.__version__}  pandas {pd.__version__}")
    say(f"  N={ctx.N}  toxic={int(z.sum())}  non-toxic={int((1 - z).sum())}")
    say(f"  mode={'loo' if args.loo else 'kfold'} "
        f"k={ctx.N if args.loo else args.k} seed={'n/a' if args.loo else args.seed} "
        f"objective={args.objective} grid={args.grid} "
        f"workers={args.workers} threads={args.threads} strict={args.strict}")
    say(f"  models: {', '.join(args.models)}")
    say(f"  settings: " + "  ".join(f"{m}={len(NS._combos(GRIDS[m])[1])}" for m in args.models))
    say()

    # ---- folds. Asserts both classes appear in every fold, which is the thing that can fail at
    # ---- large k: 33 non-toxic across 20 folds is 1-2 each, and 0 would make the fold meaningless.
    if args.loo:
        fold = NS.loo_folds(ctx.N)
        if "--k" in sys.argv:
            say("  NOTE: --k is ignored because --loo was given.")
    else:
        fold = NS.outer_folds(z, K=args.k, seed=args.seed)
    np.save(os.path.join(args.out, "fold.npy"), fold)
    ft = NS.fold_table(fold, z)
    say(NS.fold_digest(fold, z))
    if len(ft) <= 20:
        say()
        say(ft.to_string(index=False))
    if not NS.is_loo(fold) and int(ft["non-toxic"].min()) < 3:
        say(f"\n  NOTE: as few as {int(ft['non-toxic'].min())} non-toxic chemicals in a fold. The"
            f" POOLED results are unaffected (all {ctx.N} predictions pool), but the PER-FOLD"
            " columns below are then too small to read -- ignore them at this k.")
    say()

    # ---- the run, one model at a time, saved as each finishes -------------------------------------
    done = NS.load_results(args.out, args.models) if args.resume else {}
    if done:
        say(f"resuming: already have {', '.join(done)}\n")
    NRES, timings, failed = dict(done), {}, {}
    for m in args.models:
        if m in NRES:
            continue
        say(f"{m}  ({len(NS._combos(GRIDS[m])[1])} settings x {int(ft.shape[0])} folds)")
        t0 = time.time()
        try:
            NRES[m] = NS.nested_run(ctx, m, GRIDS[m], BASE, fold, objective=args.objective,
                                    strict=args.strict, verbose=True, n_jobs=args.workers)
        except Exception as e:                    # one model failing must not lose the others
            failed[m] = f"{type(e).__name__}: {e}"
            say(f"  FAILED: {failed[m]}")
            continue
        timings[m] = time.time() - t0
        p = NS.save_result(args.out, NRES[m])
        r = NRES[m]
        isec = r.get("inner_seconds")
        if isec:
            nfit = len(NS._combos(GRIDS[m])[1]) * (int(ft.shape[0]))
            say(f"  inner search {isec:.0f}s of {timings[m]:.0f}s total "
                f"({isec / timings[m]:.0%} compute, rest is worker startup and assembly); "
                f"{isec * args.workers / nfit:.3f} core-s per fit")
        say(f"  -> brier {r['brier']:.4f}  xent {r['cross_entropy']:.4f}  "
            f"acc {r['accuracy']:.4f}  assays {r['avg_tests']:.4f}   "
            f"[{timings[m]:.0f}s]  saved {os.path.basename(p)}")
        say()

    if not NRES:
        say("no model completed -- nothing to write")
        _write_log(log_path, log_lines)
        return 1

    # ---- the tables ------------------------------------------------------------------------------
    opt = NS.optimism_table(NRES, HELD_BEST)
    opt.to_csv(os.path.join(args.out, "optimism.csv"), index=False)
    say("=" * 100)
    say("OPTIMISM -- pooled out-of-fold against the LOO-tuned number. Positive means the LOO number")
    say("was flattering; expect it to grow with the number of settings searched.")
    say()
    say(opt.round(4).to_string(index=False))

    for m, r in NRES.items():
        NS.chosen_table(r).to_csv(os.path.join(args.out, f"chosen_{m}.csv"), index=False)
        r["per_fold"].to_csv(os.path.join(args.out, f"per_fold_{m}.csv"), index=False)
        say(f"\n{m}: setting chosen by each fold")
        say(NS.chosen_table(r).to_string(index=False))

    NS.predictions_frame(ctx, NRES, fold).to_csv(os.path.join(args.out, "predictions.csv"),
                                                 index=False)

    say("\n" + "=" * 100)
    if NS.is_loo(fold):
        say("PER-FOLD outer Brier is NOT MEANINGFUL under leave-one-out: each fold holds one")
        say("chemical, so its 'Brier' is that chemical's squared error and the spread is just the")
        say("range of per-chemical errors. Quantiles only, and read the pooled number instead.")
    else:
        say("PER-FOLD outer Brier (see the note above if the folds are small):")
    say()
    for m, r in NRES.items():
        ob = r["per_fold"]["outer brier"]
        head = f"{m:14} spread {ob.max() - ob.min():.4f}   "
        if len(ob) <= 8:
            say(head + "  ".join(f"f{int(x.fold)}={x['outer brier']:.4f}"
                                 for _, x in r["per_fold"].iterrows()))
        else:
            say(head + f"min {ob.min():.4f}  q25 {ob.quantile(.25):.4f}  "
                       f"median {ob.median():.4f}  q75 {ob.quantile(.75):.4f}  max {ob.max():.4f}")

    # how stable was the selection? the only readable form at 167 folds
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

    # row 103 supplied 90% of the sequential model's LOO advantage over the scalar; whether the hedge
    # survives out-of-fold is the single most diagnostic number in the whole run
    _R = 103
    say("\n" + "=" * 100)
    say(f"row {_R} -- supplied 90% of the LOO advantage (z={int(z[_R])}), fold {int(fold[_R])}."
        " LOO notebook: scalar 0.9244, seq 0.5040")
    for m, r in NRES.items():
        say(f"  {m:14} out-of-fold p = {r['post_stop'][_R]:.4f}")

    meta = {"argv": sys.argv, **vars(args), "N": int(ctx.N),
            "mode": "loo" if args.loo else "kfold", "K": int(ft.shape[0]),
            "n_settings": {m: len(NS._combos(GRIDS[m])[1]) for m in args.models},
            "grids": {m: {k: list(map(float, v)) for k, v in GRIDS[m].items()} for m in args.models},
            "fold_sizes": ft.to_dict("records"), "seconds": timings,
            "total_seconds": time.time() - t_start, "failed": failed,
            "held_best": HELD_BEST,
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                         "pandas": pd.__version__}}
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)

    say("\n" + "=" * 100)
    say(f"wrote {len(os.listdir(args.out))} files to {os.path.abspath(args.out)}")
    say(f"total {time.time() - t_start:.0f}s")
    if failed:
        say(f"FAILED models: {failed}")
    _write_log(log_path, log_lines)
    return 1 if failed else 0


def _write_log(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
