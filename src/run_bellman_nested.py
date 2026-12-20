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

THE REWARD AXIS, told apart by --reward. brier (default) is the legacy path: -p(1-p) stop reward,
flat acquisition cost c, byte-identical to every earlier run. entropy is a new, EXACTLY-comparable
reformulation: -H(Bern(p)) stop reward, state-dependent cost c_gamma(s_k) =
stopping_threshold(p_k, GAMMA, THETA) -- the SAME function the greedy engine already uses to decide
when to stop. It needs no new grid axis and no --gamma/--theta flag: GAMMA/THETA are already fixed,
non-tuned fields of Params. One-step-truncating the entropy/gamma-cost recursion reduces EXACTLY to
`models.rollout`'s own KL stopping rule -- proved in `bellman.verify` (check 14) and
`bellman_myopic.verify` (check 8), not just asserted here. --cost/--eps price the BRIER path only
and are refused (not silently ignored) under --reward entropy.

TWO EXPERIMENTS LIVE HERE, told apart by --eta-scale.

  --eta-scale const   THE LEGACY PATH, and the default. Three models, `models.GRIDS`, 168/8232/864
                      settings. Bit-identical to `bellman_loo_out/` and `bellman_loo_eps009_out/`,
                      which is asserted by RUNBOOK step 4 rather than assumed.
  --eta-scale neff        rho = RHO0 * g(2a-1 ; ETA*s)   s discounts CONTRADICTIONS only
  --eta-scale neff_full   rho = RHO0 * s * g(2a-1 ; ETA) s discounts the WHOLE transfer

                      with s = (n_eff-1)/(n_eff-1+TAU) and n_eff = 1/sum_j kappatilde_ij^2. These are
                      rho_{i,t} ONLY -- rho and rho_t have no ETA, so there is no link to scale -- and
                      they require --grid wide, the 1440-setting grid the greedy job in
                      `Read_Across_Full_Chem_cluster/` searches, IMPORTED from full_chem.GRIDS rather
                      than retyped. Same grid, same c, same eps, same folds: the only difference
                      between the two jobs is greedy vs backward induction.

TAU AND ETA_SCALE ARE DECLARED PER RUN, NEVER FITTED -- like --cost and --eps. Both are refused as
grid axes, and both are asserted into meta.json and into every fold's modal setting on the way out.

USAGE
    python run_bellman_nested.py --grid tiny --workers 4 --out ../smoke_out     # correctness gate
    python run_bellman_nested.py --loo --workers 64 --threads 1 --resume       # legacy, 3 models
    python run_bellman_nested.py --loo --grid wide --models rho_it         --eta-scale neff_full --tau 5 --eps 0.09 --workers 64 --threads 1 --resume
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
_ap.add_argument("--models", nargs="+", default=["rho", "rho_t", "rho_it"],
                 choices=("rho", "rho_t", "rho_it"),
                 help="rho_it ONLY when --eta-scale is not const: rho and rho_t have no ETA, so "
                      "there is no link for the support to scale.")
_ap.add_argument("--eta-scale", dest="eta_scale", default="const",
                 choices=("const", "neff", "neff_full"),
                 help="which link drives rho_{i,t} = RHO0 * scale * g(2a-1 ; eta), with "
                      "s = (n_eff-1)/(n_eff-1+TAU). const: scale 1, eta = ETA -- the write-up model "
                      "and the DEFAULT, so every earlier run reproduces. neff: scale 1, eta = ETA*s, "
                      "so s discounts CONTRADICTIONS only and is silent on two thirds of anchor-NAM "
                      "pairs. neff_full: scale = s, eta = ETA, so s discounts the WHOLE transfer -- "
                      "the only one that reaches an anchor whose neighbourhood AGREES with it. "
                      "Anything but const requires --grid wide and --models rho_it.")
_ap.add_argument("--tau", type=float, default=5.0,
                 help="the support half-point: TAU effective neighbours BEYOND THE FIRST give half "
                      "strength. TAU = 1 is exactly s = 1 - 1/n_eff. INERT under --eta-scale const, "
                      "and asserted to be. Declared per run, never fitted.")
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
_ap.add_argument("--reward", default="brier", choices=("brier", "entropy"),
                 help="brier (default): -p(1-p) stop reward, flat acquisition cost c. Reproduces "
                      "every earlier run byte-for-byte. entropy: -H(Bern(p)) stop reward, "
                      "state-dependent cost c_gamma(s_k) = stopping_threshold(p_k, GAMMA, THETA) -- "
                      "the same function the GREEDY engine already uses to decide when to stop, so "
                      "this one-step-truncated recursion reduces EXACTLY to models.rollout's own "
                      "accept/stop rule (bellman.verify check 14, bellman_myopic.verify check 8). "
                      "Needs no grid axis and no new flag for gamma: P.GAMMA/P.THETA are already "
                      "fixed, non-tuned constants of Params, unrestricted by --models/--grid unlike "
                      "--eta-scale. --cost/--eps are REFUSED (must stay default) under this mode -- "
                      "they have no effect once cost_fn/reward_fn are supplied.")
_ap.add_argument("--grid", default="full", choices=("full", "wide", "tiny"),
                 help="full: models.GRIDS, 168/8232/864 settings -- the legacy grid, grid-matched to "
                      "Read_Across_Results/loo_out/. wide: full_chem.GRIDS, the 1440-setting rho_it "
                      "grid with the ETA axis widened 3 -> 5 values, grid-matched to the greedy job "
                      "in Read_Across_Full_Chem_cluster/. tiny: the deterministic smoke gate.")
_ap.add_argument("--out", default=None,
                 help="default ../bellman_{mode}_{grid}_{link}[_tau{tau}]_eps{eps}_out, so no two "
                      "experiments can overwrite each other. The completed runs used explicit names.")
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
import full_chem as FC          # the wide grid and fc_base, shared with the greedy job -- not retyped
import bellman as B
import bellman_nested as NS

SCALED = args.eta_scale != "const"        # is a support s in play at all?

# ==================================================================================================
# THE END-TO-END SELF-CHECK
# ==================================================================================================
# rho_it's LOO-TUNED Brier at c = 0.003, measured on the full panel under THIS policy. Keyed by
# everything that changes the experiment. The greedy bundle pins full_chem.SCORES the same way and for
# the same reason: it is the only assertion that exercises the whole stack -- data, kernels, link,
# backward induction, tuning -- against a number computed on a different machine on a different day.
#
# A run with no pinned entry is fine, and SAYS SO LOUDLY, so a missing self-check can never be mistaken
# for a passing one.
#
#   (grid, eta_scale, tau, eps, reward) -> rho_it LOO-tuned Brier
BELLMAN_REF = {
    ("full", "const",     5.0, 0.0,  "brier"): 0.09227,   # reproduces ../bellman_loo_out/
    ("full", "const",     5.0, 0.09, "brier"): 0.08773,   # reproduces ../bellman_loo_eps009_out/
    ("wide", "const",     5.0, 0.0,  "brier"): 0.09227,   # widening ETA moves const NOT AT ALL --
    ("wide", "const",     5.0, 0.09, "brier"): 0.08773,   # eta 0.9 still wins, so wide is free here
    ("wide", "neff",      5.0, 0.09, "brier"): 0.08881,   # confirmed against a 32-worker cluster run
    ("wide", "neff_full", 1.0, 0.09, "brier"): 0.08506,
    ("wide", "neff_full", 2.0, 0.09, "brier"): 0.08503,
    ("wide", "neff_full", 5.0, 0.09, "brier"): 0.08629,
    # no ("...", "entropy") entry yet -- the first real --reward entropy run pins one here
}


def build_grids(kind, prior, models):
    """The grids, IMPORTED rather than retyped, so grid parity holds by construction.

    full  models.GRIDS[(m, prior)] -- the greedy cluster job's grids with ASYM renamed ETA and
          identical values, matching Read_Across_Results/loo_out/: 168 / 8232 / 864 settings.
    wide  full_chem.GRIDS["rho_it"] -- the SAME chemical row on all five other axes with the ETA
          axis widened 3 -> 5 values, matching Read_Across_Full_Chem_cluster/: 1440 settings.
          rho_it only, and it is the grid every scaled link must use."""
    if kind == "full":
        return {m: GRIDS[(m, prior)] for m in models}
    if kind == "wide":
        bad = [m for m in models if m not in FC.GRIDS]
        assert not bad, (f"--grid wide has no grid for {bad}: it is the rho_it study. "
                         "rho and rho_t have no ETA axis to widen -- pass --models rho_it.")
        return {m: FC.GRIDS[m] for m in models}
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


def default_out(a):
    """`../bellman_{mode}_{grid}_{link}[_tau]_{eps|reward}_out`. Every field that changes the
    EXPERIMENT is in the name, so a second link, TAU, eps or reward can never quietly overwrite the
    first.

    Dots are stripped from the NUMERIC TAGS ONLY -- eps 0.09 -> eps009, tau 0.5 -> tau05, matching
    submit.sh's old `tr -d .`. Stripping them from the whole string would eat the leading `../`."""
    tag = lambda x: f"{x:g}".replace(".", "")
    mode = "loo" if a.loo else f"k{a.k}"
    link = a.eta_scale + (f"_tau{tag(a.tau)}" if a.eta_scale != "const" else "")
    cost_tag = f"eps{tag(a.eps)}" if a.reward == "brier" else f"reward{a.reward}"
    return (f"../bellman_{mode}_{a.grid}_{link}_{cost_tag}_out"
            + ("_strict" if a.strict else ""))


def main():
    t_start = time.time()
    if args.out is None:
        args.out = default_out(args)
    os.makedirs(args.out, exist_ok=True)
    log_lines = []

    def say(s=""):
        print(s, flush=True)
        log_lines.append(str(s))

    ctx = load_context()
    z = ctx.z_full.astype(float)
    BASE = Params(PRIOR=args.prior, ETA_SCALE=args.eta_scale, TAU=args.tau)
    GR = build_grids(args.grid, args.prior, args.models)

    # ---- parity with the greedy run, asserted rather than assumed --------------------------------
    assert args.objective == "brier" or args.grid == "tiny", "greedy loo_out/ used the Brier objective"
    if args.grid == "full":
        for m in args.models:
            assert GR[m] is GRIDS[(m, args.prior)], f"{m} grid is not models.GRIDS"
    if args.grid == "wide":
        assert args.models == ["rho_it"], "--grid wide is the rho_it grid; pass --models rho_it"
        assert GR["rho_it"] is FC.GRIDS["rho_it"], "wide grid is not full_chem.GRIDS"

    # ---- the link: rho_it only, the wide grid only, and never fitted ------------------------------
    assert args.tau > 0, "TAU must be positive"
    if SCALED:
        assert args.models == ["rho_it"], (
            f"--eta-scale {args.eta_scale} needs --models rho_it: rho and rho_t have no ETA, so "
            "there is no link for the support to scale.")
        assert args.grid in ("wide", "tiny"), (
            f"--eta-scale {args.eta_scale} needs --grid wide -- the 1440-setting grid the greedy job "
            "searches. Add --grid wide.")
        assert args.prior == "chem_prior", (
            "the scaled links are the full chemical row. Under --prior uniform kappa = 1, so n_eff "
            "is the same on every row and s is a constant that RHO0 already absorbs.")
        # NOT `BASE == FC.fc_base(...)`: RHO1..3 default to NaN and nan != nan, so dataclass
        # equality on Params is always False. Assert the fields the link actually turns on.
        _fc = FC.fc_base(args.eta_scale, args.tau)
        for _f in ("PRIOR", "ETA_SCALE", "TAU"):
            assert getattr(BASE, _f) == getattr(_fc, _f), (
                f"BASE.{_f} = {getattr(BASE, _f)!r} but full_chem.fc_base says {getattr(_fc, _f)!r}")
    # TAU and ETA_SCALE are DECLARED, not fitted -- the same treatment --cost and --eps get.
    for m in args.models:
        assert not ({"TAU", "ETA_SCALE"} & set(GR[m])), (
            f"{m} grid frees TAU/ETA_SCALE; both are constants of the run, not axes")

    # ---- the reward axis: no models/grid restriction (unlike the scaled link), GAMMA/THETA never a
    # grid axis either, and --cost/--eps REFUSED rather than silently ignored once they have no
    # effect -- they are far more likely to be copy-pasted from a brier-mode command line than --tau
    # is under a brand-new flag, so a loud refusal is the safer default here.
    ENTROPY = args.reward == "entropy"
    if ENTROPY:
        assert args.cost == 0.003 and args.eps == 0.0, (
            "--cost/--eps have no effect under --reward entropy (the cost is c_gamma(s_k) = "
            "stopping_threshold(p_k, GAMMA, THETA), state-dependent; the stop reward is -H(p), "
            "unhinged) -- passing a non-default value here is almost certainly a mistake, so it is "
            "refused rather than silently ignored. Drop --cost/--eps.")
    for m in args.models:
        assert not ({"GAMMA", "THETA"} & set(GR[m])), (
            f"{m} grid frees GAMMA/THETA; both are constants of the run -- GAMMA/THETA price the "
            "entropy-mode cost via stopping_threshold and are never tuned axes")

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
    say(f"  prior {args.prior}   objective {args.objective}   reward {args.reward}   "
        f"strict {args.strict}   workers {args.workers}")
    if not ENTROPY:
        say(f"  cost c = {args.cost}   eps = {args.eps}")
    else:
        say(f"  cost c_gamma(s) = stopping_threshold(p, GAMMA={BASE.GAMMA:g}, THETA={BASE.THETA:g})"
            "  [state-dependent; --cost/--eps refused]")
    _form = {"const":     "rho = RHO0 * g(2a-1 ; ETA)",
             "neff":      "rho = RHO0 * g(2a-1 ; ETA*s)     -- s on the CONTRADICTION branch",
             "neff_full": "rho = RHO0 * s * g(2a-1 ; ETA)   -- s on the WHOLE link"}[args.eta_scale]
    say(f"  link {args.eta_scale}" + (f"   TAU = {args.tau:g}" if SCALED else "   (TAU inert)")
        + f"   {_form}")
    if SCALED:
        say(f"  s = (n_eff-1)/(n_eff-1+{args.tau:g}), so n_eff = {1+args.tau:g} is half strength"
            + ("   [TAU = 1 is exactly 1 - 1/n_eff]" if args.tau == 1.0 else ""))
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
        best_b, best_s = NS.loo_tuned(ctx, m, GR[m], BASE, args.cost, objective=args.objective,
                                      n_jobs=args.workers, eps=args.eps, reward=args.reward)
        held[m] = best_b
        say(f"  {m:8} {len(NS._combos(GR[m])[1]):5d} settings -> {args.objective} {best_b:.4f}"
            f"   {best_s}   [{time.time() - t0:.0f}s]")

    # ---- and the pinned reference, asserted or loudly skipped ------------------------------------
    key = (args.grid, args.eta_scale, float(args.tau), float(args.eps), args.reward)
    if "rho_it" not in args.models:
        say("  SELF-CHECK SKIPPED: rho_it not in --models; nothing is pinned for the static models.")
    elif args.objective != "brier" or args.strict or args.cost != 0.003:
        say("  SELF-CHECK SKIPPED: --objective/--strict/--cost differ from the pinned protocol.")
    elif key not in BELLMAN_REF:
        say(f"  SELF-CHECK SKIPPED: NO PINNED REFERENCE for {key}. The run is still valid, but "
            "nothing has confirmed this bundle reproduces a known number.")
    else:
        want = BELLMAN_REF[key]
        assert abs(held["rho_it"] - want) < 5e-5, (
            f"rho_it LOO-tuned Brier {held['rho_it']:.5f} != pinned {want:.5f} for {key}. This bundle "
            "does not reproduce the reference -- do not trust anything it produces.")
        say(f"  SELF-CHECK: rho_it LOO-tuned {held['rho_it']:.5f} matches the pinned {want:.5f} "
            f"for {key} \u2713")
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
                                    reward=args.reward)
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
    # `**vars(args)` carries --eps, --eta-scale, --tau and --reward in, but assert them rather than
    # trust it: a flag that silently defaulted would produce a plausible run that is simply the wrong
    # experiment. The P_modal check is the one that matters -- it reads the link back OUT of a fitted
    # fold, so a grid that quietly overrode ETA_SCALE could not survive it.
    assert meta["eps"] == args.eps, "eps did not reach meta.json"
    assert all(r["eps"] == args.eps for r in NRES.values()), "eps did not reach the engine"
    assert meta["eta_scale"] == args.eta_scale, "the link did not reach meta.json"
    assert meta["tau"] == args.tau, "TAU did not reach meta.json"
    assert meta["reward"] == args.reward, "reward mode did not reach meta.json"
    assert all(r["reward"] == args.reward for r in NRES.values()), "reward mode did not reach the engine"
    for m, r in NRES.items():
        assert r["P_modal"].ETA_SCALE == args.eta_scale, (m, "link lost between CLI and fold")
        assert r["P_modal"].TAU == args.tau, (m, "TAU lost between CLI and fold")
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)

    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")

    say(f"\ndone in {time.time() - t_start:.0f}s -> {args.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
