#!/bin/bash
# SLURM template for the BELLMAN nested-CV job. Adjust the #SBATCH lines for your cluster's partition
# names and limits, then:  sbatch submit.sh
#
# Written for SLURM because it is the most common; if yours is PBS/LSF/SGE the only thing that
# matters is the last few lines.

#SBATCH --job-name=bellman-nested
#SBATCH --output=bellman_%j.out
#SBATCH --error=bellman_%j.err
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem-per-cpu=1G
# #SBATCH --partition=<your-partition>     # uncomment and set from `sinfo -s`

set -euo pipefail

# ==================================================================================================
# WHAT TO SET. Everything below is an environment override, so nothing here needs editing:
#
#   ETA_SCALE=neff_full TAU=5 sbatch submit.sh      the new rho_{i,t} link -- SEE RUNBOOK SECTION 5
#   ETA_SCALE=neff_full TAU=2 sbatch submit.sh      (TAU 5 first: best FN and accuracy, and it is
#                                                   the TAU the greedy job tuned to, so the policy
#                                                   comparison is like-for-like)
#   sbatch submit.sh                                the legacy three-model run, unchanged
#
# ==================================================================================================

# --- MODE ----------------------------------------------------------------------------------------
# loo    leave-one-out outer loop: 167 folds of one chemical, each predicted from the full remaining
#        166. This is the mode that matches Read_Across_Results/loo_out/, which is the greedy run the
#        results get compared against. Use it unless you have a reason not to.
# k20    20 stratified folds, ~1/9 the cost. Cheaper cross-check; predicts from a 158-chemical
#        library, so its numbers are NOT interchangeable with the LOO ones.
MODE="${MODE:-loo}"

# --- THE LINK ------------------------------------------------------------------------------------
# rho_{i,t} = RHO0 * scale * g(2a-1 ; eta),  s = (n_eff-1)/(n_eff-1+TAU),  n_eff = 1/sum_j kappa~_ij^2
#
#   const      scale 1,  eta = ETA        the write-up model. THE DEFAULT, so a bare `sbatch
#                                         submit.sh` reproduces bellman_loo_eps009_out/ exactly.
#   neff       scale 1,  eta = ETA*s      s discounts CONTRADICTIONS only
#   neff_full  scale s,  eta = ETA        s discounts the WHOLE transfer
#
# TAU is the support half-point: TAU effective neighbours beyond the first give half strength.
# TAU = 1 is exactly s = 1 - 1/n_eff. Inert under const. NEITHER IS EVER FITTED -- both are constants
# of the run, refused as grid axes, and asserted into meta.json and into every fold's modal setting.
ETA_SCALE="${ETA_SCALE:-const}"
TAU="${TAU:-5}"

# --- the grid and the models follow from the link -------------------------------------------------
# A scaled link is a rho_{i,t} experiment ONLY -- rho and rho_t have no ETA, so there is nothing for
# the support to scale. It runs on the WIDE grid: the same 1440 settings the greedy job in
# Read_Across_Full_Chem_cluster/ searches, so greedy vs backward induction is the only difference
# between the two. run_bellman_nested.py asserts both rather than trusting this block.
if [ "${ETA_SCALE}" = "const" ]; then
    GRID="${GRID:-full}"                 # models.GRIDS: 168 / 8232 / 864 settings
    MODELS="${MODELS:-rho rho_t rho_it}"
else
    GRID="${GRID:-wide}"                 # full_chem.GRIDS: 1440 settings, ETA axis widened 3 -> 5
    MODELS="${MODELS:-rho_it}"
fi

# --- the confidence target ------------------------------------------------------------------------
# EPS enters the stop reward as -max(p(1-p) - EPS, 0): no credit for sharpening the belief once it is
# already confident enough. EPS=0 is the plain -p(1-p) and reproduces every earlier run; EPS=0.09
# means "confident once p <= 0.1 or p >= 0.9".
#
# 0.09 IS THE RIGHT DEFAULT AND IT IS NOT CLOSE. On the completed LOO runs it took rho_it's nested
# Brier from 0.1096 to 0.0904, cross-entropy from 0.3709 to 0.2965, and optimism from +0.0173 to
# +0.0027 -- see RUNBOOK section 8. Applied UNIFORMLY, as a stated constant of the decision problem,
# the same treatment --cost gets: it hurts rho_t (+0.0117 on the full panel), and that differential
# is a result to report, not a reason to fit EPS per model.
EPS="${EPS:-0.09}"

# --- how long to ask for -------------------------------------------------------------------------
# MEASURED on the completed LOO runs, not estimated -- the earlier serial estimates in this block were
# ~1.8x pessimistic, so these are the rates the jobs actually printed:
#
#   run                        core-s/fit   settings   core-hours over 167 folds
#   legacy  rho                     0.115        168        0.9
#   legacy  rho_t                   0.086       8232       32.8     <-- 65% of the legacy job
#   legacy  rho_it                  0.418        864       16.5
#                                                          ----
#                                                          50.2 core-h  ->  ~50 min on 64 cores
#
#   SCALED  rho_it only, wide       0.418       1440       27.9 core-h  ->  ~26 min on 64 cores
#
# plus ~0.2 core-h for the LOO-tuned reference the optimism column is charged against. The scaled run
# is HALF the legacy one despite a 1.7x larger grid, because it drops rho_t -- which is most of the
# legacy cost and has no ETA to scale anyway.
#
# --time=08:00:00 is deliberately generous. Each model is saved as it completes and --resume makes a
# timeout cost only the model in flight. The job prints a core-s/fit rate after the FIRST model, so
# read that and re-plan rather than trusting the table above.

# --- one process per core, ONE BLAS thread each ----------------------------------------------------
# Do not raise --threads above 1 while --workers > 1. The processes would each spawn a BLAS thread
# pool, oversubscribe the cores and run SLOWER than serial.
NPROC="${SLURM_CPUS_PER_TASK:-8}"

cd "$(dirname "$(readlink -f "$0")")/Read_Across_src"

module load python/3.11 2>/dev/null || true      # replace or delete to match your cluster
# source ../venv/bin/activate                    # uncomment if you built a venv (see RUNBOOK step 2)

export MPLBACKEND=Agg      # run_bellman_nested.py sets this too; belt and braces

echo "host $(hostname)  cores ${NPROC}  mode ${MODE}  link ${ETA_SCALE}  tau ${TAU}  grid ${GRID}"
echo "models ${MODELS}  eps ${EPS}  started $(date)"
python -V

# The engine's own checks: the tree reproduces models.rollout's belief trajectory in all six cells,
# path dependence is present under rho_it and absent under rho/rho_t. Seconds, and it fails loudly.
python bellman.py

# THE LINK's own checks: 11 structural assertions x 6 variants, three of them controls that must
# fail to be worth anything. Shared verbatim with the greedy job -- same file, same pins.
python full_chem.py --fast

# Smoke test: ~1 min, and it checks CORRECTNESS not just imports -- the tiny grid is deterministic,
# so RUNBOOK step 4 lists the exact Brier values you should see.
#
# DELIBERATELY WITHOUT --eps AND AT const, whatever the real run uses. It gates the eps = 0 legacy
# path, so the pinned RUNBOOK numbers stay valid AND it doubles as a regression check that neither
# --eps nor --eta-scale disturbed the path every earlier result was computed on.
python run_bellman_nested.py --grid tiny --workers 4 --threads 1 --out ../smoke_out

# ...and a second smoke on THIS run's actual link, so a scaled job is gated on its own code path
# rather than on the legacy one. Skipped when there is nothing extra to gate.
if [ "${ETA_SCALE}" != "const" ]; then
    python run_bellman_nested.py --grid tiny --models rho_it \
        --eta-scale "${ETA_SCALE}" --tau "${TAU}" --workers 4 --threads 1 \
        --out "../smoke_${ETA_SCALE}_tau${TAU}_out"
fi

# The real run. --resume makes re-submitting after a timeout cheap. --out is DERIVED from the link,
# TAU, grid, mode and eps, so no two experiments can overwrite each other; the path is echoed in the
# job's first table.
if [ "${MODE}" = "loo" ]; then
    python run_bellman_nested.py --loo  --grid "${GRID}" --models ${MODELS} \
        --eta-scale "${ETA_SCALE}" --tau "${TAU}" \
        --workers "${NPROC}" --threads 1 --eps "${EPS}" --resume
else
    python run_bellman_nested.py --k 20 --grid "${GRID}" --models ${MODELS} \
        --eta-scale "${ETA_SCALE}" --tau "${TAU}" \
        --workers "${NPROC}" --threads 1 --eps "${EPS}" --resume
fi

echo "finished $(date)"
echo "copy the whole output directory back; predictions.csv joins to loo_out/predictions.csv on 'row'."
