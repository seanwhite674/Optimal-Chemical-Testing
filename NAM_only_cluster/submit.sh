#!/bin/bash
# SLURM template for the NAM-ONLY nested-CV job. Adjust the #SBATCH lines for your cluster's
# partition names and limits, then:  sbatch submit.sh
#
# Written for SLURM because it is the most common; if yours is PBS/LSF/SGE the only thing that
# matters is the last few lines.

#SBATCH --job-name=nam-only-nested
#SBATCH --output=nam_only_%j.out
#SBATCH --error=nam_only_%j.err
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem-per-cpu=1G
# #SBATCH --partition=<your-partition>     # uncomment and set from `sinfo -s`

set -euo pipefail

# --- WHAT THIS RUNS ------------------------------------------------------------------------------
# The transfer ladder -- rho, rho_t, rho_{i,t} -- with NO chemical information anywhere. Both the
# analogue weights and the neighbourhood start uniform and update from observed NAM outcomes alone.
# See README.md; the short version is PRIOR = "uniform" in models.py.

# --- MODE ----------------------------------------------------------------------------------------
# loo    leave-one-out outer loop: 167 folds of one chemical, each predicted from the remaining 166.
#        Deterministic, so predictions.csv pairs chemical-by-chemical with the chemical-prior run in
#        Read_Across_Results/loo_out/. Use it unless you have a reason not to.
# k20    20 stratified folds, ~1/8 the cost. Cheaper cross-check; predicts from a smaller library, so
#        its numbers are NOT interchangeable with the LOO ones.
MODE="${MODE:-loo}"

# --- POLICY --------------------------------------------------------------------------------------
# greedy    argmax_t IG_t with the KL stopping rule (models.fold_fit). The default and the cheap one.
# bellman   backward induction over the belief tree (bellman.fold_fit); also honours COST and EPS
#           below. Roughly 4x the greedy cost per fit.
POLICY="${POLICY:-greedy}"
COST="${COST:-0.003}"
EPS="${EPS:-0.09}"

# --- GRID ----------------------------------------------------------------------------------------
# wide      rho_it's three axes extended to 280 settings. The reason this job exists: the narrow
#           optimum sits on the grid CORNER (LAMBDA_P 2, RHO0 24, ETA 0.9), so it is unresolved.
# narrow    models.GRIDS[(m,"uniform")] verbatim -- 7 / 343 / 36. Keeps settings-count parity with the
#           chemical-prior runs, and self-checks against Read_Across_src/tuned.py.
GRID="${GRID:-wide}"

# --- LINK ------------------------------------------------------------------------------------------
# const       rho_it's write-up scalar eta. The DEFAULT -- every existing output in this folder was
#             run under it, and the narrow-grid self-check against tuned.py only has a pinned
#             reference here.
# neff_full   eta additionally scaled by the anchor's effective neighbourhood size n_eff. Matches
#             Read_Across_Full_Chem_tests/ and Bellman_tests/, for the myopic-vs-non-myopic
#             comparison. rho and rho_t have no eta/kappa, so this is a no-op on them.
# TAU is inert under ETA_SCALE=const; 5 is the value used everywhere else this link appears.
ETA_SCALE="${ETA_SCALE:-const}"
TAU="${TAU:-5}"

# --- how long to ask for -------------------------------------------------------------------------
# Measured on an 8-physical-core laptop running 16 workers, i.e. HEAVILY CONTENDED, on the narrow
# grid. The single-threaded benchmark for the same fit was 0.247 s, so the true per-fit cost on a
# machine with real cores is somewhere in between and the spread is wide:
#
#   model    fits (wide, LOO)   core-s/fit (contended)   core-h        ... at 0.247 s/fit
#   rho             7 x 167 =  1,169        0.528          0.2                    0.1
#   rho_t         343 x 167 = 57,281        0.124          2.0                    0.6
#   rho_it        280 x 167 = 46,760        3.397         44.1                    3.2
#                                                         ----                    ---
#                                                         46.3 core-h             3.9
#
# On 64 cores that is 4 minutes to 45 minutes of compute, PLUS a floor of roughly 3 minutes per model
# for the outer loop, which is sequential over folds and does not parallelise. --time=04:00:00 is
# deliberately generous. Each model is saved as it completes and --resume makes a timeout cost only
# the model in flight.
#
# THE JOB PRINTS ITS OWN core-s/fit RATE AFTER THE FIRST MODEL. Read that and re-plan rather than
# trusting the table above -- it is a laptop measurement, not a cluster one.

# --- one process per core, ONE BLAS thread each ---------------------------------------------------
# Do not raise --threads above 1 while --workers > 1. The processes would each spawn a BLAS thread
# pool, oversubscribe the cores and run SLOWER than serial.
NPROC="${SLURM_CPUS_PER_TASK:-8}"

cd "$(dirname "$(readlink -f "$0")")"

module load python/3.11 2>/dev/null || true      # replace or delete to match your cluster
# source venv/bin/activate                       # uncomment if you built a venv (RUNBOOK step 2)

export MPLBACKEND=Agg      # run_nested.py sets this too; belt and braces

echo "host $(hostname)  cores ${NPROC}  mode ${MODE}  policy ${POLICY}  grid ${GRID}  eta_scale ${ETA_SCALE}  tau ${TAU}  $(date)"
python -V

# --- gate 1: did the transfer arrive intact? ------------------------------------------------------
# Hashes every vendored file against VENDOR.json. Seconds, and it fails loudly.
python verify_vendor.py

cd Read_Across_src

# --- gate 2: the engine's own structural checks ---------------------------------------------------
# 17 assertions: the ladder nests, kappa is non-circular, K_chem reads no NAM, the candidate is in no
# neighbourhood, the link is bounded, and -- the one that matters here -- the uniform row reads no
# chemical parameter at all.
python verify.py

# --- gate 3: the grids ----------------------------------------------------------------------------
# WIDE contains NARROW on every axis, and no grid names a chemical parameter.
python grids.py

# --- gate 4: the pipeline, end to end on a tiny grid -----------------------------------------------
# ~1 min. Checks CORRECTNESS not just imports: the tiny grid is deterministic, so RUNBOOK step 4
# lists the exact Brier values you should see.
#
# IT GATES THE POLICY YOU ARE ACTUALLY RUNNING. Without --policy this line always exercised the greedy
# path, so POLICY=bellman would have gone to the cluster with its own code path never executed once.
# --cost and --eps are passed unconditionally and are safe to: nested._fit routes greedy through
# models.fold_fit, which never sees them, so the greedy pins in RUNBOOK step 4 stay valid and double
# as a regression check on the shared engine.
python run_nested.py --loo --grid tiny --policy "${POLICY}" \
    --cost "${COST}" --eps "${EPS}" \
    --workers 4 --threads 1 --out ../../nam_only_smoke_out

# --- the real job ---------------------------------------------------------------------------------
# --resume makes re-submitting after a timeout cheap. The output directory carries the policy, the
# grid and the link (when not const) so no two configurations can overwrite each other.
SUFFIX=""
if [ "${ETA_SCALE}" != "const" ]; then
    SUFFIX="_${ETA_SCALE}_tau${TAU}"
fi
OUT="../../nam_only_${POLICY}_${GRID}${SUFFIX}_out"
if [ "${MODE}" = "loo" ]; then
    python run_nested.py --loo --policy "${POLICY}" --grid "${GRID}" \
        --eta-scale "${ETA_SCALE}" --tau "${TAU}" \
        --workers "${NPROC}" --threads 1 --cost "${COST}" --eps "${EPS}" \
        --out "${OUT}" --resume
else
    python run_nested.py --k 20 --policy "${POLICY}" --grid "${GRID}" \
        --eta-scale "${ETA_SCALE}" --tau "${TAU}" \
        --workers "${NPROC}" --threads 1 --cost "${COST}" --eps "${EPS}" \
        --out "${OUT}_k20" --resume
fi

echo "finished $(date)"
echo "copy the whole output directory back into NAM_only_tests/ and point the ARTIFACTS line of"
echo "NAM_only_tests/NAM_only_nested_diagnostics.ipynb at it."
