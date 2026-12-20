#!/bin/bash
# SLURM template for the FINGERPRINT-ONLY nested-CV job. Adjust the #SBATCH lines for your cluster's
# partition names and limits, then:  sbatch submit.sh
#
# Written for SLURM because it is the most common; if yours is PBS/LSF/SGE the only thing that
# matters is the last few lines.

#SBATCH --job-name=fp-only-nested
#SBATCH --output=fp_only_%j.out
#SBATCH --error=fp_only_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem-per-cpu=1G
# #SBATCH --partition=<your-partition>     # uncomment and set from `sinfo -s`

set -euo pipefail

# --- WHAT THIS RUNS ------------------------------------------------------------------------------
# The transfer ladder -- rho, rho_t, rho_{i,t} -- with STRUCTURAL SIMILARITY ONLY. No expert alerts,
# no mechanism classes. That is PRIOR = "chem_prior" with LAMBDA_C = 0, which collapses
#
#     K_chem = exp(-LAMBDA_F d_ij + LAMBDA_C phi_ij)   ->   exp(-LAMBDA_F d_ij)
#
# in the prior w^(0) AND the neighbourhood kappa^(0) at once, because models.fold_fit builds one
# K_chem and hands it to both. See README.md; gate 4 below asserts it, and asserts the control.

# --- MODE ----------------------------------------------------------------------------------------
# loo    leave-one-out outer loop: 167 folds of one chemical, each predicted from the remaining 166.
#        Deterministic, so predictions.csv pairs chemical-by-chemical with the uniform run in
#        NAM_only_tests/ and the chemical run in Read_Across_Results/loo_out/. Use it unless you have
#        a reason not to -- pairing the three priors is the whole point of the ladder.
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
# wide      LAMBDA_F extended from 4 values to 9, and rho_it's transfer axes to 280. The reason this
#           job exists: LAMBDA_F = 5 wins all three rungs but its narrow neighbours are 2 and 10, so
#           it is unresolved; and rho_it's LAMBDA_P = 2 sits on the TOP of its axis.
# narrow    fingerprint_only.GRIDS verbatim -- 28 / 1372 / 144. Keeps settings-count parity with the
#           chemical-prior runs, and self-checks against Read_Across_src/fingerprint_only.py SCORES.
# small     the diagnostics-notebook placeholder. Not a result.
GRID="${GRID:-wide}"

# --- LINK ------------------------------------------------------------------------------------------
# const       rho_it's write-up scalar eta. The DEFAULT -- every existing output in this folder was
#             run under it, and the narrow-grid self-check against fingerprint_only.py only has a
#             pinned reference here.
# neff_full   eta additionally scaled by the anchor's effective neighbourhood size n_eff. Matches
#             Read_Across_Full_Chem_tests/ and Bellman_tests/, for the myopic-vs-non-myopic
#             comparison. rho and rho_t have no eta/kappa, so this is a no-op on them.
# TAU is inert under ETA_SCALE=const; 5 is the value used everywhere else this link appears.
ETA_SCALE="${ETA_SCALE:-const}"
TAU="${TAU:-5}"

# --- how long to ask for -------------------------------------------------------------------------
# THESE ARE MEASURED, not extrapolated from a single-threaded benchmark. A serial timing of one fit
# said rho 0.035 s / rho_t 0.035 s / rho_it 0.180 s; the rates the `small` run actually reported under
# 16 workers on 8 physical cores were 7x, 6x and 24x those. Trust the measured column.
#
#   model    fits (wide, LOO)      measured core-s/fit      core-h
#   rho          63 x 167 =  10,521        0.244              0.7
#   rho_t     3,087 x 167 = 515,529        0.207             29.6
#   rho_it    2,520 x 167 = 420,840        4.290            501.0     <-- 94% of the job
#                                                           -----
#                                                           531.3 core-h
#
# On 64 cores that is ABOUT 8.3 HOURS, plus a floor of roughly 3 minutes per model for the outer loop,
# which is sequential over folds and does not parallelise. --time=12:00:00 leaves headroom; a cluster
# node with 64 real cores should beat a laptop running 16 workers on 8, but do not count on it.
#
# IF YOUR PARTITION CAPS THE WALLTIME BELOW THAT, split the job -- rho and rho_t together are only
# 30 core-h, i.e. half an hour:
#
#     python run_nested.py --loo --grid wide --models rho rho_t --workers 64 --threads 1 --out "$OUT"
#     python run_nested.py --loo --grid wide --models rho_it    --workers 64 --threads 1 --out "$OUT" --resume
#
# Or shrink the search: rho_it's cost is linear in its settings, so dropping LAMBDA_F from 9 values to
# the narrow 4 in grids.py's _LF_WIDE takes rho_it from 501 to 223 core-h.
#
# THE JOB PRINTS ITS OWN core-s/fit RATE AFTER THE FIRST MODEL. Read that and re-plan -- rho finishes
# in a couple of minutes and its rate tells you what the rest will cost on THIS machine.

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
# neighbourhood, the link is bounded, and the prior and the neighbourhood are the same K_chem -- which
# is the property this whole study leans on.
python verify.py

# --- gate 3: the grids ----------------------------------------------------------------------------
# WIDE contains NARROW, every grid frees LAMBDA_F, and none frees an axis dead at LAMBDA_C = 0.
python grids.py

# --- gate 4: NO ALERTS, NO MECHANISMS -------------------------------------------------------------
# The claim this folder exists to make, measured rather than commented. Six invariances -- K_chem is
# exactly exp(-LAMBDA_F d); the prior AND the neighbourhood ignore ALPHA / N_MIN; no prediction moves
# on any rung; the panel-wide alert_size reaches nothing -- plus a CONTROL at LAMBDA_C = 4 that must
# FAIL. A guard that cannot fail is not a guard.
python fingerprint_only.py --fast

# --- gate 5: the pipeline, end to end on a tiny grid -----------------------------------------------
# ~1 min. Checks CORRECTNESS not just imports: the tiny grid is deterministic, so RUNBOOK step 4
# lists the exact Brier values you should see.
python run_nested.py --loo --grid tiny --workers 4 --threads 1 --out ../../fp_only_smoke_out

# --- the real job ---------------------------------------------------------------------------------
# --resume makes re-submitting after a timeout cheap. The output directory carries the policy, the
# grid and the link (when not const) so no two configurations can overwrite each other.
SUFFIX=""
if [ "${ETA_SCALE}" != "const" ]; then
    SUFFIX="_${ETA_SCALE}_tau${TAU}"
fi
OUT="../../fp_only_${POLICY}_${GRID}${SUFFIX}_out"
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
echo "copy the whole output directory back into Fingerprint_only_tests/ and point the ARTIFACTS line"
echo "of Fingerprint_only_tests/Fingerprint_only_nested_diagnostics.ipynb at it."
