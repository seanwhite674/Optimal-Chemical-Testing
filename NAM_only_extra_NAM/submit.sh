#!/bin/bash
# SLURM template for the EXTRA-NAM nested-CV study. Adjust the #SBATCH lines for your cluster's
# partition names and limits, then:  sbatch submit.sh

#SBATCH --job-name=nam4-extra
#SBATCH --output=nam4_%j.out
#SBATCH --error=nam4_%j.err
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem-per-cpu=1G
# #SBATCH --partition=<your-partition>     # uncomment and set from `sinfo -s`

set -euo pipefail

# --- WHAT THIS RUNS -------------------------------------------------------------------------------
# The transfer ladder -- rho, rho_t, rho_{i,t} -- with NO chemical information anywhere, on a panel
# carrying a SYNTHETIC FOURTH ASSAY. The question: does rho_{i,t} recover its advantage when the
# PANEL supplies the separation the chemical prior otherwise would?
#
# On the real 3-NAM panel, rho_{i,t} beats rho only under the chemical prior:
#     with chemistry     -0.0233   95% CI [-0.0427, -0.0064]
#     uniform prior      +0.0024   95% CI [-0.0077, +0.0119]
#
# NAM4's rule, in full (synth.py):
#     pair_i = [(NAM1,NAM2), (NAM2,NAM3), (NAM1,NAM3)][i % 3]
#     NAM4_i = the pair's common value where that pair AGREES, else a coin flip
# P(NAM4 = z) = 0.7725 overall -- in range with the real assays (0.707 / 0.784 / 0.731), so it is a
# plausible assay and not an oracle. It is 0.9018 accurate where the pair agreed (n = 112) and 0.5091
# where it did not (n = 55): informativeness VARIES BY CASE, which is what only rho_{i,t} can exploit.

# --- THE CONDITIONS -------------------------------------------------------------------------------
# mixed   pair varies by row                     THE CLAIM
# fixed   (NAM1,NAM2) for every row              more information but NOT case-varying, so rho_t
#                                                should capture it too. THE LOAD-BEARING CONTROL.
# perm    `mixed` shuffled across rows           alignment destroyed; nobody should gain
#
# rho_t is run only where it is the control, because its grid is 7^|T| = 2401 settings -- ~98% of the
# compute. rho_{i,t}'s axes are dimension-free in |T| and do not grow at all.
CONDITIONS="${CONDITIONS:-mixed fixed perm}"
NOISE="${NOISE:-0}"          # flip NAM4 with this probability; 0.5 degenerates `mixed` to `perm`
SEED4="${SEED4:-0}"          # moves the coin flips only, never the pair assignment
GRID="${GRID:-narrow}"
MODE="${MODE:-loo}"

# --- LINK ------------------------------------------------------------------------------------------
# const       rho_it's write-up scalar eta. The DEFAULT -- every existing output in this folder was
#             run under it, and the reproduction gate (gate 5) only has a pinned reference here.
# neff_full   eta additionally scaled by the anchor's effective neighbourhood size n_eff. Matches
#             Read_Across_Full_Chem_tests/ and Bellman_tests/, for the myopic-vs-non-myopic
#             comparison. rho and rho_t have no eta/kappa, so this is a no-op on them.
# TAU is inert under ETA_SCALE=const; 5 is the value used everywhere else this link appears.
ETA_SCALE="${ETA_SCALE:-const}"
TAU="${TAU:-5}"

# --- one process per core, ONE BLAS thread each ----------------------------------------------------
# Do not raise --threads above 1 while --workers > 1: the processes would each spawn a BLAS thread
# pool, oversubscribe the cores and run SLOWER than serial.
NPROC="${SLURM_CPUS_PER_TASK:-8}"

cd "$(dirname "$(readlink -f "$0")")"

module load python/3.11 2>/dev/null || true      # replace or delete to match your cluster
# source venv/bin/activate                       # uncomment if you built a venv (RUNBOOK step 2)

export MPLBACKEND=Agg

echo "host $(hostname)  cores ${NPROC}  grid ${GRID}  conditions ${CONDITIONS}  eta_scale ${ETA_SCALE}  tau ${TAU}  $(date)"
python -V

# --- gate 1: did the transfer arrive intact? -------------------------------------------------------
python verify_vendor.py

cd Read_Across_src

# --- gate 2: the generator ------------------------------------------------------------------------
# The rule is heterogeneous (0.9018 vs 0.5091), `fixed`/`perm`/`noise` behave, `off` is inert.
python synth.py

# --- gate 3: the engine's structural checks -------------------------------------------------------
# 17 assertions at |T| = 4, including the resolution ladder 2 / 4 / 8 / 14 (ceiling 2^(k+1) = 16).
# That ladder IS the claim that a fourth assay buys rho_{i,t} another doubling, asserted rather than
# asserted-in-prose.
NAM4_MODE=mixed python verify.py

# --- gate 4: the grids ----------------------------------------------------------------------------
# rho_t frees exactly one axis per NAM in the panel; no grid reads a chemical parameter.
NAM4_MODE=mixed python grids.py

# --- gate 5: THE REPRODUCTION GATE ----------------------------------------------------------------
# With NAM4 off the bundle must recover Read_Across_src/tuned.py EXACTLY:
#     rho 0.1115   rho_t 0.1115   rho_it 0.1057
# This is what proves the |T| generalisation changed no arithmetic -- Params gained RHO4,
# rho_per_test zips against four names, and models.GRIDS slices its rho_t axes by len(TEST_COLS).
# run_nested.py asserts it internally, so a mismatch fails the job here rather than producing a
# plausible-looking wrong result three hours later.
python run_nested.py --loo --grid narrow --nam4-mode off \
    --workers "${NPROC}" --threads 1 --out ../../nam4_off_out --resume

# --- gate 6: the pipeline end to end on a tiny grid ------------------------------------------------
# ~80 s. RUNBOOK step 4f pins the exact Brier values. NOTE the tiny grid here uses ETA = 0.0, not the
# 0.9 NAM_only_cluster uses: at eta = 0.9 the belief saturates on the first assay and rho_{i,t} never
# acquires NAM4, so the gate would pass identically whether or not the synthetic assay arrived.
python run_nested.py --loo --grid tiny --nam4-mode mixed \
    --workers 4 --threads 1 --out ../../nam4_smoke_out

# --- the real job ---------------------------------------------------------------------------------
# Each condition writes its own directory and is skipped if it already finished, so a walltime
# timeout costs one resubmission rather than the whole study. The directory also carries the link
# (when not const) so a const and a neff_full run can never overwrite each other.
SUFFIX=""
if [ "${ETA_SCALE}" != "const" ]; then
    SUFFIX="_${ETA_SCALE}_tau${TAU}"
fi
for COND in ${CONDITIONS}; do
    OUT="../../nam4_${COND}${SUFFIX}_out"
    if [ -f "${OUT}/summary.txt" ]; then
        echo "== ${COND}: already complete in ${OUT}, skipping"
        continue
    fi
    case "${COND}" in
        perm) MODELS="rho rho_it" ;;          # perm only has to show the effect vanishing
        *)    MODELS="rho rho_t rho_it" ;;    # mixed and fixed need rho_t: it IS the control
    esac
    echo "== ${COND}  models: ${MODELS}  $(date)"
    if [ "${MODE}" = "loo" ]; then
        python run_nested.py --loo --grid "${GRID}" --nam4-mode "${COND}" \
            --noise "${NOISE}" --seed4 "${SEED4}" --models ${MODELS} \
            --eta-scale "${ETA_SCALE}" --tau "${TAU}" \
            --workers "${NPROC}" --threads 1 --out "${OUT}" --resume
    else
        python run_nested.py --k 20 --grid "${GRID}" --nam4-mode "${COND}" \
            --noise "${NOISE}" --seed4 "${SEED4}" --models ${MODELS} \
            --eta-scale "${ETA_SCALE}" --tau "${TAU}" \
            --workers "${NPROC}" --threads 1 --out "${OUT}_k20" --resume
    fi
done

echo "finished $(date)"
echo "copy nam4_*_out back into NAM_only_tests/ and join predictions.csv on \`row\` against"
echo "NAM_only_tests/nam_only_greedy_narrow_out/predictions.csv -- that join is the paired comparison."
