#!/bin/bash
# SLURM template for the FULL-CHEM rho_(i,t) nested-CV job, with eta scaled by the effective
# neighbourhood size. Adjust the #SBATCH lines for your cluster, then:  sbatch submit.sh

#SBATCH --job-name=fc-neff-nested
#SBATCH --output=fc_neff_%j.out
#SBATCH --error=fc_neff_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem-per-cpu=1G
# #SBATCH --partition=<your-partition>     # uncomment and set from `sinfo -s`

set -euo pipefail

# --- WHAT THIS RUNS ------------------------------------------------------------------------------
# ONE model (rho_{i,t}), ONE policy (greedy), ONE mode (167-fold LOO). The prior is K_chem at full
# strength -- Tanimoto distance AND the expert alert / mechanism boost. What is new is the LINK:
#
#     n_eff,i = 1 / sum_{j!=i} kappatilde_ij^2        participation ratio of the anchor's row
#     s_i     = (n_eff - 1) / (n_eff - 1 + TAU)       saturating support, in [0,1)
#     eta_i   = ETA * s_i                             ETA is a CEILING, not the slope itself
#
#     rho_{i,t} = RHO0 * g(2 a_{i,t} - 1 ; eta_i)
#
# eta only ever acts on a CONTRADICTED anchor. A contradiction seen through effectively one chemical
# is weak evidence and is muted; the same contradiction averaged over many comparably weighted
# neighbours is real and is allowed to invert. See README.md.

# --- GRID ----------------------------------------------------------------------------------------
# full   the chemical row of models.GRIDS with the ETA axis widened 3 -> 5 values: 1440 settings.
#        Self-checks its LOO-tuned reference against Read_Across_src/full_chem.py SCORES[TAU].
# tiny   2 settings, the deterministic smoke gate. Not a search.
GRID="${GRID:-full}"

# --- ETA_SCALE: WHICH LINK -----------------------------------------------------------------------
# rho_{i,t} = RHO0 * scale * g(2a - 1 ; eta),  with  s = (n_eff - 1)/(n_eff - 1 + TAU)
#
#   const       scale = 1   eta = ETA       the write-up's model
#   neff        scale = 1   eta = ETA * s   s discounts CONTRADICTIONS only
#   neff_full   scale = s   eta = ETA       s discounts the WHOLE transfer
#
# WHY neff_full EXISTS. "neff" is silent wherever a_{i,t} >= 1/2 -- two thirds of anchor-NAM pairs --
# and in the worst failures of the completed neff run essentially NONE of the belief sits on a
# contradicted anchor (row 94: 0.000 / 0.193 / 0.032 of the prior weight). Those same rows have
# weight-mean n_eff around 7 against a panel median of 38, so the information was there; the link just
# was not reading it. "neff_full" reads n_eff as confidence in a_{i,t} as an ESTIMATE, sign-independent.
#
# Locally, over ETA x RHO0 at the tuned lambdas: const 0.09204 / neff 0.09376 / neff_full 0.09198,
# the first thing to beat the constant link.
ETA_SCALE="${ETA_SCALE:-neff}"

# --- TAU -----------------------------------------------------------------------------------------
# The support half-point: TAU is the number of effective neighbours BEYOND THE FIRST needed for half
# the eta ceiling. DECLARED, NEVER FITTED -- grids.py refuses it as an axis, which is what keeps "no
# new hyperparameter" literally true.
#
#     TAU=1   s = 1 - 1/n_eff exactly.  n_eff of 2 / 5 / 9 / 40 keeps .50 / .80 / .89 / .975 of eta.
#     TAU=5   s = (n_eff-1)/(n_eff-1+5). The same anchors keep .17 / .44 / .62 / .89.
#
# Same one-parameter family, not two links -- gate 4 asserts the TAU=1 identity rather than arguing it.
#
# TAU MATTERS FAR MORE UNDER neff_full, because it damps the whole transfer rather than only
# contradictions. Locally, over ETA x RHO0:
#
#     TAU     0.5       1        2        3        5        8
#     brier   0.09267   0.09198  0.09251  0.09517  0.09748  0.10046
#     acc     0.862     0.862    0.868    0.862    0.862    0.844
#     FP/FN   17/6      14/9     18/4     18/5     19/4     21/5
#
# TAU=1 minimises Brier; TAU=2 wins the DECISIONS (best accuracy anywhere, and FN 4 against the
# constant link's 5) for 0.0005 of Brier. On a 134/33 toxic panel an FN is a missed toxic chemical,
# so prefer TAU=2 unless Brier is the sole criterion. TAU=5 is dominated under this link.
#
# The output directory carries ETA_SCALE and TAU, so no two configurations collide. RUN BOTH.
TAU="${TAU:-5}"

# --- STRICT --------------------------------------------------------------------------------------
# THIS IS THE ONE RUNG OF THE LADDER WHERE IT MATTERS. ctx.alert_size counts alert members over all N
# chemicals and gates the N_MIN boost inside phi; here phi is switched on, so aggregate structure from
# the held-out fold reaches the model. NAM_only (no chemistry) and Fingerprint_only (LAMBDA_C = 0)
# both assert the flag is inert; this one cannot.
#
# OFF by default for parity with Read_Across_Results/, which was produced that way -- changing the
# protocol and the link at the same time would confound them. RUN IT BOTH WAYS: the gap is a result
# about what the alert-size aggregate was worth, not a nuisance. STRICT=1 writes to a separate _strict
# directory, so the two cannot overwrite each other.
STRICT="${STRICT:-0}"

# --- how long to ask for -------------------------------------------------------------------------
# 1440 settings x 167 folds = 240,480 inner fits, all of them rho_{i,t} -- the expensive model.
#
# DO NOT SIZE THIS FROM A SERIAL BENCHMARK. On this project a serial timing of one rho_{i,t} fit said
# 0.180 s while the rate under real load was 4.29 core-s -- 24x out. The figures below scale the
# measured cluster rate for rho (0.223 core-s/fit) by the rho_it/rho ratio observed in a completed
# run (17.6x):
#
#     240,480 fits x ~3.9 core-s  =  ~260 core-h  =  ~4 hours on 64 cores
#
# --time=12:00:00 leaves room for that estimate being wrong in the same direction again. Each model is
# saved as it completes and --resume makes a timeout cost only the model in flight.
#
# THE JOB PRINTS ITS OWN core-s/fit RATE WHEN THE MODEL FINISHES. There is only one model here, so
# unlike the other bundles there is no early rate to read -- watch the per-fold lines instead: 167
# folds at a steady pace, so the first ten tell you the total.

# --- one process per core, ONE BLAS thread each ---------------------------------------------------
# Do not raise --threads above 1 while --workers > 1. The processes would each spawn a BLAS thread
# pool, oversubscribe the cores and run SLOWER than serial.
NPROC="${SLURM_CPUS_PER_TASK:-8}"

cd "$(dirname "$(readlink -f "$0")")"

module load python/3.11 2>/dev/null || true      # replace or delete to match your cluster
# source venv/bin/activate                       # uncomment if you built a venv (RUNBOOK step 2)

export MPLBACKEND=Agg      # run_nested.py sets this too; belt and braces

echo "host $(hostname)  cores ${NPROC}  grid ${GRID}  link ${ETA_SCALE}  tau ${TAU}  strict ${STRICT}  $(date)"
python -V

# --- gate 1: did the transfer arrive intact? ------------------------------------------------------
python verify_vendor.py

cd Read_Across_src

# --- gate 2: the engine's own structural checks ---------------------------------------------------
# 17 assertions: the ladder nests, kappa is non-circular, K_chem reads no NAM, the candidate is in no
# neighbourhood, and the prior and the neighbourhood are the same K_chem.
python verify.py

# --- gate 3: the grid -----------------------------------------------------------------------------
# FULL is the chemical row on its five inherited axes with ETA widened, and no grid frees TAU or
# ETA_SCALE, which are stated constants of this model.
python grids.py

# --- gate 4: THE LINK -----------------------------------------------------------------------------
# Nine checks AT EVERY PINNED TAU, two of them CONTROLS that must fail to be worth anything. Check 0
# is the TAU=1 identity: (n_eff-1)/(n_eff-1+1) IS 1 - 1/n_eff, bit-exact on the reference values and
# within one ulp of 1.0 everywhere. Then: n_eff is exactly 1 on a point mass and exactly n on a
# flat row; the support hits 0 at n_eff=1 and 1/2 at n_eff=1+TAU;
# eta_i < 1 over the WHOLE grid and every reachable state, so the eta=1 degeneracy is unreachable;
# ETA=0 agrees with the constant link exactly; at ETA>0 the two links MUST differ; and TAU must move
# the model in both directions.
python full_chem.py --fast

# --- gate 5: the pipeline, end to end on a tiny grid -----------------------------------------------
# ~100 s. The tiny grid is deterministic, so RUNBOOK step 4 lists the exact values you should see.
python run_nested.py --grid tiny --eta-scale "${ETA_SCALE}" --tau "${TAU}" \
    --workers 4 --threads 1 --out "../../fc_smoke_${ETA_SCALE}_tau${TAU}_out"

# --- the real job ---------------------------------------------------------------------------------
# --out is given explicitly so results land beside the bundle rather than inside it, matching
# NAM_only_cluster/ and Fingerprint_only_cluster/. It carries GRID, TAU and STRICT, so no two
# configurations can overwrite each other.
OUT="../../fc_greedy_${GRID}_${ETA_SCALE}_tau${TAU}_out"
if [ "${STRICT}" = "1" ]; then
    python run_nested.py --grid "${GRID}" --eta-scale "${ETA_SCALE}" --tau "${TAU}" \
        --workers "${NPROC}" --threads 1 \
        --strict --out "${OUT}_strict" --resume
else
    python run_nested.py --grid "${GRID}" --eta-scale "${ETA_SCALE}" --tau "${TAU}" \
        --workers "${NPROC}" --threads 1 \
        --out "${OUT}" --resume
fi

echo "finished $(date)"
echo "output is ${OUT} (+_strict under STRICT=1); copy the whole directory back."
