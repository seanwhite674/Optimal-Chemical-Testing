#!/bin/bash
# SLURM template for the nested-CV job. Adjust the #SBATCH lines for your cluster's partition names
# and limits, then:  sbatch submit.sh
#
# Written for SLURM because it is the most common; if yours is PBS/LSF/SGE the only thing that
# matters is the last few lines.

#SBATCH --job-name=nested-cv
#SBATCH --output=nested_%j.out
#SBATCH --error=nested_%j.err
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem-per-cpu=1G
# #SBATCH --partition=<your-partition>     # uncomment and set from `sinfo -s`

set -euo pipefail

# --- MODE ----------------------------------------------------------------------------------------
# loo    leave-one-out outer loop: 167 folds of one chemical, each predicted from the full remaining
#        166. No partition seed, no lottery -- the strongest form, and 9.1x a 20-fold run.
# k20    20 stratified folds of 7-9 chemicals, ~21 min on 64 cores. Cheaper cross-check.
MODE="${MODE:-loo}"

# --- how long to ask for -------------------------------------------------------------------------
# Cost scales as sum_k n_train(k) * (n_train(k) - 1), NOT linearly in k: more folds also means bigger
# training folds. Measured on this panel: k=5 = 1.0x, k=10 = 2.5x, k=20 = 5.6x, LOO = 9.1x.
#
# Your k=20 run took 21 min on 64 workers, so scaling by 9.1 suggests ~3h10m for LOO. Treat that as
# an upper bound: a large share of the k=20 wall clock was fixed worker startup (each of 64 workers
# rebuilds the Context), which does NOT scale with the fold count. The job now prints the
# compute-vs-startup split per model, so the first model will tell you the real rate within minutes.
# --time=06:00:00 is deliberately generous; each model is saved as it completes and --resume makes a
# timeout cost only the model in flight.

# --- one process per core, ONE BLAS thread each ----------------------------------------------------
# Do not raise --threads above 1 while --workers > 1. The processes would each spawn a BLAS thread
# pool, oversubscribe the cores and run SLOWER than serial.
NPROC="${SLURM_CPUS_PER_TASK:-8}"

cd "$(dirname "$(readlink -f "$0")")/Read_Across_Results"

module load python/3.11 2>/dev/null || true      # replace or delete to match your cluster
# source ../venv/bin/activate                    # uncomment if you built a venv (see RUNBOOK step 2)

export MPLBACKEND=Agg      # run_nested.py sets this too; belt and braces

echo "host $(hostname)  cores ${NPROC}  mode ${MODE}  started $(date)"
python -V

# Smoke test first: ~1 min, and it checks CORRECTNESS not just imports -- the tiny grid is
# deterministic, so RUNBOOK step 4 lists the exact Brier values you should see.
python run_nested.py --grid tiny --workers 4 --threads 1 --out ../smoke_out

# The real run. --resume makes re-submitting after a timeout cheap.
if [ "${MODE}" = "loo" ]; then
    python run_nested.py --loo   --workers "${NPROC}" --threads 1 --out ../loo_out    --resume
else
    python run_nested.py --k 20  --workers "${NPROC}" --threads 1 --out ../nested_out --resume
fi

echo "finished $(date)"
echo "copy the whole output directory back; the notebook reads it."
