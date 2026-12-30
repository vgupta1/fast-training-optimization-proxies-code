#!/bin/bash
# Run on one computer what the CARC batch files in slurm/ do. The steps are numbered as in the README.
#
# From the repo root, in the Python environment of requirements.txt (Intel Mac: requirements-mac.txt):
#
#     bash run_local.sh exact          # steps 3 and 4: the 375 exact solves, then the check (about 10 hours / JOBS)
#     bash run_local.sh plugin_vs_learned   # steps 5 and 6: experiment 1 (558 tuning runs, then 180 runs with new
#                                           #   training seeds), then the table (up to about 185 hours / JOBS)
#     JOBS=3 bash run_local.sh exact   # three tasks at a time (default: half the cores); each uses two cores
#
# Finished solves and runs are kept, so after an interruption run the same command again. This is safe
# only if the code and the distribution of lambda have not changed; after such a change, delete
# radiation/results/exact and radiation/results/training first. Logs: logs/local-*.out.
set -e -o pipefail
cd "$(dirname "$0")"
STAGE=${1:?"say which stage: exact or plugin_vs_learned"}

CORES=$(sysctl -n hw.physicalcpu 2>/dev/null || nproc)
export JOBS=${JOBS:-$((CORES / 2 > 0 ? CORES / 2 : 1))}
export OMP_NUM_THREADS=2
mkdir -p logs
cd radiation

# Keep a Mac awake until this script ends.
if command -v caffeinate > /dev/null; then caffeinate -i -w $$ & fi

# Stops here if the environment is wrong, e.g., PyTorch 2.2 next to NumPy 2 (see requirements-mac.txt).
python -c "import numpy, scipy, torch; torch.from_numpy(numpy.zeros(1))"
echo "$(date)  $STAGE: $CORES cores, $JOBS tasks at a time"

# Task t of JOBS does items t, t + JOBS, t + 2 JOBS, ... of the stage's list, as a CARC array job does.
if [[ $STAGE == exact ]]; then
    seq 0 $((JOBS - 1)) | xargs -P "$JOBS" -I {} bash -c \
        'python -u -m scripts.solve_exact all --task {} --num-tasks $JOBS --skip-existing > ../logs/local-exact-{}.out 2>&1'
    python -u -m scripts.pack_exact | tee ../logs/local-exact-check.out
    python -u -m scripts.summarize_draws | tee ../logs/local-exact-summary.out
elif [[ $STAGE == plugin_vs_learned ]]; then
    for STAGE_NUMBER in 1 2; do   # stage 2 needs every run of stage 1
        export STAGE_NUMBER
        seq 0 $((JOBS - 1)) | xargs -P "$JOBS" -I {} bash -c \
            'python -u -m scripts.experiment_plugin_vs_learned --stage $STAGE_NUMBER --task {} --num-tasks $JOBS --skip-existing > ../logs/local-plugin_vs_learned-stage$STAGE_NUMBER-{}.out 2>&1'
    done
    python -u -m scripts.summarize_training | tee ../logs/local-plugin_vs_learned-summary.out
else
    echo "unknown stage: $STAGE (exact or plugin_vs_learned)"; exit 1
fi
echo "$(date)  $STAGE done"
