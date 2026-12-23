#!/bin/bash
# Run on one computer what the three CARC batch files do: time one exact solve, solve the 200 test
# draws and the 175 plug-in prototypes, then summarize the test draws. About 375 solves, from under a
# minute to a few minutes each on two cores (strict thresholds take longest), so allow 10 hours / JOBS.
#
# From the repo root, in the Python environment of requirements.txt (Intel Mac: requirements-mac.txt):
#
#     bash run_local.sh                    # everything
#     JOBS=3 bash run_local.sh             # three solves at a time (default: half the cores)
#     bash run_local.sh test gradient_q5   # only these sets (test, or names of files in results/centers)
#
# Each solve uses two cores. Saved solves are kept, so after an interruption run the same command again.
# This is safe only if h and the distribution of lambda have not changed; after such a change, delete
# radiation/results/exact first. Output: radiation/results/exact/ and logs/local-*.out.
set -e -o pipefail
cd "$(dirname "$0")"

CORES=$(sysctl -n hw.physicalcpu 2>/dev/null || nproc)
JOBS=${JOBS:-$((CORES / 2 > 0 ? CORES / 2 : 1))}
export OMP_NUM_THREADS=2
mkdir -p logs
cd radiation
SETS=${*:-test $(basename -s .npz results/centers/*.npz | tr "\n" " ")}

# Keep a Mac awake until this script ends.
if command -v caffeinate > /dev/null; then caffeinate -i -w $$ & fi

# Stops here if the environment is wrong, e.g., PyTorch 2.2 next to NumPy 2 (see requirements-mac.txt).
python -c "import numpy, scipy, torch; torch.from_numpy(numpy.zeros(1))"
echo "$(date)  $CORES cores, $JOBS solves at a time; sets: $SETS"

if [[ " $SETS " == *" test "* && ! -f results/exact/test/0000.npz ]]; then
    echo "Timing one solve with nothing else running:"
    python -u -m scripts.solve_exact test --only 0 | tee ../logs/local-timing.out
fi

# One line per (set, task); task t of a set solves numbers t, t + JOBS, t + 2 JOBS, ...
for s in $SETS; do
    for t in $(seq 0 $((JOBS - 1))); do echo "$s $t"; done
done | xargs -P "$JOBS" -L 1 bash -c \
    'python -u -m scripts.solve_exact $0 --task $1 --num-tasks '"$JOBS"' --skip-existing > ../logs/local-$0-$1.out 2>&1'

echo "$(date)  solves done: $(ls results/exact/*/*.npz | wc -l | tr -d ' ') files in radiation/results/exact"
if [[ " $SETS " == *" test "* ]]; then
    python -u -m scripts.summarize_draws | tee ../logs/local-summary.out
fi
