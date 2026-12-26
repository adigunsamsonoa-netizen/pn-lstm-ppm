#!/usr/bin/env bash
# Reproduces every run reported in the paper. Single-threaded PyTorch per process;
# the two lanes below run in parallel on a 2-core machine.
set -euo pipefail
export OMP_NUM_THREADS=1
mkdir -p results logs
lane1() {
  for f in helpdesk bpi_12_w_no_repeat; do
    python -u -W ignore experiment.py data/$f.csv results > logs/$f.log 2>&1
  done
  # Environmental Permit: one process per discovery threshold; PM4Py quality
  # checks are time-limited and run on a fixed 100-case sample of the test log.
  for th in 0.4 0.1; do
    python -u -W ignore experiment.py data/env_permit.csv results_env_$th --noises $th \
      --pm_sample 100 --check_timeout 240 > logs/env_$th.log 2>&1
  done
}
lane2() {
  python -u -W ignore experiment.py data/bpi_12_w.csv results > logs/bpi_12_w.log 2>&1
  for th in 0.2 0.0; do
    python -u -W ignore experiment.py data/env_permit.csv results_env_$th --noises $th \
      --pm_sample 100 --check_timeout 240 > logs/env_$th.log 2>&1
  done
}
lane1 & lane2 & wait
python analyse.py results > results/analysis.txt
python drift.py data
echo "done"
