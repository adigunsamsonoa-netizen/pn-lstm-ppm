#!/usr/bin/env bash
# Downloads the four preprocessed public event logs released with Tax et al. (2017).
set -euo pipefail
mkdir -p data
BASE=https://raw.githubusercontent.com/verenich/ProcessSequencePrediction/master/data
for f in helpdesk bpi_12_w bpi_12_w_no_repeat env_permit; do
  curl -fsSL "$BASE/$f.csv" -o "data/$f.csv"
  echo "downloaded data/$f.csv"
done
