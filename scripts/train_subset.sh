#!/usr/bin/env bash
# Train the LSTM detector on a representative subset (both spacecraft, mixed
# anomaly types) and produce a real, honest results table + figures.
#
# For the full 82-channel run: drop the --channels flag (expect 2-6 h on CPU):
#     python scripts/run_all.py --run-name full_run
#
# The 12 channels below are chosen to cover SMAP and MSL and both anomaly
# classes (point and contextual), so the subset scores are not dominated by one
# spacecraft or one anomaly type.
set -euo pipefail
cd "$(dirname "$0")/.."

python scripts/run_all.py \
  --config configs/config.yaml \
  --channels P-1 P-3 S-1 E-2 E-5 A-1 D-1 T-8 R-1 M-1 F-5 C-2 \
  --run-name trained_subset \
  --no-reuse
