#!/usr/bin/env bash
# E1 — dataset understanding (paper Table tab:e1).
#
# Compares the Explorer against single-shot prompting (schema only, and schema + 5 rows) on actor
# discovery, relationships, table accuracy and semantic-type accuracy.
#
#   scripts/e1_understanding.sh
#
# Datasets: D4, D1 and D1-obf by default — these are the ones with reference annotations
# (D2/D3 have none yet, so E1 would produce no scores there).  Override with DATASETS=...
# Including D1/D1-obf requires ALLOW_MIMIC=1.
#
# Variants: explorer_full, single_shot_schema, single_shot_samples.

source "$(dirname "$BASH_SOURCE")/lib/common.sh"

SEEDS="${SEEDS:-5}"
DATASETS="${DATASETS:-D4,D1,D1-obf}"

preflight

run_experiment "e1" "E1" "$SEEDS" \
  explorer_full \
  single_shot_schema \
  single_shot_samples

refresh_report
