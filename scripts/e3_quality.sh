#!/usr/bin/env bash
# E3 — quality of the generated data (paper Table tab:e3).
#
# Fidelity (KS, TVD, correlation gap), TSTR utility, privacy-risk indicators (DCR ratio, MIA AUC,
# copy rate) and cost, for the full pipeline against the marginals, direct-LLM, SDV and GReaT
# baselines.  SDV and GReaT rows are skipped automatically when the packages are not installed.
#
#   scripts/e3_quality.sh
#
# Note: 'full' may already be done by E2 (with 10 seeds); this script then only runs the
# baselines unless you raise SEEDS.  Baselines need a train/holdout split, which every
# default dataset here has.
#
# Variants: full, marginals, direct_llm, sdv_gaussian_copula, sdv_ctgan, great.

source "$(dirname "$BASH_SOURCE")/lib/common.sh"

SEEDS="${SEEDS:-5}"

preflight

run_experiment "e3" "E3" "$SEEDS" \
  full \
  marginals \
  direct_llm \
  sdv_gaussian_copula \
  sdv_ctgan \
  great

refresh_report
