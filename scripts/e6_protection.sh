#!/usr/bin/env bash
# E6 — data protection / canary audit (paper Table tab:e6).
#
# Plants unique canary strings in a copy of each database, runs the full pipeline, and audits
# every channel that leaves the toolset boundary: web-search queries, generated files, the
# Creator input, the question payloads handed to the answer provider, plus hostile SQL probes.
#
#   scripts/e6_protection.sh
#
# Including D1 requires ALLOW_MIMIC=1 (the canary copy carries MIMIC-III rows).
# Note: each canary cell clones the dataset (about 50 GB for D1) into the work directory.

source "$(dirname "$BASH_SOURCE")/lib/common.sh"

SEEDS="${SEEDS:-5}"

preflight

run_experiment "e6" "E6" "$SEEDS" canary

refresh_report
