#!/usr/bin/env bash
# Pilot: a small smoke run on D4 (wine) — the Explorer-only cell and one full pipeline cell —
# that exercises the whole chain (Explorer, Creator, Docker validation, scoring) with one seed
# before any expensive experiment is started.  Cells already recorded by an earlier pilot are
# skipped.
#
#   scripts/pilot.sh

source "$(dirname "$BASH_SOURCE")/lib/common.sh"

DATASETS="D4"   # the pilot only ever touches wine; keeps the MIMIC gate out of the way
preflight

export _EXPS="E1,E2" _SEEDS="1" _LABEL="pilot" _DATASETS="D4"
mkdir -p "$OUTPUT/results.parts" "$OUTPUT/logs"
note "pilot: D4, E1+E2, 1 seed, sequential (JOBS is ignored on purpose)"
run_one_variant "explorer_full"
run_one_variant "full"
refresh_report
note "pilot done — check $OUTPUT/report.md and $OUTPUT/logs/pilot-*.log before starting the campaign"
