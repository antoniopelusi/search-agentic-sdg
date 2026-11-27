#!/usr/bin/env bash
# Rebuild the markdown report from the main results file plus every worker part file.
# Makes no LLM calls.
#
#   scripts/report.sh                     # reads $OUTPUT (default: results), prints to $OUTPUT/report.md
#   OUTPUT=results scripts/report.sh

source "$(dirname "$BASH_SOURCE")/lib/common.sh"

check_tools
[[ -d "$OUTPUT" ]] || die "$OUTPUT does not exist (nothing to report on yet)"

cli report --results "$OUTPUT" --out "$OUTPUT/report.md"
note "report written to $OUTPUT/report.md"
