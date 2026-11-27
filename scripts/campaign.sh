#!/usr/bin/env bash
# The full experiment campaign, in dependency order, filling every TBD table of the paper:
#
#   pilot -> E1 (understanding) -> E2 (construction, 10 seeds) -> E3 (quality)
#         -> E4 (ablations) -> E5 (model sweep) -> E6 (canary audit) -> report
#
#   scripts/campaign.sh
#
# Every stage resumes where it stopped, so an interrupted campaign is restarted by running this
# script again.  Stages can also be run individually (scripts/e1_understanding.sh, ...).
#
# Environment (in addition to scripts/lib/common.sh):
#   SKIP_PILOT=1   skip the pilot smoke run (only if you know the chain works)
#   SKIP_E5=1      skip the model-profile sweep (it multiplies cost by the number of profiles)
#   STAGES="e1 e2 ..."   run only these stages
#   KEEP_WORK=1    keep the temporary split/obfuscated DBs under $OUTPUT/work
#                  (deleted after every stage by default; they are rebuilt from the
#                  source datasets on demand, so deleting them never loses results)
#
# MIMIC-III: D1/D1-obf are part of the default dataset lists, so the campaign requires
# ALLOW_MIMIC=1 — set it only once you have confirmed that $SDG_API_BASE (and every profile
# endpoint, for E5) is permitted by your PhysioNet data-use agreement.

source "$(dirname "$BASH_SOURCE")/lib/common.sh"

preflight

# The split/obfuscated DBs under $OUTPUT/work are rebuilt from the source datasets on demand
# (same seed -> same file), so they are deleted after every stage by default to free disk —
# MIMIC clones are tens of GB even with copy-on-write.  The Explorer LLM cache under
# $OUTPUT/work/cache is KEPT: variants share one cached Explorer run per cell, and deleting it
# would re-pay that LLM cost in every later stage.  KEEP_WORK=1 disables the cleanup entirely.
cleanup_work() {
  if [[ "${KEEP_WORK:-0}" == "1" || ! -d "$OUTPUT/work" ]]; then
    return 0
  fi
  note "cleaning up temporary DBs in $OUTPUT/work (keeping the Explorer cache)"
  find "$OUTPUT/work" -mindepth 1 -maxdepth 1 \! -name cache -exec rm -rf {} +
}

if [[ "${SKIP_PILOT:-0}" != "1" && ! -f "$OUTPUT/results.parts/pilot-full.jsonl" ]]; then
  note "stage 0/7: pilot"
  "$(dirname "$BASH_SOURCE")/pilot.sh"
  cleanup_work
else
  note "stage 0/7: pilot skipped"
fi

STAGES="${STAGES:-e1 e2 e3 e4 e5 e6}"
SCRIPT_DIR="$(dirname "$BASH_SOURCE")"

for stage in $STAGES; do
  case "$stage" in
    e1) note "stage 1/7: E1 — dataset understanding";     "$SCRIPT_DIR/e1_understanding.sh" ;;
    e2) note "stage 2/7: E2 — construction reliability";  "$SCRIPT_DIR/e2_construction.sh" ;;
    e3) note "stage 3/7: E3 — generated-data quality";    "$SCRIPT_DIR/e3_quality.sh" ;;
    e4) note "stage 4/7: E4 — ablations";                 "$SCRIPT_DIR/e4_ablations.sh" ;;
    e5)
      if [[ "${SKIP_E5:-0}" == "1" ]]; then
        note "stage 5/7: E5 skipped (SKIP_E5=1)"
      else
        note "stage 5/7: E5 — model-profile sweep"
        "$SCRIPT_DIR/e5_generality.sh"
      fi
      ;;
    e6) note "stage 6/7: E6 — data-protection canary audit"; "$SCRIPT_DIR/e6_protection.sh" ;;
    *)  die "unknown stage '$stage' (choose from: e1 e2 e3 e4 e5 e6)" ;;
  esac
  cleanup_work
done

note "stage 7/7: report"
cli report --results "$OUTPUT" --out "$OUTPUT/report.md"
note "campaign complete — see $OUTPUT/report.md"
