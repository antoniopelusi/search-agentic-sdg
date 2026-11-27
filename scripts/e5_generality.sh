#!/usr/bin/env bash
# E5 — generality across model profiles (paper section E5).
#
# Repeats the full pipeline and the direct-LLM / marginals baselines on D4 for every profile in
# the profiles file (default experiments/profiles.json: sonnet, codex, haiku and a
# sonnet-author/haiku-critic split).  The judge is always gpt-oss-120b, never a generator model.
#
#   scripts/e5_generality.sh
#   PROFILES=my_profiles.json scripts/e5_generality.sh
#
# Every profile carries its own api_base, so --api-base is NOT passed here: each profile decides
# where its data is sent.  Check those endpoints before running on credentialed data.

source "$(dirname "$BASH_SOURCE")/lib/common.sh"

SEEDS="${SEEDS:-5}"
PROFILES="${PROFILES:-experiments/profiles.json}"
DATASETS="${DATASETS:-D4}"

check_tools
check_key
check_docker
[[ -f "$PROFILES" ]] || die "profiles file $PROFILES not found"

# Profile endpoints must all be reachable.
while IFS= read -r base; do
  code="$(curl -s -o /dev/null -m 15 -w '%{http_code}' "$base" || true)"
  [[ "$code" != "000" && -n "$code" ]] || die "endpoint $base (from $PROFILES) did not answer within 15 s"
  note "profile endpoint $base answers (HTTP $code)"
done < <(uv run python -c 'import sys; from pathlib import Path; from search.experiments.models import load_profiles, profile_endpoints; print("\n".join(profile_endpoints(load_profiles(Path(sys.argv[1])))))' "$PROFILES")

mkdir -p "$OUTPUT/results.parts" "$OUTPUT/logs"

run_profile_variant() {
  local variant="$1"
  local part="$OUTPUT/results.parts/e5-${variant}.jsonl"
  cli run \
    --output "$OUTPUT" --answers "$ANSWERS" --n-records "$N_RECORDS" --verbose \
    -e E5 --variants "$variant" --seeds "$_SEEDS" -d "$_DATASETS" \
    --profiles "$PROFILES" \
    --results-file "$part" \
    --resume-from "$OUTPUT/results.jsonl,$OUTPUT/results.parts/*.jsonl" \
    > "$OUTPUT/logs/e5-${variant}.log" 2>&1
  tail -n 2 "$OUTPUT/logs/e5-${variant}.log" >&2 || true
}
export -f run_profile_variant

export _SEEDS="$SEEDS" _DATASETS="$DATASETS"
note "E5: profiles from $PROFILES, datasets [$_DATASETS], seeds 0..$((SEEDS - 1)), JOBS=$JOBS"
printf '%s\n' full direct_llm marginals | xargs -P "$JOBS" -n 1 bash -c 'run_profile_variant "$0"'

refresh_report
