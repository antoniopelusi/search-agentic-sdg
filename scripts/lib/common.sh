#!/usr/bin/env bash
# Shared configuration and helpers for the experiment scripts (scripts/e*.sh, pilot.sh, campaign.sh).
#
# Every script sources this file.  Configuration is taken from the environment; the endpoint is
# deliberately NOT defaulted — it decides where the data is sent, so it must be set explicitly.
#
#   SDG_API_BASE   (required) LiteLLM endpoint, e.g. https://your-litellm.example.com
#   SDG_MODEL      (optional) generator model string        (default: the harness default)
#   API_KEY_ENV    (optional) env var holding the API key   (default: OPENAI_API_KEY)
#   ANSWERS        (optional) none | scripted | oracle      (default: oracle)
#   N_RECORDS      (optional) records per generator         (default: 200)
#   OUTPUT         (optional) output directory              (default: results)
#   JOBS           (optional) variants run in parallel      (default: 2)
#   SEEDS          (optional) seeds for the calling script  (per-script default; E2 uses 10)
#   DATASETS       (optional) comma list overriding the script's dataset default
#   NO_DOCKER=1    (optional) skip container validation
#   ALLOW_MIMIC=1  (optional) confirmation required whenever D1/D1-obf are in the dataset list
#
# Parallelism: each experiment script fans its variants out over $JOBS workers.  Every worker
# appends to its own part file under $OUTPUT/results.parts/ and resumes from every other results
# file, so workers never duplicate a cell and an interrupted script can simply be re-run.
# Do NOT run two experiment scripts at the same time: they share cells (e.g. 'full') and would
# compute them twice.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

# Load .env if present (see .env.template).  Variables already exported in the
# shell take precedence, so a value here never overrides an explicit override.
if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

OUTPUT="${OUTPUT:-results}"
ANSWERS="${ANSWERS:-oracle}"
N_RECORDS="${N_RECORDS:-200}"
API_KEY_ENV="${API_KEY_ENV:-OPENAI_API_KEY}"
JOBS="${JOBS:-2}"

die()  { echo "error: $*" >&2; exit 1; }
note() { echo "[$(basename "${0%.sh}")] $*" >&2; }

# ---------------------------------------------------------------------------
# Pre-flight checks
# ---------------------------------------------------------------------------
check_tools() {
  command -v uv >/dev/null 2>&1 || die "uv is not installed (https://docs.astral.sh/uv/)"
}

check_endpoint_config() {
  [[ -n "${SDG_API_BASE:-}" ]] || die "SDG_API_BASE is not set.
  The endpoint decides where your data is sent, so there is no default.
  Export it, e.g.:  export SDG_API_BASE=https://your-litellm-endpoint"
  [[ "$SDG_API_BASE" == https://* ]] || die "SDG_API_BASE must use https"
}

check_key() {
  [[ -n "${!API_KEY_ENV:-}" ]] || die "no API key: export ${API_KEY_ENV}"
}

check_endpoint_reachable() {
  local code
  code="$(curl -s -o /dev/null -m 15 -w '%{http_code}' "$SDG_API_BASE" || true)"
  [[ "$code" != "000" && -n "$code" ]] || die "endpoint $SDG_API_BASE did not answer within 15 s"
  note "endpoint $SDG_API_BASE answers (HTTP $code)"
}

check_docker() {
  if [[ "${NO_DOCKER:-0}" == "1" ]]; then
    note "NO_DOCKER=1: Docker validation is skipped (the E2 funnel stops at the critic)"
    return 0
  fi
  command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1 \
    || die "no usable Docker daemon: install/start Docker, or set NO_DOCKER=1"
}

check_mimic_allowed() {
  # MIMIC-III is credentialed data; running it means sending it to $SDG_API_BASE.
  [[ "${ALLOW_MIMIC:-0}" == "1" ]] || die "the dataset list includes MIMIC-III (D1/D1-obf).
  Confirm that $SDG_API_BASE is permitted by your PhysioNet data-use agreement,
  then re-run with ALLOW_MIMIC=1"
}

preflight() {
  check_tools
  check_endpoint_config
  check_key
  check_endpoint_reachable
  check_docker
  # An empty DATASETS means "every available dataset", which may include MIMIC-III — resolve it.
  local list="${DATASETS:-}"
  if [[ -z "$list" ]]; then
    list="$(uv run python -c 'from search.experiments.datasets import load_registry; print(",".join(k for k, v in load_registry().items() if v.available))')"
  fi
  if [[ ",$list," == *,D1* ]]; then
    check_mimic_allowed
  fi
  return 0
}

# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------
# Exported so that xargs workers (bash -c children) can use them.
cli() { uv run python -m search.experiments.run "$@"; }
export -f cli
export OUTPUT ANSWERS N_RECORDS API_KEY_ENV NO_DOCKER="${NO_DOCKER:-0}"

# common CLI args shared by every invocation (word list, unquoted on purpose)
common_args() {
  local args=(--output "$OUTPUT" --answers "$ANSWERS" --n-records "$N_RECORDS" --api-base "$SDG_API_BASE" --verbose)
  [[ -n "${SDG_MODEL:-}" ]] && args+=(--model "$SDG_MODEL")
  [[ "$API_KEY_ENV" != "OPENAI_API_KEY" ]] && args+=(--api-key-env "$API_KEY_ENV")
  [[ "${NO_DOCKER:-0}" == "1" ]] && args+=(--no-docker)
  echo "${args[@]}"
}

# Run ONE variant of ONE experiment; used as an xargs worker (see run_experiment).
# Config arrives through the environment: _EXPS, _SEEDS, _LABEL, _DATASETS ("" = every dataset).
run_one_variant() {
  local variant="$1"
  local part="$OUTPUT/results.parts/${_LABEL}-${variant}.jsonl"
  local args
  args="$(common_args)"
  # shellcheck disable=SC2086  # common_args is a word list by construction
  cli run $args \
    -e "$_EXPS" \
    --variants "$variant" \
    --seeds "$_SEEDS" \
    -d "$_DATASETS" \
    --results-file "$part" \
    --resume-from "$OUTPUT/results.jsonl,$OUTPUT/results.parts/*.jsonl" \
    > "$OUTPUT/logs/${_LABEL}-${variant}.log" 2>&1
  local status=$?
  tail -n 2 "$OUTPUT/logs/${_LABEL}-${variant}.log" >&2 || true
  return $status
}
export -f run_one_variant common_args

# run_experiment <label> <experiments> <seeds> <variant...>
#   Runs the experiment's variants, $JOBS at a time, each in its own worker with its own log.
run_experiment() {
  local label="$1" exps="$2" seeds="$3"
  shift 3
  local variants=("$@")
  mkdir -p "$OUTPUT/results.parts" "$OUTPUT/logs"

  export _EXPS="$exps" _SEEDS="$seeds" _LABEL="$label" _DATASETS="${DATASETS:-}"
  note "experiment $label: variants [${variants[*]}] x seeds 0..$((seeds - 1)) x JOBS=$JOBS"

  printf '%s\n' "${variants[@]}" | xargs -P "$JOBS" -n 1 bash -c 'run_one_variant "$0"'
  note "experiment $label: all variants finished (logs in $OUTPUT/logs/, parts in $OUTPUT/results.parts/)"
}

# After any experiment: refresh the combined report from the main file + all worker parts.
refresh_report() {
  cli report --results "$OUTPUT" --out "$OUTPUT/report.md" >/dev/null
  note "report refreshed: $OUTPUT/report.md"
}
