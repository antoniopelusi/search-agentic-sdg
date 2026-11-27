#!/usr/bin/env bash
# Pre-flight: verify tools, endpoint, API key, Docker and dataset availability.  Makes no LLM calls.
#
#   scripts/preflight.sh          # checks only
#   scripts/preflight.sh --grid   # also prints the full cell grid of the default campaign (dry run)
#
# Requires SDG_API_BASE (see scripts/lib/common.sh for all environment variables).

source "$(dirname "$BASH_SOURCE")/lib/common.sh"

preflight
note "uv, endpoint, API key and Docker: ok"

if [[ "${1:-}" == "--grid" ]]; then
  cli run --dry-run --seeds 5 --api-base "${SDG_API_BASE}"
else
  cli run --dry-run --seeds 1 --api-base "${SDG_API_BASE}" | sed -n '1,10p'
fi
