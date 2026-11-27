#!/usr/bin/env bash
# E2 — construction reliability (paper Table tab:e2).
#
# The construction funnel (plan parsed -> files emitted -> critic PASS -> Docker import ->
# /health -> /generate -> valid records) for the full system and its repair-loop ablations.
#
#   scripts/e2_construction.sh
#
# Seeds: 10 by default (the paper's protocol; override with SEEDS=...).
# Docker is required for the full funnel — start the daemon or set NO_DOCKER=1 (the funnel
# then stops at the critic stage).
#
# Variants: single_pass, critic_only, docker_only, full, retries_0/1/3.

source "$(dirname "$BASH_SOURCE")/lib/common.sh"

SEEDS="${SEEDS:-10}"

preflight

run_experiment "e2" "E2" "$SEEDS" \
  single_pass \
  critic_only \
  docker_only \
  full \
  retries_0 \
  retries_1 \
  retries_3

refresh_report
