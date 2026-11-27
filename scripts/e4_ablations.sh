#!/usr/bin/env bash
# E4 — ablations and the value of knowledge (paper Table tab:e4 and Fig. fig:budget).
#
# Each Explorer/Creator stage disabled one at a time, plus the question-budget sweep
# (k = 0, 1, 2, 3, 5 kept questions, which forces always_ask=True in the Explorer).
#
#   scripts/e4_ablations.sh
#
# Variants are paired with 'full' on matching seeds; 'full' itself may already be done
# by E2/E3 and is then skipped.
#
# Variants: no_semantic, no_enrichment, no_auto_answer, no_rephrase, no_human, no_questions,
#           no_knowledge, q0, q1, q2, q3, q5  (+ full).

source "$(dirname "$BASH_SOURCE")/lib/common.sh"

SEEDS="${SEEDS:-5}"

preflight

run_experiment "e4" "E4" "$SEEDS" \
  full \
  no_semantic \
  no_enrichment \
  no_auto_answer \
  no_rephrase \
  no_human \
  no_questions \
  no_knowledge \
  q0 \
  q1 \
  q2 \
  q3 \
  q5

refresh_report
