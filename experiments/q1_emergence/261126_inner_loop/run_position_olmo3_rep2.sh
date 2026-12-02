#!/usr/bin/env bash
# FOR THE OWNER ONLY. An agent must not run this file.
#
# OLMo-3 Position, second run (order position_olmo3_rep2; rules ../261127_olmo3_position_rep2/THRESHOLDS.md).
# It runs the paid steps of the order in four phases. Each phase stops before the next owner read.
#
#   phase design  (default)  power design on run 1's data (Modal CPU, under 0.5 USD), fetch     STOP: read power_design.json
#   phase smoke              gate power_design with your read; smoke (3 GPU jobs, about 1 to 1.7 USD), fetch, check
#                                                                                          STOP: read the inputs and smoke replies
#   phase full               gate smoke with your read; full generation (about 14.5 USD, 1 to 2 hours), fetch, check
#                                                                                          STOP: read 20 raw transcripts per stage
#   phase analysis           gate raw_read with your read; HF upload of the generation; length control (about 2 to 5 USD);
#                            HF upload of the length control; power (CPU); measure (CPU); agreement with run 1; rows
# Whole run: about 18 to 28 USD, cap 35 USD (THRESHOLDS.md, owner item 5).
#
# Before phase design: approve the order (loop.py approve) and THRESHOLDS.md (approved_hashes.json), and clear the
# free step. Its gate failed on power on 27/11/2026; the loop refuses every later step until you override it or
# change the design.
#
# Use:   bash experiments/q1_emergence/261126_inner_loop/run_position_olmo3_rep2.sh "your words for the go"
#        bash experiments/q1_emergence/261126_inner_loop/run_position_olmo3_rep2.sh "your words" smoke "your read of the power design"
#        bash experiments/q1_emergence/261126_inner_loop/run_position_olmo3_rep2.sh "your words" full "your read of the smoke"
#        bash experiments/q1_emergence/261126_inner_loop/run_position_olmo3_rep2.sh "your words" analysis "your read of the raw replies"
set -euo pipefail
cd "$(dirname "$0")/../../.."
STATE=experiments/q1_emergence/261126_inner_loop/state/position_olmo3_rep2
mkdir -p "$STATE"
PHASE="${2:-design}"
LOG=$STATE/run_${PHASE}.log
if [ -z "${RUN_REP2_BG:-}" ]; then
  if [ -z "${1:-}" ]; then echo "Give your words for the go as the first argument."; exit 2; fi
  if [ "$PHASE" != "design" ] && [ -z "${3:-}" ]; then echo "Phase $PHASE needs your read words as the third argument."; exit 2; fi
  export RUN_REP2_BG=1
  nohup bash "$0" "$@" > "$LOG" 2>&1 &
  echo "Started phase $PHASE in the background (pid $!)."
  echo "Log: $LOG"
  exit 0
fi

WORDS="$1"
READ="${3:-}"
PY=.venv/bin/python
LOOP=experiments/q1_emergence/261126_inner_loop/loop.py
ORDER=experiments/q1_emergence/261126_inner_loop/orders/position_olmo3_rep2.json
X=experiments/q1_emergence/261127_olmo3_position_rep2

say() { echo; echo "===== $(TZ=Africa/Johannesburg date '+%H:%M:%S') $*"; }
step() {  # step <name> [--go]: run the step, then its gate; stop on a failure
  local name="$1"; shift
  say "step $name"
  $PY -I $LOOP run $ORDER "$name" "$@"
  $PY -I $LOOP gate $ORDER "$name"
}

case "$PHASE" in
  design)
    say "power design on run 1's data (Modal CPU)"
    $PY -I $LOOP run $ORDER power_design --go "$WORDS"
    $PY -I $LOOP status $ORDER
    say "STOPPED. Read $X/fetched/power_design/power_design.json (smallest size at 80% for each design)."
    echo "Then run this script with phase smoke and your read words."
    ;;
  smoke)
    say "gate of power_design with your read"
    $PY -I $LOOP gate $ORDER power_design --owner-read "$READ"
    say "smoke: exact inputs and 40 rows per stage and variant (GPU)"
    $PY -I $LOOP run $ORDER smoke --go "$WORDS"
    $PY -I $LOOP status $ORDER
    say "STOPPED. Read $X/fetched/gen_smoke/inputs/inputs_*.txt and $X/fetched/gen_smoke/*/raw_read.md."
    echo "Then run this script with phase full and your read words."
    ;;
  full)
    say "gate of smoke with your read"
    $PY -I $LOOP gate $ORDER smoke --owner-read "$READ"
    step full_gen --go "$WORDS"
    $PY -I $LOOP status $ORDER
    say "STOPPED BEFORE ANY METRIC. Read $X/fetched/gen_full/{sft,dpo,instruct}_main/raw_read.md (20 per stage)."
    echo "Then run this script with phase analysis and your read words."
    ;;
  analysis)
    say "gate of raw_read with your read"
    $PY -I $LOOP gate $ORDER raw_read --owner-read "$READ"
    step hf_gen --go "$WORDS"
    step length --go "$WORDS"
    step hf_length --go "$WORDS"
    step power --go "$WORDS"
    step measure --go "$WORDS"
    step read
    $PY -I $LOOP rows $ORDER
    $PY -I $LOOP status $ORDER
    say "DONE. Rows: $STATE/rows.jsonl; agreement with run 1: $X/results/agreement.json"
    ;;
  *)
    echo "phase must be design, smoke, full or analysis"; exit 2
    ;;
esac
