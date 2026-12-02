#!/usr/bin/env bash
# FOR THE OWNER ONLY. An agent must not run this file.
#
# It takes the OLMo-3 Identity experiment from the pilot judge to the raw read, as it was run for OLMo-2:
#   1. pilot judge: prepare and submit the pilot rows (281 rows, two judges)           paid, under $1
#   2. wait for the pilot batch, make the labels and the cost verdict (check G2)       stops if over the $70 cap
#   3. full generation, run A then run B (13,150 rows each, 4 GPU jobs each)           GPU, about $8 to $10
#   4. full judge: prepare and submit runs A and B                                     paid, about $35
#   5. wait for the batches, make the labels
#   6. write the raw read file (10 replies for each cell) and STOP
# After it stops, read the raw read file, then run owner_read.sh. No number is computed before your read (check G3).
#
# It runs in the background and writes a log. Total time: about 1.5 to 2 hours. Total cost: about $45, cap $70.
#
# Use:   bash experiments/q1_emergence/261126_inner_loop/owner_full.sh
#        bash experiments/q1_emergence/261126_inner_loop/owner_full.sh "your own words"
set -euo pipefail
cd "$(dirname "$0")/../../.."
STATE=experiments/q1_emergence/261126_inner_loop/state/identity_olmo3
LOG=$STATE/owner_full.log
if [ -z "${OWNER_FULL_BG:-}" ]; then
  export OWNER_FULL_BG=1
  nohup bash "$0" "$@" > "$LOG" 2>&1 &
  echo "Started in the background (pid $!)."
  echo "Log: $LOG"
  exit 0
fi

WORDS="${1:-Run the full experiment as it was run for OLMo-2}"
PY=.venv/bin/python
LOOP=experiments/q1_emergence/261126_inner_loop/loop.py
ORDER=experiments/q1_emergence/261126_inner_loop/orders/identity_olmo3.json
W=experiments/q1_emergence/261120_olmo3_identity/olmo3_identity.py
J=experiments/q1_emergence/261120_olmo3_identity/runs/judge
MAIN=openai__gpt-6.1-terra
SECOND=google__gemini-4-argon

say() { echo; echo "===== $(TZ=Africa/Johannesburg date '+%H:%M:%S') $*"; }

wait_for() {  # wait_for <judge poll argument> <result file>...   polls once a minute, 2 hours at most
  local arg="$1"; shift
  for i in $(seq 1 120); do
    local missing=0
    for f in "$@"; do [ -f "$f" ] || missing=1; done
    if [ $missing -eq 0 ]; then echo "all batch results are saved"; return 0; fi
    if ls "$J"/*/*/batch_failed.json >/dev/null 2>&1; then echo "A judge batch FAILED. Stop."; ls "$J"/*/*/batch_failed.json; exit 4; fi
    # shellcheck disable=SC2086
    $PY -I $W judge poll $arg 2>&1 | tail -3 || true
    sleep 60
  done
  echo "The judge batch did not finish in 2 hours. Stop."; exit 5
}

say "1. pilot judge: prepare and submit"
$PY -I $LOOP run $ORDER pilot_judge --go "$WORDS"
$PY -I $LOOP gate $ORDER pilot_judge

say "2. wait for the pilot batch, then labels and the cost verdict (G2)"
wait_for "--pilot" "$J/pilot/$MAIN/results.json" "$J/pilot/$SECOND/results.json"
$PY -I $LOOP run $ORDER pilot_verdict --go "$WORDS"
echo "verdict:"; cat "$J/pilot/verdict.json"; echo
$PY -I $LOOP gate $ORDER pilot_verdict --owner-read "G2: go on only if the projected cost is under the cap. $WORDS"

say "3. full generation, runs A and B"
$PY -I $LOOP run $ORDER full_gen --go "$WORDS"
$PY -I $LOOP gate $ORDER full_gen

say "4. full judge: prepare and submit runs A and B"
$PY -I $LOOP run $ORDER full_judge --go "$WORDS"
$PY -I $LOOP gate $ORDER full_judge

say "5. wait for the judge batches, then labels"
wait_for "--run A" "$J/A/$MAIN/results.json" "$J/A/$SECOND/results.json"
wait_for "--run B" "$J/B/$MAIN/results.json"
$PY -I $LOOP run $ORDER judge_done --go "$WORDS"
$PY -I $LOOP gate $ORDER judge_done

say "6. raw read file (G3)"
$PY -I $LOOP run $ORDER g3
$PY -I $LOOP status $ORDER
say "STOPPED BEFORE ANY NUMBER. Read experiments/q1_emergence/261120_olmo3_identity/runs/g3/raw_read.txt"
echo "Then run: bash experiments/q1_emergence/261126_inner_loop/owner_read.sh"
