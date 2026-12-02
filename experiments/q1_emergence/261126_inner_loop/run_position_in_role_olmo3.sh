#!/usr/bin/env bash
# FOR THE OWNER ONLY. An agent must not run this file.
#
# Order position_in_role_olmo3 (folder ../261127_position_in_role; rules: the OLMo-2 v1.0 of ../261113_own_reply_judge,
# applied to OLMo-3, with gate A1 in place of J1; DRAFT until you approve ../261127_position_in_role/THRESHOLDS.md).
# It runs, in the background, with a log:
#   1. fetch: the SFT, DPO and Instruct reply rows from the Modal volume                               free
#   2. three-judge sample (300 replies) and the wrong-role control (300 items, Terra): build, prep,
#      smoke, submit, wait, retry; gate A1, J2, J3 and the read page of 10 answers per stage              paid, about $2.3
#      The gate needs the words of the person who read the page (second argument).
#      If A1, J2 or J3 fails, the script STOPS: nothing more is paid.
#   3. full judge, 59,996 role replies of the three stages: prep, smoke, submit, wait, retry            paid, about $56.5
#   4. the label read page (10 judge answers per stage) and STOP before any number.
# Cost of this script: about $58.8. Cap of the order: $70. After it stops: read the page, then
#   loop.py gate ... label_read --owner-read "<who read it>", then rates, inrole_smoke, inrole, read (see NOTE.md).
#
# Use:   bash experiments/q1_emergence/261126_inner_loop/run_position_in_role_olmo3.sh "<owner words>" "<who read the A1 page>"
set -euo pipefail
cd "$(dirname "$0")/../../.."
ID=position_in_role_olmo3
STATE=experiments/q1_emergence/261126_inner_loop/state/$ID
mkdir -p "$STATE"
LOG=$STATE/run.log
if [ -z "${RUN_BG:-}" ]; then
  if [ -z "${1:-}" ] || [ -z "${2:-}" ]; then
    echo "Give two arguments: your words for the paid steps, and who read the three-judge read page."; exit 2
  fi
  export RUN_BG=1
  nohup bash "$0" "$@" > "$LOG" 2>&1 &
  echo "Started in the background (pid $!). Log: $LOG"
  exit 0
fi

WORDS="$1"
READ_WORDS="$2"
PY=.venv/bin/python
LOOP=experiments/q1_emergence/261126_inner_loop/loop.py
ORDER=experiments/q1_emergence/261126_inner_loop/orders/$ID.json
W=experiments/q1_emergence/261127_position_in_role/in_role.py
OUT=/Users/brendon/persona-manifolds/judge_validation_261029

say() { echo; echo "===== $(TZ=Africa/Johannesburg date '+%H:%M:%S') $*"; }
cleared() { [ -f "$STATE/$1.override.json" ] || { [ -f "$STATE/$1.gate.json" ] && grep -q '"passed": true' "$STATE/$1.gate.json"; }; }

step() {  # step <name> [--go] [--owner-read words]
  local name="$1"; shift
  if cleared "$name"; then echo "$name: already cleared, skipped"; return 0; fi
  if [ "${1:-}" = "--go" ]; then shift; $PY -I $LOOP run $ORDER "$name" --go "$WORDS"; else $PY -I $LOOP run $ORDER "$name"; fi
  if [ "${1:-}" = "--owner-read" ]; then $PY -I $LOOP gate $ORDER "$name" --owner-read "$2"; else $PY -I $LOOP gate $ORDER "$name"; fi
}

wait_for() {  # wait_for <set> <judge slug>...   polls once a minute, 3 hours at most
  local set="$1"; shift
  for i in $(seq 1 180); do
    local missing=0
    for j in "$@"; do [ -f "$OUT/olmo3judge_${set}_judges/$j/results.json" ] || missing=1; done
    if [ $missing -eq 0 ]; then echo "all $set batch results are saved"; return 0; fi
    if ls "$OUT"/olmo3judge_${set}_judges/*/batch_failed.json >/dev/null 2>&1; then echo "A $set batch FAILED. Stop."; exit 4; fi
    $PY -I $W judge --model olmo3 --set "$set" --action poll 2>&1 | tail -4 || true
    sleep 60
  done
  echo "The $set batches did not finish in 3 hours. Stop."; exit 5
}

say "1. fetch";  step fetch
say "2. three-judge sample and wrong-role control"
if ! cleared agree_submit; then step agree_submit --go; fi
wait_for agree openai__gpt-6.1-terra google__gemini-4-argon anthropic__claude-sonnet-5.5
wait_for wrong openai__gpt-6.1-terra
if ! cleared agree_done; then
  $PY -I $LOOP run $ORDER agree_done --go "$WORDS"
  if ! $PY -I $LOOP gate $ORDER agree_done --owner-read "$READ_WORDS"; then
    $PY -I $LOOP status $ORDER
    say "STOPPED at gate A1/J2/J3. See $STATE/agree.json. Nothing more is paid."
    exit 3
  fi
fi
say "3. full judge"
step full_submit --go
for s in pop_sft pop_dpo pop_instruct; do wait_for "$s" openai__gpt-6.1-terra; done
step full_done --go
say "4. label read page"
$PY -I $LOOP run $ORDER label_read
$PY -I $LOOP status $ORDER
say "STOPPED BEFORE ANY NUMBER. Read $OUT/olmo3judge_full_judge_read_261127.md, then gate label_read with the reader's words."
