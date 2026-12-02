#!/usr/bin/env bash
# FOR THE OWNER ONLY. An agent must not run this file.
#
# Order position_in_role_olmo2 (folder ../261127_position_in_role, rules ../261113_own_reply_judge/THRESHOLDS.md v1.0).
# It runs, in the background, with a log:
#   1. fetch: the SFT and DPO reply rows from the Modal volume; the stored s0 answers (HF 9597f484) and the
#      pod A Terra labels (HF a74610f8) into /Users/brendon/persona-manifolds/judge_validation_261029/   free
#   2. recheck: J1 to J3 again from the stored answers, and the step-2 read page                       free
#      The gate needs the words of the person who read the page (second argument).
#   3. three-judge sample, 200 replies (report only): prep, smoke, submit, wait, labels               paid, about $1.2
#   4. J1 gate. J1 fails at DPO as recorded on 13/11. The script STOPS here unless you overrode j1:
#        .venv/bin/python -I experiments/q1_emergence/261126_inner_loop/loop.py override \
#          experiments/q1_emergence/261126_inner_loop/orders/position_in_role_olmo2.json j1 --words "..." --reason "..."
#      An override makes every row exploratory. Then run this script again; finished steps are skipped.
#   5. full judge, 40,000 SFT and DPO role replies: prep, smoke, submit, wait, retry                   paid, about $34
#   6. the label read page (10 judge answers per stage) and STOP before any number.
# Cost of this script: about $35.4. Cap of the order: $43. After it stops: read the page, then
#   loop.py gate ... label_read --owner-read "<who read it>", then rates, inrole_smoke, inrole, read (see NOTE.md).
#
# Use:   bash experiments/q1_emergence/261126_inner_loop/run_position_in_role_olmo2.sh "<owner words>" "<who read the step-2 page>"
set -euo pipefail
cd "$(dirname "$0")/../../.."
ID=position_in_role_olmo2
STATE=experiments/q1_emergence/261126_inner_loop/state/$ID
mkdir -p "$STATE"
LOG=$STATE/run.log
if [ -z "${RUN_BG:-}" ]; then
  if [ -z "${1:-}" ] || [ -z "${2:-}" ]; then
    echo "Give two arguments: your words for the paid steps, and who read the step-2 read page (an agent or you)."; exit 2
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
    for j in "$@"; do [ -f "$OUT/ownjudge_${set}_judges/$j/results.json" ] || missing=1; done
    if [ $missing -eq 0 ]; then echo "all $set batch results are saved"; return 0; fi
    if ls "$OUT"/ownjudge_${set}_judges/*/batch_failed.json >/dev/null 2>&1; then echo "A $set batch FAILED. Stop."; exit 4; fi
    $PY -I $W judge --model olmo2 --set "$set" --action poll 2>&1 | tail -4 || true
    sleep 60
  done
  echo "The $set batches did not finish in 3 hours. Stop."; exit 5
}

say "1. fetch";                     step fetch
say "2. recheck and the step-2 read page"; step recheck --owner-read "$READ_WORDS"
say "3. three-judge sample (report only)"
if ! cleared agree_submit; then step agree_submit --go; fi
wait_for agree openai__gpt-6.1-terra google__gemini-4-argon anthropic__claude-sonnet-5.5
step agree_done --go
say "4. J1"
if ! cleared j1; then
  $PY -I $LOOP gate $ORDER j1 || true
  if ! cleared j1; then
    $PY -I $LOOP status $ORDER
    say "STOPPED at J1: DPO fails (0.846 < 0.85). Override j1 with your words to go on (every row becomes exploratory)."
    exit 3
  fi
fi
say "5. full judge"
step full_submit --go
wait_for pop_sft openai__gpt-6.1-terra
wait_for pop_dpo openai__gpt-6.1-terra
step full_done --go
say "6. label read page"
$PY -I $LOOP run $ORDER label_read
$PY -I $LOOP status $ORDER
say "STOPPED BEFORE ANY NUMBER. Read $OUT/ownjudge_full_judge_read_261127.md, then gate label_read with the reader's words."
