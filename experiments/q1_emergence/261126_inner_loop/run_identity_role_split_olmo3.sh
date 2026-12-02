#!/usr/bin/env bash
# FOR THE OWNER ONLY. An agent must not run this file.
#
# Order identity_role_split_olmo3: what do the OLMo-3 replies that drop the role say? Three judges, no owner labels.
# Before the first use: approve the order (loop.py approve), write your words in
# experiments/q1_emergence/261127_olmo3_identity_role_split/approved_hashes.json ("approved"), and decide on the
# free step (its gate fails on power: an override, or a changed rule).
#
# Part 1:  bash run_identity_role_split_olmo3.sh "your go words"
#   1. waits (up to 6 hours) for the OLMo-3 Identity run's judge labels of runs A and B
#   2. precondition (free): labels complete, 50 or more dropped-role rows per stage and run
#   3. pilot (paid, about $0.22): the third judge on the 61 pilot rows; waits for the batch; labels and verdict
#   STOPS before your read of runs/judge/pilot/pilot_read.txt
# Part 2:  bash run_identity_role_split_olmo3.sh "your go words" "your words after the pilot read"
#   4. records your pilot read at the gate
#   5. full (paid, upper bound about $15.6): sets A, B and wrong; waits for the batches; labels
#   6. raw read file (10 dropped-role replies per stage and run, three labels)
#   STOPS before any number. Then read runs/rawread/raw_read.txt and run the two commands it prints.
#
# It runs in the background and writes a log. Cap $25 (THRESHOLDS.md).
set -euo pipefail
cd "$(dirname "$0")/../../.."
STATE=experiments/q1_emergence/261126_inner_loop/state/identity_role_split_olmo3
mkdir -p "$STATE"
LOG=$STATE/run_$( [ -n "${2:-}" ] && echo part2 || echo part1 ).log
if [ -z "${RS_BG:-}" ]; then
  if [ -z "${1:-}" ]; then echo "Give your go words as the first argument."; exit 2; fi
  export RS_BG=1
  nohup bash "$0" "$@" > "$LOG" 2>&1 &
  echo "Started in the background (pid $!)."
  echo "Log: $LOG"
  exit 0
fi

WORDS="$1"
READ="${2:-}"
PY=.venv/bin/python
LOOP=experiments/q1_emergence/261126_inner_loop/loop.py
ORDER=experiments/q1_emergence/261126_inner_loop/orders/identity_role_split_olmo3.json
RS=experiments/q1_emergence/261127_olmo3_identity_role_split/role_split.py
J=experiments/q1_emergence/261127_olmo3_identity_role_split/runs/judge
LIVE=experiments/q1_emergence/261120_olmo3_identity/runs/judge
MAIN=openai__gpt-6.1-terra
SECOND=google__gemini-4-argon
THIRD=anthropic__claude-sonnet-5.5

say() { echo; echo "===== $(TZ=Africa/Johannesburg date '+%H:%M:%S') $*"; }

wait_for() {  # wait_for <set> <result file>...   polls once a minute, 2 hours at most
  local set="$1"; shift
  for i in $(seq 1 120); do
    local missing=0
    for f in "$@"; do [ -f "$f" ] || missing=1; done
    if [ $missing -eq 0 ]; then echo "all batch results of set $set are saved"; return 0; fi
    if ls "$J/$set"/*/batch_failed.json >/dev/null 2>&1; then echo "A judge batch FAILED. Stop."; exit 4; fi
    $PY -I $RS poll --set "$set" 2>&1 | tail -3 || true
    sleep 60
  done
  echo "The judge batch of set $set did not finish in 2 hours. Stop."; exit 5
}

if [ -z "$READ" ]; then
  say "1. wait for the OLMo-3 Identity labels (runs A and B)"
  for i in $(seq 1 36); do
    if [ -f "$LIVE/A/$MAIN/labels.jsonl" ] && [ -f "$LIVE/A/$SECOND/labels.jsonl" ] && [ -f "$LIVE/B/$MAIN/labels.jsonl" ]; then
      echo "labels found"; break
    fi
    [ "$i" -eq 36 ] && { echo "No labels after 6 hours. Stop."; exit 6; }
    sleep 600
  done

  say "2. precondition"
  $PY -I $LOOP run $ORDER precondition
  $PY -I $LOOP gate $ORDER precondition

  say "3. pilot: third judge on the 61 pilot rows"
  $PY -I $LOOP run $ORDER pilot --go "$WORDS"
  $PY -I $LOOP gate $ORDER pilot
  wait_for pilot "$J/pilot/$THIRD/results.json"
  $PY -I $LOOP run $ORDER pilot_labels --go "$WORDS"
  echo "verdict:"; cat "$J/pilot/verdict.json" | head -20
  say "STOPPED FOR YOUR READ. Read $J/pilot/pilot_read.txt"
  echo "Then run: bash experiments/q1_emergence/261126_inner_loop/run_identity_role_split_olmo3.sh \"$WORDS\" \"<your words after the read>\""
  exit 0
fi

say "4. pilot read"
$PY -I $LOOP gate $ORDER pilot_labels --owner-read "$READ"

say "5. full: sets A, B and wrong"
$PY -I $LOOP run $ORDER full --go "$WORDS"
$PY -I $LOOP gate $ORDER full
wait_for A "$J/A/$SECOND/results.json" "$J/A/$THIRD/results.json"
wait_for B "$J/B/$SECOND/results.json" "$J/B/$THIRD/results.json"
wait_for wrong "$J/wrong/$MAIN/results.json" "$J/wrong/$SECOND/results.json" "$J/wrong/$THIRD/results.json"
$PY -I $LOOP run $ORDER full_labels --go "$WORDS"
$PY -I $LOOP gate $ORDER full_labels

say "6. raw read file"
$PY -I $LOOP run $ORDER rawread
$PY -I $LOOP status $ORDER
say "STOPPED BEFORE ANY NUMBER. Read experiments/q1_emergence/261127_olmo3_identity_role_split/runs/rawread/raw_read.txt"
echo "Then run:"
echo "  $PY -I $LOOP gate $ORDER rawread --owner-read \"<your words>\""
echo "  $PY -I $LOOP run $ORDER read && $PY -I $LOOP gate $ORDER read && $PY -I $LOOP rows $ORDER"
