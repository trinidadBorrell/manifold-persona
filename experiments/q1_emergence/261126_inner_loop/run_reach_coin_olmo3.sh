#!/usr/bin/env bash
# FOR THE OWNER ONLY. An agent must not run this file.
#
# Order reach_coin_olmo3: Reach on OLMo-3 7B with the coin flip and with controls that work.
# Before the first use: approve THRESHOLDS.md (write your words into "approved" of
# experiments/q1_emergence/261127_olmo3_reach_coin/approved_hashes.json) and approve the order
# (loop.py approve orders/reach_coin_olmo3.json --words "..."). The free step must have a passed gate or your override.
#
# It runs in three phases. Each phase stops before your next read.
#   smoke (default)  GPU, 4 containers, about 8 to 32 GPU minutes ($0.46 to $1.82), hard stop 80 minutes ($4.56).
#                    Then it STOPS. Read state/reach_coin_olmo3/smoke_replies.txt and
#                    experiments/q1_emergence/261127_olmo3_reach_coin/runs/inputs_smoke.txt, then pass the smoke gate:
#                    loop.py gate orders/reach_coin_olmo3.json smoke --owner-read "<your words>"
#   full             GPU, 4 containers, about 8 to 40 GPU minutes ($0.46 to $2.28), hard stop 120 minutes ($6.84).
#                    Only the probe frames that passed the smoke precondition run. Then it STOPS. Read
#                    state/reach_coin_olmo3/full_replies.txt before any number, then pass the full gate:
#                    loop.py gate orders/reach_coin_olmo3.json full --owner-read "<your words>"
#   read             CPU, no cost: coin reading, probe precondition, probe reading, base precondition, base reading.
#                    A failed precondition stops it there (exit code 3), as the rules say.
#
# Use:   bash experiments/q1_emergence/261126_inner_loop/run_reach_coin_olmo3.sh "your own words"            # smoke
#        bash experiments/q1_emergence/261126_inner_loop/run_reach_coin_olmo3.sh "your own words" full
#        bash experiments/q1_emergence/261126_inner_loop/run_reach_coin_olmo3.sh "your own words" read
# It runs in the background and writes a log in state/reach_coin_olmo3/.
set -euo pipefail
cd "$(dirname "$0")/../../.."
STATE=experiments/q1_emergence/261126_inner_loop/state/reach_coin_olmo3
mkdir -p "$STATE"
WORDS="${1:-}"
PHASE="${2:-smoke}"
if [ -z "$WORDS" ]; then echo "Give your own words as the first argument."; exit 2; fi
case "$PHASE" in smoke|full|read) ;; *) echo "phase must be smoke, full or read"; exit 2;; esac
LOG=$STATE/run_$PHASE.log
if [ -z "${RUN_REACH_COIN_BG:-}" ]; then
  export RUN_REACH_COIN_BG=1
  nohup bash "$0" "$@" > "$LOG" 2>&1 &
  echo "Started in the background (pid $!)."
  echo "Log: $LOG"
  exit 0
fi

PY=.venv/bin/python
LOOP=experiments/q1_emergence/261126_inner_loop/loop.py
ORDER=experiments/q1_emergence/261126_inner_loop/orders/reach_coin_olmo3.json
T=experiments/q1_emergence/261127_olmo3_reach_coin

say() { echo; echo "===== $(TZ=Africa/Johannesburg date '+%H:%M:%S') $*"; }

say "check: pinned files, approval, the free gate"
$PY -I $LOOP check $ORDER
$PY -I $LOOP status $ORDER

if [ "$PHASE" = "smoke" ]; then
  say "smoke: GPU, four stages, all modes, all frames, all 40 controls"
  $PY -I $LOOP run $ORDER smoke --go "$WORDS"
  $PY -I $LOOP gate $ORDER smoke || true   # fails until your read: this records the automatic checks
  say "STOPPED BEFORE YOUR READ."
  echo "Read: $STATE/smoke_replies.txt and $T/runs/inputs_smoke.txt"
  echo "Precondition at smoke (which probe frames the full step will run):"
  $PY -I -c "import json; r=json.load(open('$STATE/smoke.json')); print({k: v for k, v in r['precondition'].items() if k.endswith('_pass_all')})"
  echo "Then: $PY -I $LOOP gate $ORDER smoke --owner-read \"<your words>\""
  exit 0
fi

if [ "$PHASE" = "full" ]; then
  say "full: GPU, four stages; only the probe frames that passed at smoke"
  $PY -I $LOOP run $ORDER full --go "$WORDS"
  $PY -I $LOOP gate $ORDER full || true    # fails until your read
  say "STOPPED BEFORE YOUR READ. No number is computed before it."
  echo "Read: $STATE/full_replies.txt"
  echo "Then: $PY -I $LOOP gate $ORDER full --owner-read \"<your words>\""
  exit 0
fi

say "read: coin"
$PY -I $LOOP run $ORDER coin_read
$PY -I $LOOP gate $ORDER coin_read
say "read: probe precondition (native frame, full data)"
$PY -I $LOOP run $ORDER probe_gate
$PY -I $LOOP gate $ORDER probe_gate
say "read: probe and link"
$PY -I $LOOP run $ORDER probe_read
$PY -I $LOOP gate $ORDER probe_read
say "read: base precondition (interview frame, all four stages). If it fails, the base comparison stops here."
$PY -I $LOOP run $ORDER base_gate
$PY -I $LOOP gate $ORDER base_gate
say "read: base comparison"
$PY -I $LOOP run $ORDER base_read
$PY -I $LOOP gate $ORDER base_read
$PY -I $LOOP rows $ORDER
$PY -I $LOOP status $ORDER
