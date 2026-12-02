#!/usr/bin/env bash
# FOR THE OWNER ONLY. An agent must not run this file.
#
# OLMo-3 Self with the base cells (order orders/self_base_olmo3.json, rules ../261127_olmo3_self_base/THRESHOLDS.md).
# Before the first use: approve THRESHOLDS.md (approved_hashes.json "approved" = your words) and the order
# (loop.py approve ... --words "..."). The free step must have a passed gate or your override.
#
# Phase "smoke" (the default): from the first paid step to the stop before your read of the smoke.
#   1. smoke: base and SFT write 8 interview replies per set; base reads 8 rows of each of its 66 cells,
#      SFT of its 4; C2; the exact inputs are dumped                                    GPU, about 13 min, $0.76
#   2. fetch the smoke folder and write smoke_replies.txt, then STOP
#   Read state/self_base_olmo3/smoke_replies.txt (every reply, 2 inputs per cell type), then run
#     .venv/bin/python -I experiments/q1_emergence/261126_inner_loop/loop.py gate \
#         experiments/q1_emergence/261126_inner_loop/orders/self_base_olmo3.json smoke --owner-read "<your words>"
#
# Phase "full": after the smoke gate passed, from the full step to the stop before your read of the full replies.
#   3. full: 400 interview replies per writer; base reads 66 cells of 200 rows, SFT 4      GPU, about 23 min, $1.33
#   4. fetch the full folder and write full_replies.txt (10 replies per writer and set), then STOP
#   Read state/self_base_olmo3/full_replies.txt, then run loop.py gate ... full --owner-read "<your words>",
#   then loop.py run ... read and loop.py gate ... read. No number is computed before your read.
#
# Total cost: about $2.10, cap $5 (launcher cost guard). No judge, no paid API call, no HF upload.
# It runs in the background and writes a log.
#
# Use:   bash experiments/q1_emergence/261126_inner_loop/run_self_base_olmo3.sh "your own words" [smoke|full]
set -euo pipefail
cd "$(dirname "$0")/../../.."
STATE=experiments/q1_emergence/261126_inner_loop/state/self_base_olmo3
PHASE="${2:-smoke}"
mkdir -p "$STATE"
LOG=$STATE/run_${PHASE}.log
if [ -z "${1:-}" ]; then
  echo "Give your own words for this paid step as the first argument."; exit 2
fi
if [ "$PHASE" != "smoke" ] && [ "$PHASE" != "full" ]; then
  echo "The phase is smoke or full."; exit 2
fi
if [ -z "${RUN_SELF_BASE_BG:-}" ]; then
  export RUN_SELF_BASE_BG=1
  nohup bash "$0" "$@" > "$LOG" 2>&1 &
  echo "Started in the background (pid $!)."
  echo "Log: $LOG"
  exit 0
fi

WORDS="$1"
PY=.venv/bin/python
LOOP=experiments/q1_emergence/261126_inner_loop/loop.py
ORDER=experiments/q1_emergence/261126_inner_loop/orders/self_base_olmo3.json

say() { echo; echo "===== $(TZ=Africa/Johannesburg date '+%H:%M:%S') $*"; }

$PY -I $LOOP check $ORDER
$PY -I $LOOP status $ORDER

if [ "$PHASE" = "smoke" ]; then
  say "1. smoke (GPU): generation, reads, C2, input dump; 2. fetch and smoke_replies.txt"
  $PY -I $LOOP run $ORDER smoke --go "$WORDS"
  $PY -I $LOOP status $ORDER
  say "STOPPED BEFORE YOUR READ. Read $STATE/smoke_replies.txt and $STATE/smoke.json"
  echo "Then: $PY -I $LOOP gate $ORDER smoke --owner-read \"<your words>\""
else
  say "3. full (GPU): generation and reads, detached; 4. fetch and full_replies.txt"
  $PY -I $LOOP run $ORDER full --go "$WORDS"
  $PY -I $LOOP status $ORDER
  say "STOPPED BEFORE YOUR READ. Read $STATE/full_replies.txt and $STATE/full.json"
  echo "Then: $PY -I $LOOP gate $ORDER full --owner-read \"<your words>\""
  echo "Then: $PY -I $LOOP run $ORDER read && $PY -I $LOOP gate $ORDER read && $PY -I $LOOP rows $ORDER"
fi
