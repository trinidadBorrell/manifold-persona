#!/usr/bin/env bash
# FOR THE OWNER ONLY. An agent must not run this file.
#
# It takes the order position_axis_read from its one paid step to the stop before the read:
#   1. check that the free step passed and that the rules and the order are approved
#   2. step "axis": one Modal CPU run (no GPU): the positive control in the container, then one container for each
#      of OLMo-2 SFT, DPO, Instruct, OLMo-3 SFT, DPO, Instruct, and OLMo-2 base (E3 run_rep; its states file is read
#      from HF at a pinned revision). Each stage must rebuild the stored axis (gate R1) before any reply is written.
#      Then the small output files are copied to experiments/q1_emergence/261127_position_axis_read/runs/.
#   3. the gate of step "axis", then STOP.
# After it stops, the manager agent reads the blind sheets (runs/position_axis_read/<stage>/blind.txt), writes the
# labels, and runs the step "read". The reader is the manager agent, not you.
#
# Before you run it:
#   - approve the rule file: replace "PENDING" in 261127_position_axis_read/approved_hashes.json with your words;
#   - approve the order: .venv/bin/python -I experiments/q1_emergence/261126_inner_loop/loop.py approve \
#       experiments/q1_emergence/261126_inner_loop/orders/position_axis_read.json --words "your words"
#
# It runs in the background and writes a log. Time: about 10 to 20 minutes. Cost: about $0.15, worst case $0.72, cap $1.
#
# Use:   bash experiments/q1_emergence/261126_inner_loop/run_position_axis_read.sh "your own words"
set -euo pipefail
cd "$(dirname "$0")/../../.."
STATE=experiments/q1_emergence/261126_inner_loop/state/position_axis_read
mkdir -p "$STATE"
LOG=$STATE/run_position_axis_read.log
if [ -z "${1:-}" ]; then
  echo "Give your own words for the paid step as the first argument. Nothing was started."; exit 2
fi
if [ -z "${POSITION_AXIS_READ_BG:-}" ]; then
  export POSITION_AXIS_READ_BG=1
  nohup bash "$0" "$@" > "$LOG" 2>&1 &
  echo "Started in the background (pid $!)."
  echo "Log: $LOG"
  exit 0
fi

WORDS="$1"
PY=.venv/bin/python
LOOP=experiments/q1_emergence/261126_inner_loop/loop.py
ORDER=experiments/q1_emergence/261126_inner_loop/orders/position_axis_read.json
X=experiments/q1_emergence/261127_position_axis_read

say() { echo; echo "===== $(TZ=Africa/Johannesburg date '+%H:%M:%S') $*"; }

say "1. checks before the paid step"
$PY -I $LOOP check $ORDER
$PY -I $LOOP status $ORDER
grep -q '"approved": "PENDING"' $X/approved_hashes.json && { echo "THRESHOLDS.md is not approved (PENDING). Stop."; exit 3; }

say "2. step axis: Modal CPU, then the copy of the outputs"
$PY -I $LOOP run $ORDER axis --go "$WORDS"

say "3. gate of step axis (gate R1 for each stage, the control, the checksums)"
$PY -I $LOOP gate $ORDER axis
$PY -I $LOOP status $ORDER
say "STOPPED BEFORE THE READ. The manager agent now reads $X/runs/position_axis_read/<stage>/blind.txt first."
echo "Then it writes $X/runs/position_axis_read/labels/<stage>.json and runs: $PY -I $LOOP run $ORDER read"
