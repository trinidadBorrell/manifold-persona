#!/usr/bin/env bash
# FOR THE OWNER ONLY. An agent must not run this file.
#
# The OLMo-3 cross-role test (order cross_role_olmo3), as it ran on OLMo-2 (261114_cross_role).
#
# Part 1:  bash experiments/q1_emergence/261126_inner_loop/run_cross_role_olmo3.sh "your words"
#   1. records your approval of experiments/q1_emergence/261127_olmo3_cross_role/THRESHOLDS.md (the launcher
#      refuses while approved_hashes.json says PENDING), and your approval of the order
#   2. checks that the free step's gate passed (power, positive control, G1 reference)
#   3. smoke: 6 GPU jobs for each variant (native, bare), 4 questions per set     GPU, about 19 GPU minutes, about $1.30
#   4. copies the smoke cells here and writes the gate numbers and the text for your read, then STOPS
#   After it stops, read state/cross_role_olmo3/smoke_native_inputs.txt and smoke_bare_inputs.txt (the exact model
#   inputs and the raw replies of the 14 personas). No full run starts before your read.
#
# Part 2:  bash experiments/q1_emergence/261126_inner_loop/run_cross_role_olmo3.sh "your words" "your words on the read"
#   5. records your read at the smoke gate (the gate also checks G1 and the precondition)
#   6. full: 6 GPU jobs for each variant, 40 questions per set                    GPU, about 90 GPU minutes, about $6.30
#   7. copies the cells here and checks them (G0, G1, completeness)
#   8. the analyses (CPU): power first, then the readings, the surprise readings and the controls; then the rows
#
# Total: about 109 GPU minutes, about $7.60 (estimate), cap $15. It runs in the background and writes a log.
set -euo pipefail
cd "$(dirname "$0")/../../.."
STATE=experiments/q1_emergence/261126_inner_loop/state/cross_role_olmo3
mkdir -p "$STATE"
LOG=$STATE/run_cross_role_olmo3.log
if [ -z "${1:-}" ]; then
  echo "Give your own words as the first argument. Nothing was started."; exit 2
fi
if [ -z "${RUN_CR3_BG:-}" ]; then
  export RUN_CR3_BG=1
  nohup bash "$0" "$@" >> "$LOG" 2>&1 &
  echo "Started in the background (pid $!)."
  echo "Log: $LOG"
  exit 0
fi

WORDS="$1"
READ_WORDS="${2:-}"
NOW=$(TZ=Africa/Johannesburg date '+%d/%m/%Y %H:%M SAST')
PY=.venv/bin/python
LOOP=experiments/q1_emergence/261126_inner_loop/loop.py
ORDER=experiments/q1_emergence/261126_inner_loop/orders/cross_role_olmo3.json
THIS=experiments/q1_emergence/261127_olmo3_cross_role

say() { echo; echo "===== $(TZ=Africa/Johannesburg date '+%H:%M:%S') $*"; }

if [ -z "$READ_WORDS" ]; then
  say "1. approval of $THIS/THRESHOLDS.md and of the order, with the words: $WORDS"
  $PY -I - "$NOW" "$WORDS" "$THIS/approved_hashes.json" <<'EOF'
import json, sys
p = sys.argv[3]
d = json.load(open(p))
if d["approved"].startswith("PENDING"):
    d["approved"] = f'{sys.argv[1]}, the owner ran run_cross_role_olmo3.sh with the words: "{sys.argv[2]}"'
    open(p, "w").write(json.dumps(d, indent=1) + "\n")
print("   approved field:", d["approved"])
EOF
  if $PY -I -c "import json,sys; sys.exit(0 if json.load(open('$ORDER'))['approval']['words'].startswith('PENDING') else 1)"; then
    $PY -I $LOOP approve $ORDER --words "$WORDS"
  fi

  say "2. the free step's gate"
  if [ ! -f "$STATE/free.gate.json" ]; then
    $PY -I $LOOP run $ORDER free
    $PY -I $LOOP gate $ORDER free
  fi
  $PY -I -c "import json,sys; g=json.load(open('$STATE/free.gate.json')); sys.exit(0 if g['passed'] else 3)" \
    || { echo "The free gate did not pass. Stop."; exit 3; }

  say "3. and 4. smoke: native and bare, 6 jobs each; then the gate numbers and the text for your read"
  $PY -I $LOOP run $ORDER smoke --go "$WORDS"
  $PY -I $LOOP status $ORDER
  say "STOPPED BEFORE THE FULL RUN. Read $STATE/smoke_native_inputs.txt and $STATE/smoke_bare_inputs.txt"
  echo "Gate numbers: $STATE/smoke_native.json and $STATE/smoke_bare.json (n_cells, all_g1_passed, min_c_stage, min_c_base)"
  echo "Then run: bash experiments/q1_emergence/261126_inner_loop/run_cross_role_olmo3.sh \"$WORDS\" \"<your words on the read>\""
  exit 0
fi

say "5. smoke gate, with your read: $READ_WORDS"
$PY -I $LOOP gate $ORDER smoke --owner-read "$READ_WORDS"

say "6. and 7. full: native and bare, 6 jobs each (detached on Modal; a rerun keeps finished jobs)"
$PY -I $LOOP run $ORDER full --go "$WORDS"
$PY -I $LOOP gate $ORDER full

say "8. analyses: power first, then readings, surprise and controls"
$PY -I $LOOP run $ORDER read
$PY -I $LOOP gate $ORDER read
$PY -I $LOOP rows $ORDER
$PY -I $LOOP status $ORDER
say "DONE. Rows: $STATE/rows.jsonl. Results: $THIS/runs/native/results/ and $THIS/runs/bare/results/"
