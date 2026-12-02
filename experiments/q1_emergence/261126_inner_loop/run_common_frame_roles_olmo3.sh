#!/usr/bin/env bash
# FOR THE OWNER ONLY. An agent must not run this file.
#
# Order common_frame_roles_olmo3: all four OLMo-3 stages write the 20 E3 roles and the defaults in the E3 plain-text
# interview frame. Rules: experiments/q1_emergence/261127_common_frame_roles/THRESHOLDS.md (DRAFT until you approve).
#
# Before the first use: approve the order (loop.py approve), put your words in approved_hashes.json, run the free
# step and its gate, and put the OpenRouter key in ~/.config/openrouter/api_key on the machine that runs this.
#
# Phase 1 (one argument: your words):
#   1. smoke: 46 items per stage, 4 GPU jobs                                    GPU, about $1.50
#   STOP. The manager (an agent) reads runs/olmo3/smoke_replies.txt and runs/olmo3/g1_inputs_smoke.txt.
# Phase 2 (two arguments: your words, then the reader's words about the smoke read):
#   2. smoke gate with the reader's words
#   3. pilot: 920 items per stage                                                GPU, about $2.30 to $3.30
#   4. judge: Terra on 3,600 items, Gemini-4-Argon and Claude-Sonnet-5.5 on 1,200 each   paid, about $8.60
#   5. wait for the batches, then the precondition gate. If base does not play the roles, STOP.
#   6. full: run_main, run_rep and 5 seed cells per stage, detached              GPU, about $21 to $40
#   7. full check (Modal CPU), analysis (Modal CPU), finalize (local)
#   STOP before you read the results: runs/olmo3/results.json, then loop.py rows.
#
# It runs in the background and writes a log. Total: about 6 to 11 GPU hours spread over 4 cards in parallel,
# so about 2 to 3.5 hours wall time; cost about $34 to $54; caps GPU $50 and judges $12 (owner numbers N7).
#
# Use:   bash experiments/q1_emergence/261126_inner_loop/run_common_frame_roles_olmo3.sh "your words"
#        bash experiments/q1_emergence/261126_inner_loop/run_common_frame_roles_olmo3.sh "your words" "reader's words"
set -euo pipefail
cd "$(dirname "$0")/../../.."
STATE=experiments/q1_emergence/261126_inner_loop/state/common_frame_roles_olmo3
mkdir -p "$STATE"
LOG=$STATE/run.log
if [ -z "${CFR_BG:-}" ]; then
  export CFR_BG=1
  nohup bash "$0" "$@" >> "$LOG" 2>&1 &
  echo "Started in the background (pid $!)."
  echo "Log: $LOG"
  exit 0
fi

WORDS="${1:?give the owner words as the first argument}"
READ="${2:-}"
PY=.venv/bin/python
LOOP=experiments/q1_emergence/261126_inner_loop/loop.py
ORDER=experiments/q1_emergence/261126_inner_loop/orders/common_frame_roles_olmo3.json
J=../common_frame_roles_judge_261127
ORJ=experiments/q1_emergence/261029_judge_validation/or_judge.py
SETS=("cfr_olmo3_main openai/gpt-6.1-terra" "cfr_olmo3_argon google/gemini-4-argon" "cfr_olmo3_sonnet anthropic/claude-sonnet-5.5")

say() { echo; echo "===== $(TZ=Africa/Johannesburg date '+%d/%m %H:%M:%S') $*"; }

wait_judges() {  # polls each set once a minute until every results.json exists; 3 hours at most
  for i in $(seq 1 180); do
    local missing=0
    for s in "${SETS[@]}"; do
      set -- $s
      local d="$J/${1}_judges/${2//\//__}"
      if [ -f "$d/batch_failed.json" ]; then
        if [ "$2" = "google/gemini-4-argon" ] && [ ! -d "$d/failed_1" ]; then
          echo "Argon batch failed; resubmitting it as one batch per prompt kind (or_judge.py --resplit), once"
          $PY -I $ORJ submit "$J/${1}_items.jsonl" --model "$2" --resplit "$2"
        else
          echo "A judge batch FAILED: $d. Stop."; exit 4
        fi
      fi
      [ -f "$d/results.json" ] || { missing=1; $PY -I $ORJ poll "$J/${1}_items.jsonl" --model "$2" 2>&1 | tail -2 || true; }
    done
    if [ $missing -eq 0 ]; then echo "all judge results are saved"; return 0; fi
    sleep 60
  done
  echo "The judge batches did not finish in 3 hours. Stop."; exit 5
}

if [ -z "$READ" ]; then
  say "1. smoke (GPU)"
  $PY -I $LOOP run $ORDER smoke --go "$WORDS"
  $PY -I $LOOP status $ORDER
  say "STOPPED for the smoke read. Read experiments/q1_emergence/261127_common_frame_roles/runs/olmo3/smoke_replies.txt"
  echo "and runs/olmo3/g1_inputs_smoke.txt. Then run this script again with a second argument: the reader's words."
  exit 0
fi

say "2. smoke gate, with the reader's words"
$PY -I $LOOP gate $ORDER smoke --owner-read "$READ"

say "3. pilot (GPU)"
$PY -I $LOOP run $ORDER pilot_gen --go "$WORDS"
$PY -I $LOOP gate $ORDER pilot_gen

say "4. judges: prepare and submit (paid)"
$PY -I $LOOP run $ORDER judge --go "$WORDS"
$PY -I $LOOP gate $ORDER judge

say "5. wait for the judge batches, then the precondition gate"
wait_judges
$PY -I $LOOP run $ORDER precondition --go "$WORDS"
if ! $PY -I $LOOP gate $ORDER precondition; then
  say "STOPPED: the precondition failed. See $STATE/precondition.json. No full generation was started."
  exit 3
fi

say "6. full generation (GPU, detached on Modal), then the full check (Modal CPU)"
$PY -I $LOOP run $ORDER full_gen --go "$WORDS"
$PY -I $LOOP gate $ORDER full_gen

say "7. analysis (Modal CPU), then the readings (local)"
$PY -I $LOOP run $ORDER analyse --go "$WORDS"
$PY -I $LOOP gate $ORDER analyse
$PY -I $LOOP run $ORDER read
$PY -I $LOOP gate $ORDER read
$PY -I $LOOP status $ORDER
say "STOPPED BEFORE YOUR READ. Read experiments/q1_emergence/261127_common_frame_roles/runs/olmo3/results.json"
echo "Then: $PY -I $LOOP rows $ORDER"
