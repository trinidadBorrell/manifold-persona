#!/usr/bin/env bash
# FOR THE OWNER ONLY. An agent must not run this file.
#
# Run it AFTER you have read the smoke replies:
#   experiments/q1_emergence/261126_inner_loop/state/identity_olmo3/smoke_replies.txt
#   experiments/q1_emergence/261120_olmo3_identity/runs/g1_inputs_smoke_A.txt   (the exact inputs)
#
# It does two things:
#   1. Records that you read the smoke replies (the gate of the smoke step).
#   2. Starts the pilot generation on Modal: 281 rows over 4 stages, about 17 GPU minutes, about $1.
#
# Use:   bash experiments/q1_emergence/261126_inner_loop/owner_next.sh
#        bash experiments/q1_emergence/261126_inner_loop/owner_next.sh "your own words"
set -euo pipefail
cd "$(dirname "$0")/../../.."
WORDS="${1:-I read the smoke replies. Run the pilot.}"
PY=.venv/bin/python
LOOP=experiments/q1_emergence/261126_inner_loop/loop.py
ORDER=experiments/q1_emergence/261126_inner_loop/orders/identity_olmo3.json

echo "1. Gate of the smoke step, with your read: $WORDS"
$PY -I $LOOP gate $ORDER smoke --owner-read "$WORDS"

echo "2. Pilot generation on Modal (about 17 GPU minutes, about \$1)"
$PY -I $LOOP run $ORDER pilot_gen --go "$WORDS"
$PY -I $LOOP gate $ORDER pilot_gen
$PY -I $LOOP status $ORDER
echo "Done. Pilot replies: experiments/q1_emergence/261126_inner_loop/state/identity_olmo3/pilot_replies.txt"
echo "Next is the pilot judge. It needs the key file ~/.config/openrouter/api_key on this machine."
