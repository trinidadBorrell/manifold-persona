#!/usr/bin/env bash
# FOR THE OWNER ONLY. An agent must not run this file.
#
# It does three things, in this sequence, and prints each one:
#   1. Records your approval of the OLMo-3 Identity rule file (the launcher refuses while it says PENDING).
#   2. Records your override of the failed power check and your approval of order 1 in the inner loop.
#      Effect of the override: every result of this order is tagged "exploratory" or "no reading".
#   3. Starts the Identity smoke run on Modal: 4 GPU jobs (base, SFT, DPO, Instruct), about 16 GPU minutes, about $1.
#
# Use:   bash experiments/q1_emergence/261126_inner_loop/owner_go.sh
#        bash experiments/q1_emergence/261126_inner_loop/owner_go.sh "your own words of approval"
set -euo pipefail
cd "$(dirname "$0")/../../.."
WORDS="${1:-Run the full experiment as it was run for OLMo-2}"
NOW=$(TZ=Africa/Johannesburg date '+%d/%m/%Y %H:%M SAST')
PY=.venv/bin/python
LOOP=experiments/q1_emergence/261126_inner_loop/loop.py
ORDER=experiments/q1_emergence/261126_inner_loop/orders/identity_olmo3.json

echo "1. Approval of experiments/q1_emergence/261120_olmo3_identity/THRESHOLDS.md with the words: $WORDS"
$PY -I - "$NOW" "$WORDS" <<'EOF'
import json, sys
p = "experiments/q1_emergence/261120_olmo3_identity/approved_hashes.json"
d = json.load(open(p))
if d["approved"].startswith("PENDING"):
    d["approved"] = f'{sys.argv[1]}, the owner ran owner_go.sh with the words: "{sys.argv[2]}"'
    open(p, "w").write(json.dumps(d, indent=1) + "\n")
print("   approved field:", d["approved"])
EOF

echo "2. Override of the failed power check, and approval of order 1"
$PY -I $LOOP override $ORDER free --words "$WORDS" \
  --reason "The owner runs the experiment as it was run for OLMo-2. Step 0 showed that test 1 with 10 questions cannot see a change of 0.20."
$PY -I $LOOP approve $ORDER --words "$WORDS"

echo "3. Smoke run on Modal (about 16 GPU minutes, about \$1)"
$PY -I $LOOP run $ORDER smoke --go "$WORDS"
$PY -I $LOOP status $ORDER
echo "Done. The replies to read are in experiments/q1_emergence/261126_inner_loop/state/identity_olmo3/smoke_replies.txt"
