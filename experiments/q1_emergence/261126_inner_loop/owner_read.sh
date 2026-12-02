#!/usr/bin/env bash
# FOR THE OWNER ONLY. An agent must not run this file.
#
# Run it AFTER owner_full.sh has stopped and AFTER you have read the raw replies:
#   experiments/q1_emergence/261120_olmo3_identity/runs/g3/raw_read.txt
#
# It records your read (check G3), runs the analysis on CPU (no cost), and writes the result rows with their tags.
#
# Use:   bash experiments/q1_emergence/261126_inner_loop/owner_read.sh
#        bash experiments/q1_emergence/261126_inner_loop/owner_read.sh "your own words"
set -euo pipefail
cd "$(dirname "$0")/../../.."
WORDS="${1:-I read the raw replies before any number.}"
PY=.venv/bin/python
LOOP=experiments/q1_emergence/261126_inner_loop/loop.py
ORDER=experiments/q1_emergence/261126_inner_loop/orders/identity_olmo3.json

echo "1. Gate of the raw read (G3), with your read: $WORDS"
$PY -I $LOOP gate $ORDER g3 --owner-read "$WORDS"
echo "2. Analysis (CPU)"
$PY -I $LOOP run $ORDER read
$PY -I $LOOP gate $ORDER read
echo "3. Result rows"
$PY -I $LOOP rows $ORDER
$PY -I $LOOP status $ORDER
echo "Rows: experiments/q1_emergence/261126_inner_loop/state/identity_olmo3/rows.jsonl"
