#!/usr/bin/env bash
# FOR THE OWNER ONLY. An agent must not run this file.
#
# Second run of the OLMo-3 reference point test (replicate 1). Order: orders/reference_point_olmo3_rep1.json.
# COST of this script: the smoke, 3 A100-80GB jobs (one per stage, both variants), about $0.33 (the first run's smoke
# cost); hard stop at 20 minutes per job ($3.42). The whole second run (smoke + full) is about $3.44. Cap $8.
#
# It does five things, in this sequence, and prints each one:
#   1. Records your approval of experiments/q1_emergence/261126_olmo3_reference_point_rep1/THRESHOLDS.md
#      (approved_hashes.json; the launcher refuses while it says PENDING).
#   2. Approves the order reference_point_olmo3_rep1 with your words.
#   3. Runs the free step (CPU tests, $0) and its gate. A failed gate stops this script before any GPU job.
#   4. Starts the smoke step on Modal with your words as the go (about $0.33).
#   5. Prints the status of the order.
#
# Read THRESHOLDS.md of 261126_olmo3_reference_point_rep1 before you run it. Use:
#   bash experiments/q1_emergence/261126_inner_loop/owner_refpoint_rep1.sh "your own words of approval"
set -euo pipefail
cd "$(dirname "$0")/../../.."
if [ "$#" -ne 1 ] || [ -z "${1// }" ]; then
  echo "Give your own words of approval as the one argument." >&2
  exit 2
fi
WORDS="$1"
NOW=$(TZ=Africa/Johannesburg date '+%d/%m/%Y %H:%M SAST')
PY=.venv/bin/python
LOOP=experiments/q1_emergence/261126_inner_loop/loop.py
ORDER=experiments/q1_emergence/261126_inner_loop/orders/reference_point_olmo3_rep1.json
RUN=experiments/q1_emergence/261126_olmo3_reference_point_rep1

echo "1. Approval of $RUN/THRESHOLDS.md with the words: $WORDS"
$PY -I - "$NOW" "$WORDS" "$RUN/approved_hashes.json" <<'EOF'
import hashlib, json, sys
from pathlib import Path
p = Path(sys.argv[3])
d = json.loads(p.read_text())
bad = [rel for rel, h in d["rule_files"].items() if hashlib.sha256((p.parent / rel).read_bytes()).hexdigest() != h]
if bad:
    raise SystemExit(f"a rule file changed after its pin; nothing was approved: {bad}")
if d["approved"].startswith("PENDING"):
    d["approved"] = f'{sys.argv[1]}, the owner ran owner_refpoint_rep1.sh with the words: "{sys.argv[2]}"'
    p.write_text(json.dumps(d, indent=1) + "\n")
print("   approved field:", d["approved"])
EOF

echo "2. Approval of the order reference_point_olmo3_rep1"
$PY -I $LOOP approve $ORDER --words "$WORDS"

echo "3. Free step (CPU tests, \$0) and its gate"
$PY -I $LOOP run $ORDER free
$PY -I $LOOP gate $ORDER free

echo "4. Smoke on Modal (3 GPU jobs, about \$0.33)"
$PY -I $LOOP run $ORDER smoke --go "$WORDS"

echo "5. Status"
$PY -I $LOOP status $ORDER
echo "Done. Read these before the gate of the smoke step:"
echo "  $RUN/results/inputs_shown_smoke.txt   (the replicate-1 replies, the judge prompts, the judge's answers)"
echo "  $RUN/results/check_smoke.json         (K1, K2, the file checks)"
echo "Then, with your own words:  $PY -I $LOOP gate $ORDER smoke --owner-read \"...\""
