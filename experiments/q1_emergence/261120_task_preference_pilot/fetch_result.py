"""Fetch the already-dispatched call; never starts a GPU call."""
import argparse
import hashlib
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--attempt", choices=[2, 3], type=int, default=2)
args = parser.parse_args()
launch = json.loads((HERE / f"results/launch_attempt{args.attempt}.json").read_text())
call = modal.FunctionCall.from_id(launch["function_call_id"])
try:
    result = call.get(timeout=0)
except TimeoutError:
    print("Pilot is pending or running; no new call was submitted.")
    raise SystemExit(2)
dest = HERE / "results" / launch["remote_path"]
dest.mkdir(exist_ok=True)
receipt = {}
for name, rec in result.items():
    assert Path(name).name == name
    data = rec["text"].encode()
    assert hashlib.sha256(data).hexdigest() == rec["sha256"]
    target = dest / name
    if target.exists() and target.read_bytes() != data:
        raise ValueError(f"refusing to replace different data in {target}")
    target.write_bytes(data)
    receipt[name] = dict(sha256=rec["sha256"], size=len(data))
(dest / "fetch_receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
print(f"Fetched and hash-checked {len(receipt)} files into {dest}")
