"""Read-only recovery of pilot artifacts; no GPU and no inference."""
import hashlib
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
app = modal.App("persona-task-pref-pilot-recovery-261121")
volume = modal.Volume.from_name("persona-task-pref-pilot-261120", version=2).with_mount_options(read_only=True)


@app.function(cpu=1, memory=2048, timeout=120, retries=0, volumes={"/out": volume})
def read_files(run):
    assert run in ["pilot", "pilot_attempt2", "pilot_attempt3"]
    return {p.name: dict(text=p.read_text(), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            for p in (Path("/out") / run).iterdir() if p.is_file()}


@app.local_entrypoint()
def main(run: str = "pilot_attempt2"):
    dest = HERE / "results" / ("recovered_" + run)
    dest.mkdir(exist_ok=True)
    receipt = {}
    for name, rec in read_files.remote(run).items():
        data = rec["text"].encode()
        assert hashlib.sha256(data).hexdigest() == rec["sha256"]
        target = dest / name
        if target.exists() and target.read_bytes() != data:
            raise ValueError(f"different data already exists: {target}")
        target.write_bytes(data)
        receipt[name] = dict(sha256=rec["sha256"], size=len(data))
    (dest / "fetch_receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(f"Recovered and hash-checked {len(receipt)} files to {dest}")
