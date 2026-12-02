"""Upload the OLMo-3 stage outputs (prefetch to full run) to the private HF dataset in one commit, then check every
file's remote SHA-256 and size against the volume copy, check each run's SHA256SUMS.txt, and write a receipt (the
checks of ../261112_modal_gpu/hf_upload.py). Token: Modal secret `hf-write`, never printed. Owner, 19 Nov:
"Yes, upload to HF".

  .venv/bin/modal run experiments/q1_emergence/261118_olmo3_stages/hf_upload.py
"""
import json
from pathlib import Path

import modal

REPO = "brend0nc/manifold-persona-experiment-artifacts"
DST = "experiments/q1_emergence/261118_olmo3_stages"
HERE = Path(__file__).resolve().parent
VOLUME_DIR = "olmo3_stages"  # everything in it: full, smoke2, smoke, env check, logs, stage receipts
LOCAL_FILES = ["NOTE.md", "THRESHOLDS.md", "olmo3_run.py", "env_check.py", "modal_olmo3.py", "test_olmo3_run.py",
               "requirements-test.txt", "stages_olmo3.json", "hf_upload.py", "prefetch.log", "envcheck.log",
               "envcheck_diag.log", "smoke.log", "smoke2.log", "full.log"]
SKIP = {"acts_parts", "rows.partial.jsonl"}  # working files; the final arrays and rows are uploaded
MESSAGE = ("18-19 Nov: OLMo-3 7B Instruct line (SFT, DPO, Instruct) own replies on pod A's grid: full (21,000 main + "
           "200 bare per stage), smoke, smoke2, env check, stage receipts, logs, code and note")

image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==0.36.2", "hf-xet==1.7.1")
for f in LOCAL_FILES:
    image = image.add_local_file(HERE / f, f"/local/{f}")
app = modal.App("persona-hf-upload-olmo3-261119", image=image)
outputs = modal.Volume.from_name("persona-gpu-runs-261112", version=2)


def sha256(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@app.function(secrets=[modal.Secret.from_name("hf-write")], volumes={"/out": outputs}, cpu=4, memory=16384,
              timeout=10800, retries=0)
def upload():
    import os
    from huggingface_hub import CommitOperationAdd, HfApi
    root = Path("/out") / VOLUME_DIR
    local = {}
    for f in sorted(root.rglob("*")):
        if f.is_file() and not SKIP & set(f.relative_to(root).parts):
            local[f"{DST}/runs/{f.relative_to(root).as_posix()}"] = f
    for f in LOCAL_FILES:
        local[f"{DST}/{f}"] = Path("/local") / f
    meta = {k: (str(p), sha256(p), p.stat().st_size) for k, p in local.items()}
    sums_bad = []  # each run's own SHA256SUMS.txt against the files about to be uploaded
    for s in sorted(root.glob("*/SHA256SUMS.txt")):
        for line in s.read_text().splitlines():
            h, name = line.split(maxsplit=1)
            k = f"{DST}/runs/{s.parent.name}/{name.strip()}"
            if k not in meta or meta[k][1] != h:
                sums_bad.append(k)
    if sums_bad:
        raise SystemExit(f"files differ from their run's SHA256SUMS.txt: {sums_bad}")
    api = HfApi(token=os.environ["HF_TOKEN"])
    rev = api.create_commit(repo_id=REPO, repo_type="dataset", commit_message=MESSAGE,
                            operations=[CommitOperationAdd(path_in_repo=k, path_or_fileobj=str(p)) for k, p in local.items()]).oid
    remote = {x.path: x for x in api.get_paths_info(REPO, list(local), repo_type="dataset", revision=rev, expand=True)}
    rows, ok = [], True
    for k, (src, h, n) in meta.items():
        r = remote.get(k)
        rh = r.lfs.sha256 if r is not None and getattr(r, "lfs", None) is not None else None
        if r is not None and rh is None:  # small files are stored without LFS: compare by download
            rh = sha256(api.hf_hub_download(REPO, k, repo_type="dataset", revision=rev))
        good = r is not None and rh == h and r.size == n
        ok &= good
        rows.append(dict(path=k, source=src, sha256=h, size=n, remote_sha256=rh, match=good))
    receipt = dict(repo=REPO, revision=rev, verified=ok, sha256sums_checked=True, n_files=len(rows),
                   n_match=sum(r["match"] for r in rows), bytes=sum(r["size"] for r in rows), files=rows)
    Path(f"/out/{VOLUME_DIR}_hf_receipt_261119.json").write_text(json.dumps(receipt, indent=1))
    outputs.commit()
    return receipt


@app.local_entrypoint()
def main():
    rec = upload.remote()
    (HERE / "hf_receipt_261119.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: rec[k] for k in ("repo", "revision", "verified", "n_files", "n_match", "bytes")}, indent=1))
    if not rec["verified"]:
        raise SystemExit(3)
