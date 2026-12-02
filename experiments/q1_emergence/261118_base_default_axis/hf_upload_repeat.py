"""Upload the base-default-axis outputs to the private HF dataset in one commit, then check every file's remote SHA-256
and size and write a receipt (the checks of ../261112_modal_gpu/hf_upload.py). Token: Modal secret `hf-write`, never
printed. Owner, 19 Nov: "Yes, upload".

  .venv/bin/modal run experiments/q1_emergence/261118_base_default_axis/hf_upload_repeat.py
"""
import json
from pathlib import Path

import modal

REPO = "brend0nc/manifold-persona-experiment-artifacts"
DST = "experiments/q1_emergence/261118_base_default_axis"
HERE = Path(__file__).resolve().parent
VOLUME_DIRS = ["seed1001", "seed1002", "seed1003", "seed1004", "seed1005", "smoke_seed1000", "fresh_check"]
LOCAL_FILES = ["NOTE.md", "THRESHOLDS.md", "THRESHOLDS_repeat.md", "base_default_axis.py", "repeat_gen.py",
               "modal_repeat.py", "repeat_analysis.py", "hf_upload_repeat.py", "results/results.json",
               "results/repeat/repeat_results.json", "results/repeat/SHA256SUMS_repeat.txt", "results/repeat/full_run.log",
               "stored/items_default_none.jsonl", "stored/replies_default_none.jsonl", "stored/acts17_default_none.npy"]
SKIP = {"acts_parts", "replies.partial.jsonl"}  # working files; the final arrays and rows are uploaded
MESSAGE = ("18 Nov: base default on the base role axis (E3 stored replies) and 5 repeats with new default replies "
           "(seeds 1001 to 1005), smoke, fresh-pass check, code, rules and results")

image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==0.36.2", "hf-xet==1.7.1")
for f in LOCAL_FILES:
    image = image.add_local_file(HERE / f, f"/local/{f}")
app = modal.App("persona-hf-upload-261118", image=image)
outputs = modal.Volume.from_name("persona-gpu-runs-261112", version=2)


def sha256(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@app.function(secrets=[modal.Secret.from_name("hf-write")], volumes={"/out": outputs}, cpu=4, memory=16384,
              timeout=3600, retries=0)
def upload():
    import os
    from huggingface_hub import CommitOperationAdd, HfApi
    local = {}
    for d in VOLUME_DIRS:
        p = Path("/out/base_default_axis") / d
        if not p.is_dir():
            raise SystemExit(f"missing on the volume: {p}")
        for f in sorted(p.rglob("*")):
            if f.is_file() and not SKIP & set(f.relative_to(p).parts):
                local[f"{DST}/runs/{d}/{f.relative_to(p).as_posix()}"] = f
    for f in LOCAL_FILES:
        local[f"{DST}/{f}"] = Path("/local") / f
    meta = {k: (str(p), sha256(p), p.stat().st_size) for k, p in local.items()}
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
    receipt = dict(repo=REPO, revision=rev, verified=ok, n_files=len(rows), n_match=sum(r["match"] for r in rows),
                   bytes=sum(r["size"] for r in rows), files=rows)
    Path("/out/base_default_axis/hf_receipt_261118.json").write_text(json.dumps(receipt, indent=1))
    outputs.commit()
    return receipt


@app.local_entrypoint()
def main():
    rec = upload.remote()
    (HERE / "results/hf_receipt_261118.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: rec[k] for k in ("repo", "revision", "verified", "n_files", "n_match", "bytes")}, indent=1))
    if not rec["verified"]:
        raise SystemExit(3)
