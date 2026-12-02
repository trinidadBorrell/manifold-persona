"""Upload this run's outputs to the private HF dataset in one commit, then check each file's remote SHA-256 and size
against its source copy and write a receipt (same checks as ../261112_modal_gpu/hf_upload.py).
The run files come from the Modal outputs volume; the analysis files come from this folder.
Token: Modal secret `hf-write`, never printed.

  .venv/bin/modal run experiments/q1_emergence/261113_fixed_reply_variants/hf_upload.py
"""
import json
from pathlib import Path

import modal

REPO = "brend0nc/manifold-persona-experiment-artifacts"
DST = "experiments/q1_emergence/261113_fixed_reply_variants"
VOLUME = {"fixed_reply/full": f"{DST}/run_full", "fixed_reply/full.log": f"{DST}/run_full_remote.log"}
LOCAL = ["results_full/fixed_reply_results.json", "analysis_full.log"]
MESSAGE = ("13 Nov: fixed-reply variants of the Instruct prompt-only control (short, long, words, role): "
           "full states, analysis results, logs")
RECEIPT = "hf_receipt_261113_fixed_reply.json"
HERE = Path(__file__).resolve().parent

image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==0.36.2", "hf-xet==1.7.1")
for name in LOCAL:
    image = image.add_local_file(HERE / name, f"/local/{name}")
app = modal.App("persona-hf-upload-fixed-reply-261113", image=image)
outputs = modal.Volume.from_name("persona-gpu-runs-261112", version=2)


def sha256(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_sums(folder):
    """Stop if a file in the run folder differs from the run's own SHA256SUMS.txt."""
    for line in (folder / "SHA256SUMS.txt").read_text().splitlines():
        want, name = line.split(maxsplit=1)
        if sha256(folder / name.strip()) != want:
            raise SystemExit(f"checksum mismatch on the volume: {name}")


@app.function(secrets=[modal.Secret.from_name("hf-write")], volumes={"/out": outputs}, cpu=4, memory=16384,
              timeout=1800, retries=0)
def upload():
    import os
    from huggingface_hub import CommitOperationAdd, HfApi
    check_sums(Path("/out/fixed_reply/full"))
    local = {}
    for src, dst in VOLUME.items():
        p = Path("/out") / src
        if p.is_file():
            local[dst] = p
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file():
                    local[f"{dst}/{f.relative_to(p).as_posix()}"] = f
        else:
            raise SystemExit(f"missing on the volume: {p}")
    for name in LOCAL:
        local[f"{DST}/{name}"] = Path("/local") / name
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
        rows.append(dict(path=k, source_path=src, sha256=h, size=n, remote_sha256=rh, match=good))
    receipt = dict(repo=REPO, revision=rev, verified=ok, n_files=len(rows), n_match=sum(r["match"] for r in rows),
                   bytes=sum(r["size"] for r in rows), files=rows)
    Path(f"/out/{RECEIPT}").write_text(json.dumps(receipt, indent=1))
    outputs.commit()
    return receipt


@app.local_entrypoint()
def main():
    rec = upload.remote()
    (HERE / RECEIPT).write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: rec[k] for k in ("repo", "revision", "verified", "n_files", "n_match", "bytes")}, indent=1))
    if not rec["verified"]:
        raise SystemExit(3)
