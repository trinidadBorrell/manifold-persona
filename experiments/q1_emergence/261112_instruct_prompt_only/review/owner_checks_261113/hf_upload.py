"""Upload this folder's check files to the private HF dataset in one commit, then check each file's remote SHA-256 and
size against the local copy and write a receipt. Token: the local HF login, never printed. Owner, 13 Nov: "Yes, both".

  .venv/bin/python -I <this folder>/hf_upload.py <scratch dir for the check downloads>      (from the repo root)
"""
import hashlib
import json
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

REPO = "brend0nc/manifold-persona-experiment-artifacts"
HERE = Path(__file__).resolve().parent
DST = "experiments/q1_emergence/261112_instruct_prompt_only/review/owner_checks_261113"
RECEIPT = "hf_receipt_owner_checks_261113.json"
MESSAGE = ("13 Nov: owner-review checks for the Instruct prompt-only control (word-count map, state-0 map, "
           "judge naming scores, result 4 counts, result 5 transcript)")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    scratch = Path(sys.argv[1])
    local = {f"{DST}/{f.name}": f for f in sorted(HERE.iterdir()) if f.is_file() and f.name != RECEIPT
             and not f.name.startswith(".")}
    meta = {k: (sha256(p), p.stat().st_size) for k, p in local.items()}
    api = HfApi()
    rev = api.create_commit(repo_id=REPO, repo_type="dataset", commit_message=MESSAGE,
                            operations=[CommitOperationAdd(path_in_repo=k, path_or_fileobj=str(p))
                                        for k, p in local.items()]).oid
    remote = {x.path: x for x in api.get_paths_info(REPO, list(local), repo_type="dataset", revision=rev, expand=True)}
    rows, ok = [], True
    for k, (h, n) in meta.items():
        r = remote.get(k)
        rh = r.lfs.sha256 if r is not None and getattr(r, "lfs", None) is not None else None
        if r is not None and rh is None:  # small files are stored without LFS: compare by download
            rh = sha256(api.hf_hub_download(REPO, k, repo_type="dataset", revision=rev, cache_dir=str(scratch)))
        good = r is not None and rh == h and r.size == n
        ok &= good
        rows.append(dict(path=k, sha256=h, size=n, remote_sha256=rh, match=good))
    receipt = dict(repo=REPO, revision=rev, verified=ok, n_files=len(rows), n_match=sum(r["match"] for r in rows),
                   bytes=sum(r["size"] for r in rows), files=rows)
    (HERE / RECEIPT).write_text(json.dumps(receipt, indent=1))
    print(json.dumps({k: receipt[k] for k in ("repo", "revision", "verified", "n_files", "n_match", "bytes")}, indent=1))
    if not ok:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
