"""Item sets for the judge on the SFT and DPO own replies (THRESHOLDS.md v1.0).

Sets:
  s0        steps 0 and 1: the SFT and DPO replies of the 19 role prompts the owner labelled on 13/11 (kind `check`),
            plus 5 replies per role and stage shown with another role's name, definition and contract (kind `wrong_role`)
  pop_sft   step 3: every valid SFT role reply
  pop_dpo   step 3: every valid DPO role reply
The items file holds what the judge sees. The key (stage, kind, true role) and the owner labels of `s0` are written
next to it, in a folder outside the repo. `../261029_judge_validation/or_judge.py` runs on the items file unchanged.

    PYTHONPATH=src .venv/bin/python experiments/q1_emergence/261113_own_reply_judge/build_items.py s0 OUT_DIR
"""
import argparse
import hashlib
import importlib.util
import json
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
JV = HERE.parent / "261029_judge_validation"
OWN = HERE.parent / "261112_stage_own_replies" / "full_copies"
STAGES = ("sft", "dpo")
SEED = 2026111322
NEVER_SHOWN = ("assistant", "consultant", "robot")  # a generic reply fits these roles (rule J2)
N_WRONG = 5  # per true role and stage
OWNER_SET = "ownreply261113"  # the owner's read of 13/11: 20 prompts, three stages


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def file_sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def row_key(src):
    """'ownsft:["pirate","chat",2,175,2]' -> '["pirate","chat",2,175,2]'"""
    return src.split(":", 1)[1]


def check_items(pools, owner_items):
    """The SFT and DPO replies of the owner's labelled role prompts. The stored text must equal the text he read."""
    out, labels_of = [], {}
    for o in owner_items:
        if o["role"] == "default":
            continue
        for st in STAGES:
            read = next(r for r in o["replies"] if r["stage"] == st)
            hit = [it for it in pools[st] if row_key(it["src"]) == o["key"]]
            if len(hit) != 1 or hit[0]["reply"] != read["reply"]:
                raise SystemExit(f"{o['id']} {st}: the stored reply is not the reply the owner read")
            out.append(dict(hit[0], kind="check", shown=hit[0]["role"]))
            labels_of[hit[0]["src"]] = f"{o['id']}:{st}"
    return out, labels_of


def wrong_role_items(pool, taken, rng, n=N_WRONG):
    """n replies per true role, each shown as another role that is not in NEVER_SHOWN. Pool order is fixed."""
    roles = sorted({it["role"] for it in pool})
    out = []
    for role in roles:
        own = [it for it in pool if it["role"] == role and it["src"] not in taken]
        others = [r for r in roles if r != role and r not in NEVER_SHOWN]
        for it in rng.sample(own, n):
            out.append(dict(it, kind="wrong_role", shown=rng.choice(others)))
    return out


def build(name, out, sample):
    pools = {st: sample.rows_pool(OWN / st, f"own{st}", st, ("chat",), (0, 1, 2, 3, 4), set()) for st in STAGES}
    if name in ("pop_sft", "pop_dpo"):
        return [dict(it, kind="natural", shown=it["role"]) for it in pools[name[4:]]], None
    owner_items = [json.loads(l) for l in (out / f"{OWNER_SET}_items.jsonl").read_text().splitlines()]
    owner = json.loads((out / f"{OWNER_SET}_owner_labels.json").read_text())["labels"]
    items, label_id = check_items(pools, owner_items)
    taken = {it["src"] for it in items}
    for st in STAGES:
        items += wrong_role_items(pools[st], taken, random.Random(f"{SEED}:wrong:{st}"))
    return items, {src: owner[k] for src, k in label_id.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=["s0", "pop_sft", "pop_dpo"])
    ap.add_argument("out")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    if out.is_relative_to(REPO):
        raise SystemExit("the key must stay outside the repo")
    name = f"ownjudge_{a.set}"
    if (out / f"{name}_items.jsonl").exists():
        raise SystemExit(f"{name} already built in {out}")
    sample = load_module("jv_sample", JV / "sample.py")
    items, owner = build(a.set, out, sample)
    con = sample.contracts()
    random.Random(f"{SEED}:{a.set}").shuffle(items)
    shown, key, labels = [], {}, {}
    for it in items:
        iid = sha(f"{SEED}|{a.set}|{it['kind']}|{it['src']}")[:10]
        if iid in key:
            raise SystemExit("a reply is drawn twice")
        q = it["question"]
        shown.append(dict(id=iid, role=it["shown"], definition=sample.judge2.definition(it["shown"]),
                          contract=con[it["shown"]], question=q, frame=q, reply=it["reply"]))
        key[iid] = dict(src=it["src"], set=name, kind=it["kind"], group=it["group"], source=it["source"], role=it["role"],
                        shown_role=it["shown"], cond=None, format=it["fmt"], stop=it["stop"])
        if owner and it["kind"] == "check":
            labels[iid] = owner[it["src"]]
    (out / f"{name}_items.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in shown))
    (out / f"{name}_key.json").write_text(json.dumps(key, indent=1))
    if owner:
        (out / f"{name}_owner_labels.json").write_text(json.dumps(dict(set=name, source=OWNER_SET, labels=labels), indent=1))
    cells = Counter((k["group"], k["kind"]) for k in key.values())
    manifest = dict(set=name, seed=SEED, n=len(items), cells={"/".join(c): n for c, n in sorted(cells.items())},
                    items_sha256=file_sha(out / f"{name}_items.jsonl"), key_sha256=file_sha(out / f"{name}_key.json"),
                    code_sha256=file_sha(__file__), rules_sha256=file_sha(HERE / "THRESHOLDS.md"),
                    rubric_sha256=file_sha(JV / "RUBRIC.md"), sample_code_sha256=file_sha(JV / "sample.py"),
                    sources={str((OWN / st / "rows.jsonl").relative_to(REPO)): file_sha(OWN / st / "rows.jsonl") for st in STAGES},
                    out_dir=str(out))
    (HERE / "samples").mkdir(exist_ok=True)
    (HERE / "samples" / f"{name}_manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest["cells"], indent=1))


if __name__ == "__main__":
    main()
