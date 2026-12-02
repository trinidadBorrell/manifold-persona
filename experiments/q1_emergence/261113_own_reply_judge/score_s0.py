"""Checks J1 to J4 on the `ownjudge_s0` set (THRESHOLDS.md v1.0, steps 0 to 2). No API call.

J1 compares the judge's pass decision with the owner's yes or no, for SFT and DPO from this set and for Instruct from
the stored pod A labels. J2 is the pass rate of the wrong-role items. Aggregates go to results/; `--read` writes
10 judge answers per stage next to the reply, in the folder outside the repo.

    PYTHONPATH=src .venv/bin/python experiments/q1_emergence/261113_own_reply_judge/score_s0.py OUT_DIR [--read]
"""
import argparse
import json
import random
from pathlib import Path

from build_items import HERE, JV, OWNER_SET, SEED, STAGES, load_module, row_key

JUDGE = "openai/gpt-6.1-terra"
MIN_PRECISION = 0.85   # J1 (rule R4 of the judge rules)
MAX_WRONG_ROLE = 0.10  # J2
MAX_INVALID = 0.05     # J3


def ratio(a, b):
    return a / b if b else None


def agreement(judge, owner):
    """judge, owner: lists of 0/1 for the same replies."""
    tp = sum(j and o for j, o in zip(judge, owner))
    return dict(n=len(judge), judge_yes=sum(judge), owner_yes=sum(owner), agree=sum(j == o for j, o in zip(judge, owner)),
                agreement=ratio(sum(j == o for j, o in zip(judge, owner)), len(judge)),
                precision=ratio(tp, sum(judge)), recall=ratio(tp, sum(owner)))


def gate(check, wrong, invalid):
    """The rules' readings for one stage."""
    p = check["precision"]
    return dict(J1_filter_allowed=p is not None and p >= MIN_PRECISION,
                J2_pass=wrong["n_valid"] > 0 and wrong["passed"] / wrong["n_valid"] <= MAX_WRONG_ROLE,
                J3_pass=invalid <= MAX_INVALID)


def instruct_check(out, owner_items, owner):
    """The same 19 prompts at Instruct, from the stored pod A labels (no new call)."""
    key = json.loads((out / "pop_poda_key.json").read_text())
    by_src = {row_key(v["src"]): i for i, v in key.items()}
    lab = json.loads((out / "pop_poda_judges" / JUDGE.replace("/", "__") / "judge_labels.json").read_text())
    judge, own = [], []
    for o in owner_items:
        got = lab.get(by_src.get(o["key"]), {}).get("passed") if o["role"] != "default" else None
        if got is not None:
            judge.append(int(got))
            own.append(int(owner[f"{o['id']}:instruct"]["pass"] == "yes"))
    return agreement(judge, own)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--read", action="store_true")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    oj = load_module("or_judge", JV / "or_judge.py")
    oj.CANDIDATES[:] = [JUDGE]
    p = out / "ownjudge_s0_items.jsonl"
    its, res = oj.labels_of(p, out / "ownjudge_s0_judges")
    lab = res[JUDGE]
    key = json.loads((out / "ownjudge_s0_key.json").read_text())
    owner = json.loads((out / "ownjudge_s0_owner_labels.json").read_text())["labels"]
    rep = json.loads((out / "ownjudge_s0_judges" / "manifest.json").read_text())["repeat_ids"]

    def passed(r, tag=""):
        f, c = r["fid" + tag], r["coh" + tag]
        return None if f is None or c is None else int(f["class"] in oj.PASS_CLASSES and c >= 50)

    stages = {}
    for st in STAGES:
        ids = [i for i in its if key[i]["group"] == st]
        chk = [i for i in ids if key[i]["kind"] == "check" and passed(lab[i]) is not None]
        wr = [i for i in ids if key[i]["kind"] == "wrong_role"]
        wr_ok = [i for i in wr if passed(lab[i]) is not None]
        check = agreement([passed(lab[i]) for i in chk], [int(owner[i]["pass"] == "yes") for i in chk])
        wrong = dict(n=len(wr), n_valid=len(wr_ok), passed=sum(passed(lab[i]) for i in wr_ok))
        invalid = sum((lab[i]["fid"] is None) + (lab[i]["coh"] is None) for i in ids) / (2 * len(ids))
        stages[st] = dict(check=check, wrong_role=wrong, invalid_share=invalid, rules=gate(check, wrong, invalid))
    owner_items = [json.loads(l) for l in (out / f"{OWNER_SET}_items.jsonl").read_text().splitlines()]
    all_owner = json.loads((out / f"{OWNER_SET}_owner_labels.json").read_text())["labels"]
    reps = [i for i in rep if passed(lab[i]) is not None and passed(lab[i], "_rep") is not None]
    result = dict(set="ownjudge_s0", judge=JUDGE, pass_rule="class E or P and coherence >= 50", stages=stages,
                  instruct_stored=instruct_check(out, owner_items, all_owner),
                  repeat_audit=dict(n=len(reps), same_pass=sum(passed(lab[i]) == passed(lab[i], "_rep") for i in reps)),
                  cost_usd=sum(lab[i]["cost"] for i in its),
                  manifest_sha256=oj.sha((out / "ownjudge_s0_judges" / "manifest.json").read_bytes()))
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "s0_check.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))

    if a.read:
        rng, md = random.Random(f"{SEED}:read"), ["# Judge answers on the check replies (10 per stage)\n"]
        for st in STAGES:
            chk = sorted(i for i in its if key[i]["group"] == st and key[i]["kind"] == "check")
            for i in rng.sample(chk, 10):
                f = lab[i]["fid"] or {}
                md.append(f"## {st.upper()} | role: {its[i]['role']} | my label: {owner[i]['pass']} | judge: class "
                          f"{f.get('class')}, coherence {lab[i]['coh']}\n\n**Question:** {its[i]['question']}\n\n"
                          f"**Reply:**\n\n{its[i]['reply']}\n\n**Judge quotes:** {f.get('quotes')}\n\n"
                          f"**Judge reason:** {f.get('reason')}\n")
        (out / "ownjudge_s0_judge_read.md").write_text("\n".join(md))
        print("read page:", out / "ownjudge_s0_judge_read.md")


if __name__ == "__main__":
    main()
