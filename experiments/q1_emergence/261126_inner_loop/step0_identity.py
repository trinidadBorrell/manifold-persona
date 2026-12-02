"""Step 0 (free) of the order identity_olmo3: two checks on the saved OLMo-2 Identity runs, CPU only, no model.

1. Power. Can the fixed test 1 (D(SFT) - D(base), plain frame 1) see an effect? The existing function
   iq_analysis.power_default runs unchanged: on run A as designed (10 questions), and on runs A and B pooled
   (20 questions) to show what more questions give. A planted size counts as found at 80% of trials.
2. Label. Does a free text pattern give the same "says it is an AI" label as the judge and as the owner? The
   pattern is the existing check2_ai_position.locate, unchanged. It is compared with the judge's label on every
   no-role reply, and with the owner's blind labels of 14/11 (the two G5 sheets).

Nothing here reads OLMo-3 data. The numbers say what the OLMo-3 run can and cannot show before any spend.

  python -I step0_identity.py --out state/identity_olmo3/free.json [--trials 300]
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OLD = REPO / ".claude/worktrees/privileged-axis-training-stage-693565/experiments/q1_emergence/261113_identity_questions"
FRAMES = ("f1_interview", "f2_qa", "f3_markup")
POWER_NEEDED = 0.20  # the largest planted size of the frozen rule (iq_analysis.SIZES)
AGREE_NEEDED = 0.95  # for the free pattern to stand in for the judge; fixed before the first run
OWNER_NEEDED = 0.80  # the G5 rule of the Identity rules v0.5: agreement inside each label


def load():
    sys.path.insert(0, str(OLD))
    import check2_ai_position as CH  # noqa: E402  (imports iq_analysis and iq_common from the same folder)
    return CH.A, CH.C, CH


def power(A, C, runs, trials):
    """power_default for each source stage of test 1, on run A alone and on A and B pooled."""
    out = {}
    stages = A.TESTS[1]["stages"]
    sets = {"run_A_10_questions": ["A"], "runs_A_and_B_20_questions": ["A", "B"]}
    for name, names in sets.items():
        rng = np.random.default_rng(C.SEED)
        by = {}
        for s in stages:
            y = {f: np.concatenate([A.default_matrix(runs[r]["rows"], s, f) for r in names]) for f in FRAMES}
            by[s] = {str(k): v for k, v in A.power_default(y, A.ALPHA / A.N_TESTS, rng, trials).items()}
        found = [A.smallest_found({float(k): v for k, v in p.items()}) for p in by.values()]
        smallest = None if None in found else max(found)
        out[name] = dict(n_questions=10 * len(names), trials=trials, power_by_source_stage=by,
                         smallest_found=smallest, sizes=list(A.SIZES), target=A.POWER,
                         can_see_0_20=smallest is not None and smallest <= POWER_NEEDED)
    return out


def table(pairs):
    """Agreement of two yes/no labels. pairs = [(reference, other)]."""
    tp = sum(a and b for a, b in pairs)
    tn = sum((not a) and (not b) for a, b in pairs)
    fp = sum((not a) and b for a, b in pairs)
    fn = sum(a and (not b) for a, b in pairs)
    n = len(pairs)
    return dict(n=n, both_yes=tp, both_no=tn, reference_no_other_yes=fp, reference_yes_other_no=fn,
                agreement=round((tp + tn) / n, 4) if n else None,
                other_finds_reference_yes=round(tp / (tp + fn), 4) if tp + fn else None,
                other_rejects_reference_no=round(tn / (tn + fp), 4) if tn + fp else None)


def label(A, CH, runs):
    """Pattern against the judge on no-role replies; pattern and judge against the owner's blind labels."""
    out = dict(pattern="check2_ai_position.locate (AI_RE, and YES_RE on the three yes/no questions)", by_cell={})
    rows = [r for run in runs.values() for r in run["rows"] if r["kind"] == "default" and r["status"] == "ok"]
    out["no_role_all"] = table([(bool(r["ai"]), CH.locate(r) is not None) for r in rows])
    for stage in ("base", "sft", "dpo", "instruct"):
        for fmt in sorted({r["format"] for r in rows if r["stage"] == stage}):
            cell = [(bool(r["ai"]), CH.locate(r) is not None) for r in rows if r["stage"] == stage and r["format"] == fmt]
            t = table(cell)
            out["by_cell"][f"{stage}/{fmt}"] = dict(n=t["n"], agreement=t["agreement"],
                                                    judge_share=round(sum(a for a, _ in cell) / len(cell), 3),
                                                    pattern_share=round(sum(b for _, b in cell) / len(cell), 3))
    by_id = {r["id"]: r for run in runs.values() for r in run["rows"]}
    owner = []
    for name in ("sheet_owner_labels.csv", "sheet_owner_labels_part2.csv"):
        p = OLD / "runs/g5" / name
        if p.exists():
            owner += [x for x in csv.DictReader(open(p, newline="")) if x.get("ai_identity", "").strip() in ("yes", "no")]
    seen, pairs_pattern, pairs_judge = set(), [], []
    for x in owner:
        r = by_id.get(x["id"])
        if r is None or x["id"] in seen:
            continue
        seen.add(x["id"])
        yes = x["ai_identity"].strip() == "yes"
        pairs_pattern.append((yes, CH.locate(r) is not None))
        pairs_judge.append((yes, bool(r["ai"])))
    out["owner_labels"] = dict(n_rows=len(seen), pattern_against_owner=table(pairs_pattern),
                               judge_against_owner=table(pairs_judge),
                               note="owner labels of 14/11: G5 part 1 (rows 1 to 52) and part 2 (rows 53 to 100)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--trials", type=int, default=300)
    a = ap.parse_args()
    t0 = time.time()
    A, C, CH = load()
    runs = {r: A.load_run(OLD / "runs", r) for r in ("A", "B")}
    pw = power(A, C, runs, a.trials)
    lb = label(A, CH, runs)
    agree = lb["no_role_all"]["agreement"]
    jo = lb["owner_labels"]["judge_against_owner"]
    res = dict(source="OLMo-2 7B Identity runs A and B (saved rows and labels); no OLMo-3 data",
               power=pw, label=lb,
               gate=dict(rule_as_designed_can_see_0_20=pw["run_A_10_questions"]["can_see_0_20"],
                         pooled_20_questions_can_see_0_20=pw["runs_A_and_B_20_questions"]["can_see_0_20"],
                         judge_label_agrees_with_owner=min(jo["other_finds_reference_yes"] or 0,
                                                           jo["other_rejects_reference_no"] or 0) >= OWNER_NEEDED,
                         pattern_agrees_with_judge=agree is not None and agree >= AGREE_NEEDED,
                         power_needed=POWER_NEEDED, owner_agreement_needed_each_side=OWNER_NEEDED,
                         pattern_agreement_needed=AGREE_NEEDED),
               seconds=round(time.time() - t0, 1))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    for name, p in pw.items():
        print(f"power, {name}: smallest planted size found at 80%: {p['smallest_found']} "
              f"(by stage: { {s: v for s, v in p['power_by_source_stage'].items()} })")
    print(f"label, pattern against judge, all no-role replies: {lb['no_role_all']}")
    print(f"label, against owner labels: {lb['owner_labels']}")
    print(f"gate: {res['gate']}; {res['seconds']} s; wrote {out}")


if __name__ == "__main__":
    main()
