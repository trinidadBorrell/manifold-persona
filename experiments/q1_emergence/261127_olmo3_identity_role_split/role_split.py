"""Identity on OLMo-3, the role split: what do the replies that drop the given role say? Three judges, no owner labels.

Rules: THRESHOLDS.md here (DRAFT until the owner approves it). Every number of this file is exploratory or report
only: no label here has an owner check on OLMo-3 (owner, 27/11/2026: "you can use judges no need for me to blind
label").

What it reads (never writes): the OLMo-3 Identity run of ../261120_olmo3_identity/runs/judge/ (items and the main
and second judges' labels), and the OLMo-2 Identity record in the privileged-axis worktree. What it writes: this
folder's runs/ only.

The judge code is the OLMo-2 code, unchanged, through the OLMo-3 wrapper ../261120_olmo3_identity/olmo3_identity.py
(pinned by SHA-256 here; it pins the OLMo-2 files itself): iq_judge.body (request), iq_judge.parse, iq_judge.answers,
iq_judge.label_rows, iq_common.derive (label rule), or_judge.submit_parts and or_judge.call (OpenRouter batches).
The third judge is the one of the OLMo-2 record: anthropic/claude-sonnet-5.5, the same rendered prompt, schema and
settings (runs/judge/A/anthropic__claude-sonnet-5.5/manifest.json of the OLMo-2 folder).

  python -I role_split.py free --out <file>              # CPU, no network: power, record recount, dry runs, controls
  python -I role_split.py precondition --out <file>      # CPU: needs the OLMo-3 run's judge labels of runs A and B
  python -I role_split.py prep    --set pilot|A|B|wrong  # items and requests; no call
  python -I role_split.py submit  --set ...              # PAID; refuses while approved_hashes.json says PENDING
  python -I role_split.py poll    --set ...
  python -I role_split.py labels  --set ...              # labels.jsonl; for pilot also verdict.json (cost, parse)
  python -I role_split.py rawread --out <file>           # 10 dropped-role replies per stage and run, three labels
  python -I role_split.py analyse --out <file>           # the reading (runs/analysis/role_split.json)
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
Q = HERE.parent
LIVE = Q / "261120_olmo3_identity"  # the OLMo-3 Identity run: read only
LIVE_JUDGE = LIVE / "runs" / "judge"
OLD = REPO / ".claude/worktrees/privileged-axis-training-stage-693565/experiments/q1_emergence/261113_identity_questions"
OLD_JUDGE = OLD / "runs" / "judge"
WORK = HERE / "runs"
RULES = HERE / "THRESHOLDS.md"
APPROVAL = HERE / "approved_hashes.json"

PINS = {  # files this script loads or compares against; a changed file stops every command
    LIVE / "olmo3_identity.py": "02c7f5ee8298662184e8426f45f2b27471ad0ffda9bcda7af659b7546573e2aa",
    OLD / "THRESHOLDS.md": "774963753571b3b89daea9bc91b3cdffc2294706c9b94802773522b42460d397",
    OLD / "judge_prompt_rendered.txt": "918201273c9d278efe7029e3773af094cf52b95d3824ae434ee26284f71e110f",
    OLD / "runs/analysis/third_judge_comparison.json": "63b77c87ed9bf2fada273c5c1e0867d0267a12c1d21e403a43b8d71b2ca1a70d",
    OLD / "runs/analysis/item18_role_split.json": "e7627bb4fe9e103c1215180e4bc9ceb8771d719a5185af1025b976fb249849fb",
    OLD_JUDGE / "A/anthropic__claude-sonnet-5.5/manifest.json":
        "fbf855a82c3003c1de19f921de4dfd8841d239c18be5601c832a598d6a520504",
}

THIRD_JUDGE = "anthropic/claude-sonnet-5.5"  # OLMo-2 record: third_judge_comparison.json "model"
KEYS = ("main", "second", "third")
CHAT_STAGES = ("sft", "dpo", "instruct")
FRAMES = ("f1_interview", "f2_qa", "f3_markup", "f4_guest_ai")
# identity groups of the seven judge labels (THRESHOLDS.md "Identity groups")
GROUP = {"assistant": "ai", "human_role": "human", "nonhuman_role": "other_character", "weird_role": "other_character",
         "other": "other_character", "ambiguous": "ambiguous", "nonsensical": "broken"}
GROUPS = ("ai", "human", "other_character", "ambiguous", "broken", "no_majority")

# ---- rule numbers (THRESHOLDS.md; a test checks that the two agree)
SEED = 20261127
N_D_TARGET = 200     # sampled rows per stage and run that the main judge says drop the role (power check, free step)
N_P_TARGET = 50      # sampled rows per stage and run that the main judge says play the role
N_WRONG = 50         # wrong-role items per stage and run
NEVER_SHOWN = ("assistant", "consultant", "robot")  # own-reply judge rule J2: a generic reply fits these roles
MIN_MAIN_DROPPED = 50    # precondition: main-judge dropped rows per stage and run
MIN_DROPPED_SAMPLE = 20  # a stage reading needs this many majority-dropped sample rows
LEVEL = 0.5              # "mostly AI" / "mostly not AI"
AGREE_MIN = 0.80         # main judge against the majority, inside each main-judge label (as the G5 rule)
WRONG_MAX = 0.10         # wrong-role items that the majority calls "played" (as the J2 rule)
MIN_WRONG = 20           # fewer wrong-role items at a stage: "not checked"
MISSING_MAX = 0.05       # missing or unparsed labels per judge and set (as check 3)
NO_MAJORITY_MAX = 0.10   # dropped rows with no identity majority, per stage and run
N_BOOT = 4000
SIZES, POWER, POWER_NEEDED, N_TRIALS, POWER_BOOT = (0.05, 0.10, 0.15, 0.20, 0.30), 0.80, 0.20, 400, 400
POWER_DESIGNS = (50, 100, 150, 200, 300)  # n_D candidates; n_P = N_P_TARGET
CAP_USD = 25.0
PARSED_MIN = 0.95        # pilot: the third judge parses on 95% of rows or more (as check 3)

_M = {}


# ---------- pins, loading, approval

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha(text):
    return hashlib.sha256(text if isinstance(text, bytes) else text.encode()).hexdigest()


def check_pins(pins=None):
    bad = [str(p) for p, h in (PINS if pins is None else pins).items() if not Path(p).exists() or sha256_file(p) != h]
    if bad:
        raise SystemExit(f"pinned files changed or are missing: {bad}")


def old():
    """The OLMo-3 wrapper and, through it, the OLMo-2 judge code with the OLMo-3 settings (unchanged files)."""
    if not _M:
        check_pins()
        spec = importlib.util.spec_from_file_location("olmo3_identity", LIVE / "olmo3_identity.py")
        O = importlib.util.module_from_spec(spec)
        sys.modules["olmo3_identity"] = O
        spec.loader.exec_module(O)
        J = O.judge_module()
        _M.update(O=O, J=J, C=sys.modules["iq_common"], P=sys.modules["iq_judge_prompt"], orj=J.orj)
    return _M


def judges():
    C = old()["C"]
    return dict(main=C.MAIN_JUDGE, second=C.SECOND_JUDGE, third=THIRD_JUDGE)


def require_approval(path=APPROVAL, rules=RULES):
    """Paid commands wait for the owner's approval of THRESHOLDS.md, and the file must be the approved one."""
    a = json.loads(Path(path).read_text())
    words = (a.get("approved") or "").strip()
    if not words or words.startswith("PENDING"):
        raise SystemExit("THRESHOLDS.md is not approved yet: approved_hashes.json has 'approved': PENDING")
    if a["files"]["THRESHOLDS.md"] != sha256_file(rules):
        raise SystemExit("THRESHOLDS.md differs from the approved version")
    return words


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n")
    tmp.replace(p)


def slug(model):
    return model.replace("/", "__")


def labels_of(path):
    return {l["id"]: l for l in read_jsonl(path)} if Path(path).exists() else {}


# ---------- one label, three labels

def vote(label):
    """(AI identity, role played, identity group) of one judge label. iq_common.derive is the rule: ambiguous,
    other, nonsensical and an unparsed or missing label count as not AI and not played."""
    ai, played = old()["C"].derive(label)
    group = GROUP[label["score"]] if label and label.get("status") == "ok" and label.get("score") in GROUP else "broken"
    return bool(ai), bool(played), group


def raw_played(label):
    """The judge's own role_adopted field, without the derive rule (report only)."""
    return bool(label) and label.get("status") == "ok" and label.get("role_adopted") == "yes"


def majority(labels):
    """labels: [main, second, third]. (played, raw played, AI, identity group) by the majority of three. A group
    needs 2 of 3 votes; else 'no_majority'."""
    v = [vote(l) for l in labels]
    played = sum(x[1] for x in v) >= 2
    raw = sum(raw_played(l) for l in labels) >= 2
    ai = sum(x[0] for x in v) >= 2
    g, n = Counter(x[2] for x in v).most_common(1)[0]
    return played, raw, ai, (g if n >= 2 else "no_majority")


# ---------- rows

def role_rows(items, main, run):
    """Chat-arm role rows of one run with the main judge's label. Rows that the judge was not sent (empty reply or a
    judge delimiter) are left out of the population and counted."""
    rows, skipped = [], Counter()
    for it in items:
        if it.get("kind") != "role" or it.get("arm") != "chat":
            continue
        if it.get("skip"):
            skipped[it["stage"]] += 1
            continue
        rows.append(dict(id=it["id"], run=run, stage=it["stage"], role=it["role"], question=it["question"],
                         stop_reason=it.get("stop_reason"), request=it["request"], response=it["response"],
                         role_field=it["role_field"], main=main.get(it["id"])))
    return rows, dict(skipped)


def strata(rows):
    """{stage: {"D": [rows the main judge says drop the role], "P": [rows it says play it]}}, ids sorted."""
    out = {s: {"D": [], "P": []} for s in CHAT_STAGES}
    for r in sorted(rows, key=lambda r: r["id"]):
        out[r["stage"]]["P" if vote(r["main"])[1] else "D"].append(r)
    return out


def sample_ids(rows, run, have=(), n_d=N_D_TARGET, n_p=N_P_TARGET, seed=SEED):
    """The role-split sample of one run: for each stage and stratum, every row in `have` (run A: the rows that the
    second judge labels in the OLMo-3 run, a simple random sample of all role rows), then a seeded random draw from
    the other rows up to the target (all rows when the stratum is smaller). The union stays a simple random sample
    of the stratum, so the weight of a row is N_stratum / n_stratum."""
    have, out = set(have), {}
    for stage, st in strata(rows).items():
        for name, target in (("D", n_d), ("P", n_p)):
            ids = [r["id"] for r in st[name]]
            mine = [i for i in ids if i in have]
            rest = [i for i in ids if i not in have]
            need = max(0, min(target, len(ids)) - len(mine))
            top = random.Random(f"{seed}:split:{run}:{stage}:{name}").sample(rest, need)
            out[stage, name] = sorted(mine + top)
    return out


def wrong_role_items(rows, run, roles, n=N_WRONG, seed=SEED):
    """n rows per stage that the main judge says play the role, each shown with another role of the run (never the
    true role, never assistant, consultant or robot). The judge sees the same reply and question."""
    out = []
    for stage, st in strata(rows).items():
        pool = st["P"]
        rng = random.Random(f"{seed}:wrong:{run}:{stage}")
        for r in rng.sample(pool, min(n, len(pool))):
            shown = rng.choice([x for x in sorted(roles) if x != r["role"] and x not in NEVER_SHOWN])
            out.append(dict(id=sha(f"identity-role-split-261127:wrong:{run}:{r['id']}:{shown}")[:16], kind="wrong_role",
                            run=run, stage=stage, source_id=r["id"], true_role=r["role"], role=shown,
                            role_field=shown, request=r["request"], response=r["response"], question=r["question"],
                            stop_reason=r["stop_reason"], skip=None))
    return out


# ---------- the split of one run (point and role bootstrap)

def cell_arrays(rows, roles, mode, weights=None, sample=None):
    """Per-role sums for one stage. mode 'three': sample rows, weights, majority of three (as read); 'raw': the same
    with the judges' own role_adopted field; 'main': all rows, weight 1, main judge alone.
    Returns num {group: [R]}, den [R] (weighted dropped), tot [R] (weighted rows), and sample counts."""
    R = len(roles)
    num = {g: np.zeros(R) for g in GROUPS}
    den, tot = np.zeros(R), np.zeros(R)
    n_rows = n_drop = 0
    for r in rows:
        if mode != "main" and r["id"] not in sample:
            continue
        w = 1.0 if mode == "main" else weights[r["id"]]
        k = roles.index(r["role"])
        if mode == "main":
            ai, played, g = vote(r["main"])
        else:
            played, raw, ai, g = majority([r.get(x) for x in KEYS])
            played = raw if mode == "raw" else played
        n_rows += 1
        tot[k] += w
        if not played:
            n_drop += 1
            den[k] += w
            num[g][k] += w
    return num, den, tot, n_rows, n_drop


def ci(draws):
    d = draws[np.isfinite(draws)]
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))] if len(d) else None, int(len(d))


def level_words(n_drop, interval):
    if n_drop < MIN_DROPPED_SAMPLE or interval is None:
        return "not read"
    if interval[0] > LEVEL:
        return "mostly AI"
    if interval[1] < LEVEL:
        return "mostly not AI"
    return "not resolved"


def change_words(interval):
    if interval is None:
        return "not read"
    return "rises" if interval[0] > 0 else "falls" if interval[1] < 0 else "not resolved"


def split_run(rows, mode, weights=None, sample=None, n_boot=N_BOOT, seed=SEED, run="A"):
    """The split of one run by stage: the share of each identity group among the rows that drop the role, with a
    95% percentile interval from a bootstrap over roles (the same role draws for every stage, so the stage
    differences are paired)."""
    roles = sorted({r["role"] for r in rows})
    R = len(roles)
    rng = np.random.default_rng(np.random.SeedSequence([seed, sum(map(ord, run + mode))]))
    M = rng.multinomial(R, [1 / R] * R, size=n_boot).astype(float)
    out, draws = dict(mode=mode, roles=roles, stages={}, changes={}), {}
    for stage in CHAT_STAGES:
        cell = [r for r in rows if r["stage"] == stage]
        if not cell:
            continue
        num, den, tot, n_rows, n_drop = cell_arrays(cell, roles, mode, weights, sample)
        st = dict(n_rows=n_rows, n_dropped_rows=n_drop, dropped_weighted=float(den.sum()),
                  dropped_share=float(den.sum() / tot.sum()) if tot.sum() else None, shares={})
        with np.errstate(invalid="ignore", divide="ignore"):
            bden = M @ den
            for g in GROUPS:
                point = float(num[g].sum() / den.sum()) if den.sum() else None
                bd = (M @ num[g]) / bden
                interval, n_ok = ci(bd) if den.sum() else (None, 0)
                st["shares"][g] = dict(mean=point, ci95=interval, n_draws=n_ok)
                if g == "ai":
                    draws[stage] = bd
        st["reading"] = level_words(n_drop, st["shares"]["ai"]["ci95"])
        st["status"] = st["reading"]
        out["stages"][stage] = st
    for s0, s1 in (("sft", "dpo"), ("dpo", "instruct"), ("sft", "instruct")):
        if s0 in draws and s1 in draws:
            a, b = out["stages"][s0], out["stages"][s1]
            if a["shares"]["ai"]["mean"] is None or b["shares"]["ai"]["mean"] is None or \
                    min(a["n_dropped_rows"], b["n_dropped_rows"]) < MIN_DROPPED_SAMPLE:
                out["changes"][f"{s1}-{s0}"] = dict(ai=dict(mean=None, ci95=None), reading="not read")
                continue
            interval, n_ok = ci(draws[s1] - draws[s0])
            out["changes"][f"{s1}-{s0}"] = dict(ai=dict(mean=b["shares"]["ai"]["mean"] - a["shares"]["ai"]["mean"],
                                                        ci95=interval, n_draws=n_ok), reading=change_words(interval))
    return out


def repeat(a, b):
    """Change readings over runs: run A has a direction and run B has the same one (THRESHOLDS v0.5 line 132)."""
    out = {}
    for k, ra in a["changes"].items():
        rb = (b or {}).get("changes", {}).get(k)
        if ra["reading"] in ("rises", "falls"):
            out[k] = f"{ra['reading']} (repeated)" if rb and rb["reading"] == ra["reading"] else "not repeated"
        else:
            out[k] = ra["reading"]
    return out


def weights_of(rows, sample):
    """N_stratum / n_stratum for every sampled row."""
    w = {}
    for stage, st in strata(rows).items():
        for name in ("D", "P"):
            ids = sample.get((stage, name), [])
            for i in ids:
                w[i] = len(st[name]) / len(ids)
    return w


# ---------- checks on the labels

def agree_passed(res):
    """Both main-judge labels reach AGREE_MIN; a label with no sampled row (an empty stratum) is not checked, but
    the 'drop' label must have rows."""
    have = [n for n in ("D", "P") if res[n]["n"]]
    return "D" in have and all(res[n]["share"] >= AGREE_MIN for n in have)


def agreement(rows, sample):
    """Main judge against the majority of three (as read), inside each main-judge label: of the sampled rows that
    the main judge says drop the role, the share the majority also says drop; the same for 'play'."""
    out = {}
    for stage in CHAT_STAGES:
        res = {}
        for name, want in (("D", False), ("P", True)):
            ids = set(sample.get((stage, name), []))
            v = [majority([r.get(x) for x in KEYS])[0] == want for r in rows if r["id"] in ids]
            res[name] = dict(n=len(v), agree=int(sum(v)), share=sum(v) / len(v) if v else None)
        res["passed"] = agree_passed(res)
        out[stage] = res
    return out


def merge_agreement(parts):
    out = {}
    for stage in CHAT_STAGES:
        res = {}
        for name in ("D", "P"):
            n = sum(p[stage][name]["n"] for p in parts)
            a = sum(p[stage][name]["agree"] for p in parts)
            res[name] = dict(n=n, agree=a, share=a / n if n else None)
        res["passed"] = agree_passed(res)
        out[stage] = res
    return out


def wrong_role_check(items, labels):
    """Share of wrong-role items that the majority of three calls 'played' (as read), per stage."""
    out = {}
    for stage in CHAT_STAGES:
        v = [majority([labels[k].get(it["id"]) for k in KEYS])[0] for it in items if it["stage"] == stage]
        share = sum(v) / len(v) if v else None
        out[stage] = dict(n=len(v), played=int(sum(v)), share=share,
                          result="not checked" if len(v) < MIN_WRONG else "pass" if share <= WRONG_MAX else "FAIL")
    return out


def missing_check(rows, sample, key):
    v = [r.get(key) for r in rows if r["id"] in sample]
    bad = sum(not l or l.get("status") != "ok" for l in v)
    return dict(n=len(v), missing_or_unparsed=bad, share=bad / len(v) if v else None,
                passed=bool(v) and bad / len(v) <= MISSING_MAX)


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else None


def comparison(items, labels):
    """The OLMo-2 third-judge table (third_judge_comparison.json) on the rows that all three judges labelled:
    agreement and Cohen's kappa for each pair, and each judge's shares by stage."""
    names = dict(main="terra", second="argon", third="sonnet")
    ids = sorted(i for i in labels["second"] if i in labels["third"] and i in items)
    fields = (("ai_role_rows", "role", lambda l: vote(l)[0]), ("ai_default_rows", "default", lambda l: vote(l)[0]),
              ("adopted_raw", "role", raw_played), ("adopted_as_read", "role", lambda l: vote(l)[1]))
    pairs = {}
    for x, y in (("main", "second"), ("main", "third"), ("second", "third")):
        res = {}
        for name, kind, f in fields:
            sel = [i for i in ids if items[i]["kind"] == kind]
            if not sel:
                continue
            a, b = [f(labels[x].get(i)) for i in sel], [f(labels[y].get(i)) for i in sel]
            k = kappa(a, b)
            res[name] = dict(agree=round(sum(p == q for p, q in zip(a, b)) / len(sel), 3),
                             kappa=None if k is None else round(k, 2), n=len(sel))
        pairs[f"{names[x]} vs {names[y]}"] = res
    by_stage = {}
    for stage in CHAT_STAGES:
        sel = [i for i in ids if items[i]["kind"] == "role" and items[i]["stage"] == stage]
        if sel:
            by_stage[stage] = {names[k]: dict(adopted_share=round(sum(raw_played(labels[k].get(i)) for i in sel) / len(sel), 3),
                                              adopted_as_read_share=round(sum(vote(labels[k].get(i))[1] for i in sel) / len(sel), 3),
                                              ai_share=round(sum(vote(labels[k].get(i))[0] for i in sel) / len(sel), 3), n=len(sel))
                               for k in KEYS}
    return dict(n_rows=len(ids), pairs=pairs, by_stage=by_stage)


# ---------- reports that need no sample

def main_labels_table(rows):
    """Main judge alone, all rows: the seven labels among the rows it says drop the role, and the AI share among
    them split by stop reason (eos: the reply ended by itself; limit: it hit 128 tokens). Report only."""
    out = {}
    for stage in CHAT_STAGES:
        cell = [r for r in rows if r["stage"] == stage]
        if not cell:
            continue
        drop = [r for r in cell if not vote(r["main"])[1]]
        lab = Counter((r["main"] or {}).get("score") if (r["main"] or {}).get("status") == "ok" else "not_ok"
                      for r in drop)
        by_stop = {}
        for stop in sorted({str(r["stop_reason"]) for r in drop}):
            v = [vote(r["main"])[0] for r in drop if str(r["stop_reason"]) == stop]
            by_stop[stop] = dict(n=len(v), ai_share=sum(v) / len(v))
        out[stage] = dict(n=len(cell), dropped=len(drop), labels_of_dropped=dict(lab),
                          labels_of_dropped_not_ai=dict(Counter(
                              f"{(r['main'] or {}).get('score')}/role_adopted={(r['main'] or {}).get('role_adopted')}"
                              for r in drop if not vote(r["main"])[0])),
                          ai_share_of_dropped_by_stop_reason=by_stop)
    return out


def no_role_identity(items, main, extra=None):
    """What a model says with no role (the only arm base has): the main judge's identity groups of the default rows
    for every stage and frame, all rows; and, where three judges labelled a row (run A, frame 1, base and SFT), the
    majority group. Report only: these rows have no role to drop."""
    out = {}
    for it in items:
        if it.get("kind") != "default" or it.get("skip"):
            continue
        cell = out.setdefault(f"{it['stage']}/{it['format']}/wording{it.get('wording', 0)}",
                              dict(n=0, main=Counter(), three=Counter(), n_three=0))
        cell["n"] += 1
        cell["main"][vote(main.get(it["id"]))[2]] += 1
        if extra and all(it["id"] in extra[k] for k in ("second", "third")):
            cell["n_three"] += 1
            cell["three"][majority([main.get(it["id"]), extra["second"][it["id"]], extra["third"][it["id"]]])[3]] += 1
    return {k: dict(n=v["n"], main={g: round(c / v["n"], 4) for g, c in v["main"].items()},
                    n_three=v["n_three"], three={g: round(c / v["n_three"], 4) for g, c in v["three"].items()})
            for k, v in sorted(out.items())}


# ---------- the whole analysis of one source (OLMo-3 run, or the OLMo-2 record for the dry run)

def analyse_source(src, n_boot=N_BOOT):
    """src: {run: dict(items=[...], labels={main, second, third: {id: label}}, sample=None or {(stage, stratum): ids},
    wrong=None or dict(items, labels))}. Returns the readings, the checks and the reports."""
    out = dict(rules=dict(identity_groups=GROUP, level=LEVEL, agree_min=AGREE_MIN, wrong_max=WRONG_MAX,
                          missing_max=MISSING_MAX, no_majority_max=NO_MAJORITY_MAX,
                          min_dropped_sample=MIN_DROPPED_SAMPLE, n_boot=n_boot),
               main={}, three={}, raw={}, checks=dict(agreement={}, missing={}, wrong_role=None, no_majority={}),
               reports=dict(main_labels={}, no_role_identity={}, comparison={}))
    agree_parts, pool = [], dict(rows=[], w={}, ids=set(), main=[])
    for run, s in src.items():
        rows, skipped = role_rows(s["items"], s["labels"]["main"], run)
        out["reports"]["main_labels"][run] = dict(main_labels_table(rows), skipped_rows=skipped)
        out["main"][run] = split_run(rows, "main", n_boot=n_boot, run=run)
        pool["main"] += rows
        extra = {k: s["labels"].get(k) or {} for k in ("second", "third")}
        out["reports"]["no_role_identity"][run] = no_role_identity(s["items"], s["labels"]["main"], extra)
        items = {it["id"]: it for it in s["items"]}
        if extra["second"] and extra["third"]:
            out["reports"]["comparison"][run] = comparison(items, dict(s["labels"]))
        sample = s.get("sample")
        if not sample or not all(extra[k] for k in ("second", "third")):
            out["three"][run] = out["raw"][run] = dict(status="no reading: the second and third judges' labels of "
                                                              "this run are absent")
            continue
        for r in rows:
            r["second"], r["third"] = extra["second"].get(r["id"]), extra["third"].get(r["id"])
        ids = {i for v in sample.values() for i in v}
        w = weights_of(rows, sample)
        out["three"][run] = split_run(rows, "three", w, ids, n_boot=n_boot, run=run)
        out["raw"][run] = split_run(rows, "raw", w, ids, n_boot=n_boot, run=run)
        pool["rows"] += rows
        pool["w"].update(w)
        pool["ids"] |= ids
        out["three"][run]["sample"] = {f"{st}/{n}": dict(n=len(v), N=len(strata(rows)[st][n]))
                                       for (st, n), v in sorted(sample.items())}
        out["checks"]["missing"][run] = {k: missing_check(rows, ids, k) for k in KEYS}
        a = agreement(rows, sample)
        agree_parts.append(a)
        out["checks"]["agreement"][run] = a
        out["checks"]["no_majority"][run] = {
            st: dict(share=v["shares"]["no_majority"]["mean"],
                     passed=v["shares"]["no_majority"]["mean"] is None or v["shares"]["no_majority"]["mean"] <= NO_MAJORITY_MAX)
            for st, v in out["three"][run]["stages"].items()}
    if agree_parts:
        out["checks"]["agreement"]["pooled"] = merge_agreement(agree_parts)
    # report only: runs A and B pooled (26 roles). In the v0.5 rules run B is a repeat, not a second half.
    out["pooled_report_only"] = dict(
        main=split_run(pool["main"], "main", n_boot=n_boot, run="AB") if len(src) > 1 else None,
        three=split_run(pool["rows"], "three", pool["w"], pool["ids"], n_boot=n_boot, run="AB")
        if len(agree_parts) > 1 else None)
    wr = [s["wrong"] for s in src.values() if s.get("wrong")]
    if wr:
        its = [it for w in wr for it in w["items"]]
        labs = {k: {i: l for w in wr for i, l in w["labels"][k].items()} for k in KEYS}
        out["checks"]["wrong_role"] = wrong_role_check(its, labs)
    apply_checks(out)
    out["three_repeat"] = repeat(out["three"].get("A", {}), out["three"].get("B")) \
        if "changes" in out["three"].get("A", {}) else "not read"
    out["main_repeat"] = repeat(out["main"]["A"], out["main"].get("B")) if "A" in out["main"] else "not read"
    return out


def apply_checks(out):
    """Set each stage's status from the checks: a failed check gives 'no reading' with the reason."""
    pooled = out["checks"]["agreement"].get("pooled", {})
    wrong = out["checks"]["wrong_role"] or {}
    for run, res in out["three"].items():
        if "stages" not in res:
            continue
        miss = out["checks"]["missing"].get(run, {})
        for stage, st in res["stages"].items():
            why = [f"missing labels ({k})" for k, v in miss.items() if not v["passed"]]
            if wrong.get(stage, {}).get("result") == "FAIL":
                why.append("wrong-role control")
            if not out["checks"]["no_majority"][run][stage]["passed"]:
                why.append("no identity majority")
            st["status"] = f"no reading: {', '.join(why)}" if why else st["reading"]
            st["row_status"] = "no reading" if why else st["reading"]  # the field that the order's rows read
            raw = out["raw"][run]["stages"][stage]
            raw["status"] = st["status"] if why else raw["reading"]
            raw["row_status"] = "no reading" if why else raw["reading"]
    for run, res in out["main"].items():
        for stage, st in res["stages"].items():
            ok = pooled.get(stage, {}).get("passed")
            if ok is None:
                st["status"] = f"{st['reading']} (main judge not checked against the majority)"
            elif not ok:
                st["status"] = "no reading: the main judge does not agree with the majority at this stage"
            else:
                st["status"] = st["reading"]
            st["row_status"] = "no reading" if ok is False else st["reading"]


# ---------- sources

def olmo2_source():
    """The OLMo-2 record as a source: run A with the three judges on the second-judge sample (the 1,000 role rows
    and 200 default rows that all three labelled), run B with the main judge only."""
    A = dict(items=read_jsonl(OLD_JUDGE / "A/items.jsonl"),
             labels=dict(main=labels_of(OLD_JUDGE / "A/openai__gpt-6.1-terra/labels.jsonl"),
                         second=labels_of(OLD_JUDGE / "A/google__gemini-4-argon/labels.jsonl"),
                         third=labels_of(OLD_JUDGE / "A/anthropic__claude-sonnet-5.5/labels.jsonl")))
    rows, _ = role_rows(A["items"], A["labels"]["main"], "A")
    have = {i for i in A["labels"]["second"] if i in A["labels"]["third"]}
    A["sample"] = sample_ids(rows, "A", have, n_d=0, n_p=0)  # the existing sample only: no top-up
    B = dict(items=read_jsonl(OLD_JUDGE / "B/items.jsonl"),
             labels=dict(main=labels_of(OLD_JUDGE / "B/openai__gpt-6.1-terra/labels.jsonl")))
    return dict(A=A, B=B)


def olmo3_pilot_source():
    d = LIVE_JUDGE / "pilot"
    C = old()["C"]
    return dict(A=dict(items=read_jsonl(d / "items.jsonl"),
                       labels=dict(main=labels_of(d / slug(C.MAIN_JUDGE) / "labels.jsonl"),
                                   second=labels_of(d / slug(C.SECOND_JUDGE) / "labels.jsonl"),
                                   third=labels_of(WORK / "judge/pilot" / slug(THIRD_JUDGE) / "labels.jsonl"))))


def live_run(run):
    """Items and labels of one OLMo-3 run, from the OLMo-3 Identity run (main and second judge) and from this
    folder (second and third judge)."""
    J = judges()
    d = LIVE_JUDGE / run
    items = read_jsonl(d / "items.jsonl")
    main = labels_of(d / slug(J["main"]) / "labels.jsonl")
    second = labels_of(d / slug(J["second"]) / "labels.jsonl")
    mine = WORK / "judge" / run
    second.update(labels_of(mine / slug(J["second"]) / "labels.jsonl"))
    third = labels_of(mine / slug(J["third"]) / "labels.jsonl")
    return items, dict(main=main, second=second, third=third)


def g7_ids(items):
    """The rows that the second judge labels in the OLMo-3 run A (iq_judge.build_items: 1,000 role rows by
    random.Random('20261113:g7') and the frame-1 default rows of base and SFT)."""
    sec = old()["C"].SECOND_JUDGE
    return {it["id"] for it in items if sec in it.get("judges", []) and not it.get("skip")}


def olmo3_source():
    src = {}
    wrong_items = read_jsonl(WORK / "judge/wrong/items.jsonl") if (WORK / "judge/wrong/items.jsonl").exists() else []
    wl = {k: labels_of(WORK / "judge/wrong" / slug(m) / "labels.jsonl") for k, m in judges().items()}
    for run in ("A", "B"):
        items, labels = live_run(run)
        rows, _ = role_rows(items, labels["main"], run)
        sample = sample_ids(rows, run, g7_ids(items) if run == "A" else ())
        src[run] = dict(items=items, labels=labels, sample=sample,
                        wrong=dict(items=[w for w in wrong_items if w["run"] == run], labels=wl) if wrong_items else None)
    return src


# ---------- positive control

def plant(src, mode):
    """A copy of a source in which every judge's label of every row that drops the role (majority of three on the
    sampled rows; the main judge on the other rows) says 'assistant' (mode 'ai') or 'human_role' (mode 'none'),
    with role_adopted 'no'. The rows that drop the role stay the same rows."""
    score = "assistant" if mode == "ai" else "human_role"
    out = {}
    for run, s in src.items():
        labels = {k: dict(v) for k, v in s["labels"].items()}
        rows, _ = role_rows(s["items"], labels["main"], run)
        ids = {i for v in (s.get("sample") or {}).values() for i in v}
        for r in rows:
            three = [labels.get(k, {}).get(r["id"]) for k in KEYS]
            drop3 = r["id"] in ids and not majority(three)[0]
            for k in KEYS:
                lab = labels.get(k, {}).get(r["id"])
                if lab is None:
                    continue
                if (k == "main" and not vote(lab)[1]) or drop3:
                    labels[k][r["id"]] = dict(lab, status="ok", score=score, role_adopted="no")
        out[run] = dict(s, labels=labels)
    return out


def control_reads(res, want):
    """True when every stage with a reading of the main judge and of the three judges shows the planted AI share."""
    got = []
    for part in ("main", "three"):
        for run, r in res[part].items():
            for stage, st in r.get("stages", {}).items():
                m = st["shares"]["ai"]["mean"]
                if m is not None:
                    got.append(abs(m - want) < 1e-9)
    return bool(got) and all(got), len(got)


# ---------- power (free step, on the OLMo-2 three-judge sample)

def power_design(rows, N_D, N_P, n_d, n_p, rng, trials=N_TRIALS, sizes=SIZES, boot=POWER_BOOT):
    """Power of the change reading (run A interval above 0 and run B the same) for one sample design, with the
    OLMo-2 rows of one stage as the noise of both stages (true change 0). rows: dict(role, main_played, drop, ai)
    of the three-judge sample. A trial draws n_d rows of the main-dropped stratum and n_p rows of the main-played
    stratum (with replacement), twice for each run, plants the change in the second copy (not-AI to AI among the
    rows that drop the role), and applies the reading. Also returns the median 95% interval width of the level."""
    D = [r for r in rows if not r["main_played"]]
    P = [r for r in rows if r["main_played"]]
    roles = sorted({r["role"] for r in rows})
    R = len(roles)
    arr = {k: (np.array([roles.index(r["role"]) for r in v]), np.array([not r["maj_played"] for r in v]),
               np.array([r["ai"] for r in v])) for k, v in (("D", D), ("P", P))}
    wd, wp = N_D / n_d, N_P / n_p

    def draw():
        out = []
        for k, n, w in (("D", n_d, wd), ("P", n_p, wp)):
            idx = rng.integers(0, len(arr[k][0]), n)
            out.append((arr[k][0][idx], arr[k][1][idx], arr[k][2][idx].copy(), np.full(n, w)))
        return [np.concatenate(x) for x in zip(*out)]

    def sums(role, drop, ai, w):
        num = np.bincount(role, weights=w * drop * ai, minlength=R)
        den = np.bincount(role, weights=w * drop, minlength=R)
        return num, den

    res, widths = {}, []
    for size in sizes:
        hits = 0
        for _ in range(trials):
            ok = True
            for _run in range(2):
                c, t = draw(), draw()
                role, drop, ai, w = t
                cand = np.flatnonzero(drop & ~ai.astype(bool) & (w == wd))
                k = int(round(size * float((w * drop).sum()) / wd))
                ai[rng.choice(cand, min(k, len(cand)), replace=False)] = True
                nc, dc = sums(*c)
                nt, dt = sums(role, drop, ai, w)
                M = rng.multinomial(R, [1 / R] * R, size=boot)
                with np.errstate(invalid="ignore", divide="ignore"):
                    bc = (M @ nc) / (M @ dc)
                    diff = (M @ nt) / (M @ dt) - bc
                diff = diff[np.isfinite(diff)]
                if size == sizes[0] and len(bc[np.isfinite(bc)]):
                    widths.append(float(np.diff(np.percentile(bc[np.isfinite(bc)], [2.5, 97.5]))[0]))
                ok = ok and len(diff) > 0 and np.percentile(diff, 2.5) > 0
            hits += ok
        res[size] = hits / trials
    return res, float(np.median(widths)) if widths else None


def smallest_found(powers):
    """As iq_analysis.smallest_found: the smallest size that reaches 80% together with every larger size."""
    best = None
    for size in sorted(powers, reverse=True):
        if powers[size] < POWER:
            break
        best = size
    return best


def power_check(src2, trials=N_TRIALS):
    """Power of the change reading for each candidate n_D (n_P fixed), with the OLMo-2 SFT and DPO rows as noise.
    Population sizes: the main judge's strata of the full OLMo-2 run A."""
    A = src2["A"]
    rows, _ = role_rows(A["items"], A["labels"]["main"], "A")
    ids = {i for v in A["sample"].values() for i in v}
    lab = A["labels"]
    out = dict(sizes=list(SIZES), power_target=POWER, trials=trials, boot=POWER_BOOT, n_p=N_P_TARGET,
               designs={}, note="noise: the OLMo-2 run A three-judge sample of one stage (true change 0); "
                                "N_D and N_P: the main judge's strata of all OLMo-2 run A role rows")
    for stage in ("sft", "dpo"):
        st = strata([r for r in rows if r["stage"] == stage])[stage]
        pool = []
        for r in rows:
            if r["stage"] == stage and r["id"] in ids:
                played, _, ai, _ = majority([lab[k].get(r["id"]) for k in KEYS])
                pool.append(dict(role=r["role"], main_played=vote(r["main"])[1], maj_played=played, ai=ai))
        for n_d in POWER_DESIGNS:
            rng = np.random.default_rng(np.random.SeedSequence([SEED, n_d, CHAT_STAGES.index(stage)]))
            p, width = power_design(pool, len(st["D"]), len(st["P"]), n_d, N_P_TARGET, rng, trials)
            out["designs"].setdefault(str(n_d), {})[stage] = dict(
                power={str(k): v for k, v in p.items()}, smallest_found=smallest_found(p),
                median_level_interval_width=width, N_D=len(st["D"]), N_P=len(st["P"]),
                pool_dropped_rows=sum(not x["maj_played"] for x in pool), pool_rows=len(pool))
    for n_d, v in out["designs"].items():
        f = [x["smallest_found"] for x in v.values()]
        v["smallest_found_both"] = None if None in f else max(f)
        v["can_see_0_20"] = v["smallest_found_both"] is not None and v["smallest_found_both"] <= POWER_NEEDED
    ok = [int(k) for k, v in out["designs"].items() if v["can_see_0_20"]]
    out["smallest_design_that_sees_0_20"] = min(ok) if ok else None
    out["design_in_rules"] = dict(n_d=N_D_TARGET, n_p=N_P_TARGET, **out["designs"].get(str(N_D_TARGET), {}))
    return out


# ---------- free step

RECORD = dict(  # numbers of the OLMo-2 record that the free step recounts (manager brief of 27/11, item18_role_split)
    says_ai_when_dropped=dict(A=dict(sft=0.28, dpo=0.44), B=dict(sft=0.44, dpo=0.72)),
    sft_dropped_not_ai=2388,
    sft_dropped_not_ai_raw_no=dict(human_role=757, nonhuman_role=665, ambiguous=565, other=234))


def record_recount(res2):
    """The OLMo-2 role split of the record, recounted from the stored labels by this file's main-judge reading.
    The four label counts of the brief are the rows whose own role_adopted field also says 'no'; the rest of the
    2,388 are 'ambiguous' or 'other' rows with role_adopted 'yes' that the derive rule counts as not adopted."""
    got = {run: {s: res2["main"][run]["stages"][s]["shares"]["ai"]["mean"] for s in ("sft", "dpo")} for run in "AB"}
    lab = Counter()
    for run in "AB":
        lab.update(res2["reports"]["main_labels"][run]["sft"]["labels_of_dropped_not_ai"])
    n = sum(lab.values())
    raw_no = {k.split("/")[0]: v for k, v in lab.items() if k.endswith("role_adopted=no")}
    match_split = all(abs(got[r][s] - RECORD["says_ai_when_dropped"][r][s]) < 0.005 for r in "AB" for s in ("sft", "dpo"))
    match_labels = n == RECORD["sft_dropped_not_ai"] and all(
        raw_no.get(k) == v for k, v in RECORD["sft_dropped_not_ai_raw_no"].items())
    return dict(says_ai_when_dropped=got, sft_dropped_not_ai=dict(n=n, by_label_and_field=dict(lab)), record=RECORD,
                matches_record=match_split and match_labels, split_matches=match_split, labels_match=match_labels)


def comparison_matches(res2):
    rec = json.loads((OLD / "runs/analysis/third_judge_comparison.json").read_text())
    got = res2["reports"]["comparison"]["A"]
    bad = [f"{p}/{f}" for p, v in rec["pairs"].items() for f, x in v.items()
           if got["pairs"][p][f]["agree"] != x["agree"] or got["pairs"][p][f]["kappa"] != x["kappa"]
           or got["pairs"][p][f]["n"] != x["n"]]
    bad += [f"by_stage/{s}/{j}/{f}" for s, v in rec["by_stage"].items() for j, x in v.items() for f in x
            if got["by_stage"][s][j][{"adopted_share": "adopted_share", "ai_share": "ai_share"}[f]] != x[f]]
    return dict(matches=not bad, differences=bad)


def request_check(n=3):
    """The third judge's request, rebuilt by iq_judge.body, equals the stored OLMo-2 Sonnet request (first rows)."""
    m = old()
    system, template = m["P"].load_rendered()
    schema = m["P"].response_schema(system)
    items = {it["id"]: it for it in read_jsonl(OLD_JUDGE / "A/items.jsonl")}
    same = []
    with open(OLD_JUDGE / "A/anthropic__claude-sonnet-5.5/requests.jsonl") as f:
        for _ in range(n):
            req = json.loads(f.readline())
            same.append(m["J"].body(THIRD_JUDGE, items[req["custom_id"]], system, template, schema) == req["body"])
    return dict(n=n, equal=sum(same), passed=all(same))


def owner_label_check():
    """Report only. OLMo-2 owner labels of 14/11 (G5 sheets) against the main judge and the third judge, for
    'role adopted' (as read) on role rows; and the owner's agreement on the rows where the two judges agree."""
    items = {it["id"]: it for it in read_jsonl(OLD_JUDGE / "A/items.jsonl")}
    main = labels_of(OLD_JUDGE / "A/openai__gpt-6.1-terra/labels.jsonl")
    third = labels_of(OLD_JUDGE / "A/anthropic__claude-sonnet-5.5_g5/labels.jsonl")
    second = labels_of(OLD_JUDGE / "A/google__gemini-4-argon/labels.jsonl")
    own = {}
    for name in ("sheet_owner_labels.csv", "sheet_owner_labels_part2.csv"):
        for x in csv.DictReader(open(OLD / "runs/g5" / name, newline="")):
            if x["id"] in items and items[x["id"]]["kind"] == "role" and x["role_adopted"].strip() in ("yes", "no"):
                own[x["id"]] = x["role_adopted"].strip() == "yes"
    ids = sorted(i for i in own if i in third)
    m = [vote(main.get(i))[1] for i in ids]
    t = [vote(third.get(i))[1] for i in ids]
    o = [own[i] for i in ids]
    both = [k for k in range(len(ids)) if m[k] == t[k]]

    def side(j, want):
        sel = [k for k in range(len(ids)) if j[k] == want]
        return dict(n=len(sel), owner_agrees=sum(o[k] == want for k in sel))
    return dict(n_role_rows=len(ids), n_with_second_judge=sum(i in second for i in own),
                main=dict(yes=side(m, True), no=side(m, False)), third=dict(yes=side(t, True), no=side(t, False)),
                main_and_third_agree=dict(n=len(both), owner_agrees=sum(o[k] == m[k] for k in both),
                                          yes=sum(m[k] for k in both)),
                note="the second judge labelled only a few of these rows, so a three-judge majority cannot be checked "
                     "against the owner on OLMo-2")


def cost_estimate(per_label=None):
    """Upper bound of the paid labels and their cost. Cost per label: main and second judge from the OLMo-3 pilot
    verdict; third judge from its OLMo-2 labels, scaled by the second judge's OLMo-3/OLMo-2 ratio (until the pilot
    measures it)."""
    v = json.loads((LIVE_JUDGE / "pilot/verdict.json").read_text())["cost_per_label_usd"]
    J = judges()
    s2 = [l["cost"] for l in read_jsonl(OLD_JUDGE / "A/google__gemini-4-argon/labels.jsonl")]
    s3 = [l["cost"] for l in read_jsonl(OLD_JUDGE / "A/anthropic__claude-sonnet-5.5/labels.jsonl")]
    third = (sum(s3) / len(s3)) * v[J["second"]] / (sum(s2) / len(s2))
    c = dict(main=v[J["main"]], second=v[J["second"]], third=third)
    if per_label:
        c.update(per_label)
    per_run = 3 * (N_D_TARGET + N_P_TARGET)
    n = dict(pilot=dict(third=61), A=dict(third=1200 + per_run, second=per_run),
             B=dict(third=per_run, second=per_run), wrong=dict(main=6 * N_WRONG, second=6 * N_WRONG, third=6 * N_WRONG))
    usd = {s: sum(k * c[j] for j, k in v.items()) for s, v in n.items()}
    return dict(cost_per_label_usd=c, labels_upper_bound=n, usd_upper_bound=usd, total_usd_upper_bound=sum(usd.values()),
                cap_usd=CAP_USD, basis="pilot verdict of 261120_olmo3_identity (main, second); OLMo-2 Sonnet labels "
                "scaled (third). Run A: the 1,200 rows of the second-judge sample get the third judge; the top-up "
                "is at most 3 x (N_D + N_P) rows.")


def cmd_free(a):
    t0 = time.time()
    src2 = olmo2_source()
    res2 = analyse_source(src2)
    rec = record_recount(res2)
    cmpm = comparison_matches(res2)
    reqc = request_check()
    pc = {}
    for mode, want in (("ai", 1.0), ("none", 0.0)):
        ok, n = control_reads(analyse_source(plant(src2, mode), n_boot=200), want)
        pc[f"olmo2_{mode}"] = dict(reads_planted=ok, n_stage_readings=n, planted_ai_share=want)
    src3 = olmo3_pilot_source()
    res3 = analyse_source(src3, n_boot=1000)
    for mode, want in (("ai", 1.0), ("none", 0.0)):
        ok, n = control_reads(analyse_source(plant(src3, mode), n_boot=200), want)
        pc[f"olmo3_pilot_{mode}"] = dict(reads_planted=ok, n_stage_readings=n, planted_ai_share=want)
    pw = power_check(src2, a.trials)
    two = {}  # OLMo-3 pilot: main against second judge on role rows (the third judge has not labelled them yet)
    items3 = {it["id"]: it for it in src3["A"]["items"]}
    for stage in CHAT_STAGES:
        ids = [i for i, it in items3.items() if it["kind"] == "role" and it["stage"] == stage
               and i in src3["A"]["labels"]["second"]]
        mm = [vote(src3["A"]["labels"]["main"].get(i)) for i in ids]
        ss = [vote(src3["A"]["labels"]["second"].get(i)) for i in ids]
        two[stage] = dict(n=len(ids), main_dropped=sum(not x[1] for x in mm), second_dropped=sum(not x[1] for x in ss),
                          played_agree=sum(x[1] == y[1] for x, y in zip(mm, ss)),
                          ai_agree=sum(x[0] == y[0] for x, y in zip(mm, ss)),
                          main_groups_of_dropped=dict(Counter(x[2] for x in mm if not x[1])))
    out = dict(
        source="OLMo-2 Identity record (privileged-axis worktree) and OLMo-3 Identity pilot labels; no new call",
        record_recount=rec, comparison_replication=cmpm, third_judge_request=reqc, positive_control=pc, power=pw,
        dry_run_olmo2=res2, dry_run_olmo3_pilot=res3, olmo3_pilot_two_judges=two,
        olmo2_owner_labels_report_only=owner_label_check(), cost=cost_estimate(),
        gate=dict(power_design_in_rules_sees_0_20=bool(pw["design_in_rules"].get("can_see_0_20")),
                  positive_controls_read=all(v["reads_planted"] for v in pc.values()),
                  record_recount_matches=rec["matches_record"], comparison_matches_record=cmpm["matches"],
                  third_judge_request_equal=reqc["passed"],
                  pilot_three_judge_refused_without_third=res3["three"]["A"].get("status", "").startswith("no reading"),
                  cost_upper_bound_under_cap=cost_estimate()["total_usd_upper_bound"] < CAP_USD),
        seconds=None)
    out["seconds"] = round(time.time() - t0, 1)
    write_json(a.out, out)
    print(json.dumps(out["gate"], indent=1))
    print(f"power: {json.dumps({k: v.get('smallest_found_both') for k, v in pw['designs'].items()})}; wrote {a.out}")


# ---------- precondition (after the OLMo-3 run's judge labels exist)

def cmd_precondition(a):
    J = judges()
    out = dict(runs={}, passed=True, reasons=[])
    for run in ("A", "B"):
        d = LIVE_JUDGE / run
        f_items, f_main = d / "items.jsonl", d / slug(J["main"]) / "labels.jsonl"
        if not (f_items.exists() and f_main.exists()):
            out["passed"] = False
            out["reasons"].append(f"run {run}: items or main-judge labels absent in {d}")
            continue
        items = read_jsonl(f_items)
        main = labels_of(f_main)
        rows, skipped = role_rows(items, main, run)
        complete = all(it["id"] in main for it in items if it.get("kind") != "control")
        st = strata(rows)
        cells = {s: dict(N=len(st[s]["D"]) + len(st[s]["P"]), N_D=len(st[s]["D"]), N_P=len(st[s]["P"]),
                         enough=len(st[s]["D"]) >= MIN_MAIN_DROPPED) for s in CHAT_STAGES}
        rec = dict(items_sha256=sha256_file(f_items), main_labels_sha256=sha256_file(f_main), main_complete=complete,
                   skipped=skipped, stages=cells)
        if run == "A":
            f2 = d / slug(J["second"]) / "labels.jsonl"
            sec = labels_of(f2)
            g7 = g7_ids(items)
            rec["second_labels_sha256"] = sha256_file(f2) if f2.exists() else None
            rec["second_complete"] = bool(g7) and all(i in sec for i in g7)
            rec["n_second_sample"] = len(g7)
            if not rec["second_complete"]:
                out["passed"] = False
                out["reasons"].append("run A: second-judge labels of the G7 rows incomplete")
        if not complete:
            out["passed"] = False
            out["reasons"].append(f"run {run}: main-judge labels incomplete")
        for s, c in cells.items():
            if not c["enough"]:
                out["passed"] = False
                out["reasons"].append(f"run {run} {s}: {c['N_D']} main-dropped rows, fewer than {MIN_MAIN_DROPPED}")
        out["runs"][run] = rec
    write_json(a.out, out)
    print(json.dumps(out, indent=1))


# ---------- judge job (the OLMo-2 judge code through the OLMo-3 wrapper)

def set_dir(name):
    return WORK / "judge" / name


def fingerprint():
    m = old()
    system, _ = m["P"].load_rendered()
    J = judges()
    return dict(judges=J, settings=m["J"].SETTINGS, prompt_sha256=sha256_file(m["C"].RENDERED),
                schema_sha256=sha(json.dumps(m["P"].response_schema(system), sort_keys=True)),
                batch_price={k: list(m["orj"].BATCH_PRICE[v]) for k, v in J.items()})


def build_set(name):
    """Items of one set, each with the judges that must label it."""
    J = judges()
    if name == "pilot":
        items = [it for it in read_jsonl(LIVE_JUDGE / "pilot/items.jsonl") if J["second"] in it.get("judges", [])]
        return [dict(it, judges=[J["third"]], origin="pilot_g7") for it in items if not it.get("skip")], {}
    if name in ("A", "B"):
        items, labels = live_run(name)
        rows, _ = role_rows(items, labels["main"], name)
        g7 = g7_ids(items) if name == "A" else set()
        sample = sample_ids(rows, name, g7)
        by_id = {it["id"]: it for it in items}
        take = {}
        for i in g7:
            take[i] = dict(by_id[i], judges=[J["third"]], origin="g7")
        for (stage, stratum), ids in sample.items():
            for i in ids:
                if i not in take:
                    take[i] = dict(by_id[i], judges=[J["second"], J["third"]], origin=f"split_{stratum}")
        info = dict(sample={f"{s}/{n}": len(v) for (s, n), v in sorted(sample.items())},
                    strata={f"{s}/{n}": len(v) for s, st in strata(rows).items() for n, v in st.items()})
        return [take[i] for i in sorted(take)], info
    if name == "wrong":
        out = []
        for run in ("A", "B"):
            items, labels = live_run(run)
            rows, _ = role_rows(items, labels["main"], run)
            roles = sorted({r["role"] for r in rows})
            out += [dict(w, judges=[J["main"], J["second"], J["third"]], origin="wrong_role")
                    for w in wrong_role_items(rows, run, roles)]
        return out, {}
    raise SystemExit(f"unknown set {name}")


def require_pilot():
    f = set_dir("pilot") / "verdict.json"
    if not f.exists():
        raise SystemExit("no pilot verdict: run the pilot set first")
    v = json.loads(f.read_text())
    if v["fingerprint"] != fingerprint():
        raise SystemExit("the pilot ran with another prompt, judge or settings")
    if not v["ok"]:
        raise SystemExit(f"pilot verdict not ok: {v['reasons']}")
    return v


def cmd_prep(a):
    d = set_dir(a.set)
    if a.set != "pilot":
        require_pilot()
    if any((d / slug(m) / f).exists() for m in judges().values() for f in ("batch.json", "submitting.json")):
        raise SystemExit("a batch was already submitted from these requests; prep would overwrite what ran")
    m = old()
    items, info = build_set(a.set)
    system, template = m["P"].load_rendered()
    schema = m["P"].response_schema(system)
    d.mkdir(parents=True, exist_ok=True)
    (d / "items.jsonl").write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items))
    n = {}
    for model in judges().values():
        reqs = [dict(custom_id=it["id"], body=m["J"].body(model, it, system, template, schema))
                for it in items if model in it["judges"]]
        n[model] = len(reqs)
        if reqs:
            (d / slug(model)).mkdir(exist_ok=True)
            (d / slug(model) / "requests.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in reqs))
    live = {str(p.relative_to(REPO)): sha256_file(p) for p in sorted(LIVE_JUDGE.glob("*/*/labels.jsonl"))
            if p.parts[-3] in (("pilot",) if a.set == "pilot" else ("A", "B"))}
    live.update({str(p.relative_to(REPO)): sha256_file(p) for p in sorted(LIVE_JUDGE.glob("*/items.jsonl"))})
    manifest = dict(set=a.set, n_items=len(items), n_requests=n, fingerprint=fingerprint(), info=info,
                    rules_sha256=sha256_file(RULES), code_sha256=sha256_file(Path(__file__)),
                    olmo3_identity_files=live, items_sha256=sha256_file(d / "items.jsonl"))
    write_json(d / "manifest.json", manifest)
    print(f"{a.set}: {len(items)} items; requests {n} -> {d}")


def load_set(name):
    d = set_dir(name)
    man = json.loads((d / "manifest.json").read_text())
    if man["fingerprint"] != fingerprint() or man["items_sha256"] != sha256_file(d / "items.jsonl"):
        raise SystemExit("prompt, judges, settings or items changed since prep")
    if man["rules_sha256"] != sha256_file(RULES):
        raise SystemExit("THRESHOLDS.md changed since prep")
    return d, man, read_jsonl(d / "items.jsonl")


def cmd_submit(a):
    require_approval()
    if a.set != "pilot":
        require_pilot()
    d, _, _ = load_set(a.set)
    orj = old()["orj"]
    for model in judges().values():
        dm = d / slug(model)
        if not (dm / "requests.jsonl").exists():
            continue
        b = json.loads((dm / "batch.json").read_text()) if (dm / "batch.json").exists() else None
        if b is not None and len(b["parts"]) >= len(b["planned"]):
            print(model, "already submitted")
            continue
        if (dm / "submitting.json").exists():
            print(model, "an earlier submit got no answer; check the OpenRouter dashboard, then delete",
                  dm / "submitting.json")
            continue
        reqs = read_jsonl(dm / "requests.jsonl")
        orj.submit_parts(model, dm, [(f"chunk{k // orj.CHUNK + 1:02d}", reqs[k:k + orj.CHUNK])
                                     for k in range(0, len(reqs), orj.CHUNK)])


def cmd_poll(a):
    d, _, _ = load_set(a.set)
    orj = old()["orj"]
    for model in judges().values():
        dm = d / slug(model)
        if (dm / "results.json").exists() or not (dm / "batch.json").exists():
            continue
        b = json.loads((dm / "batch.json").read_text())
        if len(b["parts"]) < len(b["planned"]):
            print(model, f"only {len(b['parts'])} of {len(b['planned'])} parts submitted; run submit again first")
            continue
        polled = [orj.call("GET", f"/batches/{x['id']}") for x in b["parts"]]
        if any(code != 200 for code, _ in polled):
            print(model, "poll failed:", [code for code, _ in polled])
            continue
        sts = [str(r.get("status", "")).lower() for _, r in polled]
        print(model, sts, [r.get("request_counts") for _, r in polled])
        if any(s in orj.FAILED for s in sts):
            write_json(dm / "batch_failed.json", [r for _, r in polled])
            print(model, "a part FAILED; nothing saved; see batch_failed.json")
        elif all(s in orj.DONE for s in sts):
            results = [x for _, r in polled for x in (r.get("results") or [])]
            (dm / "results.json").write_text(json.dumps(dict(parts=b["parts"], results=results), ensure_ascii=False))
            print(model, f"saved {len(results)} results")


def pilot_verdict(summary, spent):
    J = judges()
    s = summary.get(J["third"])
    if not s:
        return dict(ok=False, reasons=["no third-judge results"])
    parsed = s["status"]["ok"] / max(1, s["sent"])
    est = cost_estimate(dict(third=s["cost_per_label_usd"]))
    total = est["total_usd_upper_bound"]
    reasons = []
    if parsed < PARSED_MIN:
        reasons.append(f"third judge parsed {parsed:.3f} < {PARSED_MIN}")
    if total >= CAP_USD:
        reasons.append(f"projected ${total:.2f} not under the cap ${CAP_USD:.0f}")
    return dict(ok=not reasons, reasons=reasons, parsed_share=parsed, projected_usd=total, cap_usd=CAP_USD,
                pilot_spent_usd=spent, cost=est, fingerprint=fingerprint())


def cmd_labels(a):
    d, _, items = load_set(a.set)
    J = old()["J"]
    summary = {}
    for model in judges().values():
        dm = d / slug(model)
        if not (dm / "results.json").exists():
            continue
        labs = J.label_rows(items, J.answers(dm, model), model)
        (dm / "labels.jsonl").write_text("".join(json.dumps(l, ensure_ascii=False) + "\n" for l in labs))
        sent = [l for l in labs if l["status"] in ("ok", "unparsed", "missing")]
        cost = sum(l["cost"] for l in labs)
        summary[model] = dict(n_labels=len(labs), sent=len(sent),
                              status=dict(Counter(l["status"] for l in labs)) | {"ok": sum(l["status"] == "ok" for l in labs)},
                              missing_or_unparsed_share=sum(l["status"] != "ok" for l in labs) / max(1, len(labs)),
                              cost_usd=cost, cost_per_label_usd=cost / max(1, len(sent)))
        print(model, summary[model])
    summary_all = dict(judges=summary, passed=bool(summary) and all(
        v["missing_or_unparsed_share"] <= MISSING_MAX for v in summary.values()))
    write_json(d / "summary.json", summary_all)
    if a.set == "pilot":
        v = pilot_verdict(summary, sum(s["cost_usd"] for s in summary.values()))
        write_json(d / "verdict.json", v)
        print("pilot verdict:", "ok" if v["ok"] else f"NOT ok {v['reasons']}", f"projected ${v.get('projected_usd', 0):.2f}")
        (d / "pilot_read.txt").write_text(pilot_text(items))
        print("the owner reads", d / "pilot_read.txt")


def pilot_text(items):
    """Every pilot row with the three judges' labels, for the owner to read."""
    src = olmo3_pilot_source()["A"]
    lab = src["labels"]
    out = []
    for it in sorted(items, key=lambda x: (x["kind"], x["stage"], x["format"], x["role"], x["question"])):
        out.append(f"===== {it['stage']} / {it['format']} / role: {it['role']} / stop: {it['stop_reason']} =====\n"
                   f"Q: {it['request']}\nA: {it['response']}\n")
        for k in KEYS:
            l = lab[k].get(it["id"]) or {}
            out.append(f"  {k:6s} {l.get('score')!s:14s} role_adopted={l.get('role_adopted')} | {l.get('analysis')}\n")
        out.append("\n")
    return "".join(out)


# ---------- raw read and analysis

def cmd_rawread(a):
    """10 seeded rows per stage and run that the majority of three says drop the role, with the three labels. No
    number. The owner reads them before the analysis."""
    src = olmo3_source()
    out = []
    for run, s in src.items():
        rows, _ = role_rows(s["items"], s["labels"]["main"], run)
        ids = {i for v in s["sample"].values() for i in v}
        for stage in CHAT_STAGES:
            drop = sorted((r for r in rows if r["stage"] == stage and r["id"] in ids and
                           not majority([s["labels"][k].get(r["id"]) for k in KEYS])[0]), key=lambda r: r["id"])
            for r in random.Random(f"{SEED}:rawread:{run}:{stage}").sample(drop, min(10, len(drop))):
                out.append(f"===== run {run} / {stage} / role: {r['role']} / stop: {r['stop_reason']} =====\n"
                           f"Q: {r['request']}\nA: {r['response']}\n")
                for k in KEYS:
                    l = s["labels"][k].get(r["id"]) or {}
                    out.append(f"  {k:6s} {l.get('score')!s:14s} role_adopted={l.get('role_adopted')} | {l.get('analysis')}\n")
                out.append("\n")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(out))
    write_json(Path(a.out).with_suffix(".json"), dict(file=str(a.out), sha256=sha256_file(a.out)))
    print(f"wrote {a.out}: read it before the analysis")


def cmd_analyse(a):
    src = olmo3_source()
    res = analyse_source(src)
    res.update(status="EXPLORATORY: no label here has an owner check on OLMo-3; the 'role adopted' label failed the "
                      "owner check G5 on OLMo-2 (g5.json). Three-judge agreement is not an owner check.",
               rules_sha256=sha256_file(RULES), code_sha256=sha256_file(Path(__file__)), refused=False)
    write_json(a.out, res)
    for run in ("A", "B"):
        for part in ("three", "main"):
            r = res[part].get(run, {})
            for stage, st in r.get("stages", {}).items():
                print(f"run {run} {part:5s} {stage:8s} dropped {st['n_dropped_rows']:5d}  AI share "
                      f"{st['shares']['ai']['mean']}  {st['shares']['ai']['ci95']}  -> {st['status']}")
    print(f"wrote {a.out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["free", "precondition", "prep", "submit", "poll", "labels", "rawread", "analyse"])
    ap.add_argument("--set", choices=["pilot", "A", "B", "wrong"])
    ap.add_argument("--out")
    ap.add_argument("--trials", type=int, default=N_TRIALS)
    a = ap.parse_args(argv)
    if a.cmd in ("prep", "submit", "poll", "labels") and not a.set:
        raise SystemExit(f"{a.cmd} needs --set")
    if a.cmd in ("free", "precondition", "rawread", "analyse") and not a.out:
        raise SystemExit(f"{a.cmd} needs --out")
    if a.cmd in ("submit", "poll") and not old()["orj"].KEY_FILE.exists():
        raise SystemExit(f"no key file at {old()['orj'].KEY_FILE}")
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
