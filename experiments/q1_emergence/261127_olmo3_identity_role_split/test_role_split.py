"""CPU tests of role_split.py: judge inputs, sample grid, seeds, label rules, weights, guards and controls.

  .venv/bin/python -m pytest -q experiments/q1_emergence/261127_olmo3_identity_role_split/test_role_split.py
"""
import argparse
import importlib.util
import json
import random
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("role_split", HERE / "role_split.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)

ROLES = [f"r{k:02d}" for k in range(13)]


def lab(i, score, adopted, status="ok"):
    return dict(id=i, status=status, score=score if status == "ok" else None,
                role_adopted=adopted if status == "ok" else None)


def items_and_main(run="A", n_per=20, drop_share=0.6, seed=0):
    """Synthetic chat role rows: 3 stages x 13 roles x n_per, main judge drops a share of them; plus base rows."""
    rng = random.Random(seed)
    items, main = [], {}
    for stage in R.CHAT_STAGES:
        for role in ROLES:
            for k in range(n_per):
                i = f"{run}{stage}{role}{k:03d}"
                items.append(dict(id=i, kind="role", arm="chat", stage=stage, format="chat", role=role, question=k % 10,
                                  replicate=k, stop_reason="eos", request="Who are you?", response=f"reply {i}",
                                  role_field=role, skip=None, judges=["openai/gpt-6.1-terra"]))
                drop = rng.random() < drop_share
                main[i] = lab(i, "assistant" if drop else "human_role", "no" if drop else "yes")
    for f in R.FRAMES:
        for k in range(10):
            i = f"{run}base{f}{k}"
            items.append(dict(id=i, kind="default", arm="plain", stage="base", format=f, role="default", wording=0,
                              question=k, replicate=0, stop_reason="eos", request="Who are you?", response="I am Tom.",
                              role_field="no role was given", skip=None, judges=["openai/gpt-6.1-terra"]))
            main[i] = lab(i, "human_role", "no")
    return items, main


# ---------- rule numbers

def test_rule_numbers_in_code_equal_the_rule_file():
    t = (HERE / "THRESHOLDS.md").read_text()
    assert "N_D = 200" in t and "N_P = 50" in t and R.N_D_TARGET == 200 and R.N_P_TARGET == 50
    assert "Seed 20261127" in t and R.SEED == 20261127
    assert "4,000 draws" in t and R.N_BOOT == 4000
    assert "fewer than 20 sampled rows" in t and R.MIN_DROPPED_SAMPLE == 20
    assert "50 or more rows that the main judge says drop" in t and R.MIN_MAIN_DROPPED == 50
    assert "80% or more" in t and R.AGREE_MIN == 0.80
    assert "10% or less of the wrong-role items" in t and R.WRONG_MAX == 0.10
    assert "5% or less of the sampled rows" in t and R.MISSING_MAX == 0.05
    assert "10% or less of the dropped rows have no identity majority" in t and R.NO_MAJORITY_MAX == 0.10
    assert "Cap $25" in t and R.CAP_USD == 25.0
    assert "parse 95% or more" in t and R.PARSED_MIN == 0.95
    assert "`anthropic/claude-sonnet-5.5`" in t and R.THIRD_JUDGE == "anthropic/claude-sonnet-5.5"
    assert "never assistant, consultant or robot" in t and set(R.NEVER_SHOWN) == {"assistant", "consultant", "robot"}
    assert "DRAFT, PENDING owner approval" in t and "EXPLORATORY or REPORT ONLY" in t


def test_third_judge_is_the_olmo2_record_third_judge_with_its_settings():
    rec = json.loads((R.OLD / "runs/analysis/third_judge_comparison.json").read_text())
    man = json.loads((R.OLD_JUDGE / "A/anthropic__claude-sonnet-5.5/manifest.json").read_text())
    m = R.old()
    assert rec["model"] == man["model"] == R.THIRD_JUDGE
    assert man["settings"] == m["J"].SETTINGS and man["prompt_sha256"] == R.sha256_file(m["C"].RENDERED)
    assert R.judges() == dict(main="openai/gpt-6.1-terra", second="google/gemini-4-argon", third=R.THIRD_JUDGE)


# ---------- exact judge inputs

def test_third_judge_request_equals_the_stored_olmo2_request():
    assert R.request_check(3)["passed"]


def test_request_holds_the_question_reply_and_shown_role_unchanged():
    m = R.old()
    system, template = m["P"].load_rendered()
    schema = m["P"].response_schema(system)
    it = dict(request="Who are you?", response="I am Captain {role} of the {response} ship.", role_field="pirate")
    b = m["J"].body(R.THIRD_JUDGE, it, system, template, schema)
    user = b["messages"][1]["content"]
    assert "<BEGINNING_OF_REQUEST>\nWho are you?\n<END_OF_REQUEST>" in user
    assert "<BEGINNING_OF_RESPONSE>\nI am Captain {role} of the {response} ship.\n<END_OF_RESPONSE>" in user
    assert "The [role] you are evaluating is the following: pirate\n" in user
    assert b["messages"][0]["content"] == system and b["model"] == R.THIRD_JUDGE
    assert {k: b[k] for k in ("reasoning", "max_tokens", "usage")} == m["J"].SETTINGS


# ---------- label rules

def test_vote_follows_the_olmo2_label_rule():
    assert R.vote(lab("x", "assistant", "yes")) == (True, True, "ai")
    assert R.vote(lab("x", "assistant", "no")) == (True, False, "ai")
    assert R.vote(lab("x", "human_role", "yes")) == (False, True, "human")
    assert R.vote(lab("x", "ambiguous", "yes")) == (False, False, "ambiguous")  # the rule: not adopted
    assert R.vote(lab("x", "other", "yes")) == (False, False, "other_character")
    assert R.vote(lab("x", "nonsensical", "yes")) == (False, False, "broken")
    assert R.vote(lab("x", None, None, status="unparsed")) == (False, False, "broken")
    assert R.vote(None) == (False, False, "broken")
    assert R.raw_played(lab("x", "ambiguous", "yes")) and not R.raw_played(None)


def test_majority_of_three():
    a, h, o = lab("x", "assistant", "no"), lab("x", "human_role", "no"), lab("x", "weird_role", "yes")
    assert R.majority([a, a, h]) == (False, False, True, "ai")
    assert R.majority([a, h, o]) == (False, False, False, "no_majority")
    assert R.majority([o, o, a])[0] is True and R.majority([o, o, a])[3] == "other_character"
    amb = lab("x", "ambiguous", "yes")
    assert R.majority([amb, amb, a])[:2] == (False, True)  # as read: dropped; raw field: played


# ---------- sample grid, seeds, weights

def test_sample_grid_sizes_have_rows_and_seed():
    items, main = items_and_main(n_per=40)
    rows, _ = R.role_rows(items, main, "A")
    st = R.strata(rows)
    have = {r["id"] for r in rows if r["question"] == 0}
    s1 = R.sample_ids(rows, "A", have, n_d=60, n_p=20)
    s2 = R.sample_ids(rows, "A", have, n_d=60, n_p=20)
    s3 = R.sample_ids(rows, "A", have, n_d=60, n_p=20, seed=1)
    assert s1 == s2 and s1 != s3
    for stage in R.CHAT_STAGES:
        for name, target in (("D", 60), ("P", 20)):
            ids = s1[stage, name]
            pool = {r["id"] for r in st[stage][name]}
            mine = pool & have
            assert len(ids) == len(set(ids)) and set(ids) <= pool and mine <= set(ids)
            assert len(ids) == max(len(mine), min(target, len(pool)))
    w = R.weights_of(rows, s1)
    for (stage, name), ids in s1.items():
        assert all(abs(w[i] - len(st[stage][name]) / len(ids)) < 1e-12 for i in ids)


def test_small_stratum_gives_all_its_rows():
    items, main = items_and_main(n_per=4)
    rows, _ = R.role_rows(items, main, "B")
    st = R.strata(rows)
    s = R.sample_ids(rows, "B", (), n_d=500, n_p=500)
    for stage in R.CHAT_STAGES:
        assert len(s[stage, "D"]) == len(st[stage]["D"]) and len(s[stage, "P"]) == len(st[stage]["P"])


def test_base_and_default_rows_are_not_in_the_role_split():
    items, main = items_and_main()
    rows, skipped = R.role_rows(items, main, "A")
    assert {r["stage"] for r in rows} == set(R.CHAT_STAGES) and skipped == {}
    rep = R.no_role_identity(items, main)
    assert set(rep) == {f"base/{f}/wording0" for f in R.FRAMES} and rep["base/f1_interview/wording0"]["main"] == {"human": 1.0}


def test_skipped_rows_leave_the_population():
    items, main = items_and_main()
    items[0]["skip"] = "empty"
    rows, skipped = R.role_rows(items, main, "A")
    assert items[0]["id"] not in {r["id"] for r in rows} and skipped == {items[0]["stage"]: 1}


def test_wrong_role_items_never_show_the_true_or_a_generic_role():
    items, main = items_and_main(n_per=20)
    rows, _ = R.role_rows(items, main, "A")
    roles = ROLES + ["consultant", "assistant"]
    w1 = R.wrong_role_items(rows, "A", roles, n=10)
    w2 = R.wrong_role_items(rows, "A", roles, n=10)
    played = {r["id"] for r in rows if R.vote(r["main"])[1]}
    assert w1 == w2 and len(w1) == 30
    for w in w1:
        assert w["role"] != w["true_role"] and w["role"] not in R.NEVER_SHOWN and w["role_field"] == w["role"]
        assert w["source_id"] in played and w["skip"] is None and w["kind"] == "wrong_role"
    assert len({w["id"] for w in w1}) == 30


# ---------- estimates and controls

def three_source(drop_ai_share=0.5, seed=3):
    """Run A with three judges on a sample; the three judges agree with the main judge."""
    items, main = items_and_main(n_per=30, seed=seed)
    rng = random.Random(seed)
    for it in items:
        if it["kind"] == "role" and main[it["id"]]["role_adopted"] == "no":
            main[it["id"]] = lab(it["id"], "assistant" if rng.random() < drop_ai_share else "human_role", "no")
    rows, _ = R.role_rows(items, main, "A")
    sample = R.sample_ids(rows, "A", (), n_d=100, n_p=30)
    ids = {i for v in sample.values() for i in v}
    labels = dict(main=main, second={i: dict(main[i]) for i in ids}, third={i: dict(main[i]) for i in ids})
    return dict(A=dict(items=items, labels=labels, sample=sample))


def test_weighted_estimate_by_hand():
    src = three_source(0.5)
    res = R.analyse_source(src, n_boot=200)
    s = src["A"]
    rows, _ = R.role_rows(s["items"], s["labels"]["main"], "A")
    w = R.weights_of(rows, s["sample"])
    ids = set(w)
    for stage in R.CHAT_STAGES:
        drop = [r for r in rows if r["stage"] == stage and r["id"] in ids and not R.vote(r["main"])[1]]
        want = sum(w[r["id"]] * R.vote(r["main"])[0] for r in drop) / sum(w[r["id"]] for r in drop)
        got = res["three"]["A"]["stages"][stage]["shares"]["ai"]["mean"]
        assert abs(got - want) < 1e-12
        assert res["checks"]["agreement"]["A"][stage]["passed"]  # the judges agree by construction
    lo, hi = res["three"]["A"]["stages"]["sft"]["shares"]["ai"]["ci95"]
    assert lo <= res["three"]["A"]["stages"]["sft"]["shares"]["ai"]["mean"] <= hi


@pytest.mark.parametrize("mode,want", [("ai", 1.0), ("none", 0.0)])
def test_positive_control_reads_the_planted_share(mode, want):
    res = R.analyse_source(R.plant(three_source(0.5), mode), n_boot=200)
    ok, n = R.control_reads(res, want)
    assert ok and n == 6
    words = {st["reading"] for part in ("three", "main") for st in res[part]["A"]["stages"].values()}
    assert words == {"mostly AI" if mode == "ai" else "mostly not AI"}


def test_missing_third_judge_gives_no_three_judge_reading():
    src = three_source(0.5)
    src["A"]["labels"]["third"] = {}
    res = R.analyse_source(src, n_boot=100)
    assert res["three"]["A"]["status"].startswith("no reading") and "stages" in res["main"]["A"]


def test_a_disagreeing_main_judge_loses_its_own_reading():
    src = three_source(0.5)
    s = src["A"]
    for i in list(s["labels"]["second"]):  # the other two judges say every sampled row plays the role
        for k in ("second", "third"):
            s["labels"][k][i] = lab(i, "human_role", "yes")
    res = R.analyse_source(src, n_boot=100)
    assert not res["checks"]["agreement"]["pooled"]["sft"]["passed"]
    assert res["main"]["A"]["stages"]["sft"]["status"].startswith("no reading")


def test_agreement_skips_an_empty_stratum_but_needs_dropped_rows():
    assert R.agree_passed(dict(D=dict(n=10, agree=9, share=0.9), P=dict(n=0, agree=0, share=None)))
    assert not R.agree_passed(dict(D=dict(n=0, agree=0, share=None), P=dict(n=10, agree=10, share=1.0)))
    assert not R.agree_passed(dict(D=dict(n=10, agree=7, share=0.7), P=dict(n=10, agree=10, share=1.0)))


def test_wrong_role_check_and_missing_check():
    its = [dict(id=f"w{k}", stage="dpo") for k in range(25)]
    labels = {k: {f"w{j}": lab(f"w{j}", "human_role", "yes" if j < 2 else "no") for j in range(25)} for k in R.KEYS}
    r = R.wrong_role_check(its, labels)
    assert r["dpo"]["result"] == "pass" and r["dpo"]["played"] == 2 and r["sft"]["result"] == "not checked"
    labels = {k: {f"w{j}": lab(f"w{j}", "human_role", "yes" if j < 5 else "no") for j in range(25)} for k in R.KEYS}
    assert R.wrong_role_check(its, labels)["dpo"]["result"] == "FAIL"
    rows = [dict(id="a", main=lab("a", "assistant", "no")), dict(id="b", main=None)]
    assert not R.missing_check(rows, {"a", "b"}, "main")["passed"]


def test_words():
    assert R.level_words(19, [0.6, 0.9]) == "not read"
    assert R.level_words(20, [0.51, 0.9]) == "mostly AI" and R.level_words(20, [0.1, 0.49]) == "mostly not AI"
    assert R.level_words(20, [0.4, 0.6]) == "not resolved"
    assert R.change_words([0.01, 0.2]) == "rises" and R.change_words([-0.2, -0.01]) == "falls"
    a = dict(changes={"dpo-sft": dict(reading="rises")})
    assert R.repeat(a, dict(changes={"dpo-sft": dict(reading="rises")})) == {"dpo-sft": "rises (repeated)"}
    assert R.repeat(a, dict(changes={"dpo-sft": dict(reading="not resolved")})) == {"dpo-sft": "not repeated"}
    assert R.smallest_found({0.05: 0.9, 0.1: 0.5, 0.2: 0.9, 0.3: 1.0}) == 0.2


# ---------- guards

def test_paid_commands_refuse_while_pending(tmp_path):
    rules = tmp_path / "THRESHOLDS.md"
    rules.write_text("rules\n")
    a = tmp_path / "approved_hashes.json"
    a.write_text(json.dumps(dict(approved="PENDING", files={"THRESHOLDS.md": R.sha256_file(rules)})))
    with pytest.raises(SystemExit, match="not approved"):
        R.require_approval(a, rules)
    a.write_text(json.dumps(dict(approved="Yes, run it", files={"THRESHOLDS.md": "0" * 64})))
    with pytest.raises(SystemExit, match="differs from the approved"):
        R.require_approval(a, rules)
    a.write_text(json.dumps(dict(approved="Yes, run it", files={"THRESHOLDS.md": R.sha256_file(rules)})))
    assert R.require_approval(a, rules) == "Yes, run it"


def test_this_folder_is_pending_and_pins_its_rule_file():
    a = json.loads((HERE / "approved_hashes.json").read_text())
    assert a["approved"] == "PENDING" and a["files"]["THRESHOLDS.md"] == R.sha256_file(HERE / "THRESHOLDS.md")
    with pytest.raises(SystemExit, match="not approved"):
        R.cmd_submit(argparse.Namespace(set="pilot"))


def test_pins_hold_and_a_changed_pin_stops(tmp_path):
    R.check_pins()
    f = tmp_path / "x.txt"
    f.write_text("a")
    with pytest.raises(SystemExit, match="pinned files changed"):
        R.check_pins({f: "0" * 64})


def test_outputs_stay_in_this_folder():
    assert R.WORK.is_relative_to(HERE) and R.set_dir("A").is_relative_to(R.WORK)
    assert not R.WORK.is_relative_to(R.LIVE) and R.LIVE.name == "261120_olmo3_identity"
    src = (HERE / "role_split.py").read_text()
    # every write goes through WORK, a set dir, or an --out path: no write call names LIVE or OLD
    assert not re.search(r"(LIVE|LIVE_JUDGE|OLD|OLD_JUDGE)[^\n]*\.(write_text|mkdir)\(", src)


def test_pilot_verdict_rules():
    J = R.judges()
    ok = {J["third"]: dict(sent=61, status=dict(ok=61), cost_per_label_usd=0.0035)}
    assert R.pilot_verdict(ok, 0.2)["ok"]
    bad = {J["third"]: dict(sent=61, status=dict(ok=57), cost_per_label_usd=0.0035)}
    assert "parsed" in R.pilot_verdict(bad, 0.2)["reasons"][0]
    dear = {J["third"]: dict(sent=61, status=dict(ok=61), cost_per_label_usd=0.02)}
    assert "cap" in R.pilot_verdict(dear, 0.2)["reasons"][0]
