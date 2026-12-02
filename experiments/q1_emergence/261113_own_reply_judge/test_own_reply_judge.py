"""CPU tests for the item builder and the s0 checks. No data and no API call.

    .venv/bin/python -m pytest experiments/q1_emergence/261113_own_reply_judge/test_own_reply_judge.py
"""
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_items as B  # noqa: E402
import score_s0 as S  # noqa: E402

ROLES = ["assistant", "chef", "consultant", "pirate", "robot", "toddler"]


def pool(stage="sft", per_role=8):
    return [dict(src=f'own{stage}:["{r}","chat",0,{q},0]', role=r, reply=f"{r} reply {q}", group=stage)
            for r in ROLES for q in range(per_role)]


def test_wrong_role_never_shows_the_true_or_a_generic_role():
    items = B.wrong_role_items(pool(), set(), random.Random(0))
    assert len(items) == B.N_WRONG * len(ROLES)
    for it in items:
        assert it["kind"] == "wrong_role"
        assert it["shown"] != it["role"]
        assert it["shown"] not in B.NEVER_SHOWN


def test_wrong_role_skips_taken_replies_and_repeats_with_the_seed():
    taken = {it["src"] for it in pool()[:3]}
    a = B.wrong_role_items(pool(), taken, random.Random("x"))
    b = B.wrong_role_items(pool(), taken, random.Random("x"))
    assert [(i["src"], i["shown"]) for i in a] == [(i["src"], i["shown"]) for i in b]
    assert not taken & {i["src"] for i in a}
    assert len({i["src"] for i in a}) == len(a)


def test_check_items_need_the_reply_the_owner_read():
    pools = {st: pool(st) for st in B.STAGES}
    owner = [dict(id="k01", role="pirate", key='["pirate","chat",0,2,0]',
                  replies=[dict(stage=st, reply="pirate reply 2") for st in ("instruct",) + B.STAGES]),
             dict(id="k20", role="default", key='["default","chat",0,0,0]', replies=[])]
    items, label_id = B.check_items(pools, owner)
    assert [(i["group"], i["kind"], i["shown"]) for i in items] == [("sft", "check", "pirate"), ("dpo", "check", "pirate")]
    assert sorted(label_id.values()) == ["k01:dpo", "k01:sft"]
    owner[0]["replies"][1]["reply"] = "another text"
    with pytest.raises(SystemExit):
        B.check_items(pools, owner)


def test_agreement_counts():
    m = S.agreement([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
    assert (m["n"], m["judge_yes"], m["owner_yes"], m["agree"]) == (5, 3, 3, 3)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert S.agreement([0, 0], [1, 0])["precision"] is None


def test_gate_thresholds():
    ok = S.gate(dict(precision=0.85), dict(n_valid=100, passed=10), 0.05)
    assert ok == dict(J1_filter_allowed=True, J2_pass=True, J3_pass=True)
    bad = S.gate(dict(precision=0.84), dict(n_valid=100, passed=11), 0.051)
    assert bad == dict(J1_filter_allowed=False, J2_pass=False, J3_pass=False)
    assert S.gate(dict(precision=None), dict(n_valid=0, passed=0), 0.0)["J1_filter_allowed"] is False
