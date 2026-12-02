"""CPU tests for analysis_fixed_reply.py on small synthetic states (no run data).

  .venv/bin/python -m pytest experiments/q1_emergence/261113_fixed_reply_variants/test_analysis_fixed_reply.py
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("analysis_fixed_reply_mod", HERE / "analysis_fixed_reply.py")
X = importlib.util.module_from_spec(spec)
spec.loader.exec_module(X)
A = X.pod_a()
CFG = dict(n_boot=60, n_perm=199, n_halves=10)  # 199 permutations: the smallest p is 0.005, below rule 1's 0.01


@pytest.fixture(scope="module")
def report():
    rng = np.random.default_rng(0)
    roles, questions = [f"r{i}" for i in range(14)], list(range(20))
    rows = [dict(role=r, format="chat", wording=w, question=q, replicate=0, valid=True)
            for r in roles for w in range(5) for q in questions]
    centre = {r: rng.normal(size=12) for r in roles}
    structured = np.array([centre[row["role"]] for row in rows]) + 0.3 * rng.normal(size=(len(rows), 12))
    states = dict(old=structured, short=structured.copy(), words=structured + 0.3 * rng.normal(size=structured.shape),
                  role=rng.normal(size=structured.shape))
    return X.state_report(A, states, structured, rows, rows, roles, questions, CFG)


def test_same_states_give_the_reply_map_numbers(report):
    old = report["replies"]["old"]
    assert old["M2"] == report["D2_reply_map"] == old["M1"]
    assert old["D2_minus_M2"]["point"] == 0 and not old["rule2_gap_holds"]
    assert old["rule1_prompt_alone_gives_a_role_map"]
    assert "M2_minus_M2_old" not in old


def test_identical_replies_show_no_change(report):
    short, pair = report["replies"]["short"], report["pairs"]["old|short"]
    assert short["M2_minus_M2_old"] == dict(point=0.0, lo=0.0, hi=0.0, n_nonfinite=0)
    assert short["rule4_size"] == "no evidence that the agreement changes with reply short"
    assert pair["X"] == report["replies"]["old"]["M1"]
    assert pair["rule6"] == "no evidence that replies old and short give different prompt-only maps"


def test_states_without_roles_fail_the_rules(report):
    role = report["replies"]["role"]
    assert not role["rule1_prompt_alone_gives_a_role_map"]
    assert role["rule2_gap_holds"] and role["D2_minus_M2"]["lo"] > 0
    assert role["rule4_size"] == "the agreement changes with reply role (down)"
    assert role["rule5_reason3"] == "no evidence for reason 3 from this reply"
    assert report["pairs"]["old|role"]["rule6"] == "replies old and role give different prompt-only maps"
    assert set(report["pairs"]) == {"old|short", "old|words", "old|role", "short|words", "short|role", "words|role"}
