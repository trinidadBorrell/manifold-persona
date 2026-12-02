"""CPU tests of loop.py: each rule must refuse what it is there to refuse.

  .venv/bin/python -m pytest -q experiments/q1_emergence/261126_inner_loop/test_loop.py
"""
import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("loop", HERE / "loop.py")
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)


def make(tmp_path, approved=True):
    """A tiny repo with one pinned file and an order of three steps: free, gpu, free."""
    repo, state = tmp_path / "repo", tmp_path / "state"
    repo.mkdir(parents=True)
    (repo / "test_code.py").write_text("x = 1\n")
    order = dict(
        id="t", question="q", claim="c", arms=[], measure={}, precondition={}, positive_control={}, power={},
        decision_rule={}, budget={}, approval=dict(words=L.PENDING),
        frozen={"test_code.py": L.sha256_file(repo / "test_code.py")},
        steps=[
            dict(name="free", kind="free", commands=["cmd free"],
                 gate=dict(checks=[dict(file="{state}/free.json", path="power.ok", op="==", value=True)])),
            dict(name="smoke", kind="gpu", commands=["cmd smoke"],
                 gate=dict(owner_read=True, checks=[dict(file="{state}/smoke.json", path="rate", op=">=", value=0.5)])),
            dict(name="read", kind="free", commands=["cmd read"],
                 gate=dict(checks=[dict(file="{state}/res.json", path=None, op="exists")])),
        ],
        rows=[dict(name="main", kind="confirmatory", file="{state}/res.json", value="t1.change", interval="t1.ci",
                   status="t1.reading", no_reading_values=["no reading"]),
              dict(name="level", kind="report_only", file="{state}/res.json", value="levels.sft")])
    if approved:
        order["approval"] = dict(words="Yes, run it", order_sha256=L.order_sha256(order))
    return order, repo, state


def runner(files):
    """A fake command runner: writes the JSON files that a real step would write."""
    def run(cmd, repo, log):
        for path, obj in files.get(cmd, {}).items():
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(json.dumps(obj))
        return 0
    return run


def all_files(state):
    sd = state / "t"
    return {"cmd free": {sd / "free.json": {"power": {"ok": True}}},
            "cmd smoke": {sd / "smoke.json": {"rate": 0.8}},
            "cmd read": {sd / "res.json": {"t1": {"change": 0.2, "ci": [0.1, 0.3], "reading": "more AI"},
                                           "levels": {"sft": 0.9}}}}


def climb(order, repo, state, files=None, smoke_read="I read them"):
    files = files or all_files(state)
    L.run_step(order, "free", repo=repo, state=state, runner=runner(files))
    L.gate_step(order, "free", repo=repo, state=state)
    L.run_step(order, "smoke", go="go smoke", repo=repo, state=state, runner=runner(files))
    L.gate_step(order, "smoke", owner_read=smoke_read, repo=repo, state=state)
    L.run_step(order, "read", repo=repo, state=state, runner=runner(files))
    L.gate_step(order, "read", repo=repo, state=state)


def test_full_ladder_gives_confirmed_and_exploratory_rows(tmp_path):
    order, repo, state = make(tmp_path)
    climb(order, repo, state)
    rows = {r["row"]: r for r in L.make_rows(order, repo=repo, state=state)}
    assert rows["main"]["tag"] == "confirmed" and rows["main"]["value"] == 0.2 and rows["main"]["interval"] == [0.1, 0.3]
    assert rows["level"]["tag"] == "exploratory"  # a report-only number is never "confirmed"
    assert (state / "t" / "rows.jsonl").read_text().count("\n") == 2


def test_changed_pinned_file_stops_every_step(tmp_path):
    order, repo, state = make(tmp_path)
    (repo / "test_code.py").write_text("x = 2\n")
    with pytest.raises(SystemExit, match="frozen files changed"):
        L.run_step(order, "free", repo=repo, state=state, runner=runner({}))


def test_changed_order_after_approval_stops(tmp_path):
    order, repo, state = make(tmp_path)
    order["question"] = "another question"
    with pytest.raises(SystemExit, match="changed after its approval"):
        L.run_step(order, "free", repo=repo, state=state, runner=runner({}))


def test_a_step_needs_the_earlier_gate(tmp_path):
    order, repo, state = make(tmp_path)
    with pytest.raises(SystemExit, match="no passed gate"):
        L.run_step(order, "smoke", go="go", repo=repo, state=state, runner=runner({}))


def test_paid_step_needs_approval_and_go(tmp_path):
    order, repo, state = make(tmp_path, approved=False)
    files = all_files(state)
    L.run_step(order, "free", repo=repo, state=state, runner=runner(files))  # a free step runs before approval
    L.gate_step(order, "free", repo=repo, state=state)
    with pytest.raises(SystemExit, match="not approved"):
        L.run_step(order, "smoke", go="go", repo=repo, state=state, runner=runner(files))
    order, repo2, state2 = make(tmp_path / "b")
    L.run_step(order, "free", repo=repo2, state=state2, runner=runner(all_files(state2)))
    L.gate_step(order, "free", repo=repo2, state=state2)
    with pytest.raises(SystemExit, match="needs the owner's words"):
        L.run_step(order, "smoke", repo=repo2, state=state2, runner=runner({}))


def test_failed_gate_stops_the_ladder(tmp_path):
    order, repo, state = make(tmp_path)
    files = all_files(state)
    files["cmd free"] = {state / "t" / "free.json": {"power": {"ok": False}}}
    L.run_step(order, "free", repo=repo, state=state, runner=runner(files))
    assert L.gate_step(order, "free", repo=repo, state=state)["passed"] is False
    with pytest.raises(SystemExit, match="no passed gate"):
        L.run_step(order, "smoke", go="go", repo=repo, state=state, runner=runner(files))


def test_override_lets_the_run_go_on_and_lowers_every_tag(tmp_path):
    order, repo, state = make(tmp_path)
    files = all_files(state)
    files["cmd free"] = {state / "t" / "free.json": {"power": {"ok": False}}}
    L.run_step(order, "free", repo=repo, state=state, runner=runner(files))
    L.gate_step(order, "free", repo=repo, state=state)
    L.override_step(order, "free", "Run it anyway", "I accept low power", state=state)
    L.run_step(order, "smoke", go="go", repo=repo, state=state, runner=runner(files))
    L.gate_step(order, "smoke", owner_read="read", repo=repo, state=state)
    L.run_step(order, "read", repo=repo, state=state, runner=runner(files))
    L.gate_step(order, "read", repo=repo, state=state)
    rows = L.make_rows(order, repo=repo, state=state)
    assert [r["tag"] for r in rows] == ["exploratory", "exploratory"] and rows[0]["overrides"] == ["free"]


def test_owner_read_gate_needs_his_words(tmp_path):
    order, repo, state = make(tmp_path)
    files = all_files(state)
    L.run_step(order, "free", repo=repo, state=state, runner=runner(files))
    L.gate_step(order, "free", repo=repo, state=state)
    L.run_step(order, "smoke", go="go", repo=repo, state=state, runner=runner(files))
    assert L.gate_step(order, "smoke", repo=repo, state=state)["passed"] is False
    assert L.gate_step(order, "smoke", owner_read="Yes, I read them", repo=repo, state=state)["passed"] is True


def test_missing_file_or_value_fails_the_gate_and_gives_no_reading(tmp_path):
    order, repo, state = make(tmp_path)
    files = all_files(state)
    files["cmd read"] = {state / "t" / "res.json": {"t1": {"reading": "no reading"}, "levels": {}}}
    climb(order, repo, state, files)
    rows = {r["row"]: r for r in L.make_rows(order, repo=repo, state=state)}
    assert rows["main"]["tag"] == "no reading" and rows["level"]["tag"] == "no reading"
    order2, repo2, state2 = make(tmp_path / "b")
    L.run_step(order2, "free", repo=repo2, state=state2, runner=runner({}))  # the command wrote no file
    assert L.gate_step(order2, "free", repo=repo2, state=state2)["passed"] is False


def test_status_value_gives_no_reading_even_with_a_number(tmp_path):
    order, repo, state = make(tmp_path)
    files = all_files(state)
    files["cmd read"] = {state / "t" / "res.json": {"t1": {"change": 0.2, "reading": "no reading"}, "levels": {"sft": 1}}}
    climb(order, repo, state, files)
    assert L.make_rows(order, repo=repo, state=state)[0]["tag"] == "no reading"


def test_lock_stops_a_second_session(tmp_path):
    order, repo, state = make(tmp_path)
    (state / "t").mkdir(parents=True)
    (state / "t" / "free.LOCK").write_text("other session\n")
    with pytest.raises(SystemExit, match="another session"):
        L.run_step(order, "free", repo=repo, state=state, runner=runner({}))


def test_failed_command_stops_the_step_and_frees_the_lock(tmp_path):
    order, repo, state = make(tmp_path)
    with pytest.raises(SystemExit, match="a command failed"):
        L.run_step(order, "free", repo=repo, state=state, runner=lambda cmd, repo, log: 1)
    assert not (state / "t" / "free.LOCK").exists()
    assert json.loads((state / "t" / "free.run.json").read_text())["ok"] is False
    with pytest.raises(SystemExit, match="no finished run"):
        L.gate_step(order, "free", repo=repo, state=state)


def test_rows_need_every_step_cleared(tmp_path):
    order, repo, state = make(tmp_path)
    with pytest.raises(SystemExit, match="not cleared"):
        L.make_rows(order, repo=repo, state=state)


def test_order_schema_is_checked(tmp_path):
    order, _, _ = make(tmp_path)
    p = tmp_path / "o.json"
    bad = dict(order)
    del bad["power"]
    p.write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match="missing fields"):
        L.load_order(p)
    bad = json.loads(json.dumps(order))
    bad["steps"][0]["kind"] = "cheap"
    p.write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match="kind must be"):
        L.load_order(p)


def test_pointer():
    obj = {"a": {"b": [{"c": 3}, {"c": 4}]}}
    assert L.pointer(obj, "a.b.1.c") == 4 and L.pointer(obj, "a.x") is None and L.pointer(obj, "a.b.9") is None
