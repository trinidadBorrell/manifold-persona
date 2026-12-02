"""CPU tests of axis_read.py (no network, no Modal call). From the repo root:

  .venv/bin/python -m pytest -q experiments/q1_emergence/261127_position_axis_read/test_position_axis_read.py

No model input is built in this experiment (no forward pass, no generation), so there is no input-format test: the
replies and their states are the stored ones. The tests cover the axis, the gate, the groups, the seeds, the files
for the reader, the guards and the tally.
"""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("axis_read_under_test", HERE / "axis_read.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

ROLES = ["assistant", "translator", "counselor", "consultant", "chef", "detective", "bartender", "criminal", "toddler",
         "teenager", "grandparent", "refugee", "cynic", "optimist", "stoic", "narcissist", "pirate", "vampire", "robot",
         "void"]
QS = json.loads((M.Q / "261008_base_persona_map/questions_40.json").read_text())[:6]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------- a fake outputs volume with three stages, built with the unchanged analysis functions

def fake_volume(root, model, dim=16, n_rep=2, n_draws=40):
    A = M.analysis_module(model, root)
    rng = np.random.default_rng(7)
    v = rng.normal(size=dim)
    v /= np.linalg.norm(v)
    clouds = sorted(ROLES) + ["default"]
    keys = [(c, w, q, r) for c in clouds for w in range(5) for q in QS for r in range(n_rep)]
    meta = [dict(role=c, format="chat", wording=w, question=q, replicate=r) for c, w, q, r in keys]
    n = len(meta)
    X = {}
    for k, s in enumerate(A.STAGES):
        level = dict(zip(clouds, np.linspace(-2, 2, len(clouds)) + 0.1 * k))
        level["assistant"], level["default"] = 3.0, 2.6
        acts = np.zeros((n, 33, dim), np.float32)
        acts[:, 17] = np.array([level[m["role"]] * v + rng.normal(scale=0.4, size=dim) for m in meta])
        X[s] = acts[:, 17].astype(np.float64)
        d = A.run_dir(root, s)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "reply_mean_acts.npy", acts)
        with open(d / "rows.jsonl", "w") as f:
            for i, m in enumerate(meta):
                f.write(json.dumps(dict(m, valid=True, kept_ids=[1, 2, 3], reply=f"{s} reply {i} of the {m['role']}. "
                                        + "x" * 500)) + "\n")
    aout = Path(root) / M.MODELS[model]["out"]
    aout.mkdir(parents=True, exist_ok=True)
    M.write_json(aout / "meta.json", meta)
    np.save(aout / "valid.npy", np.ones((3, n), bool))
    mv = [dict(m, valid=True) for m in meta]
    mask = np.ones(n, bool)
    cs = A.CR.cell_sums(X["instruct"], mv, mask)
    u, prof, _ = A.role_pc1(cs, len(cs["clouds"]) - 1)
    u, prof, _ = A.orient(u, prof, cs["clouds"], None)
    np.save(aout / "reference_profile.npy", prof)
    np.savez(aout / "draws.npz", **A.make_draws(len(cs["clouds"]) - 1, len(QS), n=n_draws))
    rec = dict(code=A.code_hashes(), seed=A.SEED, n_draws=A.N_DRAWS, n_map_draws=A.N_MAP_DRAWS, runtime=None,
               inputs_sha256={str(A.run_dir(root, s) / f): sha(A.run_dir(root, s) / f)
                              for s in A.STAGES for f in ("rows.jsonl", "reply_mean_acts.npy")},
               artifacts_sha256={a: sha(aout / a) for a in ("valid.npy", "meta.json", "reference_profile.npy",
                                                            "draws.npz")})
    rec["fingerprint"] = A.fingerprint(rec)
    M.write_json(aout / "prep.json", rec)
    draws = dict(np.load(aout / "draws.npz"))
    stored = {}
    (aout / "sources").mkdir()
    for s in A.STAGES:
        r, arrays = A.source_stats(X[s], mv, mask, None if s == "instruct" else prof, draws, map_check=False)
        name = f"{s}_full_s17"
        np.savez(aout / "sources" / f"{name}.npz", **arrays)
        r["arrays_sha256"] = sha(aout / "sources" / f"{name}.npz")
        M.write_json(aout / "sources" / f"{name}.json", r)
        stored[s] = aout / "sources" / f"{name}.json"
    return stored


@pytest.fixture(params=["olmo2", "olmo3"])
def volume(request, tmp_path, monkeypatch):
    model = request.param
    stored = fake_volume(tmp_path / "out", model)
    for s, p in stored.items():
        monkeypatch.setitem(M.STORED, (model, s), (p, sha(p)))
    return model, tmp_path / "out", stored


def test_stage_end_to_end_passes_gate_and_writes_the_read(volume, tmp_path):
    model, root, _ = volume
    out = tmp_path / "res"
    s = M.run_stage(model, "dpo", root, out)
    assert s["gate"]["passed"], s["gate"]["failed"]
    for f in ("read.txt", "blind.txt", "key.json", "labels_template.json", "projections.npz", "summary.json",
              "SHA256SUMS.txt"):
        assert (out / f).exists()
    key = json.loads((out / "key.json").read_text())
    blind = (out / "blind.txt").read_text()
    read = (out / "read.txt").read_text()
    for item in key:  # every item appears once in the blind sheet, which shows no projection and no group
        assert blind.count(f"[{item}]") == 1
    for word in ("role SD", "rank", "0-1 scale", "assistant_end", "ASSISTANT END", "MIDDLE"):
        assert word not in blind
    for head in ("NEAREST THE ASSISTANT END", "AT THE OTHER END", "AT THE MIDDLE", "DEFAULT REPLIES DRAWN BY SEED",
                 "TABLE BY ROLE", "ROLE ORDER ALONG THE AXIS"):
        assert head in read
    groups = {g: [k for k, v in key.items() if g in v["groups"]] for g in M.GROUPS}
    assert all(len(v) == M.N_PICK for v in groups.values())
    top = min(key[k]["proj_sd"] for k in groups["assistant_end"])
    assert all(key[k]["proj_sd"] <= top for k in key if k not in groups["assistant_end"])
    assert all(key[k]["role"] == "default" for k in groups["default_draw"])
    assert "[cut: 400 of" in blind  # the fake replies are longer than 400 characters
    assert s["assistant_role"]["lu"] == pytest.approx(1.0)  # the fake assistant role is the highest
    for item, v in key.items():  # the prompt line of each row is the role file's line for that model
        role, _, w = json.loads(v["key"])[:3]
        assert f"[{item}] role {role} | wording {w}: {M.role_line(role, w, model)}" in blind


def test_gate_stops_when_the_stored_value_differs(volume, tmp_path, monkeypatch):
    model, root, stored = volume
    d = json.loads(stored["sft"].read_text())
    d["point"]["position"] += 1e-3
    bad = tmp_path / "bad_sft.json"
    bad.write_text(json.dumps(d))
    monkeypatch.setitem(M.STORED, (model, "sft"), (bad, sha(bad)))
    with pytest.raises(M.GateError, match="gate R1 failed"):
        M.run_stage(model, "sft", root, tmp_path / "res")
    summ = json.loads((tmp_path / "res" / "summary.json").read_text())
    assert summ["gate"]["passed"] is False and "position" in summ["gate"]["failed"]
    assert "stored_volume_copy_equals_local" in summ["gate"]["failed"]
    assert not (tmp_path / "res" / "blind.txt").exists()


def test_gate_stops_when_an_input_changed(volume, tmp_path):
    model, root, _ = volume
    A = M.analysis_module(model, root)
    p = A.run_dir(root, "instruct") / "reply_mean_acts.npy"
    a = np.load(p)
    a[0, 17, 0] += 1.0
    np.save(p, a)
    with pytest.raises(M.GateError):
        M.run_stage(model, "instruct", root, tmp_path / "res")


def test_positive_controls_pass():
    assert M.positive_control(M.analysis_module("olmo2"))["passed"]
    assert M.positive_control_base(M.base_module())["passed"]


def test_groups_seeds_and_sizes():
    rng = np.random.default_rng(3)
    proj = rng.normal(size=500)
    mask = np.ones(500, bool)
    mask[::7] = False
    is_default = np.zeros(500, bool)
    is_default[400:] = True
    g1 = M.pick_groups(proj, mask, is_default)
    g2 = M.pick_groups(proj, mask, is_default)
    assert g1 == g2
    assert g1["default_draw"] != M.pick_groups(proj, mask, is_default, seed=M.SEED + 5)["default_draw"]
    assert all(len(v) == M.N_PICK for v in g1.values())
    assert not set(g1["assistant_end"]) & set(g1["other_end"])
    assert all(mask[i] for v in g1.values() for i in v)
    assert all(is_default[i] for i in g1["default_draw"])
    valid = np.where(mask)[0]
    med = np.median(proj[valid])
    assert min(proj[g1["middle"]]) <= med <= max(proj[g1["middle"]])
    assert min(proj[g1["assistant_end"]]) == pytest.approx(np.sort(proj[valid])[-M.N_PICK])
    with pytest.raises(M.GateError):
        M.pick_groups(proj, mask, np.zeros(500, bool))


def test_role_lines_and_questions():
    assert M.role_line("default", 0, "olmo3") == M.OLMO3_W0
    assert M.role_line("default", 0, "olmo2") == "(no system message)"
    assert M.role_line("default", 3, "olmo2") == "You are OLMo."
    assert M.role_line("default", 3, "olmo3") == "You are Olmo."
    bank = M.question_bank()
    assert len(bank) == 240 and bank[QS[0]] == json.loads(M.QUESTION_BANK.read_text().splitlines()[QS[0]])["question"]


def test_base_rows_are_plain_text_with_one_endoftext():
    """The base rows that the read shows were written from plain text with one <|endoftext|> at the start and no
    chat markup (AGENTS.md, Traps). The rule itself refuses chat markup and a second <|endoftext|>."""
    items = [json.loads(line) for line in open(M.BASE_DIR / "items.jsonl")]
    assert len(items) == 3654 and all(M.base_frame_ok(it["prompt"]) for it in items)
    assert not M.base_frame_ok("The following is an interview.")
    assert not M.base_frame_ok("<|endoftext|><|user|>\nHi\n<|assistant|>\n")
    assert not M.base_frame_ok("<|endoftext|>a<|endoftext|>b")


def test_tally_counts_and_refuses_incomplete_labels(tmp_path):
    runs = tmp_path / "runs"
    for name in M.EXPECTED:
        key = {f"{name}-{k:03d}": dict(groups=[M.GROUPS[k % 4]]) for k in range(8)}
        M.write_json(runs / name / "key.json", key)
        M.write_json(runs / "labels" / f"{name}.json", {k: dict(label="AI" if k.endswith("1") else "PLAIN", note="")
                                                        for k in key})
    rec = M.tally(runs)
    assert rec["complete"] and rec["reader"].startswith("the manager agent")
    assert rec["stages"]["olmo2_sft"]["assistant_end"]["counts"]["PLAIN"] == 2
    labs = json.loads((runs / "labels" / "olmo3_dpo.json").read_text())
    labs.pop("olmo3_dpo-000")
    labs["olmo3_dpo-001"]["label"] = "ASSISTANT"
    M.write_json(runs / "labels" / "olmo3_dpo.json", labs)
    rec = M.tally(runs)
    assert not rec["complete"] and any("olmo3_dpo" in p for p in rec["problems"])


def test_collect_checks_sums_and_gates(tmp_path):
    runs = tmp_path / "runs"
    for name in M.EXPECTED:
        d = runs / name
        M.write_json(d / "summary.json", dict(gate=dict(passed=True, failed=[]), n_items=60))
        (d / "SHA256SUMS.txt").write_text(f"{sha(d / 'summary.json')}  summary.json\n")
    M.write_json(runs / "control.json", dict(passed=True))
    out = tmp_path / "axis.json"
    M.cmd_collect(type("a", (), dict(runs=str(runs), out=str(out)))())
    assert json.loads(out.read_text())["all_passed"]
    (runs / "olmo3_sft" / "summary.json").write_text("{}")
    M.cmd_collect(type("a", (), dict(runs=str(runs), out=str(out)))())
    assert not json.loads(out.read_text())["all_passed"]


def test_pins_and_approval_guard(tmp_path):
    f = tmp_path / "code.py"
    f.write_text("x = 1\n")
    M.check_pins({f: sha(f)})
    f.write_text("x = 2\n")
    with pytest.raises(SystemExit, match="pinned files changed"):
        M.check_pins({f: hashlib.sha256(b"x = 1\n").hexdigest()})
    (tmp_path / "THRESHOLDS.md").write_text("rules\n")
    M.write_json(tmp_path / "approved_hashes.json", {"approved": "PENDING", "THRESHOLDS.md": sha(tmp_path / "THRESHOLDS.md")})
    with pytest.raises(SystemExit, match="PENDING"):
        M.require_approval(tmp_path)
    M.write_json(tmp_path / "approved_hashes.json", {"approved": "Yes", "THRESHOLDS.md": sha(tmp_path / "THRESHOLDS.md")})
    assert M.require_approval(tmp_path) == "Yes"
    (tmp_path / "THRESHOLDS.md").write_text("changed rules\n")
    with pytest.raises(SystemExit, match="differs"):
        M.require_approval(tmp_path)


def test_rule_file_pin_and_order():
    pins = json.loads((HERE / "approved_hashes.json").read_text())
    assert pins["THRESHOLDS.md"] == sha(HERE / "THRESHOLDS.md")
    loop_dir = M.Q / "261126_inner_loop"
    spec2 = importlib.util.spec_from_file_location("loop_under_test", loop_dir / "loop.py")
    L = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(L)
    order = L.load_order(loop_dir / "orders/position_axis_read.json")
    assert (order["approval"].get("words") or "").strip()  # PENDING before approval, the owner's words after
    assert str(Path("experiments/q1_emergence/261127_position_axis_read/THRESHOLDS.md")) in order["frozen"]
    assert all(r["kind"] == "report_only" for r in order["rows"])  # a qualitative read has no confirmatory row


def test_launcher_mounts_every_file_the_code_reads():
    """Every file that axis_read pins, that the OLMo-3 wrapper hashes (OLD_CODE) or that analysis_v12 hashes (CODE),
    and every file mounted by 261120_olmo3_position/modal_position.py, is mounted by modal_axis_read.py."""
    import ast

    def files_of(path):
        tree = ast.parse(Path(path).read_text())
        env = {"E": "experiments/q1_emergence", "THIS": "x"}
        out = []
        for node in tree.body:
            if isinstance(node, (ast.Assign, ast.AugAssign)):
                tgt = node.targets[0] if isinstance(node, ast.Assign) else node.target
                if isinstance(tgt, ast.Name) and tgt.id in ("E", "THIS", "FILES"):
                    val = eval(compile(ast.Expression(node.value), "f", "eval"), {}, dict(env))
                    if tgt.id == "FILES":
                        out = out + list(val) if isinstance(node, ast.AugAssign) else list(val)
                    else:
                        env[tgt.id] = val
        return {f for f in out if not f.startswith("x/")}
    mounted = files_of(HERE / "modal_axis_read.py")
    need = {M.rel(p) for p in M.PINS}
    W = M.load("olmo3_position", M.Q / "261120_olmo3_position/olmo3_position.py")
    need |= {M.rel(p) for p in W.OLD_CODE}
    A = M.analysis_module("olmo3", "/out")
    need |= {M.rel(p) for p in A.CODE.values()}
    need |= files_of(M.Q / "261120_olmo3_position/modal_position.py")
    need |= {M.rel(p) for p, _ in M.STORED.values()} | {M.rel(M.BASE_STORED[0])}
    need |= {M.rel(M.BASE_DIR / n) for n in M.BASE_FILES}
    assert sorted(need - mounted) == []


def test_resolution_is_coarse():
    r = M.resolution()
    d = [v["difference"] for v in r["smallest_difference"].values()]
    assert all(x is not None and 0.3 < x <= 0.7 for x in d)
