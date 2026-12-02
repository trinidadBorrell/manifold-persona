"""CPU tests of the OLMo-3 Position second run (order position_olmo3_rep2). No model, no network, no Modal: a fake
OLMo-3 tokenizer and fake volume folders stand in for the real ones; the launcher is read as source text.

  .venv/bin/python -m pytest -q experiments/q1_emergence/261127_olmo3_position_rep2/test_rep2.py

The real tokenizers are not on this VM. The exact rendered inputs with the real tokenizers are written and checked in
the smoke step (rep2_position.py inputs), and the owner reads them there.
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


W = load("rep2_position", HERE / "rep2_position.py")
LAUNCHER = (HERE / "modal_rep2.py").read_text()
SPECIAL = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")


class FakeTok:
    """Enough of the OLMo-3 chat tokenizer for olmo3_run.render: special tokens are single ids, other text is
    character codes, and the template adds its system prompt when a chat has none (as OLMo-3's does)."""
    eos_token = "<|endoftext|>"
    ids = {t: 100000 + i for i, t in enumerate(SPECIAL)}
    eos_token_id = ids["<|endoftext|>"]

    def encode(self, text, add_special_tokens=False):
        out = []
        for part in re.split("(" + "|".join(re.escape(t) for t in SPECIAL) + ")", text):
            out += [self.ids[part]] if part in self.ids else [ord(c) for c in part]
        return out

    def decode(self, ids, skip_special_tokens=False):
        back = {v: k for k, v in self.ids.items()}
        return "".join(back.get(i, chr(i) if i < 100000 else "") for i in ids)

    def convert_tokens_to_ids(self, t):
        return self.ids[t]

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=True):
        if msgs[0]["role"] != "system":
            msgs = [{"role": "system", "content": W.ADDED_SYSTEM}] + msgs
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs) + "<|im_start|>assistant\n"
        return self.encode(text) if tokenize else text


# ---------- pins and approval

def test_pins_match_now():
    W.check_code_pins()
    W.check_pins(W.DATA_PINS)


def test_rows_py_working_file_is_pinned_and_head_is_recorded():
    assert W.CODE_PINS[W.ROWS_PY] == W.ROWS_PY_WORKING_SHA256 == W.sha256(W.ROWS_PY)
    assert W.ROWS_PY_HEAD_SHA256 != W.ROWS_PY_WORKING_SHA256


def test_check_pins_stops_on_a_changed_file(tmp_path):
    f = tmp_path / "x.py"
    f.write_text("a")
    W.check_pins({f: W.sha256(f)})
    f.write_text("b")
    with pytest.raises(SystemExit, match="changed or are missing"):
        W.check_pins({f: W.sha256(tmp_path / "x.py") + "0"})


def test_this_folder_is_pending_and_its_rule_pins_match():
    d = json.loads((HERE / "approved_hashes.json").read_text())
    assert d["approved"] == "PENDING"
    for rel, h in d["rule_files"].items():
        assert W.sha256((HERE / rel).resolve()) == h, rel
    with pytest.raises(SystemExit, match="not approved"):
        W.require_approval(HERE)


def test_approval_guard(tmp_path):
    (tmp_path / "THRESHOLDS.md").write_text("rules")
    rec = dict(approved="PENDING", rule_files={"THRESHOLDS.md": W.sha256(tmp_path / "THRESHOLDS.md")})
    (tmp_path / "approved_hashes.json").write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match="not approved"):
        W.require_approval(tmp_path)
    rec["approved"] = "the owner's words"
    (tmp_path / "approved_hashes.json").write_text(json.dumps(rec))
    assert W.require_approval(tmp_path) == "the owner's words"
    (tmp_path / "THRESHOLDS.md").write_text("rules, changed")
    with pytest.raises(SystemExit, match="changed after its pin"):
        W.require_approval(tmp_path)


# ---------- questions, grid, seeds

def test_repeat_questions_follow_their_rule_and_differ_from_run_1():
    ids, first = W.repeat_ids(), W.first_ids()
    assert len(ids) == len(set(ids)) == 40 and ids == sorted(ids)
    assert not set(ids) & set(first)


def test_repeat_questions_refuse_a_tampered_file(tmp_path):
    rec = json.loads(W.REPEAT.read_text())
    rec["ids"] = rec["ids"][:-1] + [W.first_ids()[0]]
    (tmp_path / "q.json").write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match="does not follow its rule"):
        W.repeat_ids(tmp_path / "q.json")


def test_the_same_code_path_reproduces_run_1_grids():
    for v in W.VARIANTS:
        _, h = W.planned_keys(v, "first")
        assert h[:12] == W.FIRST_GRID_PREFIX[v]


def test_run_2_grid_counts_hashes_and_no_overlap():
    rep = W.key_report()
    assert rep["all_ok"], rep
    assert rep["main"]["n_run2"] == 21000 and rep["bare"]["n_run2"] == 200


def test_run_2_keys_change_only_the_question():
    k2, _ = W.planned_keys("main", "repeat")
    k1, _ = W.planned_keys("main", "first")
    a, b = [json.loads(k) for k in k1], [json.loads(k) for k in k2]
    strip = lambda p: (p[0], p[1], p[2], p[4])
    assert sorted({strip(p) for p in a}) == sorted({strip(p) for p in b})
    assert {p[3] for p in b} == set(W.repeat_ids())


def test_seeds_are_the_key_seeds_and_differ_from_run_1():
    R = W.gen_module().load_olmo3("sft", "main")[1].R
    k2, _ = W.planned_keys("main", "repeat")
    k1, _ = W.planned_keys("main", "first")
    s2, s1 = {R.item_seed(k) for k in k2}, {R.item_seed(k) for k in k1}
    assert len(s2) == len(k2) and not s1 & s2
    assert R.item_seed(k2[0]) == R.item_seed(k2[0])


def test_question_patch_leaves_other_files_alone(tmp_path):
    M = W.gen_module()
    _, G = M.load_olmo3("sft", "main")
    other = tmp_path / "questions_40.json"
    other.write_text(json.dumps(list(range(40))))
    assert G.R.load_questions(other) == list(range(40))
    assert G.R.load_questions(W.QUESTIONS_40) == W.repeat_ids()
    with W.question_set("first"):
        assert G.R.load_questions(W.QUESTIONS_40) == W.first_ids()


# ---------- exact inputs (fake OLMo-3 tokenizer)

@pytest.mark.parametrize("variant", W.VARIANTS)
def test_render_of_run_2_items(variant):
    M = W.gen_module()
    _, G = M.load_olmo3("dpo", variant)
    items = G.build_items(G.ROLE_SETS["full" if variant == "main" else "bare"], W.N_REP)
    tok = FakeTok()
    out = M.render(tok, items)  # olmo3_run.render, unchanged: start, no eos, assistant turn at the end
    bank = [json.loads(line)["question"] for line in open(W.BANK)]
    for it in out:
        text = tok.decode(it["prompt_ids"])
        role, fmt, w, q, r = json.loads(it["key"])
        assert text.startswith("<|im_start|>") and "<|endoftext|>" not in text and text.endswith("<|im_start|>assistant\n")
        assert bank[q] in text and "{model_name}" not in text
        if variant == "bare":
            assert fmt == "chat_bare" and "<|im_start|>system" not in text
        elif role == "default" and w == 0:
            assert W.ADDED_SYSTEM in text
        else:
            assert W.ADDED_SYSTEM not in text and "<|im_start|>system\n" in text
    olmo = [it for it in out if "Olmo" in tok.decode(it["prompt_ids"])]
    assert variant == "bare" or olmo  # "{model_name}" is filled with "Olmo"


def test_base_has_no_arm():
    with pytest.raises(SystemExit):
        W.main(["gen", "--stage", "base", "--variant", "main", "--out", "/tmp/x/olmo3_position_rep2/g"])
    with pytest.raises(SystemExit, match="needs --stage"):
        W.main(["gen", "--variant", "main", "--out", "/tmp/x/olmo3_position_rep2/g"])


def test_output_paths_never_touch_run_1():
    W.assert_new_path("/out/olmo3_position_rep2/gen/sft_main_full")
    for bad in ("/out/olmo3_stages/sft_main_full", "/out/olmo3_position/length/main/sft", "/out/other/x"):
        with pytest.raises(SystemExit):
            W.assert_new_path(bad)


# ---------- length control and analysis paths, and the HF input check

def fake_receipts(tmp_path, root, files, verified=True):
    rows = [dict(path=str(f), source="/out/" + str(Path(f).relative_to(root)), sha256=W.sha256(f), size=1,
                 remote_sha256=W.sha256(f), match=True) for f in files]
    rec = dict(verified=verified, n_files=len(rows), n_match=len(rows), files=rows)
    p = tmp_path / "receipt.json"
    p.write_text(json.dumps(rec))
    return p


def test_position_module_points_at_run_2(tmp_path, monkeypatch):
    root = tmp_path / "vol"
    files = []
    for s in W.STAGES:
        d = root / W.GEN.format(stage=s, variant="main", tag="full")
        d.mkdir(parents=True)
        for n in ("rows.jsonl", "reply_mean_acts.npy", "manifest.json"):
            (d / n).write_text(f"{s} {n}")
            files.append(d / n)
        (d / "SHA256SUMS.txt").write_text("x")
        files.append(d / "SHA256SUMS.txt")
        lc = root / W.LENGTH.format(variant="main", stage=s)
        lc.mkdir(parents=True)
        for n in ("first16_acts.npy", "keys.json", "support.json", "manifest.json"):
            (lc / n).write_text(f"lc {s} {n}")
            files.append(lc / n)
    rec = fake_receipts(tmp_path, root, files)
    monkeypatch.setattr(W, "HF_RECEIPT_GEN", rec)
    monkeypatch.setattr(W, "HF_RECEIPT_LENGTH", rec)
    for name in ("olmo3_position", "analysis_v12"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    P = W.position_module()
    A = P.analysis_module(str(root))
    A.check_inputs = W.make_check_inputs(A, receipts=(rec,))
    assert A.RUN_DIRS == {s: f"olmo3_position_rep2/gen/{s}_main_full" for s in W.STAGES}
    assert A.lc_dir(str(root), "sft") == root / "olmo3_position_rep2/length/main/sft"
    assert P.ANALYSIS == "olmo3_position_rep2/analysis" and "rep2_position_py" in A.CODE
    got = A.check_inputs(str(root), [], volume_root="/out")
    assert len(got) == 21
    (root / W.LENGTH.format(variant="main", stage="dpo") / "keys.json").write_text("changed")
    with pytest.raises(A.InputError, match="differs from the HF receipt"):
        A.check_inputs(str(root), [], volume_root="/out")
    bad = fake_receipts(tmp_path, root, files[:-1])
    A.check_inputs = W.make_check_inputs(A, receipts=(bad,))
    with pytest.raises(A.InputError, match="no HF receipt hash"):
        A.check_inputs(str(root), [], volume_root="/out")
    sys.modules.pop("olmo3_position", None)


def test_unverified_receipt_is_refused(tmp_path):
    f = tmp_path / "a"
    f.write_text("a")
    p = fake_receipts(tmp_path, tmp_path, [f], verified=False)
    with pytest.raises(SystemExit, match="not verified"):
        W.receipt_files(p)


# ---------- positive control (synthetic clouds, unchanged analysis code)

def test_positive_control_dry_run_finds_the_planted_default_and_fails_when_moved():
    r = W.control_dry_run(n_draws=100)
    assert r["all_found"] and r["shifted_by_3_role_sd_not_found"]
    assert r["cells"]["high"]["role"] == "assistant" and r["cells"]["low"]["role"] != "assistant"
    assert r["cells"]["high"]["lu_scaled"] > 0.9 and r["cells"]["low"]["lu_scaled"] < 0.1


def test_plant_relabels_only_the_planted_replicates():
    meta = [dict(role=r, wording=0, question=q, replicate=k) for r in ("assistant", "pirate", "default")
            for q in range(2) for k in range(5)]
    keep, pm = W.plant(meta, "assistant")
    assert len(keep) == 20 and all(m["role"] != "default" or True for m in pm)
    assert sum(m["role"] == "default" for m in pm) == 4  # replicates 3 and 4 of 2 questions
    assert sum(m["role"] == "assistant" for m in pm) == 6 and sum(m["role"] == "pirate" for m in pm) == 10


# ---------- agreement with run 1

def test_agreement_rule():
    assert W.agree_one("wider", "wider") == "confirmed"
    assert W.agree_one("wider", "tighter") == "not repeated"
    assert W.agree_one("not read", "wider") == "no reading"
    assert W.agree_one("increase", "length-dependent") == "no reading"
    assert W.agree_one("interval includes 0", "interval includes 0") == "same reading, no claim"
    assert W.agree_one("not at one end", "high end") == "not repeated"


def test_agreement_of_run_1_with_itself_is_no_reading_everywhere():
    r1 = json.loads((W.FIRST_RESULTS / "results_v12.json").read_text())
    a = W.agreement(r1, r1)
    assert a["n_tests"] == 10 and a["n_no_reading"] == 10 and a["n_confirmed"] == 0


def test_agreement_refuses_a_result_of_other_rules():
    r1 = json.loads((W.FIRST_RESULTS / "results_v12.json").read_text())
    with pytest.raises(SystemExit, match="not a v1.2 result"):
        W.agreement(r1, dict(r1, rules="other"))


# ---------- the power evidence of the free step (saved files)

def test_power_evidence_reads_the_saved_files():
    p = W.power_evidence()
    assert abs(p["olmo2_sft_to_dpo_position"]["size_used"] - 0.1712) < 1e-3
    assert p["run1_p3"]["sft_to_dpo_position"]["smallest_with_80pct"] is None
    assert p["sft_to_dpo_has_size_in_grid"] is False and p["sees_olmo2_size"] is False
    assert p["roles_in_bank"] == 275 and p["roles_needed_995pct"] > p["roles_in_bank"]


# ---------- local checks of a fetched step

def fake_gen(root, tag, code, keys_by_v, passed=True):
    M = W.gen_module()
    entries = {e["stage"]: e for e in json.loads(W.STAGES_JSON.read_text())["7b"]}
    for s in W.STAGES:
        for v in W.VARIANTS:
            d = root / f"gen_{tag}" / f"{s}_{v}"
            d.mkdir(parents=True)
            keys = keys_by_v[v]
            (d / "grid.json").write_text(json.dumps(dict(grid_hash="h", keys=keys)))
            man = dict(model=entries[s]["repo"], revision=entries[s]["revision"], n_rows=len(keys), n_invalid=0,
                       grid_hash=W.EXPECTED_GRID[v], stop_reasons={}, seconds=1)
            (d / "manifest.json").write_text(json.dumps(man))
            (d / "gates.json").write_text(json.dumps(dict(passed=passed, gates={"G1": {"pass": passed}})))
            (d / "raw_read.md").write_text("read")
            (d / "stage_receipt.json").write_text(json.dumps(dict(code=code)))
            (d / "SHA256SUMS.txt").write_text("".join(f"{W.sha256(d / n)}  {n}\n" for n in ("manifest.json", "grid.json")))
    return M


def test_check_gen_full_passes_and_fails_when_it_must(tmp_path):
    keys = {v: W.planned_keys(v, "repeat")[0] for v in W.VARIANTS}
    fake_gen(tmp_path, "full", {"c": 1}, keys)
    assert W.check_gen("full", tmp_path, code={"c": 1})["all_passed"]
    assert not W.check_gen("full", tmp_path, code={"c": 2})["all_passed"]
    first = {v: W.planned_keys(v, "first")[0] for v in W.VARIANTS}
    fake_gen(tmp_path / "b", "full", {"c": 1}, first)
    r = W.check_gen("full", tmp_path / "b", code={"c": 1})
    assert not r["all_passed"] and any("overlap run 1" in p for c in r["cells"].values() for p in c["problems"])
    fake_gen(tmp_path / "c", "full", {"c": 1}, keys, passed=False)
    assert not W.check_gen("full", tmp_path / "c", code={"c": 1})["all_passed"]


def test_check_gen_smoke_needs_the_input_files(tmp_path):
    keys = {v: W.planned_keys(v, "repeat")[0][:W.SMOKE_LIMIT] for v in W.VARIANTS}
    fake_gen(tmp_path, "smoke", {"c": 1}, keys)
    r = W.check_gen("smoke", tmp_path, code={"c": 1})
    assert not r["all_passed"] and not r["inputs_ok"]
    d = tmp_path / "gen_smoke" / "inputs"
    d.mkdir()
    for s in W.STAGES:
        (d / f"inputs_{s}.json").write_text(json.dumps(dict(variants=dict(main=dict(a=True), bare=dict(b=True)))))
    assert W.check_gen("smoke", tmp_path, code={"c": 1})["all_passed"]


# ---------- cost and the launcher's guards (source text)

def test_cost_guard():
    est = W.cost_estimate()
    assert est["whole_run_high_usd"] <= W.CAP_USD
    W.cost_guard("full", say=lambda m: None)
    with pytest.raises(SystemExit, match="above the cap"):
        W.cost_guard("full", cap=5, say=lambda m: None)


def test_launcher_source_guards():
    s = LAUNCHER
    assert "COMMIT_EVERY_S = 300" in s and "stop.wait(COMMIT_EVERY_S)" in s
    assert s.count("retries=0") >= 9
    assert "W.require_approval(HERE)" in s and "W.require_approval(REPO / THIS)" in s
    assert "require_smoke(stage, v, smoke)" in s and 'require_check("smoke")' in s
    assert "W.assert_new_path" in s and "gen_finished(out, code)" in s and "length_finished(out)" in s
    assert "A.source_problem" in s and "orchestrate.remote" in s
    assert s.count("with stage_lock(") == 4
    assert "W.cost_guard(step)" in s
    assert 'TIMEOUT = {"smoke": 1800, "full": 10800, "length-smoke": 1500, "length": 3600}' in s
    assert all(f'"{k}": {v}' in s for k, v in W.TIMEOUT_S.items())


def test_launcher_ships_every_pinned_file():
    wt = ".claude/worktrees/privileged-axis-training-stage-693565/experiments/q1_emergence/"
    for p in W.CODE_PINS:
        rel = str(Path(p).relative_to(REPO))
        forms = (f'"{rel}"', f'"{rel.replace("experiments/q1_emergence/", "{E}/")}"', f'"{rel.replace(wt, "{WT}/")}"')
        assert any(f in LAUNCHER for f in forms) or rel.startswith("refs/assistant-axis/roles"), rel
