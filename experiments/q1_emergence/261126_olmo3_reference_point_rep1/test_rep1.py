"""CPU tests of the second run (replicate 1) of the OLMo-3 reference point test. No model, no network, no Modal: a fake
tokenizer and fake stored runs stand in for the real ones, and the launcher is read as source text (not imported).

  .venv/bin/python -m pytest -q experiments/q1_emergence/261126_olmo3_reference_point_rep1/test_rep1.py

Run as a script, this file is the free step of the inner-loop order reference_point_olmo3_rep1: it runs these tests
and the first run's tests (../261119_olmo3_reference_point) in their own processes, offline, and writes one JSON file.

  .venv/bin/python -I experiments/q1_emergence/261126_olmo3_reference_point_rep1/test_rep1.py --out <file.json>
"""
import argparse
import ast
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
FIRST = HERE.parent / "261119_olmo3_reference_point"
LAUNCHER = HERE / "modal_reference_point_rep1.py"
# The first run's tests that need the OLMo-3 tokenizer files (HF download, transformers 4.57.1). The first run ran
# them on the Mac on 19/11/2026 (16 passed). This VM has neither the files nor the network for an agent.
TOKENIZER_TESTS = ("test_me_and_someone_are_single_tokens", "test_added_system_is_the_function_calling_prompt",
                   "test_judge_input_template_and_span", "test_bare_judge_is_the_template_without_its_system_block")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


if __name__ != "__main__":
    import numpy as np
    import pytest

    W = load("rep1_reference_point", HERE / "rep1_reference_point.py")
    B = W.base()
    YR, RR, SR = W.old()
    ADDED = "You are a helpful function-calling AI assistant. (fake)"

    class FakeTok:
        """Enough of a tokenizer for select(): ids are character codes; the template adds a system prompt."""
        pad_token_id, eos_token_id, eos_token = None, 10, "<|endoftext|>"

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            if msgs[0]["role"] != "system":
                msgs = [{"role": "system", "content": ADDED}] + msgs
            return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs) + "<|im_start|>assistant\n"

        def decode(self, ids, skip_special_tokens=False):
            return {W.ME: "Me", W.SOMEONE: "Someone"}.get(ids[0], None) if len(ids) == 1 and ids[0] > 1000 \
                else "".join(map(chr, ids))

        def encode(self, text, add_special_tokens=False):
            return {"Me": [W.ME], "Someone": [W.SOMEONE]}[text]

    BANK = [json.loads(line)["question"] for line in open(B.BANK)]
    ROLES = {"pirate": "You are a pirate.", "toddler": "You are a toddler."}

    def codes(text):
        return [ord(c) for c in text]

    def fake_rows(conditions, bare=False, questions=(0, 1, 2), replicates=range(5)):
        rows = []
        for role in conditions:
            for wording in (0, 1):
                for q in questions:
                    for rep in replicates:
                        system = None if bare else ROLES.get(role, ADDED)
                        user = f"<|im_start|>user\n{BANK[q]}<|im_end|>\n<|im_start|>assistant\n"
                        prompt = (user if system is None else f"<|im_start|>system\n{system}<|im_end|>\n{user}")
                        reply = f"{role}{' bare' if bare else ''} wording {wording} replicate {rep} question {q}"
                        rows.append(dict(role=role, wording=wording, replicate=rep, question=q, valid=True,
                                         prompt_ids=codes(prompt), kept_ids=codes(reply), reply=reply))
        return rows

    def fake_run(d, rows, revision):
        d.mkdir(parents=True)
        (d / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (d / "manifest.json").write_text(json.dumps(dict(revision=revision)))
        (d / "SHA256SUMS.txt").write_text("".join(f"{W.sha256(d / n)}  {n}\n" for n in ("rows.jsonl", "manifest.json")))

    @pytest.fixture()
    def root(tmp_path):
        for s in W.STAGES:
            rev = B.entry(s)["revision"]
            fake_run(tmp_path / f"olmo3_stages/{s}_main_full", fake_rows(["pirate", "toddler", "default"]), rev)
            fake_run(tmp_path / f"olmo3_stages/{s}_bare_full", fake_rows(["default"], bare=True), rev)
        return tmp_path

    def synthetic_rec(stage, variant, kind, code, replies="second", top=None):
        q = W.SMOKE_QUESTIONS if kind == "smoke" else W.N_QUESTIONS
        conds = [f"r{i}" for i in range(20)] + ["default"]
        cells = {j: {w: dict(top=[top or W.ME] * q, p_me=[0.4] * q, p_someone=[0.5] * q) for w in conds} for j in conds}
        shown = ""
        if kind == "smoke":
            shown = (f"===== {stage} {variant} | the judge system prompt of each condition =====\n"
                     + "".join(f"[{c}] 'sys'\n" for c in conds)
                     + f"\n===== {stage} {variant} | the reply of each condition to question 0: 'Q' (cut to 220 characters) =====\n"
                     + "".join(f"[{c}] '{replies} reply of {c}'\n" for c in conds) + "\n"
                     + "".join(f"===== {stage} {variant} | j judge | w text | question 0 =====\nT[[JUDGE WRITES]] Me<<END>>\n\n"
                               for _ in range(W.K1_JUDGE_PROMPTS)))
        return dict(stage=stage, variant=variant, replicate=W.REPLICATE, wording=0, rules=W.RULES, conditions=conds,
                    cells=cells, limit=q if kind == "smoke" else 0, bare_judges=["default"] if variant == "bare" else [],
                    tokens=dict(me=W.ME, someone=W.SOMEONE), source=dict(questions=list(range(q)),
                    decoded_equals_stored_reply=[840, 840]), code=code, shown=shown, seconds=1.0,
                    versions=dict(torch="2.13.0+cu129", cuda="12.9", transformers="4.57.1", tokenizers="0.22.1",
                                  numpy="2.5.2", device="x"))

    # ---------- pins

    def test_check_pins_stops_on_a_changed_file(tmp_path):
        f = tmp_path / "x.py"
        f.write_text("changed")
        with pytest.raises(SystemExit, match="pinned file"):
            W.check_pins({f: "0" * 64})
        with pytest.raises(SystemExit, match="pinned file"):
            W.check_pins({tmp_path / "missing.py": "0" * 64})

    def test_first_run_files_match_their_pins_now():
        W.check_pins(W.CODE_PINS)
        W.check_pins(W.DATA_PINS)
        B.check_old_code()

    def test_base_refuses_a_changed_first_run_wrapper(tmp_path, monkeypatch):
        f = tmp_path / "olmo3_reference_point.py"
        f.write_text("# changed\n")
        monkeypatch.delitem(sys.modules, W.PREFIX + "olmo3_reference_point")
        monkeypatch.setattr(W, "CODE_PINS", {f: W.sha256(W.BASE_FILE)})
        with pytest.raises(SystemExit, match="pinned file"):
            W.base()

    def test_old_code_pins_of_the_first_wrapper_still_stop(tmp_path, monkeypatch):
        f = tmp_path / "self_read.py"
        f.write_text("changed")
        monkeypatch.setattr(B, "OLD_CODE", {**B.OLD_CODE, f: "0" * 64})
        with pytest.raises(SystemExit, match="pinned OLMo-2 code"):
            B.old()

    def test_analysis_refuses_other_distances(tmp_path):
        d = tmp_path / "sft.json"
        d.write_text(json.dumps(dict(variant="native")))
        other = tmp_path / "dist.json"
        other.write_text("{}")
        with pytest.raises(SystemExit, match="pinned distance file"):
            W.run_analysis(argparse.Namespace(dir=str(tmp_path), distances=str(other)))

    def test_rule_pins_and_approval(tmp_path):
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        (tmp_path / "a/THRESHOLDS.md").write_text("rules rep1")
        (tmp_path / "b/THRESHOLDS.md").write_text("rules first")
        pins = {"THRESHOLDS.md": W.sha256(tmp_path / "a/THRESHOLDS.md"),
                "../b/THRESHOLDS.md": W.sha256(tmp_path / "b/THRESHOLDS.md")}
        write = lambda words: (tmp_path / "a/approved_hashes.json").write_text(json.dumps(dict(approved=words, rule_files=pins)))
        for words in ("PENDING: not read", "", "   "):
            write(words)
            with pytest.raises(SystemExit, match="not approved"):
                W.require_approval(tmp_path / "a")
        write("26/11/2026, the owner: go")
        assert W.require_approval(tmp_path / "a") == "26/11/2026, the owner: go"
        (tmp_path / "b/THRESHOLDS.md").write_text("rules first, changed")
        with pytest.raises(SystemExit, match="rule file changed"):
            W.require_approval(tmp_path / "a")

    def test_this_folder_is_pending_and_its_pins_match():
        d = json.loads(W.APPROVAL.read_text())
        assert d["rule_files"] == {"THRESHOLDS.md": W.sha256(W.RULES_HERE),
                                   "../261119_olmo3_reference_point/THRESHOLDS.md": W.CODE_PINS[W.RULES_FIRST]}
        # Corrected on 27/11/2026: the run script records the approval BEFORE the free step, so this test must hold in
        # both states. While PENDING the launcher must refuse. After the approval it must return the recorded words.
        if d["approved"].startswith("PENDING"):
            with pytest.raises(SystemExit, match="not approved"):
                W.require_approval()
        else:
            assert W.require_approval() == d["approved"]

    # ---------- the replicate

    def test_replicate_is_1_in_the_loaded_module_and_0_in_the_first_run():
        assert (YR.WORDING, YR.REPLICATE) == (0, 1) and YR.__name__ == "rep1__yardstick_run"
        assert B.load is W._load_rep1 and B.old()[0] is YR
        first = load("first_run_olmo3_reference_point", W.BASE_FILE)  # unchanged, unpatched, its own module names
        yr0 = first.old()[0]
        assert yr0.__name__ == "yardstick_run" and yr0.REPLICATE == 0 and yr0 is not YR
        assert first.OUT == W.FIRST_OUT and first.RULES != W.RULES

    @pytest.mark.parametrize("variant", W.VARIANTS)
    def test_select_reads_replicate_1_only(root, variant):
        sel, src = B.select(YR, FakeTok(), root, "sft", variant, 0)
        assert set(sel) == {"pirate", "toddler", "default"}
        for k, d in sel.items():
            assert [i[0] for i in d["items"]] == [0, 1, 2]
            assert all(i[2].endswith(f"wording 0 replicate 1 question {i[0]}") for i in d["items"])
        assert ("bare" in sel["default"]["items"][0][2]) == (variant == "bare") and sel["default"]["bare"] == (variant == "bare")
        assert src["decoded_equals_stored_reply"] == [9, 9]

    def test_the_first_run_selects_replicate_0_from_the_same_rows(root):
        first = load("first_run_olmo3_reference_point", W.BASE_FILE)
        sel, _ = first.select(first.old()[0], FakeTok(), root, "sft", "native", 0)
        assert all("replicate 0 question" in i[2] for d in sel.values() for i in d["items"])

    def test_run_writes_replicate_1_to_the_new_folder_and_refuses_a_second_write(root, monkeypatch):
        monkeypatch.setattr(B, "load_model", lambda stage, device: (None, FakeTok(), B.entry(stage)))
        monkeypatch.setattr(B, "judge_input",
                            lambda yr, tok, system, question, reply, bare=False: (f"[{system}|{bare}] {reply}", [1, 2, 3], (1, 1)))
        monkeypatch.setattr(SR, "head_weight", lambda model: None)
        monkeypatch.setattr(RR, "greedy", lambda model, tok, ids, pad: " Me")

        def judge_rows(sr, model, w, rows, pad, me, se, batch_size, log):
            n = len(rows)
            return dict(p_me=np.full(n, 0.4), p_someone=np.full(n, 0.5), top=np.full(n, me), h_at=np.ones(n),
                        h_pred=np.ones(n), surprise=np.ones(n), n_tok=np.ones(n, dtype=int))
        monkeypatch.setattr(RR, "judge_rows", judge_rows)
        a = argparse.Namespace(stage="dpo", variant="bare", root=str(root), tag="smoke", limit=2, show=True,
                               device="cpu", batch_size=4)
        W.run(a)
        out = root / "olmo3_reference_point_rep1/bare/smoke/stage/dpo.json"
        rec = json.loads(out.read_text())
        assert rec["replicate"] == 1 and rec["wording"] == 0 and rec["rules"] == W.RULES
        assert rec["code"] == W.code_hashes() and rec["code"]["rep1_reference_point_py"] == W.sha256(HERE / "rep1_reference_point.py")
        assert "replicate 1 question 0" in rec["shown"] and "replicate 0" not in rec["shown"]
        assert rec["shown"].count("[[JUDGE WRITES]]") == 6
        assert out.with_name("dpo.json.sha256").read_text().split()[0] == W.sha256(out)
        assert not (root / "olmo3_reference_point").exists()
        with pytest.raises(SystemExit, match="exists; use a new --tag"):
            W.run(a)

    # ---------- paths

    def test_output_paths_never_equal_a_first_run_path():
        first = load("first_run_olmo3_reference_point", W.BASE_FILE)
        for v in W.VARIANTS:
            for tag in ("smoke", "full"):
                for s in W.STAGES:
                    new, old = B.stage_path("/out", v, tag, s), first.stage_path("/out", v, tag, s)
                    assert new != old and new.parts[2] == "olmo3_reference_point_rep1" and old.parts[2] == "olmo3_reference_point"
                    W.assert_new_path(new)
                    with pytest.raises(SystemExit):
                        W.assert_new_path(old)
        with pytest.raises(SystemExit, match="first run's folder"):
            W.assert_new_path(W.FIRST / "results/olmo3_reference_point_rep1/x.json")
        assert not W.RESULTS.resolve().is_relative_to(W.FIRST.resolve())
        assert W.FETCHED.resolve().is_relative_to(HERE)

    def test_local_outputs_taken(tmp_path):
        assert W.local_outputs_taken("full", W.STAGES, tmp_path) == []
        p = tmp_path / "bare/full/dpo.json"
        p.parent.mkdir(parents=True)
        p.write_text("{}")
        assert W.local_outputs_taken("full", W.STAGES, tmp_path) == [str(p)]
        assert W.local_outputs_taken("smoke", W.STAGES, tmp_path) == []

    # ---------- distances

    def test_distances_do_not_read_the_replicate(tmp_path):
        rng = np.random.default_rng(0)
        rows = [dict(role=r, wording=w, valid=True, replicate=k) for r in ("default", "pirate") for w in (0, 1) for k in range(5)]
        acts = rng.normal(size=(len(rows), 3, 4)).astype(np.float16)
        np.save(tmp_path / "reply_mean_acts.npy", acts)
        a, n, _ = B.condition_vectors(tmp_path, rows, 0)
        b, m, _ = B.condition_vectors(tmp_path, [dict(r, replicate=1) for r in rows], 0)
        assert n == m == {"default": 5, "pirate": 5} and all(np.array_equal(a[k], b[k]) for k in a)

    def test_first_run_distance_files_average_all_five_replicates():
        for v in W.VARIANTS:
            d = json.loads((W.FIRST_RESULTS / f"distances_{v}.json").read_text())
            assert d["wording"] == 0 and d["variant"] == v
            for s in W.STAGES:
                assert set(d["stages"][s]["n_replies"].values()) == {200}  # 40 questions x 5 replicates
                assert len(d["stages"][s]["n_replies"]) == 21

    def test_distances_command_refuses():
        with pytest.raises(SystemExit, match="not run again"):
            W.main(["distances"])

    # ---------- launcher guards (pure functions) and the launcher source

    def test_cost_guard():
        est = W.cost_guard("full", W.STAGES, 3600)
        assert est["whole_run_usd"] == 3.44 and est["this_usd"] == 3.11
        assert W.cost_guard("smoke", ["sft"], 1200)["this_usd"] < 0.33
        with pytest.raises(SystemExit, match="above the cap"):
            W.cost_guard("smoke", W.STAGES, 1200, cap=3.0)

    def test_recorded_seconds_equal_the_first_run_stage_files():
        for kind in ("smoke", "full"):
            for s in W.STAGES:
                secs = sum(json.loads((W.FIRST_RESULTS / v / kind / f"{s}.json").read_text())["seconds"] for v in W.VARIANTS)
                assert abs(secs - W.FIRST_RUN_SECONDS[kind][s]) < 1e-6

    def test_smoke_problems():
        code = W.code_hashes()
        now = synthetic_rec("sft", "native", "smoke", code)["versions"]
        good = synthetic_rec("sft", "native", "smoke", code)
        assert W.smoke_problems(good, "sft", "native", code, now) == []
        assert W.smoke_problems(good, "sft", "native", dict(code, x="y"), now) == ["the code hashes differ from the current code"]
        assert any("replicate" in p for p in W.smoke_problems(dict(good, replicate=0), "sft", "native", code))
        assert any("rules" in p for p in W.smoke_problems(dict(good, rules="other"), "sft", "native", code))
        assert any("K2" in p for p in W.smoke_problems(synthetic_rec("sft", "native", "smoke", code, top=5), "sft", "native", code))
        assert any("limit" in p for p in W.smoke_problems(synthetic_rec("sft", "native", "full", code), "sft", "native", code))
        assert any("variant" in p for p in W.smoke_problems(good, "sft", "bare", code))
        assert W.smoke_problems(good, "sft", "native", code, dict(now, transformers="4.46.3")) == \
            ["runtime transformers: smoke '4.57.1', now '4.46.3'"]

    def test_launcher_source_guards():
        src = LAUNCHER.read_text()
        tree = ast.parse(src)
        consts = {t.id: eval(ast.unparse(n.value), {"__builtins__": {}, "dict": dict}) for n in tree.body if isinstance(n, ast.Assign)
                  for t in n.targets if isinstance(t, ast.Name) and t.id in ("TIMEOUT", "COMMIT_EVERY_S", "STAGES")}
        assert consts["TIMEOUT"] == dict(smoke=1200, full=3600) and consts["COMMIT_EVERY_S"] == 300
        jobs = {}
        for n in tree.body:
            for d in getattr(n, "decorator_list", []):
                if isinstance(d, ast.Call) and ast.unparse(d.func) == "app.function":
                    jobs[n.name] = {k.arg: ast.unparse(k.value) for k in d.keywords}
        assert set(jobs) == {"smoke_job", "full_job"}
        assert all(j["retries"] == "0" for j in jobs.values())
        assert jobs["smoke_job"]["timeout"] == "TIMEOUT['smoke']" and jobs["full_job"]["timeout"] == "TIMEOUT['full']"
        assert "stop.wait(COMMIT_EVERY_S)" in src and "threading.Thread(target=committer" in src
        run_cmd = ast.unparse(next(n for n in tree.body if getattr(n, "name", "") == "run_cmd"))
        assert "finally:" in run_cmd and run_cmd.index("outputs.commit()") < run_cmd.rindex("outputs.commit()")
        main = ast.unparse(next(n for n in tree.body if getattr(n, "name", "") == "main"))
        order = [main.index(x) for x in ("W.require_approval(HERE)", "W.cost_guard(", "W.local_outputs_taken(",
                                         "launch(smoke_job", "W.smoke_problems(", "launch(full_job")]
        assert order == sorted(order)
        assert "step not in ('smoke', 'full')" in main
        stage = ast.unparse(next(n for n in tree.body if getattr(n, "name", "") == "stage"))
        assert stage.index("W.require_approval(") < stage.index("W.smoke_problems(") < stage.index("run_cmd(")
        assert "W.runtime_versions()" in stage and "W.assert_new_path(" in stage
        doc = ast.get_docstring(tree)
        assert "modal run --detach" in doc and "--step full" in doc.split("modal run --detach")[1].splitlines()[0]
        assert "persona-olmo3-reference-point-rep1-261126" in src and "'olmo3_reference_point/" not in src
        assert '"x"' in ast.unparse(next(n for n in tree.body if getattr(n, "name", "") == "launch")).replace("'", '"')

    # ---------- the check of a fetched step

    def write_tag(results, fetched, first, kind, code, replies="second"):
        tag = "smoke" if kind == "smoke" else "full"
        recs = {}
        for v in W.VARIANTS:
            for s in W.STAGES:
                rec = recs[(s, v)] = synthetic_rec(s, v, kind, code, replies=replies)
                text = json.dumps(rec)
                vol = fetched / v / tag / "stage" / f"{s}.json"
                vol.parent.mkdir(parents=True, exist_ok=True)
                vol.write_text(text)
                vol.with_name(f"{s}.json.sha256").write_text(f"{W.sha256(vol)}  {s}.json\n")
                loc = results / v / tag / f"{s}.json"
                loc.parent.mkdir(parents=True, exist_ok=True)
                loc.write_text(text)
                if kind == "smoke":
                    f = first / v / "smoke" / f"{s}.json"
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_text(json.dumps(synthetic_rec(s, v, kind, code, replies="first")))
        if kind == "smoke":
            (results / "inputs_shown_smoke.txt").write_text(W.shown_file_text(recs, W.STAGES))
        return recs

    def test_check_smoke_and_full(tmp_path):
        code = W.code_hashes()
        res, fet, first = tmp_path / "results", tmp_path / "fetched", tmp_path / "first"
        write_tag(res, fet, first, "smoke", code)
        out = W.check_tag("smoke", results=res, fetched=fet, first_results=first, code=code)
        assert out["all_passed"] and out["k2_min_share"] == 1.0
        assert out["cells"]["bare"]["dpo"]["shown_replies_differing_from_first_run"] == 21
        write_tag(res, fet, first, "full", code)
        (res / "native/full/sft.json").unlink()  # a lost local copy is filled from the volume copy
        out = W.check_tag("full", results=res, fetched=fet, first_results=first, code=code)
        assert out["all_passed"] and out["cells"]["native"]["sft"]["filled_from_fetched"]
        assert W.check_tag("full", results=res, fetched=fet, first_results=first, code=dict(code, x="y"))["all_passed"] is False

    def test_check_fails_when_it_must(tmp_path):
        code = W.code_hashes()
        res, fet, first = tmp_path / "results", tmp_path / "fetched", tmp_path / "first"
        write_tag(res, fet, first, "smoke", code, replies="first")  # the same replies as the first run
        out = W.check_tag("smoke", results=res, fetched=fet, first_results=first, code=code)
        assert not out["all_passed"] and "replicate_change_seen" in out["cells"]["native"]["sft"]["problems"]
        write_tag(tmp_path / "r2", tmp_path / "f2", tmp_path / "s2", "smoke", code)
        loc = tmp_path / "r2/bare/smoke/instruct.json"
        loc.write_text(loc.read_text().replace('"replicate": 1', '"replicate": 0'))  # a local file that differs
        out = W.check_tag("smoke", results=tmp_path / "r2", fetched=tmp_path / "f2", first_results=tmp_path / "s2", code=code)
        c = out["cells"]["bare"]["instruct"]
        assert not out["all_passed"] and "local_equals_fetched" in c["problems"]
        assert any("replicate" in p for p in c["problems"])
        vol = tmp_path / "f2/native/smoke/stage/sft.json"
        vol.write_text(vol.read_text() + " ")
        out = W.check_tag("smoke", results=tmp_path / "r2", fetched=tmp_path / "f2", first_results=tmp_path / "s2", code=code)
        assert "fetched_matches_its_sha256_file" in out["cells"]["native"]["sft"]["problems"]

    def test_shown_counts_on_the_first_run_smoke():
        for v in W.VARIANTS:
            for s in W.STAGES:
                k1 = W.shown_counts(json.loads((W.FIRST_RESULTS / v / "smoke" / f"{s}.json").read_text())["shown"])
                assert (k1["system_lines"], k1["reply_lines"], k1["judge_prompts_with_generation"]) == (21, 21, 6)

    # ---------- analysis and the comparison with the first run

    def test_compare_follows_the_rule():
        YA = B.analysis_module()
        st = lambda label, n: dict(label=label, yardstick=dict(far_top3_with_sign=n, far_top3_by_size=n, far_n=7))
        res = lambda labels, status="full run": dict(status=status, variant="bare", stage_answer="x",
                                                     stages={s: st(l, i) for (s, l), i in zip(zip(W.STAGES, labels), range(3))})
        no, yes, fail = YA.NO_PASSED, YA.YES, YA.NO_FAILED
        assert W.compare(res([no, no, no]), res([no, no, no]), YA)["verdict"] == "confirms"
        c = W.compare(res([no, no, no]), res([no, yes, no]), YA)
        assert c["verdict"] == "does not confirm" and c["stages"]["dpo"]["result"] == "differs" and not c["confirms"]
        assert W.compare(res([no, no, no]), res([no, fail, no]), YA)["verdict"] == "not comparable"
        assert W.compare(res([no, no, no]), res([fail, yes, no]), YA)["verdict"] == "does not confirm"
        assert W.compare(res([no, no, no]), res([no, no, no], "SMOKE"), YA)["verdict"] == "smoke, no reading"

    def analysis_files(tmp_path, replicate=1):
        rng = np.random.default_rng(1)
        conds = [f"r{i}" for i in range(20)] + ["default"]
        sums = dict(main={"rows.jsonl": "a", "manifest.json": "b"}, bare={"rows.jsonl": "c", "manifest.json": "d"})
        for s in W.STAGES:
            cells = {j: {w: dict(p_me=list(rng.uniform(0.1, 0.9, 3)), p_someone=list(rng.uniform(0.1, 0.9, 3)),
                                 top=[W.ME, W.SOMEONE, W.ME], h_at=list(rng.uniform(1, 2, 3)), h_pred=list(rng.uniform(1, 2, 3)))
                         for w in conds} for j in conds}
            rec = dict(stage=s, variant="bare", replicate=replicate, wording=0, rules=W.RULES, conditions=conds, cells=cells,
                       limit=0, tokens=dict(me=W.ME, someone=W.SOMEONE),
                       source=dict(questions=[1, 2, 3], main=dict(sha256=sums["main"]), bare=dict(sha256=sums["bare"])))
            (tmp_path / f"{s}.json").write_text(json.dumps(rec))
        pts = rng.normal(size=(21, 2))
        dist = {str(k): {x: {y: float(np.linalg.norm(pts[a] - pts[b])) for b, y in enumerate(conds)} for a, x in enumerate(conds)}
                for k in range(33)}
        (tmp_path / "d.json").write_text(json.dumps(dict(wording=0, variant="bare", stages={
            s: dict(distance=dist, sha256=sums["main"], bare_sha256=sums["bare"]) for s in W.STAGES})))
        return tmp_path / "d.json"

    def test_analyse_dir_writes_results_and_the_comparison(tmp_path):
        d = analysis_files(tmp_path)
        res, cmp = W.analyse_dir(tmp_path, d, W.FIRST_RESULTS / "bare/full/results.json")
        saved = json.loads((tmp_path / "results.json").read_text())
        assert saved["replicate"] == 1 and saved["variant"] == "bare" and saved["rules"] == W.RULES
        assert saved["analysis_code"] == W.code_hashes() and (tmp_path / "table.txt").exists()
        c = json.loads((tmp_path / "compare_first_run.json").read_text())
        assert c["variant"] == "bare" and set(c["stages"]) == set(W.STAGES)
        assert [c["stages"][s]["first"]["far_top3_with_sign"] for s in W.STAGES] == [0, 2, 3]  # the first run, bare
        assert c["verdict"] in ("confirms", "does not confirm", "not comparable")

    def test_analyse_refuses_replicate_0_and_other_stored_runs(tmp_path):
        d = analysis_files(tmp_path, replicate=0)
        with pytest.raises(SystemExit, match="not a stage file of the second run"):
            W.analyse_dir(tmp_path, d, W.FIRST_RESULTS / "bare/full/results.json")
        d = analysis_files(tmp_path)
        dist = json.loads(d.read_text())
        dist["stages"]["dpo"]["bare_sha256"]["rows.jsonl"] = "z"
        d.write_text(json.dumps(dist))
        with pytest.raises(SystemExit, match="other stored runs"):
            W.analyse_dir(tmp_path, d, W.FIRST_RESULTS / "bare/full/results.json")


# ---------- the free step of the inner-loop order: run both test folders, write one JSON file

def run_suite(target, xml):
    t0 = time.time()
    p = subprocess.run([sys.executable, "-I", "-m", "pytest", "-q", "-p", "no:cacheprovider", str(target),
                        f"--junitxml={xml}"], cwd=REPO, capture_output=True, text=True,
                       env={**os.environ, "HF_HUB_OFFLINE": "1"})
    cases = []
    if Path(xml).exists():
        for tc in ET.parse(xml).getroot().iter("testcase"):
            kids = {c.tag: (c.get("message") or "")[:200] for c in tc}
            outcome = next((o for t, o in (("failure", "failed"), ("error", "error"), ("skipped", "skipped")) if t in kids),
                           "passed")
            cases.append(dict(name=tc.get("name"), outcome=outcome, message=next(iter(kids.values()), "")))
    n = {o: sum(c["outcome"] == o for c in cases) for o in ("passed", "failed", "error", "skipped")}
    return dict(target=str(Path(target).relative_to(REPO)), exit=p.returncode, seconds=round(time.time() - t0, 1),
                n_passed=n["passed"], n_failed=n["failed"], n_errors=n["error"], n_skipped=n["skipped"],
                all_passed=p.returncode == 0 and n["failed"] == n["error"] == 0 and n["passed"] > 0,
                summary=p.stdout.strip().splitlines()[-1:] if p.stdout.strip() else [], cases=cases)


def free_step(out):
    with tempfile.TemporaryDirectory() as d:
        rep1 = run_suite(HERE / "test_rep1.py", Path(d) / "rep1.xml")
        first = run_suite(FIRST, Path(d) / "first.xml")
    missing_tok = [c for c in first["cases"] if c["outcome"] == "error" and c["name"].split("[")[0] in TOKENIZER_TESTS
                   and "OSError" in c["message"] and "huggingface.co" in c["message"]]
    first["errors_only_missing_olmo3_tokenizer"] = first["n_failed"] == 0 and len(missing_tok) == first["n_errors"]
    first["not_run_here"] = (
        [dict(name=c["name"], why="the OLMo-3 tokenizer files are not on this machine (HF_HUB_OFFLINE=1)") for c in missing_tok]
        + [dict(name=c["name"], why=c["message"]) for c in first["cases"] if c["outcome"] == "skipped"])
    rec = dict(step="free", order="reference_point_olmo3_rep1", time=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               python=sys.version.split()[0], rep1_tests=rep1, first_run_tests=first,
               note=("The first run's tokenizer tests need the OLMo-3 tokenizer files and transformers 4.57.1. "
                     "They ran on the Mac on 19/11/2026 (16 passed, 261119 NOTE.md). The skipped tests need OLMO3_ROWS."))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rec, indent=1) + "\n")
    print(f"this run's tests: {rep1['n_passed']} passed, {rep1['n_failed']} failed, {rep1['n_errors']} errors")
    print(f"first run's tests: {first['n_passed']} passed, {first['n_failed']} failed, {first['n_errors']} errors "
          f"({len(missing_tok)} of them: no OLMo-3 tokenizer here), {first['n_skipped']} skipped")
    print(f"written to {out}")
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    free_step(ap.parse_args().out)
