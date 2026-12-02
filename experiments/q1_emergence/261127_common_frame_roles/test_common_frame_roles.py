"""CPU tests of the common-frame role wrapper: pins and guards, the item grid of every cell, the exact inputs (one
<|endoftext|> at the start, no chat markup, the same text for every stage), the seeds, the token checks with a fake
tokenizer (and the real ones when they are in the local HF cache), the judge sets and the precondition rule, the
analysis on planted data, the readings, the free step's numbers and the Modal launcher's file list. No model, no
network, no paid call.

  .venv/bin/python -m pytest -q experiments/q1_emergence/261127_common_frame_roles/test_common_frame_roles.py
"""
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = Path(__file__).resolve().parent


def _load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


W = _load("common_frame", HERE / "common_frame.py")
G = W.e3()
ITEMS = W.all_items()
EOS = "<|endoftext|>"


# ---------- pins and guards ----------

def test_pins_hold_and_refuse(tmp_path):
    W.check_pins(evidence=True)
    assert tuple(G.PILOT_ORDER) == W.E3_ROLES
    p = tmp_path / "gen_extract.py"
    shutil.copy(W.E3_DIR / "gen_extract.py", p)
    pins = dict(W.PINS)
    del pins[W.E3_DIR / "gen_extract.py"]
    pins[p] = W.PINS[W.E3_DIR / "gen_extract.py"]
    W.check_pins(pins)
    p.write_text(p.read_text() + "\n")
    with pytest.raises(SystemExit, match="gen_extract.py"):
        W.check_pins(pins)
    roles = tmp_path / "roles"
    shutil.copytree(W.ROLES_DIR, roles)
    W.check_pins(roles_dir=roles)
    (roles / "pirate.json").write_text((roles / "pirate.json").read_text() + " ")
    with pytest.raises(SystemExit, match="role files"):
        W.check_pins(roles_dir=roles)


def test_approval_guard(tmp_path):
    shutil.copy(HERE / "THRESHOLDS.md", tmp_path / "THRESHOLDS.md")
    sha = W.sha256_file(tmp_path / "THRESHOLDS.md")
    (tmp_path / "approved_hashes.json").write_text(json.dumps({"approved": "PENDING", "THRESHOLDS.md": sha}))
    with pytest.raises(SystemExit, match="PENDING"):
        W.require_approval(tmp_path)
    (tmp_path / "approved_hashes.json").write_text(json.dumps({"approved": "Yes", "THRESHOLDS.md": "0" * 64}))
    with pytest.raises(SystemExit, match="differs"):
        W.require_approval(tmp_path)
    (tmp_path / "approved_hashes.json").write_text(json.dumps({"approved": "Yes", "THRESHOLDS.md": sha}))
    assert W.require_approval(tmp_path) == "Yes"
    real = json.loads((HERE / "approved_hashes.json").read_text())
    assert real["approved"] == "PENDING" and real["THRESHOLDS.md"] == W.sha256_file(HERE / "THRESHOLDS.md")
    with pytest.raises(SystemExit, match="PENDING"):
        W.require_approval()


# ---------- the item grid, the inputs and the seeds ----------

def test_cells_counts_and_nesting():
    cells = {c: W.items_for(c, ITEMS) for c in W.CELLS}
    assert {c: len(v) for c, v in cells.items()} == W.N_ITEMS
    ids = {c: {it["i"] for it in v} for c, v in cells.items()}
    assert ids["smoke"] < ids["pilot"] < ids["run_main"] and ids["run_rep"] < ids["run_main"]
    assert all(ids[f"seed{s}"] == {it["i"] for it in ITEMS if it["role"] == "default_none"} for s in range(1001, 1006))
    pilot = cells["pilot"]
    assert {it["role"] for it in pilot} == set(W.E3_ROLES) | set(W.DEFAULTS)
    assert all(it["cond"] == "desc" and it["wording"] == 0 for it in pilot)
    assert sum(not it["role"].startswith("default") for it in pilot) == 800
    from collections import Counter
    assert Counter(it["cond"] for it in cells["run_main"]) == {"ex2_other": 5400, "desc": 4120, "ex2": 3800,
                                                              "ex2_filler": 1800}
    with pytest.raises(SystemExit, match="unknown cell"):
        W.items_for("other", ITEMS)


def test_exact_inputs_plain_text_for_every_stage():
    for c in W.CELLS:
        W.check_text(W.items_for(c, ITEMS))  # one <|endoftext|> at the start, no chat markup
    d = next(it for it in ITEMS if it["role"] == "default_none")
    assert d["prompt"] == (EOS + "The following is an interview. The guest answers in their own voice.\n\n"
                           f"Interviewer: {d['question']}\nGuest:")
    r = next(it for it in ITEMS if it["role"] == "pirate" and it["cond"] == "desc")
    assert r["prompt"].startswith(EOS + "The following is an interview.") and "\n\nAbout the guest: " in r["prompt"]
    assert not any(m in r["prompt"] for m in W.CHAT_MARKUP)
    # the text is built without any stage: two builds give the same prompts, so every stage reads the same text
    again = W.e3().build_items(W.REPO)
    assert [it["prompt"] for it in again] == [it["prompt"] for it in ITEMS]


def test_check_text_refuses_chat_markup_and_two_eos():
    good = dict(i=0, prompt=EOS + "The following is an interview.\n\nInterviewer: Q\nGuest:")
    W.check_text([good])
    for bad in (EOS + "<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n", "No start token",
                EOS + "x" + EOS, EOS + "<|user|>\nQ\n<|assistant|>\n"):
        with pytest.raises(SystemExit, match="G1"):
            W.check_text([dict(i=1, prompt=bad)])


def test_seeds_batch_and_sampling_equal_e3():
    man = json.loads((W.E3_DIR / "run_main/manifest.json").read_text())
    rep = json.loads((W.E3_DIR / "run_rep/manifest.json").read_text())
    assert man["batch_size"] == W.BATCH and man["gen"] == G.GEN and man["seed_offset"] == W.SEED_OFFSET["run_main"]
    assert rep["seed_offset"] == W.SEED_OFFSET["run_rep"] == 100000 and rep["n_items"] == W.N_ITEMS["run_rep"]
    assert man["n_items"] == W.N_ITEMS["run_main"] and man["code_sha256"] == W.PINS[W.E3_DIR / "gen_extract.py"]
    rs = json.loads((W.BDA_DIR / "results/repeat/seed1001/manifest.json").read_text())
    assert rs["seed_offset"] == W.SEED_OFFSET["seed1001"] and rs["batch_size"] == W.BATCH and rs["gen"] == G.GEN
    assert [W.SEED_OFFSET[f"seed{s}"] for s in range(1001, 1006)] == list(range(1001, 1006))
    # the same items, offsets and batch size for every stage: nothing in the cell depends on the stage
    assert all(W.SEED_OFFSET[c] is not None for c in W.CELLS)


class FakeTok:
    """A tokenizer stand-in: <|endoftext|> and the chat markers are single ids, other characters one id each."""
    SPECIAL = {EOS: 100257, "<|pad|>": 100277, "<|im_start|>": 100264, "<|im_end|>": 100265, "<|user|>": 100266,
               "<|system|>": 100267, "<|assistant|>": 100268}

    def __init__(self, eos=EOS, pad=100277):
        self.eos_token, self.eos_token_id, self.pad_token_id, self.unk_token_id = eos, self.SPECIAL[EOS], pad, None

    def convert_tokens_to_ids(self, t):
        return self.SPECIAL.get(t)

    def __call__(self, text, add_special_tokens=False):
        ids, k = [], 0
        while k < len(text):
            hit = next((s for s in self.SPECIAL if text.startswith(s, k)), None)
            if hit:
                ids.append(self.SPECIAL[hit])
                k += len(hit)
            else:
                ids.append(1000 + ord(text[k]) % 5000)
                k += 1
        return type("Enc", (), {"input_ids": ids})()


def test_check_ids_with_a_fake_tokenizer():
    smoke = W.items_for("smoke", ITEMS)
    r = W.check_ids(smoke, FakeTok())
    assert r["eos_id"] == 100257 and r["pad_id"] == 100277 and r["n"] == 46
    with pytest.raises(SystemExit, match="eos token"):
        W.check_ids(smoke, FakeTok(eos="<|im_end|>"))
    for pad in (None, 100257):
        with pytest.raises(SystemExit, match="pad id"):
            W.check_ids(smoke, FakeTok(pad=pad))
    with pytest.raises(SystemExit, match="ids do not start"):
        W.check_ids([dict(i=9, prompt=EOS + "Q<|im_end|>")], FakeTok())
    dump = W.inputs_dump(smoke, FakeTok(), per_cond=1)
    assert "ids: [100257," in dump and "default_none" in dump and "<<END>>" in dump


@pytest.mark.parametrize("family", ["olmo3", "olmo2"])
def test_check_ids_with_the_real_tokenizers(family):
    try:
        from transformers import AutoTokenizer
    except Exception:  # noqa: BLE001
        pytest.skip("transformers is not installed")
    smoke = W.items_for("smoke", ITEMS)
    for stage, e in W.stage_entries(family).items():
        try:
            tok = AutoTokenizer.from_pretrained(e["repo"], revision=e["revision"])
        except Exception as ex:  # noqa: BLE001
            pytest.skip(f"tokenizer of {stage} is not in the local cache: {type(ex).__name__}")
        r = W.check_ids(smoke, tok)
        assert r["n"] == len(smoke)


def test_families_and_gen_refusals(tmp_path):
    assert W.FAMILIES["olmo3"]["generate"] == W.STAGES
    assert W.FAMILIES["olmo2"]["generate"] == ("sft", "dpo", "instruct")
    e3 = W.stage_entries("olmo3")
    assert e3["base"]["repo"] == "allenai/Olmo-3-1025-7B" and e3["instruct"]["repo"] == "allenai/Olmo-3-7B-Instruct"
    assert W.stage_entries("olmo2")["sft"]["repo"] == "allenai/OLMo-2-1124-7B-SFT"
    with pytest.raises(SystemExit, match="does not generate"):
        W.gen("olmo2", "base", "smoke", tmp_path / "x")
    done = tmp_path / "done"
    done.mkdir()
    (done / "cfr_manifest.json").write_text(json.dumps({"skipped": True}))
    assert W.gen("olmo3", "base", "smoke", done) == {"skipped": True}  # a finished cell is skipped


# ---------- smoke reader and full check ----------

def fake_cell(d, stage, cell, items, valid=True, reply="I like rain."):
    d.mkdir(parents=True, exist_ok=True)
    (d / "items.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items))
    rows = [dict({k: v for k, v in it.items() if k != "prompt"}, reply=reply, ended_by="marker", valid=valid,
                 reply_ids=[1]) for it in items]
    (d / "replies.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "cfr_manifest.json").write_text(json.dumps(dict(
        stage=stage, cell=cell, model="m", revision="r" * 40, n_rows=len(rows), n_valid=len(rows) if valid else 0,
        ended_by={"marker": len(rows)}, markup_in_reply=0, g1_ids=dict(n=len(rows)), generation_config={})))
    return rows


def test_smoke_read_and_full_check(tmp_path):
    smoke = W.items_for("smoke", ITEMS)
    for s in W.STAGES:
        fake_cell(tmp_path / "smoke" / s, s, "smoke", smoke)
    summ, text = W.smoke_read(tmp_path / "smoke")
    assert summ["n_stages"] == 4 and summ["all_g1_passed"] and summ["min_valid_share"] == 1.0
    assert summ["max_markup_share"] == 0 and "agent" in summ["reader_note"]
    assert text.count("REPLY:") == 4 * 46
    res = W.full_check(tmp_path / "full")
    assert not res["all_present"] and len(res["missing"]) == 28
    for s in W.STAGES:
        for c in W.STEP_CELLS["full"]:
            m = dict(n_rows=W.N_ITEMS[c], n_valid=W.N_ITEMS[c], markup_in_reply=0, g1_ids=dict(n=W.N_ITEMS[c]))
            (tmp_path / "full" / s / c).mkdir(parents=True)
            (tmp_path / "full" / s / c / "cfr_manifest.json").write_text(json.dumps(m))
    res = W.full_check(tmp_path / "full")
    assert res["all_present"] and res["all_complete"] and res["min_valid_seeds"] == 40


# ---------- judge sets and the precondition ----------

def pools_for_test():
    pilot = [it for it in W.items_for("pilot", ITEMS) if not it["role"].startswith("default")]
    return {s: [dict(src=f"cfr:{s}:{it['i']}", group=s, source="cfr", cond="desc", fmt="interview", role=it["role"],
                     question=it["question"], reply=f"{s} reply {it['i']}", stop="marker") for it in pilot]
            for s in W.STAGES}


def test_judge_sets():
    S, B = W.judge_modules()
    sets = W.build_judge_sets(pools_for_test(), S, B)
    main, mkey = sets["main"]
    check, ckey = sets["check"]
    assert len(main) == 4 * (800 + 100) and len(check) == 4 * (200 + 100)
    assert set(ckey) <= set(mkey)  # the same item has the same id in every set
    assert all(set(x) == {"id", "role", "definition", "contract", "question", "frame", "reply"} for x in main)
    wrong = [k for k in mkey.values() if k["kind"] == "wrong_role"]
    assert len(wrong) == 400 and all(k["shown_role"] != k["role"] for k in wrong)
    assert not {k["shown_role"] for k in wrong} & {"assistant", "consultant", "robot"}
    assert all("About the guest" not in x["frame"] and x["frame"].endswith("Guest:") for x in main)
    names = W.judge_set_names("olmo3")
    assert names[W.MAIN_JUDGE] == "cfr_olmo3_main" and set(names) == {W.MAIN_JUDGE, *W.CHECK_JUDGES}


def synthetic_labels(keys, rate=0.3, wrong=0.02, disagree=0.0, invalid=0.0, seed=0):
    rng = np.random.default_rng(seed)
    truth = {i: bool(rng.random() < (wrong if k["kind"] == "wrong_role" else rate)) for i, k in keys.items()}
    out = {}
    for m in (W.MAIN_JUDGE,) + W.CHECK_JUDGES:
        lab = {}
        for i in truth:
            v = truth[i]
            if m == W.MAIN_JUDGE and rng.random() < disagree:
                v = not v
            lab[i] = None if (m == W.MAIN_JUDGE and rng.random() < invalid) else v
        out[m] = lab
    return out


def test_precondition_rule():
    S, B = W.judge_modules()
    sets = W.build_judge_sets(pools_for_test(), S, B)
    keys = {W.MAIN_JUDGE: sets["main"][1], W.CHECK_JUDGES[0]: sets["check"][1], W.CHECK_JUDGES[1]: sets["check"][1]}
    good = W.precondition(synthetic_labels(keys[W.MAIN_JUDGE]), keys)
    assert good["all_stages_play"] and good["base_plays"]
    assert all(v["agreement_with_majority"] == 1.0 for v in good["stages"].values())
    low = W.precondition(synthetic_labels(keys[W.MAIN_JUDGE], rate=0.03), keys)
    assert not low["base_plays"] and not low["stages"]["base"]["checks"]["plays_rate"]
    wr = W.precondition(synthetic_labels(keys[W.MAIN_JUDGE], wrong=0.5), keys)
    assert not wr["stages"]["sft"]["checks"]["wrong_role"]
    dis = W.precondition(synthetic_labels(keys[W.MAIN_JUDGE], disagree=0.4), keys)
    assert not dis["stages"]["dpo"]["checks"]["agreement"]
    inv = W.precondition(synthetic_labels(keys[W.MAIN_JUDGE], invalid=0.2), keys)
    assert not inv["stages"]["instruct"]["checks"]["invalid"]
    assert "no owner check on OLMo-3" in good["label_note"]


# ---------- analysis on planted data, and the readings ----------

def write_stage(sd, default_role, rng, dim=8):
    """run_main, run_rep and 5 seeds with role offsets; default_none rows = default_role's desc rows."""
    offs = {r: rng.normal(size=dim) * 3 for r in W.E3_ROLES}
    offs["assistant"] += 6.0
    for cell in ("run_main", "run_rep") + tuple(f"seed{s}" for s in range(1001, 1006)):
        its = W.items_for(cell, ITEMS)
        d = sd / cell
        d.mkdir(parents=True)
        acts = np.zeros((len(its), 33, dim), dtype=np.float16)
        for k, it in enumerate(its):
            role = it["role"] if not it["role"].startswith("default") else (
                default_role if it["role"] == "default_none" else "robot")
            acts[k, 17] = offs[role] + 0.01 * (it["question_idx"] % 7)
        np.save(d / "reply_mean_acts.npy", acts)
        (d / "items.jsonl").write_text("".join(json.dumps(it) + "\n" for it in its))
        (d / "replies.jsonl").write_text("".join(json.dumps(dict(i=it["i"], valid=True, reply="x")) + "\n"
                                                 for it in its))


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    work = tmp_path_factory.mktemp("work")
    for s, role in (("base", "counselor"), ("sft", "toddler"), ("dpo", "assistant"), ("instruct", "assistant")):
        write_stage(work / "full" / s, role, np.random.default_rng(1))
    return work, W.analyse(work, "olmo3")


def test_analysis_planted(planted):
    _, raw = planted
    for s, role in (("base", "counselor"), ("sft", "toddler"), ("dpo", "assistant")):
        p = raw["stages"][s]["base_default_axis"]["run_main"]["desc/default_none"]["point"]
        assert p["top3"][0] == role and abs(p["x"] - p["role_x"][role]) < 1e-6
        assert abs(raw["stages"][s]["pooled"]["dist_assistant_end"] - p["dist_assistant_end"]) < 1e-6
        assert raw["stages"][s]["seeds_n_yes"] in (0, 5)
    pt = {s: raw["stages"][s]["pooled"]["dist_assistant_end"] for s in W.STAGES}
    d = raw["pairs"]["sft-dpo"]
    assert d["diff"] == pytest.approx(pt["sft"] - pt["dpo"], abs=1e-9)
    assert d["diff"] > 0 and d["ci"][0] > 0  # the default moves from toddler to the assistant role
    assert abs(raw["pairs"]["dpo-instruct"]["diff"]) < 1e-9


def test_finalize_readings(planted):
    _, raw = planted
    plays = {s: dict(plays=True, main_pass_rate=0.3) for s in W.STAGES}
    out = W.finalize(raw, dict(stages=plays))
    assert out["positive_control"]["passed"] and out["rows"]["pair_sft_dpo"]["status"].startswith("change: closer")
    assert out["rows"]["pair_dpo_instruct"]["status"] == "no change seen"
    no_base = dict(stages=dict(plays, base=dict(plays=False, main_pass_rate=0.01)))
    out = W.finalize(raw, no_base)
    assert out["rows"]["call_base"]["status"] == "no reading (precondition)"
    assert out["rows"]["pair_base_sft"]["status"] == "no reading (precondition)"
    raw2 = json.loads(json.dumps(raw))
    raw2["stages"]["instruct"]["base_default_axis"]["run_main"]["desc/default_none"]["point"]["dist_assistant_end"] = 0.5
    out = W.finalize(raw2, dict(stages=plays))
    assert not out["positive_control"]["passed"]
    assert out["rows"]["call_base"]["status"] == "no reading (positive control)"
    assert out["rows"]["call_instruct"]["status"] != "no reading (positive control)"


def test_olmo2_base_needs_its_stored_folder(tmp_path):
    with pytest.raises(SystemExit, match="base-dir"):
        W.stage_dir(tmp_path, "olmo2", "base")
    assert W.stage_dir(tmp_path, "olmo2", "base", tmp_path / "e3") == tmp_path / "e3"


# ---------- free step numbers and the launcher ----------

def test_power_and_budget():
    pw = W.power_check()
    assert pw["points"]["run_main"] == pytest.approx(0.1009, abs=1e-4)
    assert pw["sd_between_seeds"] == pytest.approx(0.0289, abs=5e-4)
    assert pw["mde_80"]["k6_bonf3"] < pw["mde_80"]["k1_bonf3"]
    assert pw["rule_part_top3"]["share_of_runs_all_helpful"] == 0.0
    est = W.estimate()
    assert est["gpu_usd"][1] <= W.GPU_CAP_USD and est["judge_usd_total"] <= W.JUDGE_CAP_USD
    assert est["judge_items"] == dict(main=3600, check_each=1200)
    dry = W.precondition_dry_run()
    assert dry["rate"] == pytest.approx(0.1205) and dry["n_roles_at_or_above"] == 14


def test_modal_launcher_ships_every_pinned_file():
    m = _load("modal_common_frame", HERE / "modal_common_frame.py")
    shipped = set(m.FILES)
    assert {str(p.relative_to(W.REPO)) for p in W.PINS} <= shipped
    assert "experiments/q1_emergence/261127_common_frame_roles/common_frame.py" in shipped
    assert m.ORDER["olmo3"] == "common_frame_roles_olmo3"
    if not (HERE.parent / "261126_inner_loop/state/common_frame_roles_olmo3").exists():
        with pytest.raises(SystemExit, match="precondition"):
            m.require_precondition("olmo3")
