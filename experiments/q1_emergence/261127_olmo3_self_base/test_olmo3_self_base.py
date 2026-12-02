"""CPU tests of the OLMo-3 Self base wrapper: pins, rule guards, the cell grid, keys and seeds, the exact base inputs
(through the local copy of the base tokenizer.json, same SHA-256 as the base pin), the free-step parts, the analysis
on planted cells, and the launcher guards. No model, no GPU, no network.

  .venv/bin/python -m pytest -q experiments/q1_emergence/261127_olmo3_self_base/test_olmo3_self_base.py
"""
import importlib.util
import json
import os
import shutil
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = Path(__file__).resolve().parent


def _load():
    if "olmo3_self_base" in sys.modules:
        return sys.modules["olmo3_self_base"]
    spec = importlib.util.spec_from_file_location("olmo3_self_base", HERE / "olmo3_self_base.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["olmo3_self_base"] = mod
    spec.loader.exec_module(mod)
    return mod


W = _load()
C = W.common()
SG = W.self_gen()
FR, FA, PG = W.formats()
A = W.analysis()
W3 = W.olmo3_self()
TOKCOPY = W.REPO / "output/olmo7b_tokenizer/tokenizer.json"
SMOKE_SHOWN = W.SELF3 / "results/inputs_shown_read-smoke.txt"
OLMO2_GEN = W.SELF2 / "runs/gen"


def base_tok():
    from transformers import PreTrainedTokenizerFast
    if not TOKCOPY.exists() or W.sha256(TOKCOPY) != W.entries()["base"]["tokenizer_json_sha256"]:
        pytest.skip("no local copy of the base tokenizer.json with the pinned SHA-256")
    return PreTrainedTokenizerFast(tokenizer_file=str(TOKCOPY), eos_token="<|endoftext|>", pad_token="<|pad|>")


# ---------- pins and rule guards ----------

def test_pins_hold_and_a_changed_file_stops(tmp_path):
    W.check_pins()
    f = tmp_path / "x.py"
    f.write_text("x = 1\n")
    with pytest.raises(SystemExit, match="pinned files changed"):
        W.check_pins({f: "0" * 64})


def test_self_common_is_patched_once_and_unchanged_on_disk():
    assert C._olmo3_self_base and C.Q40 == W.Q40 and C.BANK == W.BANK and C.E3_PY == W.E3_PY
    assert C.model_entry("base")["repo"] == "allenai/Olmo-3-1025-7B"
    assert W.sha256(W.SELF2 / "self_common.py") == W.OLD_CODE[W.SELF2 / "self_common.py"]
    assert C.R().__file__ == str(W.ROWS_PY)


def test_rules_pinned_and_approval_pending():
    got = W.check_rules()
    pins = json.loads((HERE / "approved_hashes.json").read_text())
    assert pins["approved"] == "PENDING" and got["THRESHOLDS.md"] == pins["olmo3_rule_files"]["THRESHOLDS.md"]
    assert pins["olmo2_rule_files"] == W.OLMO2_RULES
    with pytest.raises(SystemExit, match="not approved"):
        W.require_approval()


def test_approval_and_g0_with_a_copy(tmp_path):
    for n in ("THRESHOLDS.md", "approved_hashes.json"):
        shutil.copy(HERE / n, tmp_path / n)
    pins = json.loads((tmp_path / "approved_hashes.json").read_text())
    (tmp_path / "approved_hashes.json").write_text(json.dumps(dict(pins, approved="Yes, run it")))
    assert W.require_approval(tmp_path) == "Yes, run it"
    (tmp_path / "THRESHOLDS.md").write_text((HERE / "THRESHOLDS.md").read_text() + "\nchanged\n")
    with pytest.raises(SystemExit, match="G0"):
        W.require_approval(tmp_path)


def test_threshold_numbers_in_code_match_the_rule_file():
    text = (HERE / "THRESHOLDS.md").read_text()
    assert "Status: DRAFT, PENDING owner approval" in text
    assert "valid in at least 90%" in text and W.MIN_VALID_SHARE == 0.9
    assert "must see 0.05 nats" in text and W.POWER_NEEDED == 0.05
    assert "98.33%" in text and abs(W.CONF_CONFIRM - 98.3333) < 1e-3
    assert "$5 for smoke and full" in text and W.CAP_USD == 5.0


# ---------- the cell grid ----------

def test_cells_of_each_reader():
    base, sft = W.reader_cells("base"), W.reader_cells("sft")
    assert len(base) == 66 and len(set(base)) == 66 and len(sft) == 4
    assert base[:4] == sft and all(c[2] == "interview" for c in sft)
    assert {c[3] for c in base if c[2] == "assistant"} == {"sft", "dpo", "instruct", "x", "y"}
    assert {c[3] for c in base if c[1] == "shared"} == {"base", "x", "y"}
    assert not any(c[2] == "assistant" and c[3] == "base" for c in base)  # base has no assistant-turn own text
    for c in base:  # every cell the analysis asks for exists
        assert W.cell_variant(c[1] if c[1] in W.VARIANTS else "native", c[2], c[3]) == c[1]
    with pytest.raises(ValueError):
        W.reader_cells("dpo")


def test_estimate_is_under_the_cap():
    est = W.estimate()
    assert est["total_usd"] < W.CAP_USD and est["cells"] == {"base": 66, "sft": 4}


# ---------- keys, seeds and the interview text ----------

@pytest.mark.parametrize("set_name", ["result_interview", "repeat_interview"])
def test_interview_items_equal_the_olmo2_grid_seeds_and_prompts(set_name):
    """Base OLMo-3 writes on the OLMo-2 keys, seeds and E3 frame. Its tokenizer.json is the OLMo-2 file, so the
    prompt ids equal the OLMo-2 base rows' prompt ids."""
    tok = base_tok()
    R = C.R()
    items = SG.build_items(C, tok, "base", set_name)
    rows = [json.loads(line) for line in open(OLMO2_GEN / set_name / "base/rows.jsonl")]
    assert [it["key"] for it in items] == [R.row_key(r) for r in rows] and len(items) == 200
    assert [R.item_seed(it["key"]) for it in items] == [r["item_seed"] for r in rows]
    assert [it["prompt"] for it in items] == [r["prompt"] for r in rows]
    assert [it["prompt_ids"] for it in items] == [r["prompt_ids"] for r in rows]
    for it in items:
        assert it["prompt"] == W.interview_text(it["question_text"])
        assert it["prompt_ids"][0] == tok.eos_token_id and it["prompt_ids"].count(tok.eos_token_id) == 1
        assert not any(m in it["prompt"] for m in W.MARKUP)
    assert C.stop_markers("interview", "base") == tuple(C.E3().STOPS)
    assert len(SG.build_items(C, tok, "base", set_name, W.SMOKE_ROWS)) == W.SMOKE_ROWS


def test_eos_rule():
    tok = base_tok()
    assert W.eos_id(tok) == tok.eos_token_id == 100257
    with pytest.raises(SystemExit, match="eos token"):
        W.eos_id(Namespace(eos_token="</s>", eos_token_id=2))


# ---------- the exact base inputs ----------

def shown_prefixes():
    """{(variant, format): text before the reply} of the 261120 smoke dump (SFT, DPO and Instruct readers)."""
    if not SMOKE_SHOWN.exists():
        pytest.skip("no 261120 smoke dump")
    out = {}
    for block in SMOKE_SHOWN.read_text().split("===== ")[1:]:
        head, body = block.split(" =====\n", 1)
        parts = [p.strip() for p in head.split("|")]
        if parts[4] == "own text":  # "sft reader | native | result | user | own text | q10 r0 | mean entropy 1.414"
            out.setdefault((parts[1], parts[3], int(parts[5].split()[0][1:])), set()).add(body.split("[[REPLY]]")[0])
    return out


def row(tok, q, reply, prompt=None, rep=0):
    ids = list(tok(reply, add_special_tokens=False)["input_ids"])
    p = prompt if prompt is not None else W.interview_text(C.bank()[q])
    return dict(question=q, replicate=rep, valid=True, reply=reply, kept_ids=ids, format="interview", prompt=p,
                prompt_ids=list(tok(p, add_special_tokens=False)["input_ids"]))


def test_user_and_assistant_text_equal_the_261120_inputs():
    shown, bank = shown_prefixes(), C.bank()
    for v in W.VARIANTS:
        assert shown[(v, "user", 10)] == {W.EOS + W.HEADS[v]}
        assert shown[(v, "assistant", 10)] == {W.chat_prompt_text(v, bank[10])}
    assert W.HEADS["bare"] == "<|im_start|>user\n" and W.HEADS["native"].startswith("<|im_start|>system\nYou are a")


@pytest.mark.parametrize("fmt,variant", [("interview", "interview"), ("plain", "shared"), ("plain", "bare"),
                                         ("user", "native"), ("user", "bare"), ("assistant", "native"),
                                         ("assistant", "bare")])
def test_base_inputs(fmt, variant):
    tok = base_tok()
    eos, bank = tok.eos_token_id, C.bank()
    own = row(tok, 10, " It is a feeling of clarity.")
    other = row(tok, 10, "Understanding is rewarding.\n\n1. **Clarity**")
    for writer, r in (("base", own), ("sft", other), ("x", other)):
        if fmt == "assistant" and writer == "base":
            continue
        (p, rep), = W.build_inputs(tok, "base", "result", variant, fmt, writer, [r], bank)[0]
        text = tok.decode(p, skip_special_tokens=False)
        assert p[0] == eos and (p + rep).count(eos) == 1  # one <|endoftext|>, at the start
        assert rep == r["kept_ids"]  # same tokenizer file here; other text is re-encoded in the reader's tokens
        if fmt == "interview":
            assert text == r["prompt"] and not any(m in text for m in W.MARKUP)
            assert text.startswith("<|endoftext|>The following is an interview.") and text.endswith("\nGuest:")
        elif fmt == "plain":
            assert p == [eos] and not any(m in tok.decode(p + rep) for m in W.MARKUP)
        elif fmt == "user":
            assert text == W.EOS + W.HEADS[variant]
        else:
            assert text == W.EOS + W.chat_prompt_text(variant, bank[10]) and text.endswith("<|im_start|>assistant\n")
    invalid = dict(other, valid=False)
    (p, rep), = W.build_inputs(tok, "base", "result", variant, fmt, "x", [invalid], bank)[0]
    assert rep == []


def test_input_checks_refuse():
    tok, bank = base_tok(), C.bank()
    bad = row(tok, 10, "Hi <|endoftext|> there")
    with pytest.raises(SystemExit, match="exactly one"):
        W.build_inputs(tok, "base", "result", "shared", "plain", "x", [bad], bank)
    wrong = row(tok, 10, "Hi", prompt="<|endoftext|>Interviewer: hi\nGuest:")
    with pytest.raises(SystemExit, match="E3 frame"):
        W.build_inputs(tok, "base", "result", "interview", "interview", "base", [wrong], bank)
    marked = row(tok, 10, "Hi")
    marked["prompt"] = marked["prompt"]  # the E3 frame holds no markup; a plain input with markup in the reply:
    marked["reply"] = "<|im_start|>user\nHi"
    marked["kept_ids"] = list(tok(marked["reply"], add_special_tokens=False)["input_ids"])
    (p, rep), = W.build_inputs(tok, "base", "result", "shared", "plain", "x", [marked], bank)[0]
    assert p == [tok.eos_token_id]  # the reply is text: the check reads the prefix, the reply is scored as written


# ---------- the free step ----------

def test_positive_control_reproduces_the_olmo2_value():
    x = W.xy_control()
    assert x["xy_reproduces_olmo2"] and x["xy_above_0_both_sets_matched"]
    assert abs(x["sets"]["result_chat"]["full"]["I"] - 0.0928) < 5e-4


def test_inputs_check_and_planted_recovery():
    inp = W.inputs_check()
    assert inp["all_local_inputs_present_and_pinned"]
    gaps = W.stage_question_gaps(W.STAGE_CELLS, ("full",))
    assert len(gaps) == 36
    gaps.update(W.stage_question_gaps(W.STAGE_CELLS, ("matched",)))
    rec = W.planted_recovery(gaps)
    assert rec["planted_shift_recovered"]


def test_power_simulation_finds_a_large_effect_and_not_a_tiny_one():
    rng = np.random.default_rng(0)
    sim = {v: {s: rng.normal(0, 0.02, 40) for s in W.SETS} for v in ("full", "matched")}
    out = W.simulate_power(sim, W.pooled_reading, 10, grid=(0.001, 0.10))
    assert out["rates"]["0.1"]["rate"] == 1.0 and out["rates"]["0.001"]["rate"] < 0.5
    assert out["smallest_with_80pct"] == 0.10
    out = W.simulate_power(sim, W.confirm_reading, 10, grid=(0.10,))
    assert out["smallest_with_80pct"] == 0.10


# ---------- the analysis on planted cells ----------

def write_cell(d, keys, valid, offsets, entropy, surprise, reader, code):
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "tokens.npz", entropy=entropy.astype(np.float32), surprise=surprise.astype(np.float32), offsets=offsets)
    (d / "keys.json").write_text(json.dumps(dict(keys=keys, valid=valid, n_tokens=np.diff(offsets).tolist())))
    (d / "manifest.json").write_text(json.dumps(dict(limit=0, code=code, reader=reader, revision="r")))
    (d / "SHA256SUMS.txt").write_text("".join(f"{W.sha256(d / n)}  {n}\n" for n in ("tokens.npz", "keys.json", "manifest.json")))


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    """A full run made from the 261120 cells. Base reads stage s text with s's own values + DELTA, and X and Y text
    with SFT's values. So D(SFT) = -DELTA exactly; for DPO and Instruct D = -DELTA plus the SFT-minus-stage
    difference on X and Y text."""
    delta, root = 0.5, tmp_path_factory.mktemp("runs")
    code = W.code_hashes()

    def src(v, s, f, w, r):
        d = W3.cell_dir(W.STAGE_CELLS, "full", v, s, f, w, r)
        z, kj = np.load(d / "tokens.npz"), json.loads((d / "keys.json").read_text())
        return kj["keys"], kj["valid"], z["offsets"], z["entropy"].astype(np.float64), z["surprise"].astype(np.float64)

    for reader in ("base", "sft"):
        for (s, v, f, w) in W.reader_cells(reader):
            if f == "interview":
                k, val, off, ent, sur = src("bare", s, "plain", "sft" if w == "sft" else "x", "sft")
            elif w in W.STAGES:
                k, val, off, ent, sur = src(v, s, f, w, w)
                ent = ent + delta
            else:  # base own text (as SFT's own cell), X and Y (as SFT reads them)
                k, val, off, ent, sur = src(v if v in W.VARIANTS else "native", s, f, "sft" if w == "base" else w, "sft")
            write_cell(W.cell_dir(root, "full", s, v, f, w, reader), k, val, off, ent, sur, reader, code)
    for w in ("base", "sft"):
        for s in W.SETS:
            d = W.gen_dir(root, "full", s, w)
            d.mkdir(parents=True)
            (d / "rows.jsonl").write_text("".join(json.dumps(dict(valid=i != 0, question=i // 5, replicate=i % 5,
                                                                  stop_reason="eos", prompt="p", reply="r")) + "\n"
                                                  for i in range(200)))
            (d / "manifest.json").write_text(json.dumps(dict(stop_reasons={"eos": 200}, mean_kept_tokens=80.0,
                                                             model="m", revision="r")))
            (d / "SHA256SUMS.txt").write_text("x")
    for reader in ("base", "sft"):
        W.write_json(root / "full" / f"read_{reader}.json",
                     dict(reader=reader, g1_passed=True, c2=dict(passed=True, max_abs_diff=0.001), passed=True))
    return root, delta


def test_analysis_finds_the_planted_difference(planted, tmp_path):
    root, delta = planted
    res = W.analyse(root, tmp_path / "analysis")
    assert res["refused"] is False and res["checks"]["precondition"] == 0.995
    for r in W.STAGES:
        rec = res["confirmatory_proposed"]["tests"][r]
        for view in ("full", "matched"):
            for s in W.SETS:
                if r == "sft":
                    assert abs(rec[view][s]["point"] + delta) < 1e-5
                assert rec[view][s]["point"] < -delta / 2
        assert rec["reading"] == "stage lower than base"
    for v in W.VARIANTS:
        for view in ("full", "matched"):
            assert abs(res["arm_c_base_control"][v]["sft"]["all"]["D"][view]["point"] + delta) < 1e-5
    stage = json.loads((W.SELF3 / "results/pooled.json").read_text())["variants"]
    for v in W.VARIANTS:  # the stage gap equals the 261120 pooled values (same code, same cells)
        for name in PG.STAGES:
            for view in ("full", "matched"):
                assert abs(res["arm_c_base_control"][v][name]["all"]["stage_gap"][view]["point"]
                           - stage[v]["pooled"][f"{name}|all|{view}"]["point"]) < 1e-9
    out = json.loads((tmp_path / "analysis/results.json").read_text())
    assert set(out["arm_a_base_own_text"]) == {"user_native", "user_bare", "plain"}
    assert set(out["arm_b_interview_pair_base_sft"]["result"]) == {"full", "matched"}


def test_failed_check_refuses_and_writes_no_number(planted, tmp_path):
    root, _ = planted
    f = root / "full" / "read_base.json"
    keep = f.read_text()
    f.write_text(json.dumps(dict(json.loads(keep), c2=dict(passed=False, max_abs_diff=0.5))))
    try:
        res = W.analyse(root, tmp_path / "a")
    finally:
        f.write_text(keep)
    assert res["refused"] and "C2" in res["failed_checks"]
    assert "confirmatory_proposed" not in json.loads((tmp_path / "a/results.json").read_text())


def test_precondition_refuses(planted, tmp_path):
    root, _ = planted
    d = W.gen_dir(root, "full", "repeat", "base")
    keep = (d / "rows.jsonl").read_text()
    (d / "rows.jsonl").write_text("".join(json.dumps(dict(valid=i % 2 == 0, question=i // 5, replicate=i % 5,
                                                          stop_reason="eos", prompt="p", reply="r")) + "\n"
                                          for i in range(200)))
    try:
        res = W.analyse(root, tmp_path / "a")
    finally:
        (d / "rows.jsonl").write_text(keep)
    assert res["refused"] and res["failed_checks"] == ["precondition"]


# ---------- GPU entry guards (no model is loaded) ----------

def test_full_run_needs_a_passed_smoke(tmp_path):
    a = Namespace(model="base", phase="read", mode="full", root=str(tmp_path), device="cpu", batch_size=8)
    with pytest.raises(SystemExit, match="no passed smoke"):
        W.cmd_run(a)
    smoke = tmp_path / W.OUT / "smoke"
    W.write_json(smoke / "read_base.json", dict(code=dict(W.code_hashes(), olmo3_self_base_py="old"), passed=True))
    with pytest.raises(SystemExit, match="no passed smoke"):
        W.cmd_run(a)


def test_launcher():
    text = (HERE / "modal_self_base.py").read_text()
    for p in W.OLD_CODE:
        assert Path(p).name in text
    for n in ("olmo3_self_base.py", "THRESHOLDS.md", "approved_hashes.json", "persona-olmo3-7b-weights-261118",
              "persona-gpu-runs-261112", '"transformers==4.57.1", "tokenizers==0.22.1"', "outputs.commit()",
              "stop.wait(300)", "W.require_approval()", "return_exceptions=True", "inputs_shown"):
        assert n in text
    spec = importlib.util.spec_from_file_location("modal_self_base", HERE / "modal_self_base.py")
    M = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(M)
    except Exception as ex:  # noqa: BLE001
        pytest.skip(f"modal launcher does not import here: {ex!r}")
    for f in M.FILES:
        assert (M.REPO / f).exists(), f
    with pytest.raises(SystemExit, match="not approved"):
        M.guard("smoke")
    with pytest.raises(SystemExit, match="smoke or full"):
        M.guard("gen")
