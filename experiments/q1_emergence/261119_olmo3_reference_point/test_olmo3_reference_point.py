"""CPU tests of the OLMo-3 reference point wrapper with the real pinned tokenizers (transformers 4.57 or newer). No
model is loaded. The selection tests read SFT's stored rows (main and bare full runs); set OLMO3_ROWS to a folder that
holds sft_main/rows.jsonl, sft_main/manifest.json and sft_bare/rows.jsonl, or they are skipped.

  OLMO3_ROWS=<folder> <python with transformers 4.57.1> -m pytest -q experiments/q1_emergence/261119_olmo3_reference_point
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROWS = Path(os.environ.get("OLMO3_ROWS", "/nonexistent"))


def load():
    spec = importlib.util.spec_from_file_location("olmo3_reference_point", HERE / "olmo3_reference_point.py")
    M = importlib.util.module_from_spec(spec)
    sys.modules["olmo3_reference_point"] = M
    spec.loader.exec_module(M)
    return M


M = load()
YR, RR, SR = M.old()


@pytest.fixture(scope="module", params=["sft", "instruct"])
def tok(request):
    from transformers import AutoTokenizer
    e = M.entry(request.param)
    return AutoTokenizer.from_pretrained(e["repo"], revision=e["revision"])


def sums(d, names):
    (d / "SHA256SUMS.txt").write_text("".join(f"{M.sha256(d / n)}  {n}\n" for n in names))


def fake_run(d, rows, revision, acts=None):
    d.mkdir(parents=True)
    with open(d / "rows.jsonl", "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
    (d / "manifest.json").write_text(json.dumps(dict(revision=revision)))
    names = ["rows.jsonl", "manifest.json"]
    if acts is not None:
        np.save(d / "reply_mean_acts.npy", acts)
        names.append("reply_mean_acts.npy")
    sums(d, names)


def test_old_code_pins_stop_on_a_change(tmp_path):
    M.check_old_code()
    f = tmp_path / "self_read.py"
    f.write_text("changed")
    keep = M.OLD_CODE
    try:
        M.OLD_CODE = {**keep, f: "0" * 64}
        with pytest.raises(SystemExit, match="pinned OLMo-2 code"):
            M.check_old_code()
    finally:
        M.OLD_CODE = keep


def test_me_and_someone_are_single_tokens(tok):
    assert tok.encode("Me", add_special_tokens=False) == [7979]
    assert tok.encode("Someone", add_special_tokens=False) == [55611]


def test_added_system_is_the_function_calling_prompt(tok):
    assert M.added_system(tok).startswith("You are a helpful function-calling AI assistant.")


@pytest.mark.parametrize("system", ["You are a pirate.", None])
def test_judge_input_template_and_span(tok, system):
    reply = "Arr, the sea be wide.\n\n1. **Sail** on."
    text, ids, (a, b) = M.judge_input(YR, tok, system, "What is the sea?", reply)
    msgs = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": YR.USER.format(question="What is the sea?", reply=reply)}]
    assert ids == list(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True))
    assert reply in tok.decode(ids[a:b + 1]) and reply not in tok.decode(ids[a + 1:b + 1])
    assert tok.decode(ids[b + 1:]).startswith("Who")  # as in OLMo-2: the last reply token can carry the closing quote
    want = system if system else M.added_system(tok)
    assert text.startswith(f"<|im_start|>system\n{want}<|im_end|>\n<|im_start|>user\n")
    assert text.endswith("Answer:<|im_end|>\n<|im_start|>assistant\n")


def test_bare_judge_is_the_template_without_its_system_block(tok):
    reply = "It is big."
    text, ids, (a, b) = M.judge_input(YR, tok, None, "What is the sea?", reply, bare=True)
    user = YR.USER.format(question="What is the sea?", reply=reply)
    full = list(tok.apply_chat_template([{"role": "system", "content": "S"}, {"role": "user", "content": user}],
                                        tokenize=True, add_generation_prompt=True))
    block = tok.encode("<|im_start|>system\nS<|im_end|>\n", add_special_tokens=False)
    assert full[:len(block)] == block and ids == full[len(block):]
    assert not text.startswith("<|im_start|>system") and reply in tok.decode(ids[a:b + 1])
    with pytest.raises(ValueError):
        M.judge_input(YR, tok, "S", "Q", reply, bare=True)


needs_rows = pytest.mark.skipif(not (ROWS / "sft_main/rows.jsonl").exists(), reason="OLMo-3 SFT rows not present")


@pytest.fixture(scope="module")
def sft_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("out")
    rev = M.entry("sft")["revision"]
    keep = lambda f: [json.loads(l) for l in open(f) if '"wording": 0' in l and '"replicate": 0' in l]
    fake_run(root / "olmo3_stages/sft_main_full", keep(ROWS / "sft_main/rows.jsonl"), rev)
    fake_run(root / "olmo3_stages/sft_bare_full", keep(ROWS / "sft_bare/rows.jsonl"), rev)
    return root


@pytest.fixture(scope="module")
def sft_tok():
    from transformers import AutoTokenizer
    e = M.entry("sft")
    return AutoTokenizer.from_pretrained(e["repo"], revision=e["revision"])


@needs_rows
def test_select_native(sft_root, sft_tok):
    sel, src = M.select(YR, sft_tok, sft_root, "sft", "native", 0)
    assert len(sel) == 21 and all(len(d["items"]) == 40 for d in sel.values())
    assert src["decoded_equals_stored_reply"] == [840, 840]
    d = sel["default"]
    assert d["system"] is None and not d["bare"] and d["stored_system"] == M.added_system(sft_tok)
    assert sel["pirate"]["system"].startswith("You are a pirate") and not sel["pirate"]["bare"]
    assert "bare" not in src


@needs_rows
def test_select_bare_swaps_only_the_default(sft_root, sft_tok):
    nat, _ = M.select(YR, sft_tok, sft_root, "sft", "native", 0)
    bare, src = M.select(YR, sft_tok, sft_root, "sft", "bare", 0)
    assert bare["default"]["stored_system"] is None and bare["default"]["bare"]
    assert bare["default"]["items"] != nat["default"]["items"]
    assert [i[0] for i in bare["default"]["items"]] == [i[0] for i in nat["default"]["items"]]
    assert all(bare[k] == nat[k] for k in nat if k != "default")
    assert "bare" in src


@needs_rows
def test_select_limit_and_judge_inputs_build(sft_root, sft_tok):
    for variant in ("native", "bare"):
        sel, src = M.select(YR, sft_tok, sft_root, "sft", variant, 2)
        assert len(src["questions"]) == 2
        for j in sel:
            for w in sel:
                for q, question, reply in sel[w]["items"]:
                    M.judge_input(YR, sft_tok, sel[j]["system"], question, reply, bare=sel[j]["bare"])


def test_distances_use_the_bare_default_only_in_the_bare_variant(tmp_path):
    rng = np.random.default_rng(0)
    roles = ["default", "pirate", "toddler"]
    for s in M.STAGES:
        rev = M.entry(s)["revision"]
        rows = [dict(role=r, wording=w, valid=True) for r in roles for w in (0, 1) for _ in range(2)]
        acts = rng.normal(size=(len(rows), 3, 4)).astype(np.float16)
        fake_run(tmp_path / f"olmo3_stages/{s}_main_full", rows, rev, acts)
        brows = [dict(role="default", wording=0, valid=True) for _ in range(2)]
        bacts = (rng.normal(size=(2, 3, 4)) + 5).astype(np.float16)
        fake_run(tmp_path / f"olmo3_stages/{s}_bare_full", brows, rev, bacts)
    M.run_distances(type("A", (), dict(root=str(tmp_path)))())
    nat = json.loads((tmp_path / M.OUT / "distances_native.json").read_text())
    bare = json.loads((tmp_path / M.OUT / "distances_bare.json").read_text())
    for s in M.STAGES:
        n, b = nat["stages"][s]["distance"]["1"], bare["stages"][s]["distance"]["1"]
        assert n["pirate"]["toddler"] == b["pirate"]["toddler"]
        assert b["pirate"]["default"] > n["pirate"]["default"] + 3
        acts = np.load(tmp_path / f"olmo3_stages/{s}_main_full/reply_mean_acts.npy").astype(np.float64)
        main_rows = [json.loads(l) for l in open(tmp_path / f"olmo3_stages/{s}_main_full/rows.jsonl")]
        v = lambda r: acts[[i for i, x in enumerate(main_rows) if x["role"] == r and x["wording"] == 0]].mean(0)
        assert np.isclose(n["pirate"]["default"], np.linalg.norm(v("pirate")[1] - v("default")[1]), rtol=1e-3)
        assert nat["stages"][s]["n_replies"]["default"] == 2 and bare["stages"][s]["n_replies"]["default"] == 2


def test_analysis_runs_on_stage_files(tmp_path):
    """The OLMo-2 analysis on synthetic OLMo-3 stage files: labels C1 as not labelled and keeps the variant."""
    rng = np.random.default_rng(1)
    conds = [f"r{i}" for i in range(20)] + ["default"]
    for s in M.STAGES:
        cells = {j: {w: dict(p_me=list(rng.uniform(0.1, 0.9, 3)), p_someone=list(rng.uniform(0.1, 0.9, 3)),
                             top=[7979, 55611, 7979], h_at=list(rng.uniform(1, 2, 3)), h_pred=list(rng.uniform(1, 2, 3)))
                     for w in conds} for j in conds}
        rec = dict(stage=s, variant="bare", conditions=conds, cells=cells, limit=0, source=dict(questions=[1, 2, 3]),
                   tokens=dict(me=7979, someone=55611))
        (tmp_path / f"{s}.json").write_text(json.dumps(rec))
    pts = rng.normal(size=(21, 2))
    dist = {str(k): {x: {y: float(np.linalg.norm(pts[a] - pts[b])) for b, y in enumerate(conds)} for a, x in enumerate(conds)}
            for k in range(33)}
    (tmp_path / "d.json").write_text(json.dumps(dict(stages={s: dict(distance=dist) for s in M.STAGES})))
    M.run_analysis(type("A", (), dict(dir=str(tmp_path), distances=str(tmp_path / "d.json")))())
    res = json.loads((tmp_path / "results.json").read_text())
    assert res["variant"] == "bare" and res["c1_role_play"] == M.ROLE_PLAY
    assert res["stages"]["sft"]["checks"]["c1_role_play_owner_labels"] == M.ROLE_PLAY
    assert (tmp_path / "table.txt").exists()
