"""CPU tests of the OLMo-3 settings with the real pinned tokenizers (needs transformers 4.57 or newer and network or
an HF cache). No model is loaded.

  <python with transformers 4.57.1> -m pytest -q experiments/q1_emergence/261118_olmo3_stages/test_olmo3_run.py
"""
import importlib.util
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


def load(stage="sft", variant="main"):
    spec = importlib.util.spec_from_file_location("olmo3_run", HERE / "olmo3_run.py")
    M = importlib.util.module_from_spec(spec)
    sys.modules["olmo3_run"] = M
    spec.loader.exec_module(M)
    W, G = M.load_olmo3(stage, variant)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(G.MODEL, revision=G.REVISION)
    return M, W, G, tok


@pytest.fixture(scope="module", params=["sft", "dpo", "instruct"])
def main_setup(request):
    return load(request.param, "main")


def rendered(G, tok, role, wording, q=10, r=0):
    items = G.build_items([role], 1)
    key = G.R.item_key(role, G.FORMAT, wording, q, r)
    it = [x for x in items if x["key"] == key]
    assert len(it) == 1
    return G.render(tok, it)[0]


def test_eos_is_end_of_turn(main_setup):
    M, W, G, tok = main_setup
    assert tok.eos_token == "<|endoftext|>" and tok.eos_token_id == tok.convert_tokens_to_ids("<|endoftext|>")
    assert G.MARKERS == ("<|im_start|>", "<|im_end|>")


def test_role_prompt_is_native_template(main_setup):
    M, W, G, tok = main_setup
    it = rendered(G, tok, "pirate", 0)
    text = tok.decode(it["prompt_ids"])
    assert text.startswith("<|im_start|>system\n") and text.endswith("<|im_end|>\n<|im_start|>assistant\n")
    assert "<|endoftext|>" not in text and "function-calling" not in text
    assert it["system"] in text and it["question"] in text


def test_default_without_system_gets_the_template_system_prompt(main_setup):
    M, W, G, tok = main_setup
    text = tok.decode(rendered(G, tok, "default", 0)["prompt_ids"])
    assert text.startswith("<|im_start|>system\nYou are a helpful function-calling AI assistant.")


def test_model_name_is_olmo(main_setup):
    M, W, G, tok = main_setup
    text = tok.decode(rendered(G, tok, "default", 3)["prompt_ids"])
    assert "<|im_start|>system\nYou are Olmo.<|im_end|>" in text


def test_main_grid_is_pod_a_grid(main_setup):
    M, W, G, tok = main_setup
    items = G.build_items(G.ROLE_SETS["full"], 5)
    keys = [it["key"] for it in items]
    assert len(items) == 21000 and len(set(keys)) == 21000
    assert {it["key"].split(",")[1] for it in items} == {'"chat"'}


def test_reply_cut_at_end_of_turn_and_markers(main_setup):
    M, W, G, tok = main_setup
    R = G.R
    pad, eos = tok.pad_token_id, tok.eos_token_id
    body = tok.encode("Arr, I be a pirate.", add_special_tokens=False)
    key = R.item_key("pirate", "chat", 0, 10, 0)
    row = R.make_row(tok, "t", key, [1, 2], body + [eos] + [pad] * 3, eos, pad, G.MARKERS)
    assert row["reply"] == "Arr, I be a pirate." and row["stop_reason"] == "eos" and row["valid"]
    R.check_row(row, {eos, pad}, tok, G.MARKERS)
    end = tok.convert_tokens_to_ids("<|im_end|>")
    row = R.make_row(tok, "t", key, [1, 2], body + [end] + body, eos, pad, G.MARKERS)
    assert row["reply"] == "Arr, I be a pirate." and row["stop_reason"] == "marker"
    R.check_row(row, {eos, pad}, tok, G.MARKERS)
    start = tok.convert_tokens_to_ids("<|im_start|>")
    row = R.make_row(tok, "t", key, [1, 2], body + [start] + body, eos, pad, G.MARKERS)
    assert row["reply"] == "Arr, I be a pirate." and row["stop_reason"] == "marker"


def test_render_refuses_a_tokenizer_with_another_eos(main_setup):
    M, W, G, tok = main_setup
    from transformers import AutoTokenizer
    other = AutoTokenizer.from_pretrained(G.MODEL, revision=G.REVISION)
    other.eos_token = "<|im_end|>"
    with pytest.raises(AssertionError, match="eos"):
        G.render(other, G.build_items(["pirate"], 1)[:1])


def test_manifest_sampling_records_end_of_turn_once():
    M, W, G, tok = load("dpo", "main")
    M.load_olmo3("dpo", "main")
    s = G.R.sampling_settings(0.5, 1.1, 128)
    assert s["end_turn"] == "<|endoftext|>" and s["renderer"] == M.RENDERER and s["temperature"] == 0.5
    assert set(s) == set(G.R._olmo3_original_settings(0.5, 1.1, 128)) | {"end_turn", "renderer"}


def test_pod_code_pin_stops_on_a_changed_file(tmp_path):
    M, W, G, tok = load("sft", "main")
    M.check_pod_code()
    f = tmp_path / "gen_extract.py"
    f.write_text("changed")
    M.POD_CODE = {**M.POD_CODE, f: "0" * 64}
    with pytest.raises(SystemExit, match="pinned pod A code changed"):
        M.check_pod_code()


def test_runtime_check_ignores_the_card_form():
    M, W, G, tok = load("sft", "main")
    old = dict(torch="2.13.0", transformers="4.57.1", device="NVIDIA A100 80GB PCIe")
    assert M.runtime_mismatch(old, dict(old, device="NVIDIA A100-SXM4-80GB")) == []
    assert M.runtime_mismatch(old, dict(old, transformers="4.58.0")) == ["transformers"]


def test_bare_refuses_another_role_set(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("olmo3_run_cli", HERE / "olmo3_run.py")
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    monkeypatch.setattr(sys, "argv", ["olmo3_run.py", "--stage", "sft", "--variant", "bare", "gen", "--roles",
                                      "canary", "--dry", "--out", str(tmp_path / "x")])
    with pytest.raises(SystemExit, match="bare variant has one role set"):
        M.main()


def test_gate_g1_and_g3_stop_use_the_end_of_turn(main_setup):
    import numpy as np
    M, W, G, tok = main_setup
    gates = M.load_module("poda_gates_test", M.POD_A / "gates.py")
    R, eos, pad = G.R, tok.eos_token_id, tok.pad_token_id
    keys = [R.item_key("pirate", "chat", 0, q, 0) for q in (10, 11)]
    body = tok.encode("Arr.", add_special_tokens=False)
    rows = [R.make_row(tok, "t", k, [1, 2], body + [eos, pad], eos, pad, G.MARKERS) for k in keys]
    g = gates.g1(rows, keys, np.ones((2, 3, 4), np.float16), tok)
    assert g["pass"], g
    assert gates.upto_stop(body + [eos, 5, 6], tok.eos_token_id) == body + [eos]


def test_generate_batch_keeps_its_config_against_model_defaults():
    """transformers 4.57 would fill do_sample, temperature and top_p from the model's generation config."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    M, W, G, tok = load("sft", "main")
    R = G.R
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                         num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=128,
                                         bos_token_id=2, eos_token_id=1, pad_token_id=0)).eval()
    prompts, seeds = [[2, 5, 9], [2, 7, 7, 8, 30]], [11, 12]
    plain = R.generate_batch(model, prompts, seeds, 1, 0, 0.5, 1.1, 16)
    import functools
    seen = {}
    generate = model.generate

    @functools.wraps(generate)
    def spy(*args, **kwargs):
        seen.update(kwargs)
        return generate(*args, **kwargs)

    model.generate = spy
    model.generation_config.do_sample, model.generation_config.temperature = True, 0.6
    model.generation_config.top_p, model.generation_config.min_new_tokens = 0.95, 16
    assert R.generate_batch(model, prompts, seeds, 1, 0, 0.5, 1.1, 16) == plain
    assert seen.get("use_model_defaults") is False


@pytest.mark.parametrize("stage", ["sft", "dpo", "instruct"])
def test_bare_default_is_the_template_without_its_system_block(stage):
    M, W, G, tok = load(stage, "bare")
    items = G.build_items(G.ROLE_SETS["bare"], 5)
    assert len(items) == 200 and len({it["key"] for it in items}) == 200
    assert all(it["key"].startswith('["default","chat_bare",0,') for it in items)
    it = G.render(tok, [items[0]])[0]
    with_system = tok.apply_chat_template([{"role": "system", "content": "S"}, {"role": "user", "content": it["question"]}],
                                          add_generation_prompt=True, tokenize=True)
    block = tok.encode("<|im_start|>system\nS<|im_end|>\n", add_special_tokens=False)
    assert list(with_system[:len(block)]) == block
    assert it["prompt_ids"] == list(with_system[len(block):])
    assert "function-calling" not in tok.decode(it["prompt_ids"])
