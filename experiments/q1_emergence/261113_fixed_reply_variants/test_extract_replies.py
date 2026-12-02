"""CPU tests for extract_replies.py: the reply texts on the cached OLMo-2-7B-Instruct tokenizer, and the two checks
and the pooling on a small fake model (no real model).

  HF_HUB_OFFLINE=1 .venv/bin/python -m pytest experiments/q1_emergence/261113_fixed_reply_variants/test_extract_replies.py
"""
import importlib.util
import json
import types
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("extract_replies_mod", HERE / "extract_replies.py")
X = importlib.util.module_from_spec(spec)
spec.loader.exec_module(X)
C3 = X.control()
INP = X.CONTROL / "inputs"


class Fake(torch.nn.Module):
    """Hidden state l = (token embedding + position embedding) * (l + 1); a token's state ignores later tokens."""

    def __init__(self, vocab, width=16):
        super().__init__()
        torch.manual_seed(0)
        self.emb, self.pos = torch.nn.Embedding(vocab, width), torch.nn.Embedding(512, width)
        self.config = types.SimpleNamespace(hidden_size=width)

    @property
    def device(self):
        return self.emb.weight.device

    def forward(self, ids, attention_mask=None, output_hidden_states=True):
        h = self.emb(ids) + self.pos(torch.arange(ids.shape[1]))[None]
        return types.SimpleNamespace(hidden_states=tuple(h * (l + 1) for l in range(25)))


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(C3.MODEL, revision=C3.REVISION)


@pytest.fixture(scope="module")
def setup(tok):
    prompts = [json.loads(line) for line in (INP / "c3_prompts.jsonl").open()]
    prompts = prompts[:20] + [p for p in prompts if p["role"] in X.EXAMPLE_ROLES][::40]
    model, R = Fake(len(tok)), C3.rows_module()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    checks = json.loads((INP / "check_rows.json").read_text())
    check_stored = R.pool_spans(model, [c["prompt_ids"] + c["kept_ids"] for c in checks],
                                [[len(c["prompt_ids"]), len(c["prompt_ids"]) + len(c["kept_ids"])] for c in checks],
                                pad, layers=[C3.CHECK_STATE])[:, 0]
    old = tok.encode(C3.NEUTRAL_SPEECH, add_special_tokens=False)
    old_stored = R.pool_spans(model, [p["prompt_ids"] + old for p in prompts],
                              [[len(p["prompt_ids"]), len(p["prompt_ids"]) + len(old)] for p in prompts],
                              pad, layers=C3.STATES).astype(np.float16)
    return dict(prompts=prompts, model=model, R=R, checks=checks, check_stored=check_stored, old_stored=old_stored)


def run(setup, tok, out, **change):
    s = {**setup, **change}
    return X.extract(s["model"], tok, s["R"], C3, s["prompts"], s["checks"], s["check_stored"], s["old_stored"], out, 8)


def test_reply_texts(tok):
    spec_, ids = X.load_replies(tok, C3)
    assert [len(ids[n]) for n in X.ORDER] == [29, 6, 128, 29, 29]
    assert ids["old"] == json.loads((X.CONTROL / "run_c3_full/manifest.json").read_text())["neutral_ids"]
    assert ids["short"] == ids["old"][:6] and ids["long"][:29] == ids["old"]
    assert len({spec_[n]["text"] for n in X.ORDER}) == 5


def test_wrong_token_count_stops(tok, tmp_path):
    bad = json.loads((HERE / "replies.json").read_text())
    bad["words"]["n_tokens"] = 30
    (tmp_path / "replies.json").write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match="words has 29 tokens"):
        X.load_replies(tok, C3, tmp_path / "replies.json")


def test_extract_pools_the_reply_span(setup, tok, tmp_path):
    fields = run(setup, tok, tmp_path / "run")
    assert min(v["min"] for v in fields["old_check"]["states"].values()) > 0.999
    assert not (tmp_path / "run/acts_old.npy").exists()
    model, p = setup["model"], setup["prompts"][3]
    for name in ("short", "long", "words", "role"):
        acts = np.load(tmp_path / f"run/acts_{name}.npy")
        assert acts.shape == (len(setup["prompts"]), 3, 16) and acts.dtype == np.float16
        ids = fields["replies"][name]["ids"]
        n = len(p["prompt_ids"])
        with torch.no_grad():
            h = model(torch.tensor([p["prompt_ids"] + ids])).hidden_states
        want = np.stack([h[s][0, n:n + len(ids)].mean(0).numpy() for s in X.STATES])
        assert np.allclose(acts[3], want, rtol=2e-3, atol=2e-3)
    ex = json.loads((tmp_path / "run/examples.json").read_text())
    assert len(ex) == 4 * 5
    for e in ex:
        assert e["span_text"] == fields["replies"][e["reply"]]["text"]
        assert e["input_text"].endswith("<|assistant|>\n" + e["span_text"])


def test_old_check_stops_on_other_states(setup, tok, tmp_path):
    other = setup["old_stored"].copy()
    other[5] = -other[5]
    with pytest.raises(SystemExit, match="old check failed"):
        run(setup, tok, tmp_path / "run", old_stored=other)
    assert not list((tmp_path / "run").glob("acts_*.npy"))


def test_environment_check_stops(setup, tok, tmp_path):
    with pytest.raises(SystemExit, match="environment check failed"):
        run(setup, tok, tmp_path / "run", check_stored=-setup["check_stored"])
    assert not (tmp_path / "run").exists()
