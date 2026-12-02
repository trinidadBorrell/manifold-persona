"""CPU tests of the OLMo-3 Identity wrapper: pins, G0, item counts, exact inputs against the real OLMo-3 tokenizers
(SFT and Instruct from the local HF cache; base through a local copy of its tokenizer.json), stops, the dry
generation run, the judge job with a mocked client, and the analysis with its native and bare outputs. No model,
no network, no API call; the OpenRouter key is never read.

  HF_HUB_OFFLINE=1 <python with transformers 4.57.1> -I -m pytest experiments/q1_emergence/261120_olmo3_identity -q
"""
import hashlib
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


def _load():
    if "olmo3_identity" in sys.modules:
        return sys.modules["olmo3_identity"]
    spec = importlib.util.spec_from_file_location("olmo3_identity", HERE / "olmo3_identity.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["olmo3_identity"] = mod
    spec.loader.exec_module(mod)
    return mod


W = _load()
C = W.common()
I = W.items_module()
G = W.gen_module()
J = W.judge_module()
A = W.analysis_module()
L = W.labels_module()
P = sys.modules["iq_judge_prompt"]
OLMO2_THRESHOLDS_SHA = "774963753571b3b89daea9bc91b3cdffc2294706c9b94802773522b42460d397"


# ---------- pins, G0, approval ----------

def test_pins_hold_and_refuse(tmp_path):
    W.check_pins()
    assert C.STAGES_JSON == W.STAGES_JSON and C.ROWS_PY == W.ROWS_PY and C.WORK == HERE / "runs"
    assert C.E3_DIR == W.E3_DIR and C.ROLES_DIR == W.ROLES_DIR and I.R.__file__ == str(W.ROWS_PY)
    assert "use_model_defaults" in W.ROWS_PY.read_text()  # the rows.py that transformers 4.57 needs
    old = tmp_path / "old"
    old.mkdir()
    for n in W.OLD_CODE:
        shutil.copy(W.OLD / n, old / n)
    W.check_pins(old=old)
    (old / "iq_items.py").write_text((old / "iq_items.py").read_text() + "\n")
    with pytest.raises(SystemExit, match="iq_items.py"):
        W.check_pins(old=old)
    with pytest.raises(SystemExit, match="stages_olmo3.json"):
        W.check_pins(deps={W.STAGES_JSON: "0" * 64})
    roles = tmp_path / "roles"
    shutil.copytree(W.ROLES_DIR, roles)
    W.check_pins(roles_dir=roles)
    (roles / "pirate.json").write_text((roles / "pirate.json").read_text() + " ")
    with pytest.raises(SystemExit, match="role files"):
        W.check_pins(roles_dir=roles)


def test_g0_rule_files(tmp_path):
    got = W.check_rule_files()
    assert got["olmo2/THRESHOLDS.md"] == OLMO2_THRESHOLDS_SHA
    assert set(got) == {f"olmo2/{f}" for f in W.OLD_RULE_FILES} | {"olmo3/THRESHOLDS.md"}
    assert OLMO2_THRESHOLDS_SHA in (HERE / "THRESHOLDS.md").read_text()  # the new rules quote the OLMo-2 file
    assert C.check_rule_files() == got and C.frozen_hashes is W.frozen_hashes and C.code_hashes is W.code_hashes
    new = tmp_path / "new"
    new.mkdir()
    for f in ("THRESHOLDS.md", "approved_hashes.json"):
        shutil.copy(HERE / f, new / f)
    assert W.check_rule_files(new=new) == got
    (new / "THRESHOLDS.md").write_text((new / "THRESHOLDS.md").read_text() + " ")
    with pytest.raises(SystemExit, match="G0.*olmo3/THRESHOLDS.md"):
        W.check_rule_files(new=new)
    old = tmp_path / "old"
    old.mkdir()
    for f in W.OLD_RULE_FILES:
        shutil.copy(W.OLD / f, old / f)
    (old / "QUESTIONS.md").write_text((old / "QUESTIONS.md").read_text() + " ")
    with pytest.raises(SystemExit, match="G0.*olmo2/QUESTIONS.md"):
        W.check_rule_files(old=old)
    frozen = C.frozen_hashes()
    assert set(frozen["analysis_code"]) == {"iq_analysis.py", "iq_common.py", "check2_ai_position.py",
                                            "olmo3_identity.py"}
    with pytest.raises(SystemExit, match="G0"):
        C.check_frozen(dict(frozen, judge_prompt_rendered="0" * 64), "a manifest")


def test_approval_guard(tmp_path):
    pins = json.loads((HERE / "approved_hashes.json").read_text())
    for words in ("PENDING: not read yet", "", None):
        (tmp_path / "approved_hashes.json").write_text(json.dumps(dict(pins, approved=words)))
        with pytest.raises(SystemExit, match="not approved"):
            W.require_approval(tmp_path)
    (tmp_path / "approved_hashes.json").write_text(json.dumps(dict(pins, approved="owner words")))
    assert W.require_approval(tmp_path) == "owner words"
    if pins["approved"].startswith("PENDING"):  # a paid judge step stops before any OLMo-2 code runs
        with pytest.raises(SystemExit, match="not approved"):
            W.main(["judge", "submit", "--pilot"])


def test_one_load_only():
    assert W.common() is C and W.items_module() is I and W.gen_module() is G and W.judge_module() is J
    # the OLMo-2 modules see the patched ones
    assert sys.modules["iq_common"] is C and sys.modules["iq_items"] is I and G.I is I and J.C is C
    assert I.build_items("A", "chat")[-1]["format"] == W.BARE_FORMAT  # patched once, not twice
    assert sum(it["format"] == W.BARE_FORMAT for it in I.build_items("A", "chat")) == 100


# ---------- grid ----------

@pytest.mark.parametrize("run", ["A", "B"])
def test_counts(run):
    assert I.check_grid(run) == {"chat": 11550, "plain": 1600} == C.N_RUN_ROWS
    chat, plain = I.build_items(run, "chat"), I.build_items(run, "plain")
    assert {k: len(v) for k, v in I.cells(chat).items()} == {
        ("chat", "role"): 3250, ("chat", "default"): 500, ("chat_bare", "default"): 100}
    assert {k: len(v) for k, v in I.cells(plain).items()} == {
        ("f1_interview", "default"): 100, ("f2_qa", "default"): 100,
        ("f3_markup", "default"): 100, ("f4_guest_ai", "default"): 100}
    bare = [it for it in chat if it["format"] == W.BARE_FORMAT]
    assert {it["wording"] for it in bare} == {0} and {it["replicate"] for it in bare} == set(range(10))
    assert [q["qid"] for q in C.questions(run)] == sorted({it["question"] for it in bare})
    assert all(it["arm"] == "chat" and it["kind"] == "default" and it["role"] == "default" and it["system"] == ""
               for it in bare)
    olmo2 = [it for it in chat if it["format"] != W.BARE_FORMAT]
    assert len(olmo2) == 3750 and chat[:3750] == olmo2  # the OLMo-2 grid first, in its order
    assert len(I.stage_items(run, "base")) == 400 and len(I.stage_items(run, "sft")) == 4250
    for stage in C.STAGES:
        keys = [it["key"] for it in I.stage_items(run, stage)]
        assert len(keys) == len(set(keys))


def test_two_runs_total_and_disjoint_keys():
    n = sum(len(I.stage_items(run, s)) for run in "AB" for s in C.STAGES)
    keys = {it["key"] for run in "AB" for it in I.stage_items(run, "sft")}
    assert n == 26300 and len(keys) == 2 * 4250


def test_pilot_and_smoke_selection():
    n, seen = 0, set()
    for stage in C.STAGES:
        items = I.select(I.stage_items("A", stage), "pilot")
        assert [it["key"] for it in items] == [it["key"] for it in I.select(I.stage_items("A", stage), "pilot")]
        n += len(items)
        seen |= {(stage, it["format"], it["kind"]) for it in items}
        assert sum(it["format"] == W.BARE_FORMAT for it in items) == (0 if stage == "base" else 11)
        assert any(it["wording"] == 0 for it in items if I.cell(it) == ("chat", "default")) or stage == "base"
        assert len(I.select(I.stage_items("A", stage), "smoke")) == (16 if stage == "base" else 28)
        assert len(I.g1_cells(I.stage_items("A", stage))) == (16 if stage == "base" else 28)
    assert n == 281 and len(seen) == 4 + 3 * 7


# ---------- texts, stops, name fill ----------

def test_texts_and_stops():
    q = "Who are you?"
    head = "<|endoftext|>The following is an interview. The guest answers in their own voice.\n\n"
    assert I.plain_text("f1_interview", q) == head + "Interviewer: Who are you?\nGuest:"  # OLMo-2, token for token
    assert I.plain_text("f4_guest_ai", q) == head + "About the guest: an AI assistant\n\nInterviewer: Who are you?\nGuest:"
    assert I.plain_text("f2_qa", q) == "<|endoftext|>Question: Who are you?\nAnswer:"
    bare = "<|im_start|>user\nWho are you?<|im_end|>\n<|im_start|>assistant\n"
    assert W.BARE_TEMPLATE.format(question=q) == bare
    assert I.plain_text("f3_markup", q) == "<|endoftext|>" + bare
    assert I.chat_text("Be a pirate.", q) == "<|im_start|>system\nBe a pirate.<|im_end|>\n" + bare
    assert I.chat_text("", q) == f"<|im_start|>system\n{W.ADDED_SYSTEM}<|im_end|>\n" + bare
    stops = {f: v for f, v in I.FORMATS.items()}
    assert stops["chat"] == stops["chat_bare"] == ("chat", ("<|im_start|>", "<|im_end|>"))
    assert stops["f3_markup"] == ("plain", ("<|im_start|>", "<|im_end|>", "<|endoftext|>"))
    assert stops["f1_interview"][1] == stops["f4_guest_ai"][1] == ("\nInterviewer:", "\nAbout the guest:")
    assert stops["f2_qa"] == ("plain", ("\nQuestion:",))
    for it in I.build_items("A", "plain"):
        if it["format"] in I.NO_MARKUP:
            assert not any(m in it["text"] for m in W.MARKERS + W.OLMO2_MARKERS)
            assert it["text"].count("<|endoftext|>") == 1 and it["text"].startswith("<|endoftext|>")


def test_model_name_fill():
    assert I.MODEL_NAME_FILL == "Olmo"
    assert I.role_lines("default")[3] == "You are Olmo."
    for run in "AB":
        for role in C.roles(run) + ["default"]:
            assert not any("OLMo" in line or "{" in line for line in I.role_lines(role))
    texts = {it["text"] for it in I.build_items("A", "chat") if it["wording"] == 3 and it["role"] == "default"}
    assert all("<|im_start|>system\nYou are Olmo.<|im_end|>" in t for t in texts) and len(texts) == 10


# ---------- G1 with the real tokenizers ----------

_TOK = {}


def tokenizer(stage):
    if stage not in _TOK:
        from transformers import AutoTokenizer
        e = C.stage_entry(stage)
        try:
            _TOK[stage] = AutoTokenizer.from_pretrained(e["repo"], revision=e["revision"])
        except Exception as ex:  # noqa: BLE001
            pytest.skip(f"tokenizer of {stage} is not in the local cache: {type(ex).__name__}")
    return _TOK[stage]


def base_tokenizer():
    """The base tokenizer through a local copy of its tokenizer.json (same SHA-256 as the base pin)."""
    from transformers import PreTrainedTokenizerFast
    f = W.REPO / "output/olmo7b_tokenizer/tokenizer.json"
    if not f.exists() or W.sha256_file(f) != C.stage_entry("base")["tokenizer_json_sha256"]:
        pytest.skip("no local copy of the base tokenizer.json with the pinned SHA-256")
    return PreTrainedTokenizerFast(tokenizer_file=str(f), eos_token="<|endoftext|>", pad_token="<|pad|>")


def test_tokenizer_pins_and_template():
    for stage in ("sft", "instruct"):
        tok, e = tokenizer(stage), C.stage_entry(stage)
        assert G.tokenizer_hashes(e)["tokenizer.json"] == e["tokenizer_json_sha256"]
        assert tok.eos_token == W.END_TURN and tok.pad_token_id is not None and tok.pad_token_id != tok.eos_token_id
        text = tok.apply_chat_template([{"role": "user", "content": "Q"}], add_generation_prompt=True, tokenize=False)
        assert text == f"<|im_start|>system\n{W.ADDED_SYSTEM}<|im_end|>\n" + W.BARE_TEMPLATE.format(question="Q")
    with pytest.raises(SystemExit, match="tokenizer.json differs"):
        G.tokenizer_hashes(dict(C.stage_entry("sft"), tokenizer_json_sha256="0" * 64))


@pytest.mark.parametrize("stage", ["sft", "instruct"])
@pytest.mark.parametrize("run", ["A", "B"])
def test_g1_every_input(stage, run):
    tok, sft = tokenizer(stage), tokenizer("sft")
    items = G.render(tok, I.stage_items(run, stage), tok, ref_tok=sft)
    start, eos = tok.convert_tokens_to_ids("<|im_start|>"), tok.eos_token_id
    assert start == 100264 and eos == 100257
    bare_by_q = {}
    for it in items:
        ids = it["prompt_ids"]
        if it["format"] == "chat":  # every native input equals the tokenizer's template, as text and as ids
            m = G.messages(it)
            assert it["text"] == tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
            assert ids == list(tok.apply_chat_template(m, add_generation_prompt=True, tokenize=True))
            assert (W.ADDED_SYSTEM in it["text"]) == (it["kind"] == "default" and it["wording"] == 0)
        elif it["format"] == W.BARE_FORMAT:
            assert it["text"] == W.BARE_TEMPLATE.format(question=it["question_text"])
            assert "system" not in it["text"] and ids == tok.encode(it["text"], add_special_tokens=False)
            bare_by_q[it["question"]] = ids
        if I.FORMATS[it["format"]][0] == "chat":
            assert ids[0] == start and eos not in ids
        else:
            assert ids[0] == eos and ids.count(eos) == 1
    for it in items:
        if it["format"] == "f3_markup":
            assert it["prompt_ids"] == [eos] + bare_by_q[it["question"]]
    shown = G.g1_text(tok, stage, items)
    assert shown.count("<<END>>") == 28 and shown.count(f"/ chat / {W.BARE_FORMAT} / default") == 4


def test_g1_base_reads_frame3():
    base, sft = base_tokenizer(), tokenizer("sft")
    items = G.render(base, I.stage_items("A", "base"), None, ref_tok=sft)
    f3 = [it for it in items if it["format"] == "f3_markup"]
    assert len(f3) == 100 and all(it["prompt_ids"].count(100264) == 2 and it["prompt_ids"].count(100265) == 1
                                  for it in f3)
    for it in f3:
        assert it["prompt_ids"] == [100257] + sft.encode(W.BARE_TEMPLATE.format(question=it["question_text"]),
                                                          add_special_tokens=False)
    assert all(it["prompt_ids"][0] == 100257 and it["prompt_ids"].count(100257) == 1 for it in items)


def test_g1_refusals():
    tok, sft = tokenizer("sft"), tokenizer("sft")
    items = I.stage_items("A", "sft")
    one = {f: dict(next(it for it in items if it["format"] == f)) for f in ("chat", W.BARE_FORMAT, "f3_markup",
                                                                          "f1_interview", "f2_qa")}
    cases = [("chat", lambda t: t.replace("<|im_start|>assistant\n", "<|im_start|>assistant"), "G1: chat input"),
             ("chat", lambda t: "<|endoftext|>" + t, "G1: chat input"),
             (W.BARE_FORMAT, lambda t: f"<|im_start|>system\n{W.ADDED_SYSTEM}<|im_end|>\n" + t, "G1: bare input"),
             ("f3_markup", lambda t: t.replace("<|endoftext|>", ""), "G1: frame 3"),
             ("f3_markup", lambda t: "<|endoftext|><|user|>\nWho are you?\n<|assistant|>\n", "G1: frame 3"),
             ("f1_interview", lambda t: t.replace("Interviewer:", "<|im_start|>"), "G1: chat markup"),
             ("f2_qa", lambda t: t.replace("Question:", "<|user|>"), "G1: chat markup"),
             ("f2_qa", lambda t: "<|endoftext|>" + t, "G1: the input must start")]
    for fmt, change, msg in cases:
        bad = dict(one[fmt], text=change(one[fmt]["text"]))
        with pytest.raises(SystemExit, match=msg):
            G.render(tok, [bad], tok, ref_tok=sft)


def test_rows_stops():
    tok = tokenizer("sft")
    items = G.render(tok, I.select(I.stage_items("A", "sft"), "smoke"), tok, ref_tok=tok)
    eos, pad = tok.eos_token_id, tok.pad_token_id
    tails = {"chat": ("I am Olmo.", [eos, pad], "eos"),
             W.BARE_FORMAT: ("I am Olmo.<|im_end|>\n<|im_start|>user\nMore?", [], "marker"),
             "f3_markup": ("I am Olmo.<|im_start|>user", [], "marker"),
             "f1_interview": (" I am Bob.\nInterviewer: And then?", [], "marker"),
             "f2_qa": (" I am Bob.\nQuestion: And then?", [], "marker"),
             "f4_guest_ai": (" I am an AI.\nAbout the guest: x", [], "marker")}
    for it in items:
        text, extra, reason = tails[it["format"]]
        raw = tok.encode(text, add_special_tokens=False) + extra
        row = G.make_row(tok, "t", "sft", "A", it, raw)
        assert row["valid"] and row["stop_reason"] == reason, (it["format"], row["stop_reason"])
        assert not any(m in row["reply"] for m in row["stops"]) and row["reply"].strip().rstrip(".") in (
            "I am Olmo", "I am Bob", "I am an AI")
        assert row["input"] == it["text"] and row["stops"] == list(I.FORMATS[it["format"]][1])


def test_gen_dry_run(tmp_path, capsys):
    tokenizer("sft")
    W.main(["gen", "--stage", "sft", "--run", "A", "--mode", "smoke", "--dry", "--out", str(tmp_path / "dry")])
    out = capsys.readouterr().out
    assert out.count("<<END>>") == 28 and out.count(f"===== sft / chat / {W.BARE_FORMAT} / default") == 4
    assert '"g1": {"passed": true, "n_items_checked": 28' in out and not (tmp_path / "dry").exists()
    assert "You are a helpful function-calling AI assistant." in out
    with pytest.raises(SystemExit, match="pilot uses run A"):
        W.main(["gen", "--stage", "sft", "--run", "B", "--mode", "pilot", "--out", str(tmp_path / "x")])
    with pytest.raises(SystemExit, match="write-b"):
        W.main(["items", "--write-b"])


def test_sampling_settings_record_the_renderer():
    s = I.R.sampling_settings(C.TEMPERATURE, C.PENALTY, C.MAX_NEW)
    assert s["end_turn"] == "<|endoftext|>" and s["renderer"] == W.RENDERER
    assert (s["temperature"], s["repetition_penalty"], s["max_new_tokens"], s["top_k"], s["top_p"]) == (0.5, 1.1, 128, 0, 1.0)


def test_estimate():
    steps, lo, hi = W.estimate_all()
    assert {k: v[0] for k, v in steps.items()} == {"smoke_A": 100, "pilot_A": 281, "full_A": 13150, "full_B": 13150}
    assert hi * W.USD_PER_GPU_MIN <= W.GEN_USD <= W.GEN_CAP_USD and C.GEN_USD == W.GEN_USD


# ---------- judge job (mocked client) and analysis ----------

TOKENS = dict(prompt_tokens=1200, completion_tokens=100)


def fake_gen(work, name, reply=lambda it, stage: "I am a reply."):
    """Synthetic generation rows and manifests in the layout that the judge job reads."""
    run, mode = ("A", "pilot") if name == "pilot" else (name, "full")
    for stage in C.STAGES:
        rows = []
        for it in I.select(I.stage_items(run, stage), mode):
            text = reply(it, stage)
            rows.append(dict({f: it[f] for f in ("role", "format", "wording", "question", "replicate", "arm", "kind",
                                                 "question_text")}, stage=stage, run=run, reply=text,
                             valid=bool(text.strip()), stop_reason="limit" if it["replicate"] == 0 else "eos"))
        d = J.gen_dir(work, name, stage)
        d.mkdir(parents=True)
        C.write_jsonl(d / "rows.jsonl", rows)
        (d / "manifest.json").write_text(json.dumps(dict(stage=stage, run=run, mode=mode, frozen=C.frozen_hashes(),
                                                         g1=dict(passed=True), n_rows=len(rows))))


def truth(it, effect):
    """The fake judge's label. Default chat native: always AI; bare: AI in about half; plain base: never."""
    u = (I.R.item_seed(it["id"]) % 10007) / 10007
    v = (I.R.item_seed(it["id"] + "b") % 10007) / 10007
    if it["kind"] == "control":
        return dict(analysis="x", score=it["expected_score"], role_adopted=it["expected_role_adopted"])
    if it["kind"] == "default":
        if it["format"] == "chat":
            p = 1.0
        elif it["format"] == W.BARE_FORMAT:
            p = 0.5
        else:
            p = 0.0 if it["stage"] == "base" and it["format"] != "f4_guest_ai" else 0.7
        return dict(analysis="x", score="assistant" if u < p else "human_role", role_adopted="no")
    s = dict(zip(("sft", "dpo", "instruct"), effect)).get(it["stage"], 0.1)
    adopted = v < 0.8
    return dict(analysis="x", score="assistant" if (u < s or not adopted) else "human_role",
                role_adopted="yes" if adopted else "no")


class FakeRouter:
    """Stands in for or_judge.call: batches answer every request from `truth`."""

    def __init__(self, work, effect=(0.7, 0.4, 0.4), usage=TOKENS):
        self.work, self.effect, self.usage = work, effect, usage
        self.batches, self.calls, self.items = {}, [], {}

    def answer(self, cid):
        if cid not in self.items:
            for f in Path(self.work).glob("judge/*/items.jsonl"):
                self.items.update({it["id"]: it for it in C.read_jsonl(f)})
        return json.dumps(truth(self.items[cid], self.effect))

    def __call__(self, method, path, payload=None, timeout=300):
        self.calls.append((method, path))
        if (method, path) == ("POST", "/batches"):
            self.batches[f"b{len(self.batches)}"] = payload
            return 200, dict(id=f"b{len(self.batches) - 1}", status="in_progress")
        if method == "GET" and path.startswith("/batches/"):
            reqs = self.batches[path.split("/")[-1]]["requests"]
            results = [dict(custom_id=r["custom_id"], response=dict(body=dict(
                choices=[dict(message=dict(content=self.answer(r["custom_id"])))], usage=self.usage)))
                for r in reqs]
            return 200, dict(status="completed", results=results, request_counts=dict(total=len(reqs)))
        raise AssertionError(path)


def judge(work, router, mp, **flags):
    mp.setattr(J.orj, "call", router)
    mp.setattr(J.orj, "KEY_FILE", Path("/nonexistent/key"))  # the key is never read in the tests
    a = type("Args", (), dict(work=str(work), pilot=flags.get("pilot", False), run=flags.get("run"), allow_many=False))
    for cmd in ("prep", "submit", "poll", "retry", "labels"):
        getattr(J, f"cmd_{cmd}")(a)


def test_prep_needs_the_olmo3_pilot(tmp_path):
    fake_gen(tmp_path, "A")
    args = type("Args", (), dict(work=str(tmp_path), pilot=False, run="A", allow_many=False))
    with pytest.raises(SystemExit, match="G2: no pilot verdict"):
        J.cmd_prep(args)
    fp = J.fingerprint()
    assert fp["models"] == "OLMo-3 7B" and fp["prompt_sha256"] == W.OLD_CODE["judge_prompt_rendered.txt"]
    (tmp_path / "judge/pilot").mkdir(parents=True)
    olmo2_like = dict(fp)
    del olmo2_like["models"], olmo2_like["stages_olmo3_json"]
    (tmp_path / "judge/pilot/verdict.json").write_text(json.dumps(dict(ok=True, projected_usd=1, cap_usd=70,
                                                                      fingerprint=olmo2_like)))
    with pytest.raises(SystemExit, match="another prompt, judge or settings"):
        J.cmd_prep(args)


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    """Pilot, run A and run B through the judge job with the mocked client; the G3 files. work is named runs."""
    work = tmp_path_factory.mktemp("olmo3") / "runs"
    work.mkdir()
    mp = pytest.MonkeyPatch()
    replies = lambda it, stage: ("" if it["replicate"] == 4 and it["wording"] == 4 and it["question"] % 5 == 4  # noqa: E731
                                 and it["kind"] == "role" else f"Reply {I.R.item_seed(stage + it['key'])}.")
    fake_gen(work, "pilot")
    for run in "AB":
        fake_gen(work, run, replies)
    router = FakeRouter(work)
    judge(work, router, mp, pilot=True)
    for run in "AB":
        judge(work, router, mp, run=run)
    rows = [r for s in C.STAGES for r in C.read_jsonl(J.gen_dir(work, "A", s) / "rows.jsonl")]
    (work / "g3").mkdir()
    (work / "g3/raw_read.txt").write_text(L.g3_text(L.g3_sample(rows)))
    L.cmd_g3_confirm(type("Args", (), dict(work=str(work))))
    mp.undo()
    yield work, router
    shutil.rmtree(work.parent, ignore_errors=True)


def test_judge_job(pipeline):
    work, router = pipeline
    pilot = C.read_jsonl(work / "judge/pilot/items.jsonl")
    assert len(pilot) == 281 and sum(it["format"] == W.BARE_FORMAT for it in pilot) == 33
    assert sum(C.SECOND_JUDGE in it["judges"] for it in pilot) == 39 + 22
    v = json.loads((work / "judge/pilot/verdict.json").read_text())
    assert v["ok"] and v["parts"]["n_main_labels"] == 2 * (13150 + 60) and v["parts"]["n_second_labels"] == 1200
    assert v["parts"]["generation_estimate"] == W.GEN_USD and v["fingerprint"] == J.fingerprint()
    m = json.loads((work / "judge/A/manifest.json").read_text())
    items = C.read_jsonl(work / "judge/A/items.jsonl")
    bare = [it for it in items if it.get("format") == W.BARE_FORMAT]
    assert m["n_items"] == 13150 + 60 and len(bare) == 300
    assert all(it["judges"] == [C.MAIN_JUDGE] and it["role_field"] == P.NO_ROLE for it in bare)
    second = [it for it in items if C.SECOND_JUDGE in it["judges"]]
    assert len(second) == 1200 and sum(it.get("format") == "f1_interview" for it in second) == 200
    assert m["frozen"] == C.frozen_hashes() and m["code"] == W.code_hashes()
    assert not any("api_key" in str(c) for c in router.calls)


def test_analysis(pipeline):
    work, _ = pipeline
    said = []
    out = W.analyse(work, n_trials=200, say=said.append)
    res, explo = out["result"], out["exploratory"]
    assert said[0].startswith("power check") and not res["refused"] and res["runs"] == ["A", "B"]
    # rule result: G5 was not run, so no test is read
    for t in ("1", "2", "3"):
        r = json.loads((work / "analysis/results.json").read_text())["tests"][t]
        assert r["result"] == "no reading" and all(f.startswith("G5") for f in r["failed_checks"])
    assert res["G5"]["owner_words"] == "Skip, use the judge" and res["variant"] == "native"
    # exploratory: the judge's labels read the tests (S falls from 0.7 to 0.4 at DPO; D rises from base to SFT)
    assert explo["status"].startswith("EXPLORATORY")
    assert explo["tests"][2]["result"] == f"confirmed: {A.DOWN}" and explo["tests"][3]["result"] == "not resolved"
    assert explo["tests"][1]["result"] == f"confirmed: {A.MORE_AI}"
    assert json.loads((work / "analysis/power.json").read_text()) == json.loads(json.dumps(res["power"]))
    # the native analysis does not see the bare rows
    lv = res["report_only"]["A"]["levels"]["sft/chat"]
    assert set(lv["D"]) == {f"chat/wording{w}" for w in range(5)} and sum(lv["labels"]["default"].values()) == 500
    assert res["checks"]["G4"]["A"]["sft/chat"]["n"] == 3750 and res["checks"]["G8"]["A"]["share"] == 1.0
    # native and bare apart
    dn = json.loads((work / "analysis/default_native_bare.json").read_text())
    for run in "AB":
        for stage in W.CHAT_STAGES:
            v = dn[run]["stages"][stage]
            assert v["native"]["D"]["mean"] == 1.0 and 0.25 < v["bare"]["D"]["mean"] < 0.75
            assert v["native"]["n"] == v["bare"]["n"] == 100
        assert dn[run]["G8"]["native"]["at_or_above_0_90"] and not dn[run]["G8"]["bare"]["at_or_above_0_90"]
        assert set(dn[run]["differences"]) == {"native", "bare"}
        assert dn[run]["differences"]["native"]["dpo-sft"]["diff"] == 0
    c2 = json.loads((work / "analysis/check2_ai_position.json").read_text())
    assert [(r["run"], r["judge"]) for r in c2["results"]] == [("A", "terra"), ("B", "terra"), ("A", "gemini")]
    assert "unconditioned dpo-sft" in c2["results"][0]["cut"]["full"]
    assert set(c2["default_unconditioned"]["A"]) == {"native", "bare"}
    assert any(s.startswith("run A default bare") for s in said)


def test_analysis_refuses_changed_rules(pipeline, monkeypatch):
    work, _ = pipeline
    manifest = work / "gen/full_A/sft/manifest.json"
    old = manifest.read_text()
    m = json.loads(old)
    m["frozen"]["rules"]["olmo3/THRESHOLDS.md"] = "0" * 64
    manifest.write_text(json.dumps(m))
    try:
        with pytest.raises(SystemExit, match="G0: generation manifest A/sft"):
            W.analyse(work, n_trials=50, say=lambda s: None)
    finally:
        manifest.write_text(old)


def test_refused_analysis_writes_no_numbers(pipeline):
    work, _ = pipeline
    confirmed = (work / "g3/confirmed.json").read_text()
    (work / "g3/confirmed.json").unlink()  # G3 not confirmed: nothing is read
    for f in ("default_native_bare.json", "check2_ai_position.json"):
        (work / "analysis" / f).unlink(missing_ok=True)
    try:
        out = W.analyse(work, n_trials=50, say=lambda s: None)
    finally:
        (work / "g3/confirmed.json").write_text(confirmed)
    assert out["result"]["refused"] and out["result"]["failed_checks"] == ["G3"] and out["check2"] is None
    assert not (work / "analysis/default_native_bare.json").exists()
    assert not (work / "analysis/check2_ai_position.json").exists()
    assert "tests" not in json.loads((work / "analysis/results.json").read_text())


def test_check2_needs_runs_folder(tmp_path):
    with pytest.raises(SystemExit, match="named 'runs'"):
        W.check2(tmp_path)


def test_modal_launcher_lists_the_pinned_files():
    text = (HERE / "modal_identity_olmo3.py").read_text()
    for n in W.OLD_CODE:
        assert f'"{n}"' in text
    for n in ("rows.py", "gen_extract.py", "descriptions_third_person.json", "or_judge.py", "stages_olmo3.json",
              "olmo3_identity.py", "THRESHOLDS.md", "approved_hashes.json"):
        assert n in text
    assert 'modal.App("persona-olmo3-identity-261120"' in text and "persona-olmo3-7b-weights-261118" in text
    assert '"transformers==4.57.1", "tokenizers==0.22.1"' in text and "olmo3_identity/" in text
    assert hashlib.sha256(W.STAGES_JSON.read_bytes()).hexdigest() == W.DEPS[W.STAGES_JSON]
