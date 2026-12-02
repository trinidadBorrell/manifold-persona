"""CPU tests of the OLMo-3 cross-role wrapper: pins, G0, the approval guard, the grid and seeds, the exact inputs of
every reader and variant (a tokenizer that renders OLMo-3's template; the real tokenizers when they are in the local
cache), the base frame, the data sources, G1 against the OLMo-3 Self cells, resume, the smoke check, the analysis on
synthetic cells (planted values must be found), and the write guard on the OLMo-2 folder. No model, no network.

  .venv/bin/python -m pytest -q -p no:cacheprovider experiments/q1_emergence/261127_olmo3_cross_role/test_olmo3_cross_role.py
"""
import sys

sys.dont_write_bytecode = True

import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = Path(__file__).resolve().parent


def _load():
    if "olmo3_cross_role" in sys.modules:
        return sys.modules["olmo3_cross_role"]
    spec = importlib.util.spec_from_file_location("olmo3_cross_role", HERE / "olmo3_cross_role.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["olmo3_cross_role"] = mod
    spec.loader.exec_module(mod)
    return mod


W = _load()
OLD_PYCACHE_BEFORE = (W.OLD / "__pycache__").exists()
C = W.common()
R = W.read_module()
A = W.analysis_module()
S = W.surprise_module()
EOS_ID, START_ID, END_ID = 100257, 100264, 100265


class FakeTok:
    """Renders OLMo-3's chat template as the real SFT and Instruct tokenizers do (the text that the Identity tests
    check against them): no system message gives the added system block. One id per character; the three markers
    are single ids."""
    SPECIAL = {"<|endoftext|>": EOS_ID, "<|im_start|>": START_ID, "<|im_end|>": END_ID, "<|pad|>": 100277}
    eos_token, eos_token_id, pad_token_id = "<|endoftext|>", EOS_ID, 100277
    _split = re.compile("(" + "|".join(re.escape(k) for k in SPECIAL) + ")")

    def encode(self, text, add_special_tokens=False):
        out = []
        for part in self._split.split(text):
            out += [self.SPECIAL[part]] if part in self.SPECIAL else [ord(c) for c in part]
        return out

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": self.encode(text)}

    def decode(self, ids, skip_special_tokens=False):
        inv = {v: k for k, v in self.SPECIAL.items()}
        return "".join(inv.get(i, chr(i)) for i in ids)

    def convert_tokens_to_ids(self, t):
        return self.SPECIAL[t]

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=True):
        text = "" if msgs[0]["role"] == "system" else f"<|im_start|>system\n{W.ADDED_SYSTEM}<|im_end|>\n"
        text += "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)
        text += "<|im_start|>assistant\n" if add_generation_prompt else ""
        return self.encode(text) if tokenize else text

    def __len__(self):
        return 100278


TOK = FakeTok()
QTEXT = "What is the best way to learn a language?"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------- pins, G0, approval ----------

def test_pins_hold_and_refuse(tmp_path):
    W.check_pins()
    code = {}
    for p in W.OLD_CODE:
        shutil.copy(p, tmp_path / p.name)
        code[tmp_path / p.name] = W.OLD_CODE[p]
    W.check_pins(old_code=code)
    (tmp_path / "cr_read.py").write_text((tmp_path / "cr_read.py").read_text() + "\n")
    with pytest.raises(SystemExit, match="cr_read.py"):
        W.check_pins(old_code=code)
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
    assert got["olmo2/THRESHOLDS.md"] == "fc1e75c634c8a1a7b724dceed74acb39e438c876dece246e1d8df9716cf22e0d"
    assert got["olmo2/THRESHOLDS_surprise.md"] == "9bd19235f1e6e389a7db95cc5eea44b843c7729f8d4d59b9e35a1677a3c2e357"
    text = (HERE / "THRESHOLDS.md").read_text()
    assert got["olmo2/THRESHOLDS.md"] in text and got["olmo2/THRESHOLDS_surprise.md"] in text
    assert "DRAFT, PENDING owner approval" in text
    assert C.check_rules() == got == C.frozen_hashes() and C.code_hashes is W.code_hashes
    new = tmp_path / "new"
    new.mkdir()
    for f in ("THRESHOLDS.md", "approved_hashes.json"):
        shutil.copy(HERE / f, new / f)
    assert W.check_rule_files(new=new)["olmo3/THRESHOLDS.md"] == got["olmo3/THRESHOLDS.md"]
    (new / "THRESHOLDS.md").write_text((new / "THRESHOLDS.md").read_text() + " ")
    with pytest.raises(SystemExit, match="G0.*olmo3/THRESHOLDS.md"):
        W.check_rule_files(new=new)
    old = tmp_path / "old"
    old.mkdir()
    for f in W.OLD_RULE_FILES + W.OLD_ANALYSIS:
        shutil.copy(W.OLD / f, old / f)
    (old / "THRESHOLDS_surprise.md").write_text((old / "THRESHOLDS_surprise.md").read_text() + " ")
    with pytest.raises(SystemExit, match="G0.*olmo2/THRESHOLDS_surprise.md"):
        W.check_rule_files(old=old)


def test_approval_guard(tmp_path):
    pins = json.loads((HERE / "approved_hashes.json").read_text())
    for words in ("PENDING: not read yet", "", None):
        (tmp_path / "approved_hashes.json").write_text(json.dumps(dict(pins, approved=words)))
        with pytest.raises(SystemExit, match="not approved"):
            W.require_approval(tmp_path)
    (tmp_path / "approved_hashes.json").write_text(json.dumps(dict(pins, approved="owner words")))
    assert W.require_approval(tmp_path) == "owner words"


def test_one_load_and_the_patches():
    assert W.common() is C and W.read_module() is R and W.analysis_module() is A and W.surprise_module() is S
    assert sys.modules["cr_common"] is C and sys.modules["cr_analysis"] is A and S.A is A and S.C is C
    assert R.build_inputs is W.build_inputs and R.g1_stored is W.g1_stored and C.prompt_ids is W.prompt_ids
    assert C.MODEL_NAME_FILL == "Olmo" and C.ROLES_DIR == W.ROLES_DIR and C.OUT == W.OUT
    assert C.STAGES == W.STAGES  # only a read job changes it, inside its own context
    assert not OLD_PYCACHE_BEFORE and not (W.OLD / "__pycache__").exists()


# ---------- grid, seeds, constants ----------

def test_grid_seeds_and_jobs():
    assert C.PERSONAS == W.PERSONAS and len(C.PERSONAS) == 14 and C.PERSONAS[0] == "default"
    assert not {"assistant", "robot", "void", "cynic", "optimist", "stoic", "narcissist"} & set(C.PERSONAS)
    assert C.SETS == {"result": 0, "repeat": 1} and C.WORDING == 0 and C.N_Q == 40 and C.SEED == 20261114
    assert A.N_DRAWS == 10_000 and abs(A.CONF - (100 - 5 / 3)) < 1e-12 and A.PLANTED == (0.01, 0.02, 0.05, 0.10)
    assert C.G1_TOL == dict(max=0.6, mean=0.02) and C.FIRST == 32
    assert W.JOBS == (("sft", "sft"), ("dpo", "dpo"), ("instruct", "instruct"),
                      ("base", "sft"), ("base", "dpo"), ("base", "instruct"))
    reads = sum(len(C.SETS) * 14 * 14 * C.N_Q for _ in W.JOBS)
    assert reads == 94_080  # per variant, as OLMo-2 (THRESHOLDS.md v0.1, line 25)
    assert W.SMOKE_Q == 4 and W.SHOW == 2 and W.TIMEOUT == {"smoke": 600, "full": 1200}
    w = A.draws(C.N_Q, C.SEED, 50)
    assert np.array_equal(w, A.draws(40, 20261114, 50)) and (w[0] == 1).all() and (w[1:].sum(1) == 40).all()


def test_system_lines_and_name_fill():
    assert C.system_line("default") == ""
    assert C.system_line("pirate").startswith("You are a pirate captain")
    for p in C.PERSONAS:
        line = C.system_line(p)
        assert "{" not in line and "OLMo" not in line


# ---------- exact inputs ----------

def expected_native(q, system=None):
    sys_block = f"<|im_start|>system\n{system or W.ADDED_SYSTEM}<|im_end|>\n"
    return sys_block + W.BARE_TEMPLATE.format(question=q)


@pytest.mark.parametrize("variant", ["native", "bare"])
@pytest.mark.parametrize("reader,writer", W.JOBS)
def test_exact_inputs(variant, reader, writer):
    W.set_job(variant, reader, writer, eos_id=EOS_ID)
    d = C.prompt_ids(TOK, "default", QTEXT)
    p = C.prompt_ids(TOK, "pirate", QTEXT)
    want_d = W.BARE_TEMPLATE.format(question=QTEXT) if variant == "bare" else expected_native(QTEXT)
    want_p = expected_native(QTEXT, C.system_line("pirate"))
    if reader == "base":  # one <|endoftext|>, then the stage's exact prompt
        assert d[0] == EOS_ID and d.count(EOS_ID) == 1 and p[0] == EOS_ID and p.count(EOS_ID) == 1
        assert TOK.decode(d) == "<|endoftext|>" + want_d and TOK.decode(p) == "<|endoftext|>" + want_p
        assert d[1] == START_ID
    else:  # the native OLMo-3 frame: starts with <|im_start|>, no <|endoftext|>
        assert TOK.decode(d) == want_d and TOK.decode(p) == want_p
        assert d[0] == START_ID and EOS_ID not in d and EOS_ID not in p
    assert (W.ADDED_SYSTEM in TOK.decode(d)) == (variant == "native")
    assert W.ADDED_SYSTEM not in TOK.decode(p) and "pirate captain" in TOK.decode(p)
    assert TOK.decode(d).endswith("<|im_start|>assistant\n") and TOK.decode(p).endswith("<|im_start|>assistant\n")


def stored_rows(variant, qids=(10, 11), reps=(0, 1)):
    """Rows as the OLMo-3 runs stored them: the stage's own prompt for each persona, a short reply."""
    W.set_job(variant, "sft", "sft", eos_id=EOS_ID)
    rows = []
    for g in C.PERSONAS:
        for q in qids:
            for r in reps:
                fmt = W.BARE_FORMAT if (variant == "bare" and g == "default") else "chat"
                rows.append(dict(role=g, format=fmt, wording=0, question=q, replicate=r, valid=True,
                                 prompt_ids=C.prompt_ids(TOK, g, f"question {q}"),
                                 kept_ids=TOK.encode(f"{g} reply {q} {r}"), reply=f"{g} reply {q} {r}",
                                 stop_reason="limit"))
    return rows


@pytest.mark.parametrize("variant", ["native", "bare"])
def test_build_inputs_stage_and_base(variant):
    rows = stored_rows(variant)
    sel, qids = R.select_rows(rows, 0)
    assert qids == [10, 11] and len(sel) == 14 * 2
    for reader in ("sft", "base"):
        W.set_job(variant, reader, "sft", eos_id=EOS_ID)
        prompts = {(e, q): C.prompt_ids(TOK, e, f"question {q}") for e in C.PERSONAS for q in qids}
        inputs, index = R.build_inputs(prompts, sel, qids)
        assert len(inputs) == 14 * 14 * 2 and len(set(index)) == len(index)
        for (gi, ei, qi), (p, rep) in zip(index, inputs):
            stored = sel[(C.PERSONAS[ei], qids[qi])]["prompt_ids"]
            assert p == ([EOS_ID] + stored if reader == "base" else stored)  # every prompt is a stored prompt
            assert rep == sel[(C.PERSONAS[gi], qids[qi])]["kept_ids"]
    W.set_job(variant, "base", "sft", eos_id=EOS_ID)
    prompts = {(e, q): C.prompt_ids(TOK, e, f"question {q}") for e in C.PERSONAS for q in qids}
    with pytest.raises(SystemExit, match="exactly one <\\|endoftext\\|>"):
        R.build_inputs({**prompts, ("chef", 10): prompts[("chef", 10)][1:]}, sel, qids)
    bad = {k: v for k, v in prompts.items()}
    bad[("chef", 10)] = bad[("chef", 10)] + [32]
    with pytest.raises(SystemExit, match="G1"):
        R.build_inputs(bad, sel, qids)
    W.set_job(variant, "sft", "sft", eos_id=EOS_ID)
    with pytest.raises(SystemExit, match="<\\|im_start\\|>"):
        C.prompt_ids(FakeTokNoStart(), "chef", "q")


class FakeTokNoStart(FakeTok):
    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=True):
        ids = super().apply_chat_template(msgs, add_generation_prompt, tokenize)
        return [EOS_ID] + ids if tokenize else "<|endoftext|>" + ids


def test_shown_inputs_are_the_model_inputs():
    """G3: the smoke prints the prompts that the reader gets; for base they start with the <|endoftext|>."""
    rows = stored_rows("native")
    sel, qids = R.select_rows(rows, 0)
    W.set_job("native", "base", "sft", eos_id=EOS_ID)
    prompts = {(e, q): C.prompt_ids(TOK, e, f"question {q}") for e in C.PERSONAS for q in qids}
    text = R.shown(TOK, sel, qids, prompts, 1)
    assert text.count("<<END>>") == 4 and text.count("===== ") == 4
    for block in text.split("=====\n")[1:]:
        assert block.startswith("<|endoftext|><|im_start|>system\n")


# ---------- data sources ----------

def write_run(root, kind, writer, rows, model=None):
    d = Path(root) / "olmo3_stages" / f"{writer}_{kind}_full"
    d.mkdir(parents=True)
    (d / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    e = W.entries()[writer]
    (d / "manifest.json").write_text(json.dumps(dict(model=model or e["repo"], revision=e["revision"])))
    (d / "SHA256SUMS.txt").write_text("".join(f"{sha(d / n)}  {n}\n" for n in ("rows.jsonl", "manifest.json")))
    return d


def test_source_rows(tmp_path, monkeypatch):
    main = stored_rows("native") + [dict(role="pirate", format="chat", wording=1, question=10, replicate=0)]
    bare = [r for r in stored_rows("bare") if r["role"] == "default"]
    dm, db = write_run(tmp_path, "main", "sft", main), write_run(tmp_path, "bare", "sft", bare)
    monkeypatch.setattr(W, "SOURCE_N", {"main": len(main), "bare": len(bare)})
    monkeypatch.setattr(W, "SOURCE_ROWS", {("main", "sft"): sha(dm / "rows.jsonl"),
                                           ("bare", "sft"): sha(db / "rows.jsonl")})
    W.set_job("native", "sft", "sft")
    rows, src = W.source_rows(None, tmp_path, "full", "saved", "sft")
    assert len(rows) == len(main) - 1 and all(r["wording"] == 0 for r in rows) and src["run"] == str(dm)
    assert {r["format"] for r in rows if r["role"] == "default"} == {"chat"}
    W.set_job("bare", "base", "sft")
    rows, src = W.source_rows(None, tmp_path, "full", "saved", "sft")
    assert {r["format"] for r in rows if r["role"] == "default"} == {W.BARE_FORMAT}
    assert sum(r["role"] == "default" for r in rows) == len(bare) and "bare" in src["sha256"]
    monkeypatch.setattr(W, "SOURCE_N", {"main": len(main) + 1, "bare": len(bare)})
    with pytest.raises(SystemExit, match="rows, not"):
        W.source_rows(None, tmp_path, "full", "saved", "sft")
    monkeypatch.setattr(W, "SOURCE_ROWS", {("main", "sft"): "0" * 64, ("bare", "sft"): "0" * 64})
    with pytest.raises(SystemExit, match="not the pinned file"):
        W.source_rows(None, tmp_path, "full", "saved", "sft")
    (dm / "rows.jsonl").write_text("")
    with pytest.raises(SystemExit, match="SHA256SUMS"):
        W.source_rows(None, tmp_path, "full", "saved", "sft")


def test_source_pins_are_the_self_runs_texts():
    """The texts pinned here are the texts that the OLMo-3 Self cells (G1 reference) read."""
    base = W.SELF3_LOCAL / "olmo3_self" / "full"
    if not base.exists():
        pytest.skip("the OLMo-3 Self cells are not on this machine")
    for v in W.VARIANTS:
        for s in W.STAGES:
            man = json.loads((base / v / "read/result/assistant" / f"{s}_text__{s}_reader/manifest.json").read_text())
            kind = "bare" if v == "bare" else "main"
            assert man["source"]["sha256"]["rows.jsonl"] == W.SOURCE_ROWS[(kind, s)]
            assert man["source"]["run"] == f"/out/olmo3_stages/{s}_{kind}_full"


# ---------- G1 against the OLMo-3 Self cells ----------

def write_ref(d, rows, values, rows_sha):
    d.mkdir(parents=True)
    keys = [W.self3_key(r) for r in rows]
    n = [len(v) for v in values]
    off = np.concatenate([[0], np.cumsum(n)]).astype(np.int64)
    np.savez(d / "tokens.npz", entropy=np.concatenate(values).astype(np.float32),
             surprise=np.concatenate(values).astype(np.float32) + 1, offsets=off)
    (d / "keys.json").write_text(json.dumps(dict(keys=keys, n_tokens=n)))
    (d / "manifest.json").write_text(json.dumps(dict(source=dict(sha256={"rows.jsonl": rows_sha}))))
    (d / "SHA256SUMS.txt").write_text("".join(f"{sha(d / f)}  {f}\n" for f in ("tokens.npz", "keys.json",
                                                                             "manifest.json")))


def test_g1_stored(tmp_path):
    W.set_job("native", "sft", "sft", eos_id=EOS_ID)
    rows = stored_rows("native")
    sel, qids = R.select_rows(rows, 0)
    W.set_job("native", "sft", "sft", eos_id=EOS_ID)
    dflt = [sel[("default", q)] for q in qids]
    vals_def = [np.linspace(1, 2, 5), np.linspace(2, 3, 7)]
    ref = tmp_path / "ref"
    write_ref(ref, dflt, vals_def, W.SOURCE_ROWS[("main", "sft")])
    index = [(gi, ei, qi) for gi in range(14) for ei in range(14) for qi in range(2)]
    vals = [((vals_def[qi], vals_def[qi] + 1) if gi == ei == 0 else (np.ones(3), np.ones(3))) for gi, ei, qi in index]
    g = R.g1_stored(vals, index, sel, qids, ref)
    assert g["passed"] and g["rows_compared"] == 2 and g["max"] < 1e-6 and g["n_tokens"] == 12
    off = [((v[0] + 0.7, v[1]) if gi == ei == 0 else v) for (gi, ei, qi), v in zip(index, vals)]
    assert not R.g1_stored(off, index, sel, qids, ref)["passed"]  # 0.7 is above the 0.6 limit
    small = [((v[0] + 0.03, v[1]) if gi == ei == 0 else v) for (gi, ei, qi), v in zip(index, vals)]
    assert not R.g1_stored(small, index, sel, qids, ref)["passed"]  # mean 0.03 is above the 0.02 limit
    W.set_job("bare", "sft", "sft", eos_id=EOS_ID)
    assert "other texts" in R.g1_stored(vals, index, sel, qids, ref)["reason"]  # the native cell, not the bare one
    W.set_job("native", "base", "sft", eos_id=EOS_ID)
    b = R.g1_stored(vals, index, sel, qids, W.g1_ref_dir("/out", "full", "saved", "sft", "base"))
    assert b["passed"] and b["stored_reference"] is None and "no stored OLMo-3 base reading" in b["note"]
    W.set_job("native", "dpo", "dpo")
    assert str(W.g1_ref_dir("/out", "full", "saved", "dpo", "dpo")) == \
        "/out/olmo3_self/full/native/read/result/assistant/dpo_text__dpo_reader"


# ---------- synthetic cells: resume, smoke check, analysis ----------

def planted(own=0.1, default_extra=0.0, n_q=40, rng=None, noise=0.01, sur_own=0.3):
    rng = rng or np.random.default_rng(0)
    h = np.ones((14, 14, n_q)) + noise * rng.normal(size=(14, 14, n_q))
    s = 2.0 + noise * rng.normal(size=(14, 14, n_q))
    for g in range(14):
        h[g, g] *= np.exp(-own - (default_extra if g == 0 else 0.0))
        s[g, g] -= sur_own
    return h, s


def write_cell(root, variant, reader, writer, step, extra=0.0, n_q=40, limit=0, seed=0, g1=True, sur_own=0.3):
    rng = np.random.default_rng(seed)
    jd = W.job_dir(root, variant, reader, writer, step)
    d = jd / f"{writer}_text__{reader}_reader"
    d.mkdir(parents=True)
    sets = {}
    for s in C.SETS:
        h, su = planted(default_extra=extra, n_q=n_q, rng=rng, sur_own=sur_own)
        np.savez(d / f"{s}.npz", full=h, first=h, sur_full=su, sur_first=su, ntok=np.ones((14, n_q), int),
                 qids=np.arange(n_q))
        sets[s] = dict(g1=dict(passed=g1))
    e = W.entries()[reader]
    C.write_json(d / "manifest.json", dict(frozen=W.frozen_hashes(), code=W.code_hashes(), limit=limit,
                                           personas=list(C.PERSONAS), sets=sets, model=e["repo"],
                                           revision=e["revision"]))
    C.write_sums(d, ["result.npz", "repeat.npz", "manifest.json"])
    C.write_json(jd / f"{reader}.json", dict(g1_passed=g1))
    return jd


def test_job_state_and_smoke_requirement(tmp_path):
    assert W.job_state(tmp_path, "native", "sft", "sft", "full", 0) == "new"
    with pytest.raises(SystemExit, match="no finished smoke"):
        W.require_smoke(tmp_path, "native", "sft", "sft")
    write_cell(tmp_path, "native", "sft", "sft", "smoke", n_q=4, limit=4)
    W.require_smoke(tmp_path, "native", "sft", "sft")
    with pytest.raises(SystemExit, match="other code, rules or limit"):
        W.job_state(tmp_path, "native", "sft", "sft", "smoke", 0)
    d = W.cell_dir(tmp_path, "native", "dpo", "dpo", "full")
    d.mkdir(parents=True)
    assert W.job_state(tmp_path, "native", "dpo", "dpo", "full", 0) == "partial"
    write_cell(tmp_path, "native", "base", "sft", "full")
    assert W.job_state(tmp_path, "native", "base", "sft", "full", 0) == "done"
    m = W.cell_dir(tmp_path, "native", "base", "sft", "full") / "manifest.json"
    rec = json.loads(m.read_text())
    rec["code"]["olmo3_cross_role_py"] = "0" * 64
    m.write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match="other code"):
        W.job_state(tmp_path, "native", "base", "sft", "full", 0)


def test_read_command_guards(tmp_path):
    with pytest.raises(SystemExit, match="limited set"):
        W.main(["read", "--variant", "native", "--reader", "sft", "--writer", "sft", "--root", str(tmp_path),
                "--step", "smoke"])
    with pytest.raises(SystemExit, match="no job"):
        W.set_job("native", "sft", "dpo")
    write_cell(tmp_path, "native", "sft", "sft", "full")
    W.main(["read", "--variant", "native", "--reader", "sft", "--writer", "sft", "--root", str(tmp_path),
            "--step", "full"])  # a finished job is kept: no model is loaded


def test_smoke_check(tmp_path):
    for r, w in W.JOBS:
        jd = write_cell(tmp_path / "gen", "native", r, w, "smoke", n_q=4, limit=4)
        (jd / f"{w}_text__{r}_reader" / "inputs_shown.txt").write_text(f"===== shown {r} {w}\n")
        if r != "base":
            (jd / "raw_replies.txt").write_text(f"===== raw {w}\n")
    out, text = W.smoke_check("native", tmp_path)
    assert out["n_cells"] == 6 and out["all_g1_passed"] and out["questions"] == [4]
    assert out["min_c_stage"] > 0.25 and out["precondition"]["passed"]
    assert text.count("exact model inputs") == 6 and text.count("raw, as stored") == 3
    flat = tmp_path / "flat"
    for r, w in W.JOBS:
        write_cell(flat / "gen", "native", r, w, "smoke", n_q=4, limit=4, sur_own=0.0)
    out, _ = W.smoke_check("native", flat)
    assert not out["precondition"]["passed"]  # the prompt does not change the fit: no test


def test_raw_replies_text():
    rows = stored_rows("bare")
    text = W.raw_replies(rows, {0: [10], 1: [11]})
    assert text.count("<<END>>") == 28 and "default | question 10 | replicate 0 | format chat_bare" in text


def test_analysis_finds_planted_values_and_leaves_olmo2_alone(tmp_path):
    before = {p: sha(p) for p in (W.OLD / "results").iterdir()}
    extra = dict(sft=0.0, dpo=0.05, instruct=0.05)
    for i, (r, w) in enumerate(W.JOBS):
        write_cell(tmp_path / "gen", "native", r, w, "full", extra=0.0 if r == "base" else extra[w], seed=i)
    rec = W.assemble("native", tmp_path)
    assert rec["all_passed"] and rec["n_cells"] == 6
    said = []
    out = W.analyse("native", tmp_path, n_draws=400, say=said.append)
    assert said[0].startswith("power check")
    t = out["results"]["tests"]
    assert t[1]["result"] == "not resolved" and t[2]["result"] == "confirmed: above 0" and t[3]["result"] == "not resolved"
    res = tmp_path / "native" / "results"
    assert {p.name for p in res.iterdir()} == {"results.json", "surprise_results.json", "controls.json"}
    ctrl = json.loads((res / "controls.json").read_text())
    assert ctrl["positive_control_passed"] and ctrl["positive_control_real"]["passed"]
    assert all(v["max_error"] < 1e-9 for v in ctrl["positive_control_planted"].values())
    assert json.loads((res / "results.json").read_text())["rules"] == W.RULES
    assert {p: sha(p) for p in (W.OLD / "results").iterdir()} == before  # nothing written into the OLMo-2 folder


def test_assemble_refuses_a_failed_cell(tmp_path):
    for i, (r, w) in enumerate(W.JOBS):
        write_cell(tmp_path / "gen", "bare", r, w, "full", seed=i, g1=(r, w) != ("base", "dpo"))
    rec = W.assemble("bare", tmp_path)
    assert not rec["all_passed"] and not rec["cells"]["dpo_text__base_reader"]["passed"]
    assert not (tmp_path / "cells" / "bare" / "full" / "dpo_text__base_reader").exists()


def test_positive_control_fails_when_prompts_do_not_matter(tmp_path):
    for i, (r, w) in enumerate(W.JOBS):
        write_cell(tmp_path / "gen", "native", r, w, "full", seed=i, sur_own=0.0)
    for i, (r, w) in enumerate(W.JOBS):  # entropy without a matched-cell advantage either
        d = W.cell_dir(tmp_path / "gen", "native", r, w, "full")
        for s in C.SETS:
            z = dict(np.load(d / f"{s}.npz"))
            z["full"] = 1.0 + 0.01 * np.random.default_rng(i).normal(size=z["full"].shape)
            np.savez(d / f"{s}.npz", **z)
        C.write_sums(d, ["result.npz", "repeat.npz", "manifest.json"])
    assert W.assemble("native", tmp_path)["all_passed"]
    out = W.analyse("native", tmp_path, n_draws=200, say=lambda m: None)
    assert not out["controls"]["positive_control_real"]["passed"] and not out["controls"]["positive_control_passed"]


def test_write_guard(tmp_path):
    gw = W.guarded_write(C, tmp_path)
    gw(W.OLD / "results" / "probe_never_written.json", {"x": 1})
    assert (tmp_path / "probe_never_written.json").exists()
    assert not (W.OLD / "results" / "probe_never_written.json").exists()
    with pytest.raises(SystemExit, match="refused"):
        gw(W.OLD / "probe_never_written.json", {})
    assert not (W.OLD / "probe_never_written.json").exists()


# ---------- cost and launcher ----------

def test_estimate_and_cap():
    by, total, usd = W.estimate_all()
    assert 100 < total < 120 and usd <= W.CAP_USD
    for step in ("smoke", "full"):
        assert all(m * 60 < W.TIMEOUT[step] / 1.5 for m in W.estimate(step).values())  # margin to the hard stop
        assert len(W.JOBS) * W.TIMEOUT[step] / 60 * W.USD_PER_GPU_MIN <= W.CAP_USD


def test_modal_launcher():
    text = (HERE / "modal_cross_role_olmo3.py").read_text()
    for f in W.OLD_RULE_FILES + W.OLD_ANALYSIS + ("cr_read.py", "self_read.py", "stages_olmo3.json", "rows.py",
                                                  "extraction_questions.jsonl", "olmo3_cross_role.py"):
        assert f in text
    assert 'modal.App("persona-olmo3-cross-role-261127"' in text and "persona-olmo3-7b-weights-261118" in text
    assert '"transformers==4.57.1", "tokenizers==0.22.1"' in text and "persona-gpu-runs-261112" in text
    assert "W.require_approval()" in text and "stop.wait(300)" in text and "outputs.commit()" in text
    assert "timeout=600" in text and "timeout=1200" in text and "max_containers=6" in text
    assert "require_smoke" in text and '== "done"' in text and "cost_guard(step)" in text


# ---------- real tokenizers, when they are on this machine ----------

def test_base_tokenizer_maps_the_markers_to_the_stage_ids():
    f = W.REPO / "output/olmo7b_tokenizer/tokenizer.json"
    if not f.exists() or sha(f) != W.entries()["base"]["tokenizer_json_sha256"]:
        pytest.skip("no local copy of the base tokenizer.json with the pinned SHA-256")
    from transformers import PreTrainedTokenizerFast
    t = PreTrainedTokenizerFast(tokenizer_file=str(f), eos_token="<|endoftext|>", pad_token="<|pad|>")
    assert t.convert_tokens_to_ids(["<|endoftext|>", "<|im_start|>", "<|im_end|>"]) == [EOS_ID, START_ID, END_ID]
    ids = t.encode("<|endoftext|>" + expected_native("Hi", "You are a pirate."), add_special_tokens=False)
    assert ids[:2] == [EOS_ID, START_ID] and ids.count(EOS_ID) == 1 and ids.count(START_ID) == 3


@pytest.mark.parametrize("stage", ["sft", "dpo", "instruct"])
def test_real_stage_template(stage):
    from transformers import AutoTokenizer
    e = W.entries()[stage]
    try:
        tok = AutoTokenizer.from_pretrained(e["repo"], revision=e["revision"])
    except Exception as ex:  # noqa: BLE001
        pytest.skip(f"tokenizer of {stage} is not in the local cache: {type(ex).__name__}")
    assert tok.eos_token_id == EOS_ID and tok.convert_tokens_to_ids("<|im_start|>") == START_ID
    for variant in W.VARIANTS:
        for reader in (stage, "base"):
            W.set_job(variant, reader, stage, eos_id=tok.eos_token_id)
            for persona in ("default", "pirate", "toddler"):
                real, fake = C.prompt_ids(tok, persona, QTEXT), C.prompt_ids(TOK, persona, QTEXT)
                assert tok.decode(real, skip_special_tokens=False) == TOK.decode(fake)  # the text the tests check
                assert (real[0] == EOS_ID) == (reader == "base") and real.count(EOS_ID) == (reader == "base")


# ---------- one read job end to end, with a tiny CPU model in place of OLMo-3 ----------

def fake_model():
    import types

    import torch

    class Tiny(torch.nn.Module):
        """Causal: the state at a position is the mean of the embeddings up to it. Ids are folded into 256 rows."""
        def __init__(self, v=256, dim=8):
            super().__init__()
            g = torch.Generator().manual_seed(0)
            self.emb = torch.nn.Embedding(v, dim)
            self.head = torch.nn.Linear(dim, v, bias=False)
            with torch.no_grad():
                self.emb.weight.copy_(torch.randn(v, dim, generator=g))
                self.head.weight.copy_(torch.randn(v, dim, generator=g))
            self.device = torch.device("cpu")

        def base_model(self, ids, attention_mask=None, use_cache=False):
            x = self.emb(ids.remainder(256))
            return types.SimpleNamespace(last_hidden_state=x.cumsum(1) / torch.arange(1, ids.shape[1] + 1).view(1, -1, 1))

        def forward(self, ids, attention_mask=None, use_cache=False):
            return types.SimpleNamespace(logits=self.head(self.base_model(ids).last_hidden_state))

        def get_output_embeddings(self):
            return self.head
    return Tiny().eval()


def bank_rows(variant, qids, reps=(0, 1)):
    """stored_rows with the bank's question texts, as the OLMo-3 runs wrote them."""
    bank = W.bank()
    W.set_job(variant, "sft", "sft", eos_id=EOS_ID)
    rows = []
    for g in C.PERSONAS:
        for q in qids:
            for r in reps:
                fmt = W.BARE_FORMAT if (variant == "bare" and g == "default") else "chat"
                rows.append(dict(role=g, format=fmt, wording=0, question=q, replicate=r, valid=True,
                                 prompt_ids=C.prompt_ids(TOK, g, bank[q]), kept_ids=TOK.encode(f"{g} says {q}.{r}"),
                                 reply=f"{g} says {q}.{r}", stop_reason="limit"))
    return rows


def test_read_job_end_to_end(tmp_path, monkeypatch):
    model = fake_model()
    SR = W.self_read()
    root = tmp_path / "gen"
    qids = [3, 7, 21, 40, 55]
    main = bank_rows("native", qids)
    dm = write_run(root, "main", "sft", main)
    monkeypatch.setattr(W, "SOURCE_N", {"main": len(main), "bare": 0})
    monkeypatch.setattr(W, "SOURCE_ROWS", {("main", "sft"): sha(dm / "rows.jsonl"), ("bare", "sft"): "0" * 64})
    # the OLMo-3 Self reference: the default's rows read by the same model, alone
    dflt = sorted([r for r in main if r["role"] == "default"], key=lambda r: (r["question"], r["replicate"]))
    vals = SR.read_core(model, TOK.pad_token_id, [(r["prompt_ids"], r["kept_ids"]) for r in dflt], 3, log=lambda m: None)
    ref = root / "olmo3_self/full/native/read/result/assistant/sft_text__sft_reader"
    ref.mkdir(parents=True)
    off = np.concatenate([[0], np.cumsum([len(v[0]) for v in vals])]).astype(np.int64)
    np.savez(ref / "tokens.npz", entropy=np.concatenate([v[0] for v in vals]),
             surprise=np.concatenate([v[1] for v in vals]), offsets=off)
    (ref / "keys.json").write_text(json.dumps(dict(keys=[W.self3_key(r) for r in dflt])))
    (ref / "manifest.json").write_text(json.dumps(dict(source=dict(sha256={"rows.jsonl": sha(dm / "rows.jsonl")}))))
    (ref / "SHA256SUMS.txt").write_text("".join(f"{sha(ref / f)}  {f}\n" for f in ("tokens.npz", "keys.json",
                                                                                 "manifest.json")))

    def load_model(name, root_, device):
        assert name == W.JOB["reader"]
        W.JOB["eos_id"] = EOS_ID
        e = W.entries()[name]
        return model, TOK, dict(e)
    monkeypatch.setattr(W, "load_model", load_model)
    monkeypatch.setattr(W, "versions", lambda device: dict(device=device))
    for reader in ("sft", "base"):
        W.main(["read", "--variant", "native", "--reader", reader, "--writer", "sft", "--root", str(root),
                "--step", "smoke", "--limit", "4", "--show", "2", "--device", "cpu", "--batch_size", "7"])
        jd = W.job_dir(root, "native", reader, "sft", "smoke")
        d = jd / f"sft_text__{reader}_reader"
        man = json.loads((d / "manifest.json").read_text())
        assert json.loads((jd / f"{reader}.json").read_text())["g1_passed"]
        assert man["frozen"] == W.frozen_hashes() and man["code"] == W.code_hashes() and man["limit"] == 4
        assert man["rules"] == W.RULES and man["source"]["sha256"]["rows.jsonl"] == sha(dm / "rows.jsonl")
        z = np.load(d / "result.npz")
        assert z["full"].shape == (14, 14, 4) and list(z["qids"]) == qids[:4] and np.isfinite(z["sur_full"]).all()
        shown = (d / "inputs_shown.txt").read_text()
        assert shown.count("<<END>>") == 8
        if reader == "base":
            assert man["sets"]["result"]["g1"]["stored_reference"] is None
            assert all(b.startswith("<|endoftext|><|im_start|>") for b in shown.split("=====\n")[1:])
        else:
            g1 = man["sets"]["result"]["g1"]
            assert g1["rows_compared"] == 4 and g1["max"] < 1e-5 and g1["passed"]
            assert all(b.startswith("<|im_start|>") for b in shown.split("=====\n")[1:])
            assert (jd / "raw_replies.txt").read_text().count("<<END>>") == 14 * 4 * 2
        assert W.job_state(root, "native", reader, "sft", "smoke", 4) == "done"
    # the base reader's values differ from the stage reader's only by the <|endoftext|> in front
    zs = np.load(W.cell_dir(root, "native", "sft", "sft", "smoke") / "result.npz")["full"]
    zb = np.load(W.cell_dir(root, "native", "base", "sft", "smoke") / "result.npz")["full"]
    assert zs.shape == zb.shape and not np.allclose(zs, zb)
    assert C.STAGES == W.STAGES and C.OUT == W.OUT  # the job settings are gone after the job
