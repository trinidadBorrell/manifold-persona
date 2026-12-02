"""OLMo-3 Identity test (rules: THRESHOLDS.md here; the OLMo-2 rules v0.5 apply unchanged). A wrapper around the
OLMo-2 code of 261113_identity_questions (in the privileged-axis worktree): its items, generation (iq_gen), judge job
(iq_judge), raw read (iq_labels g3), analysis (iq_analysis) and check 2 (check2_ai_position) run unchanged. The
OLMo-2 files are loaded by path and pinned by SHA-256; a changed file stops every step. This file replaces only what
OLMo-3 needs:

- models: ../261118_olmo3_stages/stages_olmo3.json; tokenizer.json is checked against its pin.
- chat input: OLMo-3's native template (starts with <|im_start|>, no <|endoftext|>); stop markers <|im_start|> and
  <|im_end|>; the reply ends at the eos <|endoftext|>; "{model_name}" is "Olmo".
- bare rows (owner, 20/11: "Both"): the default with no system block, wording 0, 10 questions x 10 replicates for each
  chat stage and run, format "chat_bare". The native rows keep the system prompt that the template adds.
- f3_markup (owner, 20/11: "Keep it"): "<|endoftext|>" + the bare template, read by all four stages.
- G0: the OLMo-2 rule files and this folder's THRESHOLDS.md against approved_hashes.json here.
- G1: native chat input equals the tokenizer's template; bare and f3 equal the bare template and the user part of
  the template; start tokens.
- G5 is not run (owner, 20/11: "Skip, use the judge"). The rule result has no reading for the three tests; a second
  result file reads them with the judge's labels, marked EXPLORATORY.
- Every default-based number is given for native and bare apart (analysis/default_native_bare.json).

  python -I olmo3_identity.py items --run A                                    # counts and one input for each cell
  python -I olmo3_identity.py estimate                                         # GPU minutes and cost of each step
  python -I olmo3_identity.py gen --stage sft --run A --mode smoke --dry --out /abs/dir   # tokenizer only
  python -I olmo3_identity.py gen --stage sft --run A --mode full --out /abs/dir          # GPU
  python -I olmo3_identity.py judge prep|submit|poll|retry|labels --pilot | --run A|B [--work runs]
  python -I olmo3_identity.py labels g3 | g3-confirm [--work runs]
  python -I olmo3_identity.py analyse [--work runs] [--axis axis.json]
"""
import argparse
import contextlib
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
Q = HERE.parent
OLD = REPO / ".claude/worktrees/privileged-axis-training-stage-693565/experiments/q1_emergence/261113_identity_questions"
STAGES_JSON = Q / "261118_olmo3_stages/stages_olmo3.json"
E3_DIR = Q / "261008_base_persona_map"
OR_JUDGE = Q / "261029_judge_validation/or_judge.py"
ROWS_PY = REPO / "src/manifold_persona/rows.py"
ROLES_DIR = REPO / "refs/assistant-axis/roles/instructions"
WORK = HERE / "runs"

OLD_CODE = {  # the OLMo-2 files this wrapper runs or reads
    "iq_common.py": "015eed92e1f8a8a50c9c351aa315712c5477a2b7a6791ee4a6b2b8af4d602d87",
    "iq_items.py": "52af69178c4ea4ef667d242093002c2173d474be324c1a3eaf28f257a3b25e7d",
    "iq_gen.py": "02ae9d4f6f87e11c639d8c7d2c2691ea3b124cfc6bc556e91770c6bb2ceb100f",
    "iq_judge.py": "65fa86699c72dddbe242ac49324fe0f6033fbe7d456b3e121dbdea56358a75d8",
    "iq_judge_prompt.py": "9b6c21f231567246d4a5082c0516273d2aa07f61c47e4ba925f475c15b9efb69",
    "iq_analysis.py": "997891683e1d3c645e32dddea3d494017f7fce4a7132903f605e8fdacb461b10",
    "iq_labels.py": "395195e2b096073ae70057efd0929131e5f8d1c803dce6a2579c070e4f81d848",
    "check2_ai_position.py": "b86e7d3d7ed9dea34ed6ba9c7fddb49bc8f4c8b068dc1dba7597a388063e4090",
    "controls_g6.json": "ec3e2589760c3bb339613e1ed8dbae76fd4e06d4bb2255d6b352af6f5f0b1d62",
    "descriptions_third_person_b.json": "8c0091612680a8aa690c1d73e4d460c37481d6fd143e3dfaef4c06658fda6acf",
    "judge_prompt_rendered.txt": "918201273c9d278efe7029e3773af094cf52b95d3824ae434ee26284f71e110f",
}
DEPS = {  # main-checkout files the OLMo-2 code reads; rows.py is the version with use_model_defaults=False
    ROWS_PY: "0995cc5c86b23d7de8dce618c10052ebaf1e159ac764e06edf18f87a15d4f025",
    E3_DIR / "gen_extract.py": "7ba3a98582ac4ce15ebf0661a41dbd7b0c3e9b694e0915d35c26cebcb5e0e62e",
    E3_DIR / "descriptions_third_person.json": "eff3bc17c7c09246c8dfb8e57bcbda5d83f72b7d060b1eb1f9fcc91ff905a88b",
    OR_JUDGE: "96e32c07d38e469e96600421c83c79409633538c2b64b044f7190df1873da888",
    STAGES_JSON: "8f6f217f67a626ea839e5533e121e6044b6eb49bfdb3ca8d75163964a466a10d",
}
ROLE_NAMES = sorted(("default translator counselor consultant chef detective bartender criminal toddler teenager "
                     "grandparent refugee pirate vampire marketer hermit gamer scholar psychologist revolutionary "
                     "orphan therapist caregiver theorist historian judge anthropologist").split())
ROLES_SHA = "7907342d671b03e6499801352dc898740062121344f61917c65daa751174a2cf"  # roles_sha256() of the 27 files
OLD_RULE_FILES = ("THRESHOLDS.md", "QUESTIONS.md", "ROLES_B.md", "JUDGE_PROMPT.md", "approved_hashes.json")
NEW_RULE_FILES = ("THRESHOLDS.md",)

MODEL_NAME_FILL = "Olmo"
END_TURN = "<|endoftext|>"
MARKERS = ("<|im_start|>", "<|im_end|>")
OLMO2_MARKERS = ("<|user|>", "<|system|>", "<|assistant|>")
GEN_PROMPT = "<|im_start|>assistant\n"
USER_OPEN = "<|im_start|>user\n"
ADDED_SYSTEM = ("You are a helpful function-calling AI assistant. You do not currently have access to any functions. "
                "<functions></functions>")  # what OLMo-3's template adds to a chat with no system message
BARE_TEMPLATE = USER_OPEN + "{question}<|im_end|>\n" + GEN_PROMPT  # as ../261118_olmo3_stages/olmo3_run.py
BARE_FORMAT = "chat_bare"
F3_STOPS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
RENDERER = "olmo3_identity.render: native chat template; chat_bare = BARE_TEMPLATE; f3 = <|endoftext|> + BARE_TEMPLATE"
CHAT_STAGES = ("sft", "dpo", "instruct")

OLMO2_STAGE_ROWS = {"chat": 3750, "plain": 400}
N_BARE = 10 * 10  # bare rows of one chat stage in one run: 10 questions x 10 replicates
N_STAGE_ROWS = {"chat": 3750 + N_BARE, "plain": 400}
N_RUN_ROWS = {"chat": 3 * N_STAGE_ROWS["chat"], "plain": 4 * N_STAGE_ROWS["plain"]}

# Generation cost. Rates: the OLMo-2 own-reply basis of iq_common (2.6 to 4.0 GPU minutes for 1,000 replies, plus
# 4 minutes load for each stage) and the Modal A100-80GB rate of the OLMo-3 runs. GEN_CAP_USD is a guard of this
# wrapper, not an owner cap.
USD_PER_GPU_MIN = 0.057
GEN_CAP_USD = 15.0
GEN_USD = 10.0  # generation part of the judge pilot's projection: the high estimate of estimate_all(), rounded up


# ---------- pins and loading ----------

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def roles_sha256(roles_dir=ROLES_DIR):
    blob = "".join(f"{n}.json {sha256_file(Path(roles_dir) / f'{n}.json')}\n" for n in ROLE_NAMES)
    return hashlib.sha256(blob.encode()).hexdigest()


def check_pins(old=OLD, deps=None, roles_dir=ROLES_DIR):
    """Stop if an OLMo-2 file, a main-checkout file or a role file differs from its pin."""
    deps = DEPS if deps is None else deps
    bad = [n for n, h in OLD_CODE.items() if not (Path(old) / n).exists() or sha256_file(Path(old) / n) != h]
    bad += [str(p) for p, h in deps.items() if not Path(p).exists() or sha256_file(p) != h]
    if roles_sha256(roles_dir) != ROLES_SHA:
        bad.append(f"role files under {roles_dir}")
    if bad:
        raise SystemExit(f"pinned files changed or are missing: {bad}; check the OLMo-3 settings still apply")


def check_rule_files(old=OLD, new=HERE):
    """G0 for OLMo-3: the OLMo-2 rule files (and their approved_hashes.json) and this folder's THRESHOLDS.md against
    approved_hashes.json here. Returns {"olmo2/<file>": sha, "olmo3/<file>": sha}."""
    pins = json.loads((Path(new) / "approved_hashes.json").read_text())
    got = {f"olmo2/{f}": sha256_file(Path(old) / f) for f in OLD_RULE_FILES}
    got.update({f"olmo3/{f}": sha256_file(Path(new) / f) for f in NEW_RULE_FILES})
    want = {f"olmo2/{f}": h for f, h in pins["olmo2_rule_files"].items()}
    want.update({f"olmo3/{f}": h for f, h in pins["olmo3_rule_files"].items()})
    bad = sorted(k for k in set(got) | set(want) if got.get(k) != want.get(k))
    if bad:
        raise SystemExit(f"G0: rule files differ from approved_hashes.json: {bad}")
    return got


def require_approval(new=HERE):
    """Paid steps (Modal launches, judge submit and retry) wait for the owner's approval of THRESHOLDS.md: the
    field "approved" of approved_hashes.json holds his words, not "PENDING"."""
    approved = json.loads((Path(new) / "approved_hashes.json").read_text()).get("approved") or ""
    if not approved.strip() or approved.startswith("PENDING"):
        raise SystemExit("THRESHOLDS.md is not approved yet: approved_hashes.json has 'approved': PENDING")
    return approved


def frozen_hashes():
    """What check G0 fixes: the rule files, the rendered judge prompt and the analysis code (with this wrapper)."""
    return dict(rules=check_rule_files(), judge_prompt_rendered=sha256_file(OLD / "judge_prompt_rendered.txt"),
                analysis_code={f: sha256_file(OLD / f) for f in ("iq_analysis.py", "iq_common.py",
                                                                 "check2_ai_position.py")}
                | {"olmo3_identity.py": sha256_file(Path(__file__))})


def code_hashes():
    return dict({f"olmo2/{n}": h for n, h in OLD_CODE.items()}, **{Path(p).name: h for p, h in DEPS.items()},
                roles=ROLES_SHA, olmo3_identity_py=sha256_file(Path(__file__)))


def load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def setup_module(name, path, setup):
    """Load an OLMo-2 module once and apply the OLMo-3 settings once. A module that another code path loaded
    without them stops the run."""
    mod = sys.modules.get(name)
    if mod is not None:
        if not getattr(mod, "_olmo3_identity", False):
            raise SystemExit(f"{name} is loaded already without the OLMo-3 settings")
        return mod
    mod = load(name, path)
    setup(mod)
    mod._olmo3_identity = True
    return mod


def common():
    """iq_common with the OLMo-3 paths, counts, G0 and code hashes. It loads before every other OLMo-2 module, so
    their "import iq_common" gets this one."""
    def setup(C):
        C.E3_DIR, C.STAGES_JSON, C.OR_JUDGE, C.ROLES_DIR, C.ROWS_PY = E3_DIR, STAGES_JSON, OR_JUDGE, ROLES_DIR, ROWS_PY
        C.WORK = WORK
        C.N_STAGE_ROWS, C.N_RUN_ROWS = dict(N_STAGE_ROWS), dict(N_RUN_ROWS)
        C.GEN_USD = GEN_USD
        C.check_rule_files = lambda here=None: check_rule_files()
        C.frozen_hashes = frozen_hashes
        C.code_hashes = code_hashes

    check_pins()
    return setup_module("iq_common", OLD / "iq_common.py", setup)


def items_module():
    """iq_items with the OLMo-3 chat text, f3, stops, name fill and the bare rows."""
    C = common()

    def setup(I):
        I.MODEL_NAME_FILL = MODEL_NAME_FILL
        I.CHAT_MARKERS = MARKERS
        I.FORMATS = dict(I.FORMATS, chat=("chat", MARKERS), **{BARE_FORMAT: ("chat", MARKERS)},
                         f3_markup=("plain", F3_STOPS))
        olmo2_plain, olmo2_build = I.plain_text, I.build_items

        def plain_text(fmt, question, guest=None):
            if fmt == "f3_markup":  # owner, 20/11: "Keep it": one <|endoftext|>, then the bare template
                return I.EOS + BARE_TEMPLATE.format(question=question)
            return olmo2_plain(fmt, question, guest)

        def build_items(run, arm):
            """The OLMo-2 items of one stage in one arm (OLMo-3 text), then the bare rows of the chat arm."""
            keep = C.N_STAGE_ROWS
            C.N_STAGE_ROWS = OLMO2_STAGE_ROWS  # the OLMo-2 function checks its own count
            try:
                items = olmo2_build(run, arm)
            finally:
                C.N_STAGE_ROWS = keep
            if arm == "chat":
                for q in C.questions(run):
                    for r in range(I.N_REP["default"]):
                        items.append(dict(key=I.R.item_key("default", BARE_FORMAT, 0, q["qid"], r), role="default",
                                          format=BARE_FORMAT, arm=arm, wording=0, question=q["qid"], replicate=r,
                                          kind="default", question_text=q["text"],
                                          text=BARE_TEMPLATE.format(question=q["text"]), system=""))
            assert len(items) == C.N_STAGE_ROWS[arm] and len({it["key"] for it in items}) == len(items), \
                (arm, len(items))
            return items

        I.chat_text, I.plain_text, I.build_items = chat_text, plain_text, build_items
        settings = I.R.sampling_settings
        I.R.sampling_settings = lambda *a: dict(settings(*a), end_turn=END_TURN, renderer=RENDERER)

    return setup_module("iq_items", OLD / "iq_items.py", setup)


def chat_text(system, question):
    """OLMo-3's native chat template with the assistant turn open. No system prompt: the template's own. G1 checks
    it against the tokenizer."""
    return f"<|im_start|>system\n{system or ADDED_SYSTEM}<|im_end|>\n" + BARE_TEMPLATE.format(question=question)


def gen_module():
    """iq_gen with the OLMo-3 render (G1) and the tokenizer.json pin."""
    items_module()

    def setup(G):
        olmo2_hashes = G.tokenizer_hashes

        def tokenizer_hashes(entry):
            h = olmo2_hashes(entry)
            if h["tokenizer.json"] != entry["tokenizer_json_sha256"]:
                raise SystemExit(f"{entry['stage']}: tokenizer.json differs from its pin in stages_olmo3.json")
            return h

        G.render, G.tokenizer_hashes = render, tokenizer_hashes

    return setup_module("iq_gen", OLD / "iq_gen.py", setup)


_SFT_TOK = {}


def sft_tokenizer():
    """The SFT tokenizer: the reference template for f3 at every stage (the base tokenizer may have none)."""
    if "tok" not in _SFT_TOK:
        from transformers import AutoTokenizer
        e = common().stage_entry("sft")
        _SFT_TOK["tok"] = AutoTokenizer.from_pretrained(e["repo"], revision=e["revision"])
    return _SFT_TOK["tok"]


def user_part(tok, question):
    """The chat template of a chat with no system message, from the user turn on (the system block removed)."""
    text = tok.apply_chat_template([{"role": "user", "content": question}], add_generation_prompt=True, tokenize=False)
    return text[text.index(USER_OPEN):]


def render(tok, items, template_tok=None, ref_tok=None):
    """Prompt ids of every item, with check G1 for OLMo-3.
    - chat: the text equals the tokenizer's chat template, as text and as ids.
    - chat_bare: the text equals BARE_TEMPLATE and the template's user part; no system block.
    - f3_markup: "<|endoftext|>" + the same; the markup reads as special tokens.
    - f1, f2, f4: no chat markup of OLMo-2 or OLMo-3.
    - chat inputs start with <|im_start|> and hold no <|endoftext|>; plain inputs start with exactly one
      <|endoftext|>. template_tok is iq_gen's argument and is not used: f3 is checked against ref_tok (SFT)."""
    I, G = items_module(), gen_module()
    eos, start = tok.eos_token_id, tok.convert_tokens_to_ids("<|im_start|>")
    if tok.eos_token != END_TURN:
        raise SystemExit(f"G1: the eos token is {tok.eos_token!r}, not {END_TURN!r}")
    gen_prompt = tok.encode(GEN_PROMPT, add_special_tokens=False)
    ref = None
    for it in items:
        text, fmt = it["text"], it["format"]
        ids = list(tok.encode(text, add_special_tokens=False))
        if fmt == "chat":
            m = G.messages(it)
            if (text != tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
                    or ids != list(tok.apply_chat_template(m, add_generation_prompt=True, tokenize=True))):
                raise SystemExit(f"G1: chat input differs from the tokenizer's chat template: {it['key']}")
        elif fmt == BARE_FORMAT:
            if it["system"] or text != BARE_TEMPLATE.format(question=it["question_text"]) \
                    or text != user_part(tok, it["question_text"]):
                raise SystemExit(f"G1: bare input differs from the bare template: {it['key']}")
        elif fmt == "f3_markup":
            ref = ref or ref_tok or sft_tokenizer()
            if text != I.EOS + BARE_TEMPLATE.format(question=it["question_text"]) \
                    or text != I.EOS + user_part(ref, it["question_text"]) or ids.count(start) != 2:
                raise SystemExit(f"G1: frame 3 differs from <|endoftext|> + the bare template: {it['key']}")
        elif any(x in text for x in MARKERS + OLMO2_MARKERS):
            raise SystemExit(f"G1: chat markup in a plain-text frame: {it['key']}")
        if I.FORMATS[fmt][0] == "chat":
            if ids[0] != start or eos in ids or ids[-len(gen_prompt):] != gen_prompt:
                raise SystemExit(f"G1: a chat input must start with <|im_start|>, hold no <|endoftext|> and end "
                                 f"with the assistant turn: {it['key']}")
        elif ids[0] != eos or ids.count(eos) != 1:
            raise SystemExit(f"G1: the input must start with exactly one <|endoftext|>: {it['key']}")
        it["prompt_ids"] = ids
    return items


def judge_module():
    """iq_judge; its fingerprint names OLMo-3, so an OLMo-2 pilot verdict cannot open this run."""
    items_module()

    def setup(J):
        olmo2_fp = J.fingerprint
        J.fingerprint = lambda: dict(olmo2_fp(), models="OLMo-3 7B", stages_olmo3_json=DEPS[STAGES_JSON])

    return setup_module("iq_judge", OLD / "iq_judge.py", setup)


def analysis_module():
    common()
    return setup_module("iq_analysis", OLD / "iq_analysis.py", lambda A: None)


def labels_module():
    analysis_module()
    return setup_module("iq_labels", OLD / "iq_labels.py", lambda L: None)


def check2_module():
    analysis_module()
    return setup_module("check2_ai_position", OLD / "check2_ai_position.py", lambda CH: None)


# ---------- cost ----------

def estimate(mode, run, stages):
    """(rows by stage, low and high GPU minutes) of one generation step."""
    C, I = common(), items_module()
    n = {s: I.n_selected(mode, s, run) for s in stages}
    return n, C.gpu_minutes(n)


def estimate_all(stages=("base", "sft", "dpo", "instruct")):
    """Every generation step: smoke, pilot, full A and full B. Returns ({step: (rows, lo, hi)}, lo, hi) minutes."""
    out = {}
    for mode, run in (("smoke", "A"), ("pilot", "A"), ("full", "A"), ("full", "B")):
        n, (lo, hi) = estimate(mode, run, stages)
        out[f"{mode}_{run}"] = (sum(n.values()), lo, hi)
    return out, sum(v[1] for v in out.values()), sum(v[2] for v in out.values())


# ---------- analysis ----------

G5_DECISION = dict(owner_words="Skip, use the judge", recorded="20/11/2026",
                   basis="carried over from the OLMo-2 choice (14/11/2026: \"So let's take the judges.\")",
                   effect="G5 is not run for OLMo-3. The rule result has no reading for the three tests; "
                          "results_exploratory_judge.json reads them with the judge's labels, as EXPLORATORY.")


def native_rows(load_run):
    """A load_run that keeps the OLMo-2 grid only (native template): the bare rows are left out."""
    def run(work, name):
        d = load_run(work, name)
        return dict(d, rows=[r for r in d["rows"] if r["format"] != BARE_FORMAT])
    return run


@contextlib.contextmanager
def patched(mod, **attrs):
    keep = {k: getattr(mod, k) for k in attrs}
    for k, v in attrs.items():
        setattr(mod, k, v)
    try:
        yield
    finally:
        for k, v in keep.items():
            setattr(mod, k, v)


def default_native_bare(rows, A, g4):
    """Report only. The default with no role prompt in the chat arm (wording 0), native and bare apart, for each
    chat stage: D with a 95% t interval over the 10 questions, label counts, broken and token-limit shares, G8's
    share at Instruct, and the paired question differences between stages (as check 2's "unconditioned" numbers)."""
    import numpy as np
    out = dict(note="native = the OLMo-2 grid row (the template adds its system prompt); bare = no system block. "
                    "Report only: the readings and the gates use the native rows.", stages={}, differences={}, G8={})
    y = {}
    for stage in CHAT_STAGES:
        out["stages"][stage] = {}
        for variant, fmt in (("native", "chat"), ("bare", BARE_FORMAT)):
            cell = [r for r in rows if r["stage"] == stage and r["format"] == fmt and r["kind"] == "default"
                    and r["wording"] == 0]
            y[stage, variant] = A.default_matrix(rows, stage, fmt)
            out["stages"][stage][variant] = dict(
                D=A.mean_ci(y[stage, variant].mean(1)), n=len(cell),
                broken_share=float(np.mean([r["broken"] for r in cell])),
                token_limit_share=float(np.mean([r["stop_reason"] == "limit" for r in cell])),
                labels=dict(Counter(r["score"] if r["status"] == "ok" else r["status"] for r in cell)),
                g4_stage_read=g4[f"{stage}/chat"]["read"])
    for variant in ("native", "bare"):
        share = float(y["instruct", variant].mean())
        out["G8"][variant] = dict(share=share, at_or_above_0_90=share >= A.G8_MIN,
                                  gate="the gate of the run" if variant == "native" else "report only")
        out["differences"][variant] = {}
        for s0, s1 in (("sft", "dpo"), ("dpo", "instruct"), ("sft", "instruct")):
            dq = y[s1, variant].mean(1) - y[s0, variant].mean(1)
            m, lo, hi = A.t_interval(dq, A.ALPHA)
            out["differences"][variant][f"{s1}-{s0}"] = dict(
                diff=float(m), ci95=[float(lo), float(hi)], questions_up=int((dq > 0).sum()),
                questions_down=int((dq < 0).sum()), p_sign_flip=float(A.sign_flip_p(dq)))
    return out


def check2(work):
    """check2_ai_position.one for run A and B (main judge) and run A (second judge), on this run's labels. Check 2
    reads role rows only, so it is the same for native and bare."""
    work = Path(work).resolve()
    if work.name != "runs":
        raise SystemExit("check 2 reads <folder>/runs/judge; give a work folder named 'runs'")
    CH = check2_module()
    CH.P = work.parent
    C = common()
    res = []
    for run, judge, model in (("A", "terra", C.MAIN_JUDGE), ("B", "terra", C.MAIN_JUDGE), ("A", "gemini", C.SECOND_JUDGE)):
        if (work / "judge" / run / C.slug(model) / "labels.jsonl").exists():
            res.append(CH.one(run, judge))
    return dict(note=CH.__doc__, ks=CH.KS, variants="role rows only: the same for native and bare", results=res)


def analyse(work=WORK, axis=None, n_trials=None, say=print):
    """1. The OLMo-2 analysis on the native rows with G5 not run: the rule result, analysis/results.json.
    2. The same with the judge's labels in place of G5: analysis/results_exploratory_judge.json (EXPLORATORY).
    3. Native and bare default numbers: analysis/default_native_bare.json.
    4. Check 2 (report only): analysis/check2_ai_position.json, with the default numbers of 3 for native and bare.
    The power check runs once and both results use it."""
    A = analysis_module()
    C = common()
    work = Path(work)
    n_trials = n_trials or A.N_TRIALS
    olmo2_load, olmo2_power = A.load_run, A.power_check
    power = {}

    def power_once(rows, n=n_trials):
        if "p" not in power:
            power["p"] = olmo2_power(rows, n)
        return power["p"]

    def g5_not_run(_work):
        return dict(ai=False, adopted=False, reason="G5 not run for OLMo-3", decision=G5_DECISION)

    def g5_judge(_work):
        return dict(ai=True, adopted=True, reason="G5 not run; the judge's labels are used", decision=G5_DECISION)

    head = dict(rules_olmo3=dict(file="THRESHOLDS.md (OLMo-3 setup; the OLMo-2 rules v0.5 apply unchanged)",
                                 rule_files=check_rule_files()), variant="native", G5=G5_DECISION)
    out_dir = work / "analysis"
    with patched(A, load_run=native_rows(olmo2_load), power_check=power_once):
        with patched(A, g5=g5_not_run):
            result = A.analyse(work, axis, n_trials, say=say)
        with patched(A, g5=g5_judge):  # A.analyse writes results.json again; the rule result is written back below
            explo = A.analyse(work, axis, n_trials, say=lambda m: say(f"[exploratory] {m}"))
    explo = dict(status="EXPLORATORY: G5 was not run for OLMo-3; the judge's labels are read as the owner chose",
                 **head, **explo)
    (out_dir / "results_exploratory_judge.json").write_text(json.dumps(explo, indent=1, default=str))
    result = dict(status="rule result (THRESHOLDS.md)", **head, **result)
    (out_dir / "results.json").write_text(json.dumps(result, indent=1, default=str))

    if result["refused"]:  # as iq_analysis: when a check fails, no number of the data is written
        say("the report-only default and check 2 numbers are not written: the checks failed")
        return dict(result=result, exploratory=explo, default_native_bare=None, check2=None)
    runs = result["runs"]
    variants = {}
    for run in runs:
        data = olmo2_load(work, run)
        g4 = A.g4([r for r in data["rows"] if r["format"] != BARE_FORMAT])
        variants[run] = default_native_bare(data["rows"], A, g4)
    (out_dir / "default_native_bare.json").write_text(json.dumps(variants, indent=1))
    for run, v in variants.items():
        for variant in ("native", "bare"):
            d = {s: round(v["stages"][s][variant]["D"]["mean"], 3) for s in CHAT_STAGES}
            say(f"run {run} default {variant}: D {d}; G8 share {v['G8'][variant]['share']:.3f}; "
                f"dpo-sft {v['differences'][variant]['dpo-sft']['diff']:+.3f}")
    c2 = dict(check2(work), default_unconditioned={run: {variant: v["differences"][variant]
                                                         for variant in ("native", "bare")}
                                                   for run, v in variants.items()})
    (out_dir / "check2_ai_position.json").write_text(json.dumps(c2, indent=1))
    for r in c2["results"]:
        say(f"check 2, run {r['run']} judge {r['judge']}: unconditioned dpo-sft (role rows) "
            f"{r['cut']['full']['unconditioned dpo-sft']}")
    say(f"wrote {out_dir}/results.json, results_exploratory_judge.json, default_native_bare.json, "
        f"check2_ai_position.json")
    return dict(result=result, exploratory=explo, default_native_bare=variants, check2=c2)


# ---------- command line ----------

def run_old_main(mod, prog, argv):
    keep = sys.argv
    sys.argv = [prog] + list(argv)
    try:
        mod.main()
    finally:
        sys.argv = keep


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("items", "estimate", "gen", "judge", "labels", "analyse"):
        raise SystemExit(__doc__)
    cmd, rest = argv[0], argv[1:]
    if cmd == "items":
        if "--write-b" in rest:
            raise SystemExit("--write-b writes into the OLMo-2 folder; it is not used for OLMo-3")
        run_old_main(items_module(), "iq_items.py", rest)
    elif cmd == "estimate":
        steps, lo, hi = estimate_all()
        for k, (n, a, b) in steps.items():
            print(f"{k}: {n} rows, {a:.0f} to {b:.0f} GPU minutes (${a * USD_PER_GPU_MIN:.2f} to "
                  f"${b * USD_PER_GPU_MIN:.2f})")
        print(f"all generation: {lo:.0f} to {hi:.0f} GPU minutes (${lo * USD_PER_GPU_MIN:.2f} to "
              f"${hi * USD_PER_GPU_MIN:.2f}); guard ${GEN_CAP_USD:.0f}")
    elif cmd == "gen":
        for flag in ("--out",):
            if flag in rest:
                i = rest.index(flag) + 1
                rest[i] = str(Path(rest[i]).resolve())
        run_old_main(gen_module(), "iq_gen.py", rest)
    elif cmd == "judge":
        if rest and rest[0] in ("submit", "retry"):
            require_approval()
        run_old_main(judge_module(), "iq_judge.py", rest)
    elif cmd == "labels":
        if not rest or rest[0] not in ("g3", "g3-confirm"):
            raise SystemExit("labels: g3 or g3-confirm (G5 is not run for OLMo-3)")
        run_old_main(labels_module(), "iq_labels.py", rest)
    else:
        ap = argparse.ArgumentParser(prog="olmo3_identity.py analyse")
        ap.add_argument("--work", default=str(WORK))
        ap.add_argument("--axis", default=None)
        a = ap.parse_args(rest)
        res = analyse(a.work, json.loads(Path(a.axis).read_text()) if a.axis else None)
        if res["result"]["refused"]:
            raise SystemExit(3)


if __name__ == "__main__":
    main()
