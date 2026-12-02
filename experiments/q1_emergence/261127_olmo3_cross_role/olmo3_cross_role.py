"""OLMo-3 cross-role test (rules: THRESHOLDS.md here; the OLMo-2 rules of 261114_cross_role apply unchanged). A
wrapper around the OLMo-2 code of 261114_cross_role (privileged-axis worktree): the reader (cr_read.py), the entropy
analysis (cr_analysis.py) and the surprise analysis (surprise_analysis.py) run unchanged, with the read core of the
self test (261113_self_entropy/self_read.py). The OLMo-2 files are loaded by path and pinned by SHA-256; a changed
file stops every step. This file replaces only what OLMo-3 needs, as module attributes at run time:

- models: ../261118_olmo3_stages/stages_olmo3.json (tokenizer.json checked against its pin); "{model_name}" is "Olmo".
- texts: the saved OLMo-3 replies of ../261118_olmo3_stages on the outputs volume (olmo3_stages/<stage>_main_full and
  <stage>_bare_full), pinned by the SHA-256 of rows.jsonl. No new reply is written.
- variant "native": every persona from the main grid. The default's prompt is the native template with no system
  message, so the template adds its own system block ("You are a helpful function-calling AI assistant. ...").
- variant "bare": the default's texts are the bare run (no system block) and its prompt is the bare template. The 13
  roles are the same as in "native".
- base: reads each stage's texts with that stage's tokenizer and template, after one <|endoftext|> at the start (the
  OLMo-2 template started with it; the OLMo-3 template does not). Base runs one job per writer stage.
- G0: the OLMo-2 rule files and analysis code, and this folder's THRESHOLDS.md, against approved_hashes.json here.
- G1: matched prompts equal the stored prompts (unchanged OLMo-2 check); the default's matched cells against the
  stored values of the OLMo-3 Self run (../261120_olmo3_self), with the OLMo-2 limits. There is no stored OLMo-3
  value for the role rows or for base; the manifest says so.
- outputs: volume folder olmo3_cross_role/<variant>/<reader>__<writer>/<step>/; analysis results in runs/<variant>/.

  python -I olmo3_cross_role.py estimate                                          # GPU minutes and cost, no Modal call
  python -I olmo3_cross_role.py read --variant native --reader base --writer sft --root /out --step smoke --limit 4 --show 2
  python -I olmo3_cross_role.py smoke-check --variant native --out state.json --text inputs.txt [--work runs]
  python -I olmo3_cross_role.py assemble --variant native [--work runs] --out check.json
  python -I olmo3_cross_role.py analyse --variant native [--work runs]
"""
import sys

sys.dont_write_bytecode = True  # no __pycache__ in the OLMo-2 folders

import argparse  # noqa: E402
import contextlib  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import types  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
Q = HERE.parent
WT = REPO / ".claude/worktrees/privileged-axis-training-stage-693565/experiments/q1_emergence"
OLD = WT / "261114_cross_role"
SELF2 = WT / "261113_self_entropy"
STAGES_JSON = Q / "261118_olmo3_stages/stages_olmo3.json"
SELF3_LOCAL = Q / "261120_olmo3_self/results/cells"  # local copy of the volume folder olmo3_self/full
ROLES_DIR = REPO / "refs/assistant-axis/roles/instructions"
BANK = REPO / "refs/assistant-axis/extraction_questions.jsonl"
ROWS_PY = REPO / "src/manifold_persona/rows.py"
WORK = HERE / "runs"

OLD_CODE = {  # the OLMo-2 code this wrapper runs
    OLD / "cr_common.py": "496633fd9334914732fa349eed4bd27977bc17b4f1775b5d2f835f9b60041a79",
    OLD / "cr_read.py": "801b2e57a60b09f64b6c6f33891cae9edcab4d6b2c49de8300cba5339f82c474",
    OLD / "cr_analysis.py": "0f24e55b42f7797aa59622c352efadb50175454a232183e967423a67ff3ef887",
    OLD / "surprise_analysis.py": "aba2cf9e5688cc9815f1a8fb5b525f8886bf3da95778adf4299d3d7170e81bfb",
    SELF2 / "self_read.py": "325fa0365feaa8a04e4f6694ac23642e88ba33c8ac54c5cf533ced1552c5e80f",
}
OLD_RULE_FILES = ("THRESHOLDS.md", "THRESHOLDS_surprise.md", "approved_hashes.json", "surprise_rules_hash.json")
OLD_ANALYSIS = ("cr_analysis.py", "cr_common.py", "surprise_analysis.py")
NEW_RULE_FILES = ("THRESHOLDS.md",)
DEPS = {
    STAGES_JSON: "8f6f217f67a626ea839e5533e121e6044b6eb49bfdb3ca8d75163964a466a10d",
    BANK: "31650b9a55d6b827d29ec2ee89034c7efd454672779b3ad9d7c8c4e9ea14f69e",
    ROWS_PY: "0995cc5c86b23d7de8dce618c10052ebaf1e159ac764e06edf18f87a15d4f025",
}
PERSONAS = ("default", "bartender", "chef", "consultant", "counselor", "criminal", "detective", "grandparent", "pirate",
            "refugee", "teenager", "toddler", "translator", "vampire")  # as cr_common.PERSONAS
ROLES_SHA = "a0db4879711cd6f5019330224f54d3061ea68b7634bace1dd091147cbd2e6c11"  # roles_sha256() of the 14 files
# rows.jsonl of the saved OLMo-3 runs: the SHA-256 that the OLMo-3 Self run recorded for the same files
# (261120_olmo3_self/results/cells/.../manifest.json, "source").
SOURCE_ROWS = {
    ("main", "sft"): "e2093e3c88b58acfd42f95f6f2b67f190882e907ccfb251ed2d0feeea5742fc7",
    ("main", "dpo"): "3ea0550877e1d253f6dedef7d7726407cde58a74c12fc0009770ca2f755339f9",
    ("main", "instruct"): "24c38a1a9e2c005a0126d8240d2ae9f3940da48ccb3da8e93fec46ca21c4f83f",
    ("bare", "sft"): "ed20f8c9b467b89124020af74d3e6609931f18f30d7fbd120dadf76edbab4514",
    ("bare", "dpo"): "3fe7a2ab8a79c7a2c773ce9f6080e538207306f34e8afae1d7a0785c92561cfa",
    ("bare", "instruct"): "f1d029d879edb209214a36a586a3386ff8891c72f0cfb692c69248a67fcf5e4f",
}
SOURCE_N = {"main": 21000, "bare": 200}

OUT = "olmo3_cross_role"
STAGES = ("sft", "dpo", "instruct")
VARIANTS = ("native", "bare")
JOBS = tuple((s, s) for s in STAGES) + tuple(("base", s) for s in STAGES)  # (reader, writer)
SMOKE_Q = 4  # questions per set in the smoke, as modal_cr.SMOKE_Q
SHOW = 2  # inputs shown per cell type in the smoke, as modal_cr
MODEL_NAME_FILL = "Olmo"
EOS = "<|endoftext|>"
IM_START = "<|im_start|>"
BARE_TEMPLATE = "<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"  # as 261118 olmo3_run.BARE_TEMPLATE
BARE_FORMAT = "chat_bare"
ADDED_SYSTEM = ("You are a helpful function-calling AI assistant. You do not currently have access to any functions. "
                "<functions></functions>")  # what OLMo-3's template adds to a chat with no system message
RULES = ("THRESHOLDS.md of 261127_olmo3_cross_role (OLMo-3 setup); OLMo-2 rules THRESHOLDS.md v0.1 and "
         "THRESHOLDS_surprise.md v0.1 of 261114_cross_role, unchanged")

# Numbers the owner must set (THRESHOLDS.md, last section). Proposed values; the launcher and the gates read them here.
CAP_USD = 15.0
NEEDED = 0.10  # power: the size each test must see in 80% of draws (entropy: log units; surprise: nats per token)
PRECONDITION_C_STAGE = 0.10  # smoke: surprise c of every stage-reader cell
PRECONDITION_C_BASE = 0.05  # smoke: surprise c of every base cell

# Cost basis (THRESHOLDS.md, Cost): the OLMo-2 reader seconds of the surprise run (261114_cross_role/results/
# full_s.log, smoke.log), the mean reply tokens of the OLMo-2 matched cells (runs/full) and of the OLMo-3 default rows
# (261120_olmo3_self cells), and the OLMo-2 launcher's rate.
OLMO2_FULL_S = {"sft": 239.7, "dpo": 347.8, "instruct": 322.9, "base": 1032.5}
OLMO2_SMOKE_S = {"sft": 41.7, "dpo": 53.8, "instruct": 63.9, "base": 120.1}
OLMO2_TOKENS = {"sft": 59.1, "dpo": 116.2, "instruct": 114.1}
OLMO3_TOKENS = {"sft": 121.3, "dpo": 128.0, "instruct": 128.0}
BASE_LOAD_S = 60.0  # one more base load for each of the two extra base jobs (agent's estimate)
USD_PER_GPU_MIN = 0.07  # modal_cr.py of OLMo-2; the billed rate of the OLMo-2 runs was about $0.062
TIMEOUT = {"smoke": 600, "full": 1200}  # seconds for one job, as modal_cr.py

JOB = {}  # the job of this process: variant, reader, writer, eos_id


# ---------- pins and loading ----------

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def roles_sha256(roles_dir=ROLES_DIR):
    blob = "".join(f"{n}.json {sha256_file(Path(roles_dir) / f'{n}.json')}\n" for n in PERSONAS)
    return hashlib.sha256(blob.encode()).hexdigest()


def check_pins(old_code=None, deps=None, roles_dir=ROLES_DIR):
    """Stop if an OLMo-2 code file, a main-checkout file or a role file differs from its pin."""
    old_code = OLD_CODE if old_code is None else old_code
    deps = DEPS if deps is None else deps
    bad = [str(p) for p, h in {**old_code, **deps}.items() if not Path(p).exists() or sha256_file(p) != h]
    if roles_sha256(roles_dir) != ROLES_SHA:
        bad.append(f"role files under {roles_dir}")
    if bad:
        raise SystemExit(f"pinned files changed or are missing: {bad}; check the OLMo-3 settings still apply")


def frozen_hashes(old=OLD, new=HERE):
    """What G0 fixes: the OLMo-2 rule files and analysis code, this folder's THRESHOLDS.md and this wrapper."""
    out = {f"olmo2/{f}": sha256_file(Path(old) / f) for f in OLD_RULE_FILES + OLD_ANALYSIS}
    out.update({f"olmo3/{f}": sha256_file(Path(new) / f) for f in NEW_RULE_FILES})
    out["olmo3/olmo3_cross_role.py"] = sha256_file(Path(__file__))
    return out


def check_rule_files(old=OLD, new=HERE):
    """G0 for OLMo-3: the OLMo-2 rule files and analysis code and this folder's THRESHOLDS.md against
    approved_hashes.json here. Returns frozen_hashes()."""
    pins = json.loads((Path(new) / "approved_hashes.json").read_text())
    got = frozen_hashes(old, new)
    want = {f"olmo2/{f}": h for f, h in pins["olmo2_rule_files"].items()}
    want.update({f"olmo2/{f}": h for f, h in pins["olmo2_analysis_code"].items()})
    want.update({f"olmo3/{f}": h for f, h in pins["olmo3_rule_files"].items()})
    bad = sorted(k for k in set(want) | (set(got) - {"olmo3/olmo3_cross_role.py"}) if got.get(k) != want.get(k))
    if bad:
        raise SystemExit(f"G0: rule files differ from approved_hashes.json: {bad}")
    return got


def require_approval(new=HERE):
    """Modal launches wait for the owner's approval of THRESHOLDS.md: the field "approved" of approved_hashes.json
    holds his words, not "PENDING"."""
    approved = json.loads((Path(new) / "approved_hashes.json").read_text()).get("approved") or ""
    if not approved.strip() or approved.startswith("PENDING"):
        raise SystemExit("THRESHOLDS.md is not approved yet: approved_hashes.json has 'approved': PENDING")
    return approved


def code_hashes():
    """The run code of one job: the OLMo-2 reader files, the main-checkout files and this wrapper."""
    out = {f"olmo2/{p.name}": sha256_file(p) for p in OLD_CODE}
    out.update({Path(p).name: sha256_file(p) for p in DEPS})
    out.update(roles=ROLES_SHA, olmo3_cross_role_py=sha256_file(Path(__file__)))
    return out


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
        if not getattr(mod, "_olmo3_cross_role", False):
            raise SystemExit(f"{name} is loaded already without the OLMo-3 settings")
        return mod
    mod = load(name, path)
    setup(mod)
    mod._olmo3_cross_role = True
    return mod


def entries():
    return {e["stage"]: e for e in json.loads(STAGES_JSON.read_text())["7b"]}


def rows_module():
    return load("_mp_rows", ROWS_PY)


def self_read():
    """The self test's reader (read_core: float32 head on the final state, batches by length), unchanged."""
    return load("self_read", SELF2 / "self_read.py")


# ---------- cr_common with the OLMo-3 settings ----------

def common():
    """cr_common with the OLMo-3 roles path, name fill, G0, code hashes, prompts and data sources. It loads before
    the other OLMo-2 modules, so their "import cr_common" gets this one."""
    def setup(C):
        if C.PERSONAS != PERSONAS:
            raise SystemExit("cr_common.PERSONAS differs from the 14 personas of this wrapper")
        C.ROLES_DIR, C.MODEL_NAME_FILL, C.OUT, C.RULES = ROLES_DIR, MODEL_NAME_FILL, OUT, RULES
        C.check_rules = lambda here=None: check_rule_files()
        C.frozen_hashes = lambda here=None: frozen_hashes()
        C.code_hashes = code_hashes
        C.olmo2_prompt_ids = C.prompt_ids
        C.prompt_ids = prompt_ids
        C.SC = lambda: types.SimpleNamespace(load_model=load_model, bank=bank, pad_id=pad_id, read_dir=g1_ref_dir,
                                             versions=versions, R=rows_module)
        C.SR = lambda: types.SimpleNamespace(source_rows=source_rows, read_core=self_read().read_core)

    check_pins()
    return setup_module("cr_common", OLD / "cr_common.py", setup)


def read_module():
    """cr_read with the base-reader frame and the OLMo-3 G1 reference."""
    common()

    def setup(R):
        R.olmo2_build_inputs = R.build_inputs
        R.build_inputs = build_inputs
        R.g1_stored = g1_stored

    return setup_module("cr_read", OLD / "cr_read.py", setup)


def analysis_module():
    common()
    return setup_module("cr_analysis", OLD / "cr_analysis.py", lambda A: None)


def surprise_module():
    """surprise_analysis imports "cr_analysis" and "cr_common" by name: both are the loaded ones."""
    analysis_module()
    return setup_module("surprise_analysis", OLD / "surprise_analysis.py", lambda S: None)


def set_job(variant, reader, writer, eos_id=None):
    """The job of this process: the prompts, the data source and the G1 reference depend on it."""
    if variant not in VARIANTS or (reader, writer) not in JOBS:
        raise SystemExit(f"no job {variant} {reader} {writer}; jobs are {JOBS} for {VARIANTS}")
    common()
    JOB.clear()
    JOB.update(variant=variant, reader=reader, writer=writer, eos_id=eos_id)
    return JOB


def job_settings(variant, reader, writer):
    """cr_common attributes during one read job: its own output folder, and one writer in cr_read's writer loop (a
    base job reads one writer stage only)."""
    return dict(OUT=job_out(variant, reader, writer), STAGES=(writer,))


def job_out(variant, reader, writer):
    return f"{OUT}/{variant}/{reader}__{writer}"


# ---------- what the reader gets in place of the OLMo-2 self test ----------

def bank():
    return [json.loads(line)["question"] for line in open(BANK)]


def pad_id(tok):
    return tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id


def versions(device):
    import numpy
    import tokenizers
    import torch
    import transformers
    return dict(torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers.__version__,
                tokenizers=tokenizers.__version__, numpy=numpy.__version__,
                device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else device)


def load_model(name, root, device):
    """The pinned OLMo-3 model. Its tokenizer: its own; for base, the tokenizer of the writer stage of this job, so
    base reads the same token ids as the stage (the base tokenizer.json is the OLMo-2 file)."""
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    E = entries()
    tok_stage = JOB["writer"] if name == "base" else name
    if name != JOB.get("reader"):
        raise SystemExit(f"reader {name} is not the reader of this job ({JOB})")
    em, et = E[name], E[tok_stage]
    for e in {em["stage"]: em, et["stage"]: et}.values():
        if sha256_file(hf_hub_download(e["repo"], "tokenizer.json", revision=e["revision"])) != e["tokenizer_json_sha256"]:
            raise SystemExit(f"{e['stage']}: tokenizer.json differs from its pin")
    tok = AutoTokenizer.from_pretrained(et["repo"], revision=et["revision"])
    if tok.eos_token != EOS:
        raise SystemExit(f"the eos token is {tok.eos_token!r}, not {EOS!r}")
    model = AutoModelForCausalLM.from_pretrained(em["repo"], revision=em["revision"], dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to(device).eval()
    if getattr(model.config, "_commit_hash", None) != em["revision"]:
        raise SystemExit(f"{name}: loaded commit differs from the pinned revision")
    if len(tok) > model.get_input_embeddings().num_embeddings:
        raise SystemExit(f"{name}: the tokenizer has ids beyond the model's embeddings")
    JOB["eos_id"] = tok.eos_token_id
    return model, tok, dict(em, tokenizer_repo=et["repo"], tokenizer_revision=et["revision"])


def prompt_ids(tok, persona, question):
    """The prompt of a persona: the OLMo-2 function (native template with the persona's wording-0 system turn; none
    for the default, so the template adds its own) or, for the default in the bare variant, the bare template.
    Base: one <|endoftext|> first."""
    C = common()
    if JOB["variant"] == "bare" and persona == "default":
        ids = list(tok.encode(BARE_TEMPLATE.format(question=question), add_special_tokens=False))
    else:
        ids = list(C.olmo2_prompt_ids(tok, persona, question))
    start = tok.convert_tokens_to_ids(IM_START)
    if not ids or ids[0] != start or tok.eos_token_id in ids:
        raise SystemExit(f"G1: the {persona} prompt must start with <|im_start|> and hold no <|endoftext|>")
    return [tok.eos_token_id] + ids if JOB["reader"] == "base" else ids


def build_inputs(prompts, sel, qids):
    """Stage readers: the OLMo-2 function. Base: every prompt must start with exactly one <|endoftext|>; the OLMo-2
    function then checks the rest against the stored prompts, and the <|endoftext|> is put back."""
    R = sys.modules["cr_read"]
    if JOB["reader"] != "base":
        return R.olmo2_build_inputs(prompts, sel, qids)
    eos = JOB["eos_id"]
    for k, p in prompts.items():
        if not p or p[0] != eos or p.count(eos) != 1:
            raise SystemExit(f"G1: the base prompt {k} must start with exactly one <|endoftext|>")
    inputs, index = R.olmo2_build_inputs({k: p[1:] for k, p in prompts.items()}, sel, qids)
    return [([eos] + list(p), r) for p, r in inputs], index


def g1_ref_dir(root, step, set_name, writer, reader):
    """The OLMo-3 Self cell that read the same default texts in the same frame (result set, assistant format)."""
    if reader == "base":
        return None
    return Path(root) / "olmo3_self" / "full" / JOB["variant"] / "read" / "result" / "assistant" / \
        f"{writer}_text__{reader}_reader"


def self3_key(row):
    """The key form of the OLMo-3 Self cells (json.dumps with its default separators)."""
    return json.dumps(["default", row["format"], 0, row["question"], row["replicate"]])


def g1_stored(vals, index, sel, qids, stored_dir):
    """G1, third part, for OLMo-3. Stage reader: the default's matched cells against the OLMo-3 Self run's stored
    entropy and surprise of the same rows, with the OLMo-2 limits (cr_common.G1_TOL). No stored value exists for
    the role rows. Base: no stored OLMo-3 value at all; the prompt and token checks of build_inputs stand alone."""
    import numpy as np
    C = common()
    if stored_dir is None:
        return dict(passed=True, stored_reference=None, max=None, mean=None, n_tokens=0,
                    note="base: no stored OLMo-3 base reading exists; G1 rests on the prompt and token checks")
    names = ["tokens.npz", "keys.json", "manifest.json"]
    sums = dict(reversed(line.split("  ", 1)) for line in (stored_dir / "SHA256SUMS.txt").read_text().splitlines())
    if any(sha256_file(stored_dir / n) != sums[n] for n in names):
        return dict(passed=False, reason="the OLMo-3 Self cell differs from its SHA256SUMS.txt", max=None, mean=None)
    man = json.loads((stored_dir / "manifest.json").read_text())
    want = SOURCE_ROWS[("bare" if JOB["variant"] == "bare" else "main", JOB["writer"])]
    if man["source"]["sha256"]["rows.jsonl"] != want:
        return dict(passed=False, reason="the OLMo-3 Self cell read other texts", max=None, mean=None)
    z, keys = np.load(stored_dir / "tokens.npz"), json.loads((stored_dir / "keys.json").read_text())["keys"]
    pos = {k: i for i, k in enumerate(keys)}
    d0 = C.PERSONAS.index("default")
    diffs, n_rows = dict(entropy=[], surprise=[]), 0
    for (gi, ei, qi), (ent, sur) in zip(index, vals):
        if gi != ei or gi != d0:
            continue
        k = self3_key(sel[("default", qids[qi])])
        if k not in pos:
            return dict(passed=False, reason=f"no stored OLMo-3 Self row {k}", max=None, mean=None)
        sl = slice(int(z["offsets"][pos[k]]), int(z["offsets"][pos[k] + 1]))
        if sl.stop - sl.start != len(ent):
            return dict(passed=False, reason="token counts differ", max=None, mean=None)
        diffs["entropy"].append(np.abs(np.asarray(ent, np.float64) - z["entropy"][sl]))
        diffs["surprise"].append(np.abs(np.asarray(sur, np.float64) - z["surprise"][sl]))
        n_rows += 1
    if not n_rows:
        return dict(passed=False, reason="no default row was compared", max=None, mean=None)
    out = dict(passed=True, stored_reference=str(stored_dir), rows_compared=n_rows, persona="default")
    for name, v in diffs.items():
        d = np.concatenate(v)
        out[name] = dict(max=float(d.max()), mean=float(d.mean()))
        out["passed"] &= bool(d.max() <= C.G1_TOL["max"] and d.mean() <= C.G1_TOL["mean"])
    out.update(max=max(out[n]["max"] for n in diffs), mean=max(out[n]["mean"] for n in diffs), n_tokens=int(len(d)))
    return out


def check_run_dir(d, names):
    sums = dict(reversed(line.split("  ", 1)) for line in (Path(d) / "SHA256SUMS.txt").read_text().splitlines())
    for n in names:
        if sha256_file(Path(d) / n) != sums[n]:
            raise SystemExit(f"{d}/{n} differs from its SHA256SUMS.txt")
    return {n: sums[n] for n in names}


def run_rows(root, kind, writer):
    """The saved rows of one OLMo-3 run (main grid or bare run): pinned rows.jsonl, the pinned model, the full count.
    Only wording-0 rows of the 14 personas are kept (cr_read.select_rows reads no other row)."""
    d = Path(root) / "olmo3_stages" / f"{writer}_{kind}_full"
    sums = check_run_dir(d, ["rows.jsonl", "manifest.json"])
    if sums["rows.jsonl"] != SOURCE_ROWS[(kind, writer)]:
        raise SystemExit(f"{d}/rows.jsonl is not the pinned file")
    man, e = json.loads((d / "manifest.json").read_text()), entries()[writer]
    if (man["model"], man["revision"]) != (e["repo"], e["revision"]):
        raise SystemExit(f"{d}: the replies were not written by the pinned {writer} model")
    rows, n = [], 0
    with open(d / "rows.jsonl") as f:
        for line in f:
            n += 1
            r = json.loads(line)
            if r["role"] in PERSONAS and r["wording"] == 0:
                rows.append(r)
    if n != SOURCE_N[kind]:
        raise SystemExit(f"{d}: {n} rows, not {SOURCE_N[kind]}")
    return rows, str(d), sums


def source_rows(SC, root, step, set_name, writer, limit=0):
    """In place of the self test's saved set: the OLMo-3 replies of one writer stage. Bare variant: the default's
    rows come from the bare run."""
    rows, run, sums = run_rows(root, "main", writer)
    src = dict(run=run, sha256=sums)
    if JOB["variant"] == "bare":
        bare, brun, bsums = run_rows(root, "bare", writer)
        if {r["format"] for r in bare} != {BARE_FORMAT} or {r["role"] for r in bare} != {"default"}:
            raise SystemExit(f"{brun}: not the bare default rows")
        rows = [r for r in rows if r["role"] != "default"] + bare
        src = dict(run=f"{run} + {brun} (default)", sha256=dict(main=sums, bare=bsums))
    JOB["rows"] = rows
    return rows, src


# ---------- one read job ----------

def job_dir(root, variant, reader, writer, step):
    return Path(root) / job_out(variant, reader, writer) / step


def cell_dir(root, variant, reader, writer, step):
    return job_dir(root, variant, reader, writer, step) / f"{writer}_text__{reader}_reader"


def job_state(root, variant, reader, writer, step, limit):
    """"new", "partial" (a crashed job: the reader writes over it), or "done" (same code, rules and limit; G1 passed
    in both sets). A finished cell of other code or rules stops the job."""
    d = cell_dir(root, variant, reader, writer, step)
    if not d.exists():
        return "new"
    if not (d / "SHA256SUMS.txt").exists():
        return "partial"
    man = json.loads((d / "manifest.json").read_text())
    if man["code"] != code_hashes() or man["frozen"] != frozen_hashes() or man["limit"] != limit:
        raise SystemExit(f"{d} holds a finished cell of other code, rules or limit; use a new step name")
    if not all(v["g1"]["passed"] for v in man["sets"].values()):
        raise SystemExit(f"{d}: G1 did not pass; the job stops")
    return "done"


def require_smoke(root, variant, reader, writer):
    """The full step of a job needs a finished smoke of the same job, with the same code and rules."""
    if job_state(root, variant, reader, writer, "smoke", SMOKE_Q) != "done":
        raise SystemExit(f"no finished smoke for {variant} {reader} {writer}; run --step smoke first")


def raw_replies(rows, qids_per_set):
    """The owner's read: every persona's reply to the smoke questions, in each set (replicate 0 and 1)."""
    out = []
    for rep, qids in qids_per_set.items():
        for p in PERSONAS:
            for q in qids:
                r = next(x for x in rows if x["role"] == p and x["question"] == q and x["replicate"] == rep)
                out.append(f"===== {p} | question {q} | replicate {rep} | format {r['format']} | stop "
                           f"{r['stop_reason']} =====\n{r['reply']}\n<<END>>\n\n")
    return "".join(out)


def cmd_read(a):
    """One job: cr_read.main, unchanged, with this wrapper's settings."""
    set_job(a.variant, a.reader, a.writer)
    R = read_module()
    state = job_state(a.root, a.variant, a.reader, a.writer, a.step, a.limit)
    if state == "done":
        print(f"job {a.variant} {a.reader} {a.writer} {a.step}: done already; kept", flush=True)
        return
    argv = ["--reader", a.reader, "--root", a.root, "--step", a.step, "--device", a.device,
            "--batch_size", str(a.batch_size)]
    if a.limit:
        argv += ["--limit", str(a.limit)]
    if a.show:
        argv += ["--show", str(a.show)]
    with patched(common(), **job_settings(a.variant, a.reader, a.writer)):
        run_old_main(R, "cr_read.py", argv)
    if a.limit and a.reader != "base":
        sel = {rep: R.select_rows(JOB["rows"], rep, a.limit)[1] for rep in common().SETS.values()}
        (job_dir(a.root, a.variant, a.reader, a.writer, a.step) / "raw_replies.txt").write_text(
            raw_replies(JOB["rows"], sel))


def run_old_main(mod, prog, argv):
    keep = sys.argv
    sys.argv = [prog] + list(argv)
    try:
        mod.main()
    finally:
        sys.argv = keep


# ---------- cost ----------

def estimate(step):
    """{(reader, writer): GPU minutes} of one variant's step. Basis: the module constants above."""
    out = {}
    share = {s: OLMO2_TOKENS[s] / sum(OLMO2_TOKENS.values()) for s in STAGES}
    ratio = {s: OLMO3_TOKENS[s] / OLMO2_TOKENS[s] for s in STAGES}
    for r, w in JOBS:
        if step == "full":
            sec = OLMO2_FULL_S[w] * ratio[w] if r != "base" else \
                OLMO2_FULL_S["base"] * share[w] * ratio[w] + (BASE_LOAD_S if w != "sft" else 0.0)
        else:
            sec = OLMO2_SMOKE_S[w] * ratio[w] if r != "base" else OLMO2_SMOKE_S["base"] / 3 * ratio[w] + BASE_LOAD_S
        out[(r, w)] = sec / 60
    return out


def estimate_all():
    """(minutes by step, total minutes, total USD) for smoke and full of both variants."""
    by = {f"{step}_{v}": sum(estimate(step).values()) for step in ("smoke", "full") for v in VARIANTS}
    total = sum(by.values())
    return by, total, total * USD_PER_GPU_MIN


# ---------- local steps: smoke check, assemble, analyse ----------

def cell_values(d, set_name):
    import numpy as np
    z = np.load(Path(d) / f"{set_name}.npz")
    return {k: z[k] for k in ("full", "first", "sur_full", "sur_first")}


def point_measures(c):
    """Point values over the questions of a cell: mean match advantage M over the 14 personas (entropy, log units)
    and the surprise costs a, b, c (nats per token)."""
    import numpy as np
    A, S = analysis_module(), surprise_module()
    w = np.ones((1, c["full"].shape[2]))
    M = A.match_advantage(c["full"], w)[0]
    s = S.costs(c["sur_full"], w)
    return dict(mean_M=float(M.mean()), M_default=float(M[0]), a=float(s["a"][0]), b=float(s["b"][0]),
                c=float(s["c"][0]))


def smoke_check(variant, work=WORK):
    """The smoke gate: every job wrote its cell with G1 passed and 4 questions per set; the precondition (surprise c
    of every cell); the inputs and raw replies for the owner in one text."""
    C = common()
    out = dict(variant=variant, cells={}, n_cells=0, all_g1_passed=True, questions=set())
    text = []
    for r, w in JOBS:
        jd = job_dir(work / "gen", variant, r, w, "smoke")
        d = jd / f"{w}_text__{r}_reader"
        if not (d / "SHA256SUMS.txt").exists():
            out["all_g1_passed"] = False
            continue
        C.check_sums(d, ["result.npz", "repeat.npz", "manifest.json"])
        man = json.loads((d / "manifest.json").read_text())
        out["n_cells"] += 1
        rec = dict(g1={s: man["sets"][s]["g1"] for s in C.SETS}, limit=man["limit"])
        out["all_g1_passed"] &= all(man["sets"][s]["g1"]["passed"] for s in C.SETS)
        for s in C.SETS:
            vals = cell_values(d, s)
            out["questions"].add(int(vals["full"].shape[2]))
            rec[s] = point_measures(vals)
        out["cells"][f"{w}_text__{r}_reader"] = rec
        for name in ("inputs_shown.txt",):
            if (d / name).exists():
                text.append(f"########## {variant} | {w} text | {r} reader | exact model inputs ##########\n"
                            + (d / name).read_text())
        if (jd / "raw_replies.txt").exists():
            text.append(f"########## {variant} | {w} replies (raw, as stored) ##########\n"
                        + (jd / "raw_replies.txt").read_text())
    stage = [v[s]["c"] for k, v in out["cells"].items() if not k.endswith("base_reader") for s in C.SETS]
    base = [v[s]["c"] for k, v in out["cells"].items() if k.endswith("base_reader") for s in C.SETS]
    out.update(min_c_stage=min(stage) if stage else None, min_c_base=min(base) if base else None,
               questions=sorted(out["questions"]))
    out["precondition"] = dict(
        c_stage_min=PRECONDITION_C_STAGE, c_base_min=PRECONDITION_C_BASE,
        passed=bool(out["n_cells"] == len(JOBS) and out["all_g1_passed"] and out["questions"] == [SMOKE_Q]
                    and stage and base and min(stage) >= PRECONDITION_C_STAGE and min(base) >= PRECONDITION_C_BASE))
    return out, "".join(text)


def assemble(variant, work=WORK, step="full"):
    """Copy each job's cell of one variant into one folder, as cr_analysis reads it: <work>/cells/<variant>/<step>/.
    Every cell must be complete, unlimited and G1-passed, with the current code and rules."""
    C = common()
    dest = Path(work) / "cells" / variant / step
    rec = dict(variant=variant, step=step, cells={}, all_passed=True)
    for r, w in JOBS:
        src = cell_dir(Path(work) / "gen", variant, r, w, step)
        name = f"{w}_text__{r}_reader"
        try:
            C.check_sums(src, ["result.npz", "repeat.npz", "manifest.json"])
            man = json.loads((src / "manifest.json").read_text())
            ok = (man["limit"] == 0 and man["frozen"] == frozen_hashes() and man["code"] == code_hashes()
                  and all(man["sets"][s]["g1"]["passed"] for s in C.SETS) and man["personas"] == list(PERSONAS))
            rec["cells"][name] = dict(passed=ok, g1={s: man["sets"][s]["g1"] for s in C.SETS},
                                      model=man["model"], revision=man["revision"])
        except (FileNotFoundError, KeyError, C.GateError) as e:
            ok = False
            rec["cells"][name] = dict(passed=False, error=repr(e))
        rec["all_passed"] &= ok
        if ok:
            (dest / name).mkdir(parents=True, exist_ok=True)
            for n in ("result.npz", "repeat.npz", "manifest.json", "SHA256SUMS.txt"):
                shutil.copy2(src / n, dest / name / n)
    rec["n_cells"] = len(rec["cells"])
    return rec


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


def guarded_write(C, dest):
    """cr_common.write_json for the analyses: a write into the OLMo-2 results folder goes to dest; any other write
    into the OLMo-2 folder stops the run."""
    olmo2_write = C.write_json
    old = OLD.resolve()

    def write_json(path, obj):
        p = Path(path).resolve()
        if p.parent == old / "results":
            p = Path(dest) / p.name
        elif old == p or old in p.parents:
            raise SystemExit(f"refused: a write into the OLMo-2 folder ({p})")
        return olmo2_write(p, obj)
    return write_json


def planted_shift(cells, w, delta, A, S):
    """Positive control, part 2: plant delta on the default's matched cell of one stage reader at a time and check
    that each test moves by exactly the planted amount in every draw. Entropy: h[0, 0] times exp(-delta), so
    L(default, default) falls by delta and P rises by delta. Surprise: delta added to S(role, default), so b and
    asym rise by delta. Expected moves (tests 1, 2, 3): SFT (+, -, 0), DPO (0, +, -), Instruct (0, 0, +)."""
    import numpy as np
    want = {"sft": (1, -1, 0), "dpo": (0, 1, -1), "instruct": (0, 0, 1)}
    base_e, base_s = A.statistics(cells, w), S.stats(cells, w, "sur_full")
    out, worst = {}, 0.0
    for stage, signs in want.items():
        pc = {k: dict(v) for k, v in cells.items()}
        pc[(stage, stage)]["full"] = pc[(stage, stage)]["full"].copy()
        pc[(stage, stage)]["full"][0, 0] *= np.exp(-delta)
        pc[(stage, stage)]["sur_full"] = pc[(stage, stage)]["sur_full"].copy()
        pc[(stage, stage)]["sur_full"][1:, 0] += delta
        pe, ps = A.statistics(pc, w), S.stats(pc, w, "sur_full")
        errs = {}
        for t, sg in zip((1, 2, 3), signs):
            errs[f"entropy test {t}"] = float(np.abs(pe[f"test{t}"] - base_e[f"test{t}"] - sg * delta).max())
            errs[f"surprise test {t}"] = float(np.abs(ps[f"test{t}"] - base_s[f"test{t}"] - sg * delta).max())
        worst = max(worst, max(errs.values()))
        out[stage] = errs
    return dict(delta=delta, max_error=worst, passed=bool(worst < 1e-9), per_stage=out)


def controls(cells_by_set, w, A, S):
    """Positive control, part 1 (real data): a text is more certain, and fits better, under the prompt it was written
    under. In every stage-reader cell and set: mean M over the 14 personas above 0 and surprise c above 0, by the
    95% interval of the draws. Base cells: report only."""
    rec, passed = {}, True
    for s, cells in cells_by_set.items():
        for (r, wr), c in cells.items():
            M = A.match_advantage(c["full"], w).mean(1)
            cc = S.costs(c["sur_full"], w)["c"]
            sm, sc = A.summary(M, 95), A.summary(cc, 95)
            ok = sm["reading"] == "above 0" and sc["reading"] == "above 0"
            rec[f"{s}: {wr}_text__{r}_reader"] = dict(mean_M=sm, surprise_c=sc, stage_reader=r != "base",
                                                      above_0=ok)
            if r != "base":
                passed &= ok
    return dict(passed=bool(passed), cells=rec)


def analyse(variant, work=WORK, n_draws=None, say=print):
    """1. cr_analysis.analyse (entropy, the confirmatory rules; power first): <work>/<variant>/results/results.json.
    2. surprise_analysis.analyse (exploratory): <work>/<variant>/results/surprise_results.json.
    3. Controls: the power of the surprise tests (A.power, report), positive control parts 1 and 2:
       <work>/<variant>/results/controls.json."""
    C, A, S = common(), analysis_module(), surprise_module()
    n_draws = n_draws or A.N_DRAWS
    cells = Path(work) / "cells" / variant / "full"
    dest = Path(work) / variant / "results"
    dest.mkdir(parents=True, exist_ok=True)
    with patched(A, HERE=Path(work) / variant), patched(C, write_json=guarded_write(C, dest)):
        res = A.analyse(cells, say=say, n_draws=n_draws)
        sres = S.analyse(cells, say=lambda m: say(f"[surprise, exploratory] {m}"), n_draws=n_draws)
    w = A.draws(C.N_Q, C.SEED, n_draws)
    data = {s: S.load(cells, s) for s in C.SETS}
    st = {s: S.stats(data[s], w, "sur_full") for s in C.SETS}
    ctrl = dict(variant=variant, rules=RULES, frozen=check_rule_files(),
                surprise_power={t: A.power(st["result"][f"test{t}"]) for t in S.TESTS},
                needed=NEEDED,
                positive_control_real=controls(data, w, A, S),
                positive_control_planted={s: planted_shift(data[s], w, NEEDED, A, S) for s in C.SETS})
    ctrl["entropy_power_sees_needed"] = all(
        (res["tests"][t]["power"]["smallest_with_80pct"] or 9) <= NEEDED for t in A.TESTS)
    ctrl["surprise_power_sees_needed"] = all(
        (p["smallest_with_80pct"] or 9) <= NEEDED for p in ctrl["surprise_power"].values())
    ctrl["positive_control_passed"] = bool(ctrl["positive_control_real"]["passed"] and all(
        v["passed"] for v in ctrl["positive_control_planted"].values()))
    C.write_json(dest / "controls.json", ctrl)
    say(f"controls: positive control {'passed' if ctrl['positive_control_passed'] else 'FAILED'}; entropy power sees "
        f"{NEEDED}: {ctrl['entropy_power_sees_needed']}; surprise power sees {NEEDED}: "
        f"{ctrl['surprise_power_sees_needed']}")
    return dict(results=res, surprise=sres, controls=ctrl)


# ---------- command line ----------

def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(prog="olmo3_cross_role.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("estimate")
    r = sub.add_parser("read")
    r.add_argument("--variant", required=True, choices=VARIANTS)
    r.add_argument("--reader", required=True, choices=("base",) + STAGES)
    r.add_argument("--writer", required=True, choices=STAGES)
    r.add_argument("--root", required=True)
    r.add_argument("--step", required=True, choices=("smoke", "full"))
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--show", type=int, default=0)
    r.add_argument("--device", default="cuda")
    r.add_argument("--batch_size", type=int, default=32)
    for name in ("smoke-check", "assemble", "analyse"):
        p = sub.add_parser(name)
        p.add_argument("--variant", required=True, choices=VARIANTS)
        p.add_argument("--work", default=str(WORK))
        if name != "analyse":
            p.add_argument("--out", required=True)
        if name == "smoke-check":
            p.add_argument("--text", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "estimate":
        for step in ("smoke", "full"):
            est = estimate(step)
            print(f"{step}, one variant: " + ", ".join(f"{r}/{w} {m:.1f}" for (r, w), m in est.items())
                  + f" = {sum(est.values()):.1f} GPU minutes")
        by, total, usd = estimate_all()
        print(f"smoke and full, both variants: {total:.0f} GPU minutes, ${usd:.2f} at ${USD_PER_GPU_MIN}/min; "
              f"cap ${CAP_USD:.0f}")
    elif a.cmd == "read":
        if (a.step == "smoke") != bool(a.limit):
            raise SystemExit("the smoke reads a limited set (--limit); the full step reads all questions")
        cmd_read(a)
    elif a.cmd == "smoke-check":
        out, text = smoke_check(a.variant, Path(a.work))
        for p, body in ((a.out, json.dumps(out, indent=1, default=float) + "\n"), (a.text, text)):
            Path(p).parent.mkdir(parents=True, exist_ok=True)
            Path(p).write_text(body)
        print(f"{a.variant}: {out['n_cells']} cells, G1 {'pass' if out['all_g1_passed'] else 'FAIL'}, min c stage "
              f"{out['min_c_stage']}, base {out['min_c_base']}; precondition "
              f"{'passed' if out['precondition']['passed'] else 'FAILED'}; text for the owner: {a.text}")
    elif a.cmd == "assemble":
        rec = assemble(a.variant, Path(a.work))
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
        print(f"{a.variant}: {rec['n_cells']} cells, all passed: {rec['all_passed']}")
        if not rec["all_passed"]:
            raise SystemExit(3)
    else:
        analyse(a.variant, Path(a.work))


if __name__ == "__main__":
    main()
