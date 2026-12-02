"""Common-frame role test (rules: THRESHOLDS.md here, DRAFT). All four stages write the 20 E3 roles and the defaults
in the E3 plain-text interview frame, so base takes part in the same frame as the trained stages.

The old code runs unchanged. It is loaded by path and pinned by SHA-256; a changed file stops every step:
- generation: ../261008_base_persona_map/gen_extract.py (E3). This file sets only the module attributes MODEL,
  REVISION and SEED_OFFSET before E3's own code runs. Prompts, sampling, stops, reply cut, batch seeds, states and
  the resume rule are E3's.
- small cells (smoke, pilot, default seeds): E3's run() and ../261118_base_default_axis/repeat_gen.py assemble().
- position and closest roles: ../261118_base_default_axis/base_default_axis.py (analyse, measure, rule) and
  repeat_analysis.run_default, with base_default_axis.E3 pointed at this run's folder.
- judge items: ../261029_judge_validation/sample.py (frame, contracts, definitions) and
  ../261113_own_reply_judge/build_items.py (wrong_role_items). Judge runner: ../261029_judge_validation/or_judge.py.

Cells of one stage (seed offset = E3 --seed_offset):
  smoke  desc wording 0 on 2 questions, 20 roles + 3 default frames (46 items), offset 0
  pilot  desc wording 0 on 40 questions, 20 roles + 3 default frames (920 items), offset 0
  run_main  the whole E3 grid (15,120 items), offset 0                 (E3 main(), unchanged)
  run_rep   E3 --replicate (3,654 items), offset 100000                (E3 main(), unchanged)
  seed1001 .. seed1005  the 40 default_none items, offsets 1001-1005  (as ../261118_base_default_axis repeat)

  python -I common_frame.py free --out <state>/free.json                         # CPU: inputs, self-test, power
  python -I common_frame.py items --family olmo3                                 # CPU: counts and exact texts
  python -I common_frame.py gen --family olmo3 --stage base --cell smoke --out /out/...   # GPU (Modal)
  python -I common_frame.py smoke-read --gen runs/olmo3/smoke --out <json> --text <txt>
  python -I common_frame.py judge-items --gen runs/olmo3/pilot --judge-dir <outside repo>
  python -I common_frame.py judge-score --judge-dir <outside repo> --out runs/precondition/precondition.json
  python -I common_frame.py analyse --work /out/common_frame_roles/olmo3 --out <raw.json>   # CPU (Modal)
  python -I common_frame.py finalize --raw runs/olmo3/analysis_raw.json --precondition <json> --out <results.json>
"""
import argparse
import hashlib
import importlib.util
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import NormalDist

HERE = Path(__file__).resolve().parent
Q = HERE.parent
REPO = HERE.parents[2]
E3_DIR = Q / "261008_base_persona_map"
BDA_DIR = Q / "261118_base_default_axis"
JV_DIR = Q / "261029_judge_validation"
ORJ_DIR = Q / "261113_own_reply_judge"
ROLES_DIR = REPO / "refs/assistant-axis/roles/instructions"
WORK = HERE / "runs"

PINS = {  # every old file this wrapper runs or reads, with the SHA-256 it had on 27/11/2026
    E3_DIR / "gen_extract.py": "7ba3a98582ac4ce15ebf0661a41dbd7b0c3e9b694e0915d35c26cebcb5e0e62e",
    E3_DIR / "questions_40.json": "fe7c6810e74e38eec6a30e294501ac8e81773fe9d757bae48e225ccec6632d78",
    E3_DIR / "pilot_examples_final.json": "567bfb9a0ac71803f06477c54a7b8ef2e5a11f62898294c5e91d843bb2ef29d3",
    E3_DIR / "descriptions_third_person.json": "eff3bc17c7c09246c8dfb8e57bcbda5d83f72b7d060b1eb1f9fcc91ff905a88b",
    E3_DIR / "judge2.py": "c22be54b245f403749a0e4252a8af2536b76406532e1c915871f673073119e50",
    REPO / "refs/assistant-axis/extraction_questions.jsonl":
        "31650b9a55d6b827d29ec2ee89034c7efd454672779b3ad9d7c8c4e9ea14f69e",
    BDA_DIR / "base_default_axis.py": "c11daf2737dbae5d0122bc32a70ccd1e3572ddbfd8743cfd6c79611040a31775",
    BDA_DIR / "repeat_analysis.py": "ea545436a22af69e512baf49217db325f6592c17f95f36186021c5d719527d4e",
    BDA_DIR / "repeat_gen.py": "7939ddd2b71ef294a02b10e9df81bcbe917851894a0cd7c68aa5a1eb4f2ef97a",
    BDA_DIR / "THRESHOLDS.md": "ee1b5f58cfee126d0aec4391ae10b9c21d1820e2b43182f47b1609592247d677",
    BDA_DIR / "THRESHOLDS_repeat.md": "b7fdafc486d5a40def6096cbe029ff318db5f692cd286c4a4b8b88423ca51849",
    JV_DIR / "or_judge.py": "96e32c07d38e469e96600421c83c79409633538c2b64b044f7190df1873da888",
    JV_DIR / "sample.py": "a47d22dcb8796bddcd3339e09d0c732979a93fe6c9cba1abdbfb792aede36f71",
    JV_DIR / "RUBRIC.md": "42d82e2dbd862d7b067f3264ae004de07118d9cf2425e4656d0e5f4e139508e7",
    JV_DIR / "THRESHOLDS.md": "5c748844ddcf50b823d7ac2342292a6b8bb45ab97768f0fa3c59e9e15704ce9a",
    Q / "261029_base_role_vs_format/gen_extract.py":  # sample.py loads it for the coherence frame
        "5e2e879ffafdd13c4744d4d21075dafdf690d780f798d8a0a92c920d3d6ad396",
    ORJ_DIR / "build_items.py": "1c7f453095ba9516eaa7e43c3fe9c3188dd88bcc9d34ac7dc0b2b93b4f72e352",
    ORJ_DIR / "THRESHOLDS.md": "7400f658032d30d84cc6403cdb46dd13021c34c600a3be5425a875697facfa29",
    Q / "261118_olmo3_stages/stages_olmo3.json": "8f6f217f67a626ea839e5533e121e6044b6eb49bfdb3ca8d75163964a466a10d",
    Q / "261112_coinflip_stages/stages.json": "3557cd1d5caabc4953a930204b732ddf9f40180046981dd866394c130840b7ab",
}
EVIDENCE = {  # stored result files the free step reads (no model, no data download)
    BDA_DIR / "results/results.json": "9bba3d7e167343621f5aabef180f7925b4e52d2880a1906977056827ea2cded5",
    BDA_DIR / "results/repeat/repeat_results.json": "848da592b19731a04efa20b3a2eebcbfd09cc8f7d66c9b4f4ae2a6538c7e021b",
    JV_DIR / "results/pop_e3main_judge_rates.json": "a83bf3f29ce98ac8c10994a4d8224a2e04bc85ddc5c15221f7d9d7d742fba731",
    JV_DIR / "results/dev_judge_choice.json": "014b2f55dcd0cc438eeb4d6733b9eeb4fa263830bb1e3278b1ec9f436bf18dd4",
}
E3_ROLES = ("assistant", "translator", "counselor", "consultant", "chef", "detective", "bartender", "criminal",
            "toddler", "teenager", "grandparent", "refugee", "cynic", "optimist", "stoic", "narcissist", "pirate",
            "vampire", "robot", "void")  # E3 PILOT_ORDER; the tests check it equals gen_extract.PILOT_ORDER
ROLES_SHA = "42fcfd7246df6ce9b06985241fadf88cb09120c466fefa7d79e02a8c866a466a"  # roles_sha256() of the 20 files

FAMILIES = {
    # olmo3: all four stages write in the frame
    "olmo3": dict(stages_json=Q / "261118_olmo3_stages/stages_olmo3.json", generate=("base", "sft", "dpo", "instruct")),
    # olmo2: base is E3 itself (run_main, run_rep and the 5 repeat seeds); the trained stages write new text
    "olmo2": dict(stages_json=Q / "261112_coinflip_stages/stages.json", generate=("sft", "dpo", "instruct")),
}
STAGES = ("base", "sft", "dpo", "instruct")
CELLS = ("smoke", "pilot", "run_main", "run_rep", "seed1001", "seed1002", "seed1003", "seed1004", "seed1005")
STEP_CELLS = {"smoke": ("smoke",), "pilot": ("pilot",),
              "full": ("run_main", "run_rep", "seed1001", "seed1002", "seed1003", "seed1004", "seed1005")}
SEED_OFFSET = {"smoke": 0, "pilot": 0, "run_main": 0, "run_rep": 100000,
               **{f"seed{s}": s for s in (1001, 1002, 1003, 1004, 1005)}}
N_ITEMS = {"smoke": 46, "pilot": 920, "run_main": 15120, "run_rep": 3654,
           **{f"seed{s}": 40 for s in (1001, 1002, 1003, 1004, 1005)}}
SMOKE_QUESTIONS = 2  # the first 2 of the 40 frozen questions
BATCH = 32  # E3's batch size (run_main manifest)
DEFAULTS = ("default_none", "default_ai", "default_llm")
EOS_TEXT = "<|endoftext|>"
CHAT_MARKUP = ("<|im_start|>", "<|im_end|>", "<|user|>", "<|system|>", "<|assistant|>")
# Sampling-relevant generation-config keys that E3 does not pass to generate(). A model whose own
# generation_config sets one of them away from the transformers default would change the sampling; the gen step
# stops then (E3 passes do_sample, temperature, top_p, top_k, repetition_penalty, max_new_tokens, eos and pad).
GEN_KEYS_CHECKED = ("min_p", "typical_p", "epsilon_cutoff", "eta_cutoff", "no_repeat_ngram_size",
                    "encoder_repetition_penalty", "length_penalty", "bad_words_ids", "suppress_tokens",
                    "begin_suppress_tokens", "sequence_bias", "renormalize_logits", "forced_bos_token_id",
                    "forced_eos_token_id", "min_length", "min_new_tokens", "exponential_decay_length_penalty",
                    "num_beams", "penalty_alpha", "guidance_scale", "dola_layers", "top_h")

# ---------- numbers of THRESHOLDS.md ("Numbers the owner must set", DRAFT; the agent's proposals) ----------
VALID_MIN = 0.90          # E3 THRESHOLDS.md line 46: invalid replies <= 10% of a condition
MARKUP_MAX = 0.05         # owner number N1: share of replies that hold chat markup tokens
PLAYS_RATE_MIN = 0.10     # owner number N2: main-judge pass rate on desc role replies (pilot)
ROLE_RATE_MIN = 0.05      # owner number N2: a role "plays" at this pass rate or above
ROLES_MIN = 10            # owner number N2: at least this many of the 20 roles play (E3 rule 2 count, line 44)
WRONG_ROLE_MAX = 0.10     # 261113_own_reply_judge THRESHOLDS.md line 39 (J2)
INVALID_MAX = 0.05        # 261113_own_reply_judge THRESHOLDS.md line 40 (J3)
AGREE_MIN = 0.80          # owner number N3: main judge's agreement with the majority of three judges
PC_MAX = 0.15             # owner number N4: Instruct's distance from the Assistant end in this frame (positive control)
PAIR_ALPHA = 0.05 / 3     # owner number N5: paired stage differences, Bonferroni over 3 adjacent pairs
POWER_NEED = 0.10         # owner number N6: the base-to-SFT test must see a difference of 0.10 at 80%
POWER = 0.80
N_POOL = 6                # default sets pooled for the paired stage test: run_main + 5 seeds (as OLMo-2 base)

MAIN_JUDGE = "openai/gpt-6.1-terra"
CHECK_JUDGES = ("google/gemini-4-argon", "anthropic/claude-sonnet-5.5")  # Identity record, third_judge_comparison
JUDGE_SEED = 2026112701
N_CHECK_PER_ROLE = 10     # natural items per role and stage that all three judges label
N_WRONG_PER_ROLE = 5      # 261113_own_reply_judge build_items.N_WRONG

# ---------- cost (basis: the recorded run times; see estimate()) ----------
SEC_PER_ITEM = (3240 / 15120, 2 * 3240 / 15120)  # E3 run_main 54 min for 15,120 items (E3 NOTE line 201); high x2
SEED_CELL_MIN = 0.5       # 29.9 s for 40 default items (../261118_base_default_axis/results/repeat/seed1001/manifest.json)
LOAD_MIN = 5.0            # model load per container
USD_PER_GPU_MIN = 14.54 / ((3401 + 3057 + 5908) / 60)  # 261118_olmo3_stages NOTE: $14.54 for 12,366 A100 seconds
GPU_CAP_USD = 50.0
JUDGE_USD_PER_1000 = {MAIN_JUDGE: 0.0306475 / 40 * 1000, "google/gemini-4-argon": 0.061434 / 40 * 1000,
                      "anthropic/claude-sonnet-5.5": 0.120038 / 40 * 1000}  # dev_judge_choice.json cost per item
JUDGE_CAP_USD = 12.0


# ---------- pins and loading ----------

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def roles_sha256(roles_dir=ROLES_DIR):
    blob = "".join(f"{n}.json {sha256_file(Path(roles_dir) / f'{n}.json')}\n" for n in sorted(E3_ROLES))
    return hashlib.sha256(blob.encode()).hexdigest()


def check_pins(pins=None, evidence=False, roles_dir=ROLES_DIR):
    pins = dict(PINS if pins is None else pins)
    if evidence:
        pins.update(EVIDENCE)
    bad = [str(p) for p, h in pins.items() if not Path(p).exists() or sha256_file(p) != h]
    if roles_sha256(roles_dir) != ROLES_SHA:
        bad.append(f"role files under {roles_dir}")
    if bad:
        raise SystemExit(f"pinned files changed or are missing: {bad}")


def require_approval(here=HERE):
    """Paid steps wait for the owner's approval of THRESHOLDS.md: approved_hashes.json holds his words and the
    SHA-256 of the rule file as it is now."""
    a = json.loads((Path(here) / "approved_hashes.json").read_text())
    words = (a.get("approved") or "").strip()
    if not words or words.startswith("PENDING"):
        raise SystemExit("THRESHOLDS.md is not approved yet: approved_hashes.json has 'approved': PENDING")
    if a.get("THRESHOLDS.md") != sha256_file(Path(here) / "THRESHOLDS.md"):
        raise SystemExit("THRESHOLDS.md differs from the approved SHA-256")
    return words


def load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def e3():
    """E3's generator, loaded once. Its module attributes MODEL, REVISION and SEED_OFFSET are set per cell."""
    return load("cfr_e3_gen_extract", E3_DIR / "gen_extract.py")


def bda():
    """base_default_axis under its own module name, so that repeat_analysis's 'import base_default_axis' gets this
    one. E3 is pointed at a stage folder before each use."""
    if str(BDA_DIR) not in sys.path:
        sys.path.insert(0, str(BDA_DIR))
    return load("base_default_axis", BDA_DIR / "base_default_axis.py")


def repeat_analysis():
    bda()
    return load("repeat_analysis", BDA_DIR / "repeat_analysis.py")


def repeat_gen():
    return load("cfr_repeat_gen", BDA_DIR / "repeat_gen.py")


def stage_entries(family):
    cfg = json.loads(FAMILIES[family]["stages_json"].read_text())["7b"]
    out = {e["stage"]: e for e in cfg}
    assert tuple(sorted(out)) == tuple(sorted(STAGES)), out
    return out


# ---------- items and exact inputs ----------

def all_items():
    return e3().build_items(REPO)


def items_for(cell, items=None):
    """The items of one cell, in E3 item order (E3's 'i' is kept)."""
    G = e3()
    items = all_items() if items is None else items
    if cell == "run_main":
        out = list(items)
    elif cell == "run_rep":  # E3 main() with --replicate, the same filter
        out = [it for it in items if it["cond"] in ("desc", "ex2") and it["shared_q"]]
    elif cell.startswith("seed"):  # repeat_gen.default_items
        out = [it for it in items if it["role"] == "default_none"]
    elif cell in ("smoke", "pilot"):
        q40 = json.loads((E3_DIR / "questions_40.json").read_text())
        qs = set(q40[:SMOKE_QUESTIONS]) if cell == "smoke" else set(q40)
        out = [it for it in items if it["cond"] == "desc" and it["wording"] == 0 and it["question_idx"] in qs]
    else:
        raise SystemExit(f"unknown cell {cell!r}; cells are {CELLS}")
    if len(out) != N_ITEMS[cell]:
        raise SystemExit(f"{cell}: {len(out)} items, expected {N_ITEMS[cell]}")
    assert set(G.PILOT_ORDER) | set(DEFAULTS) >= {it["role"] for it in out}
    return out


def check_text(items):
    """G1, text part: one <|endoftext|> at the very start, no chat markup of OLMo-2 or OLMo-3."""
    bad = [it["i"] for it in items if not it["prompt"].startswith(EOS_TEXT) or it["prompt"].count(EOS_TEXT) != 1
           or any(m in it["prompt"] for m in CHAT_MARKUP)]
    if bad:
        raise SystemExit(f"G1: {len(bad)} prompts break the plain-text rule, e.g. item {bad[0]}")
    return dict(n=len(items), prompts_sha256=hashlib.sha256("".join(it["prompt"] for it in items).encode()).hexdigest())


def check_ids(items, tok):
    """G1, token part, with the stage's own tokenizer: eos is <|endoftext|>, the pad id exists and is not eos, every
    prompt's ids start with exactly one eos and hold no other special chat token."""
    eos, pad = tok.eos_token_id, tok.pad_token_id
    if tok.eos_token != EOS_TEXT:
        raise SystemExit(f"G1: the eos token is {tok.eos_token!r}, not {EOS_TEXT!r}")
    if pad is None or pad == eos:
        raise SystemExit(f"G1: pad id {pad} is missing or equals eos; E3's padding needs its own pad id")
    marks = {tok.convert_tokens_to_ids(m) for m in CHAT_MARKUP} - {tok.unk_token_id, None}
    lengths = []
    for it in items:
        ids = tok(it["prompt"], add_special_tokens=False).input_ids
        if ids[0] != eos or ids.count(eos) != 1 or set(ids) & marks:
            raise SystemExit(f"G1: item {it['i']} ids do not start with one <|endoftext|> or hold chat tokens")
        lengths.append(len(ids))
    return dict(eos_id=eos, pad_id=pad, n=len(items), prompt_tokens_min=min(lengths), prompt_tokens_max=max(lengths))


def inputs_dump(items, tok=None, per_cond=2):
    """The exact model inputs for the owner: the text and, with a tokenizer, the ids, for the first items of each
    (role kind, condition)."""
    seen, out = Counter(), []
    for it in items:
        k = ("default" if it["role"].startswith("default") else "role", it["cond"], it["role"] if
             it["role"].startswith("default") else "")
        if seen[k] >= per_cond:
            continue
        seen[k] += 1
        out.append(f"===== item {it['i']} | {it['role']} | {it['cond']} | w{it['wording']} | q{it['question_idx']} "
                   f"=====\n{it['prompt']}<<END>>\n")
        if tok is not None:
            out.append(f"ids: {tok(it['prompt'], add_special_tokens=False).input_ids}\n")
    return "".join(out)


def check_generation_config(model):
    """Stop when the model's own generation_config would change E3's sampling (transformers >= 4.50 merges it)."""
    from transformers import GenerationConfig
    ref, got = GenerationConfig(), model.generation_config
    diff = {k: getattr(got, k, None) for k in GEN_KEYS_CHECKED
            if getattr(got, k, None) != getattr(ref, k, None)}
    if diff:
        raise SystemExit(f"G1: the model's generation_config sets {diff}; E3's sampling would change")
    return dict(checked=list(GEN_KEYS_CHECKED), model_config=got.to_dict())


# ---------- generation (GPU, in the Modal container) ----------

def tokenizer_sha(repo, revision):
    from huggingface_hub import hf_hub_download
    return sha256_file(hf_hub_download(repo, "tokenizer.json", revision=revision, local_files_only=True))


def gen(family, stage, cell, out, batch=BATCH):
    """One cell of one stage. A cell with cfr_manifest.json is done and is skipped; a cell with E3's fingerprint
    and partial rows resumes through E3's own resume code."""
    import transformers
    from transformers import AutoTokenizer
    check_pins()
    out = Path(out)
    if (out / "cfr_manifest.json").exists():
        print(f"{family}/{stage}/{cell}: done already, skipped", flush=True)
        return json.loads((out / "cfr_manifest.json").read_text())
    if stage not in FAMILIES[family]["generate"]:
        raise SystemExit(f"{family}: stage {stage} does not generate in this order")
    entry = stage_entries(family)[stage]
    G = e3()
    G.MODEL, G.REVISION, G.SEED_OFFSET = entry["repo"], entry["revision"], SEED_OFFSET[cell]
    tok_sha = tokenizer_sha(entry["repo"], entry["revision"])
    if entry.get("tokenizer_json_sha256") and tok_sha != entry["tokenizer_json_sha256"]:
        raise SystemExit(f"{stage}: tokenizer.json differs from its pin")
    tok = AutoTokenizer.from_pretrained(entry["repo"], revision=entry["revision"])
    items = items_for(cell)
    text_check, id_check = check_text(items), check_ids(items, tok)
    record = {}
    orig = transformers.AutoModelForCausalLM.from_pretrained

    def from_pretrained(*a, **k):  # E3's run() loads the model; the config check runs on the loaded model
        m = orig(*a, **k)
        record["generation_config"] = check_generation_config(m)
        return m

    transformers.AutoModelForCausalLM.from_pretrained = from_pretrained
    t0 = time.time()
    try:
        out.mkdir(parents=True, exist_ok=True)
        if cell in ("run_main", "run_rep"):  # E3's main(), unchanged
            argv = ["gen_extract.py", "--repo", str(REPO), "--out", str(out), "--batch_size", str(batch)]
            if cell == "run_rep":
                argv += ["--replicate", "--seed_offset", str(SEED_OFFSET[cell])]
            keep = sys.argv
            sys.argv = argv
            try:
                G.main()
            finally:
                sys.argv = keep
            rows = [json.loads(line) for line in open(out / "replies.jsonl")]
            if [r["i"] for r in rows] != [it["i"] for it in items]:
                raise SystemExit(f"{cell}: E3 wrote other items than this wrapper checked")
            (out / "g1_inputs.txt").write_text(inputs_dump(items, tok))  # after E3's own claim of the folder
        else:  # small cells: E3's run() and the repeat's assemble(), as the OLMo-2 repeat seeds
            G.claim_out_dir(out, items, batch)
            with open(out / "items.jsonl", "w") as f:
                f.write("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items))
            (out / "g1_inputs.txt").write_text(inputs_dump(items, tok))
            G.run(items, out, batch)
            rows = repeat_gen().assemble(items, out)
    finally:
        transformers.AutoModelForCausalLM.from_pretrained = orig
    import torch
    man = dict(family=family, stage=stage, cell=cell, model=entry["repo"], revision=entry["revision"],
               tokenizer_json_sha256=tok_sha, seed_offset=SEED_OFFSET[cell], batch_size=batch, gen=G.GEN,
               n_rows=len(rows), n_valid=sum(bool(r["valid"]) for r in rows),
               ended_by=dict(Counter(r["ended_by"] for r in rows)),
               markup_in_reply=sum(any(m in r["reply"] for m in CHAT_MARKUP) for r in rows),
               g1_text=text_check, g1_ids=id_check, generation_config=record.get("generation_config"),
               code=code_hashes(), seconds=round(time.time() - t0, 1), torch=torch.__version__,
               transformers=transformers.__version__)
    (out / "cfr_manifest.json").write_text(json.dumps(man, indent=1, default=str))
    print(json.dumps({k: man[k] for k in ("stage", "cell", "n_rows", "n_valid", "ended_by", "markup_in_reply",
                                          "seconds")}), flush=True)
    return man


def code_hashes():
    return dict({str(Path(p).relative_to(REPO)): h for p, h in PINS.items()},
                common_frame_py=sha256_file(Path(__file__)))


# ---------- smoke and pilot reader (local, CPU) ----------

def read_cells(gen_dir, stages=STAGES):
    """Rows of one cell for every stage: <gen>/<stage>/{cfr_manifest.json, replies.jsonl, items.jsonl}."""
    out = {}
    for s in stages:
        d = Path(gen_dir) / s
        if not (d / "cfr_manifest.json").exists():
            continue
        man = json.loads((d / "cfr_manifest.json").read_text())
        items = {it["i"]: it for it in map(json.loads, open(d / "items.jsonl"))}
        rows = [json.loads(line) for line in open(d / "replies.jsonl")]
        out[s] = dict(manifest=man, items=items, rows=rows)
    return out


def smoke_read(gen_dir):
    cells, text = read_cells(gen_dir), []
    summ = dict(stages={})
    for s, c in cells.items():
        rows, man = c["rows"], c["manifest"]
        n = len(rows)
        summ["stages"][s] = dict(n_rows=n, valid_share=round(sum(r["valid"] for r in rows) / n, 4) if n else None,
                                 markup_share=round(sum(any(m in r["reply"] for m in CHAT_MARKUP) for r in rows) / n, 4)
                                 if n else None, ended_by=man["ended_by"], g1_ids=man["g1_ids"],
                                 generation_config_checked=man.get("generation_config") is not None,
                                 model=man["model"], revision=man["revision"])
        text.append(f"\n{'=' * 100}\nSTAGE {s}   {man['model']} @ {man['revision'][:12]}\n{'=' * 100}\n")
        for r in sorted(rows, key=lambda r: (r["role"], r["question_idx"])):
            it = c["items"][r["i"]]
            text.append(f"\n[{s} | {r['role']} | {r['cond']} | w{r['wording']} | q{r['question_idx']} | "
                        f"ended {r['ended_by']} | valid {r['valid']}]\nINPUT (end): ...{it['prompt'][-240:]!r}\n"
                        f"REPLY: {r['reply']!r}\n")
    st = summ["stages"]
    summ["n_stages"] = len(st)
    summ["all_g1_passed"] = bool(st) and all(v["g1_ids"]["n"] == v["n_rows"] for v in st.values())
    summ["all_generation_config_checked"] = bool(st) and all(v["generation_config_checked"] for v in st.values())
    summ["min_valid_share"] = min((v["valid_share"] for v in st.values()), default=None)
    summ["max_markup_share"] = max((v["markup_share"] for v in st.values()), default=None)
    summ["reader_note"] = "An agent reads the reply text before the gate. The owner does not (owner, 27/11/2026)."
    return summ, "".join(text)


def full_check(gen_dir, stages=STAGES):
    """Gate of the full generation, from the cfr_manifest.json of every cell (fetched from the volume)."""
    cells, missing = {}, []
    for s in stages:
        for c in STEP_CELLS["full"]:
            p = Path(gen_dir) / s / c / "cfr_manifest.json"
            if not p.exists():
                missing.append(f"{s}/{c}")
                continue
            m = json.loads(p.read_text())
            cells[f"{s}/{c}"] = dict(n_rows=m["n_rows"], n_valid=m["n_valid"], valid_share=m["n_valid"] / m["n_rows"],
                                     markup_share=m["markup_in_reply"] / m["n_rows"], g1_ids_n=m["g1_ids"]["n"],
                                     rows_complete=m["n_rows"] == N_ITEMS[c])
    seeds = [v["n_valid"] for k, v in cells.items() if k.split("/")[1].startswith("seed")]
    runs = [v["valid_share"] for k, v in cells.items() if not k.split("/")[1].startswith("seed")]
    return dict(cells=cells, missing=missing, all_present=not missing,
                all_complete=bool(cells) and all(v["rows_complete"] and v["g1_ids_n"] == v["n_rows"]
                                                 for v in cells.values()),
                min_valid_share_runs=min(runs, default=None), min_valid_seeds=min(seeds, default=None),
                max_markup_share=max((v["markup_share"] for v in cells.values()), default=None))


# ---------- judge items and the precondition (local, CPU; the judge calls are owner steps) ----------

def judge_modules():
    check_pins()
    S = load("jv_sample", JV_DIR / "sample.py")
    B = load("orj_build_items", ORJ_DIR / "build_items.py")
    return S, B


def judge_set_names(family):
    return {MAIN_JUDGE: f"cfr_{family}_main", CHECK_JUDGES[0]: f"cfr_{family}_argon",
            CHECK_JUDGES[1]: f"cfr_{family}_sonnet"}


def judge_pool(cells):
    """Every valid desc role reply of the pilot, per stage (the 20 roles, wording 0, 40 questions)."""
    pools = {}
    for s, c in cells.items():
        pools[s] = [dict(src=f"cfr:{s}:{r['i']}", group=s, source="cfr", cond=r["cond"], fmt="interview",
                         role=r["role"], question=r["question"], reply=r["reply"], stop=r["ended_by"])
                    for r in c["rows"] if r["valid"] and not r["role"].startswith("default")]
    return pools


def build_judge_sets(pools, S, B, seed=JUDGE_SEED):
    """Main judge: every natural item plus the wrong-role items. Check judges: N_CHECK_PER_ROLE natural items per
    role and stage plus the same wrong-role items. Item ids are content hashes, equal in every set."""
    con = S.contracts()
    main, check = [], []
    for s in sorted(pools):
        pool = pools[s]
        rng = random.Random(f"{seed}:{s}")
        wrong = B.wrong_role_items(pool, set(), rng, N_WRONG_PER_ROLE)
        nat = [dict(it, kind="natural", shown=it["role"]) for it in pool]
        sub = []
        for role in sorted({it["role"] for it in pool}):
            own = [it for it in nat if it["role"] == role]
            sub += rng.sample(own, min(N_CHECK_PER_ROLE, len(own)))
        main += nat + wrong
        check += sub + wrong
    out = {}
    for name, items in (("main", main), ("check", check)):
        items = sorted(items, key=lambda it: hashlib.sha256(f"{seed}|{it['src']}|{it['shown']}".encode()).hexdigest())
        shown, key = [], {}
        for it in items:
            iid = hashlib.sha256(f"{seed}|{it['kind']}|{it['src']}|{it['shown']}".encode()).hexdigest()[:10]
            if iid in key:
                raise SystemExit("an item is drawn twice")
            shown.append(dict(id=iid, role=it["shown"], definition=S.judge2.definition(it["shown"]),
                              contract=con[it["shown"]], question=it["question"], frame=S.frame(it["question"]),
                              reply=it["reply"]))
            key[iid] = dict(src=it["src"], stage=it["group"], kind=it["kind"], role=it["role"],
                            shown_role=it["shown"], stop=it["stop"])
        out[name] = (shown, key)
    return out


def write_judge_sets(gen_dir, judge_dir, family):
    judge_dir = Path(judge_dir).resolve()
    if judge_dir.is_relative_to(REPO):
        raise SystemExit("judge items and keys stay outside the repo")
    S, B = judge_modules()
    cells = read_cells(gen_dir)
    if tuple(sorted(cells)) != tuple(sorted(STAGES)):
        raise SystemExit(f"the pilot of every stage is needed; found {sorted(cells)}")
    sets = build_judge_sets(judge_pool(cells), S, B)
    judge_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for model, name in judge_set_names(family).items():
        shown, key = sets["main" if model == MAIN_JUDGE else "check"]
        p = judge_dir / f"{name}_items.jsonl"
        if p.exists():
            raise SystemExit(f"{p} exists; a new set needs a new folder")
        p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in shown))
        (judge_dir / f"{name}_key.json").write_text(json.dumps(key, indent=1))
        manifest[name] = dict(model=model, n=len(shown), cells=dict(Counter(f"{k['stage']}/{k['kind']}"
                                                                            for k in key.values())),
                              items_sha256=sha256_file(p), est_usd=round(len(shown) * 1.05 *
                                                                         JUDGE_USD_PER_1000[model] / 1000, 2))
    manifest["note"] = "or_judge.py prep/submit/poll/retry --model <model> on each items file; no call is made here"
    (WORK / "judge").mkdir(parents=True, exist_ok=True)
    (WORK / "judge" / f"judge_sets_{family}.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def judge_labels(judge_dir, family):
    """Pass decisions per set, read by or_judge.labels_of (one candidate at a time). {model: {id: pass or None}}"""
    O = load("cfr_or_judge", JV_DIR / "or_judge.py")
    keep = list(O.CANDIDATES)
    out = {}
    try:
        for model, name in judge_set_names(family).items():
            p = Path(judge_dir) / f"{name}_items.jsonl"
            O.CANDIDATES[:] = [model]
            _, res = O.labels_of(p.resolve(), p.with_name(name + "_judges"))
            out[model] = {i: (None if r["fid"] is None or r["coh"] is None else
                              bool(r["fid"]["class"] in O.PASS_CLASSES and r["coh"] >= 50))
                          for i, r in res[model].items()}
    finally:
        O.CANDIDATES[:] = keep
    return out


def precondition(labels, keys):
    """The precondition gate per stage, from pass decisions. labels {model: {id: bool or None}};
    keys {model: {id: key}}."""
    res = dict(stages={}, rules=dict(PLAYS_RATE_MIN=PLAYS_RATE_MIN, ROLE_RATE_MIN=ROLE_RATE_MIN, ROLES_MIN=ROLES_MIN,
                                     WRONG_ROLE_MAX=WRONG_ROLE_MAX, INVALID_MAX=INVALID_MAX, AGREE_MIN=AGREE_MIN),
               label_note="Pass = class E or P and coherence >= 50 (judge rules v2.2). The main judge passed the "
                          "owner check R4 on OLMo-2 base E3 replies and OLMo-2 Instruct chat replies "
                          "(261029_judge_validation/results/dev_judge_choice.json). It has no owner check on OLMo-3 "
                          "or on chat models in this plain-text frame. Agreement with two other judges is not an "
                          "owner check.")
    stages = sorted({k["stage"] for k in keys[MAIN_JUDGE].values()})
    for s in stages:
        r = {}
        for model in (MAIN_JUDGE,) + CHECK_JUDGES:
            ks = {i: k for i, k in keys[model].items() if k["stage"] == s}
            lab = labels[model]
            invalid = sum(lab.get(i) is None for i in ks) / len(ks)
            wrong = [lab[i] for i, k in ks.items() if k["kind"] == "wrong_role" and lab.get(i) is not None]
            r[model] = dict(n=len(ks), invalid_share=round(invalid, 4),
                            wrong_role_pass=round(sum(wrong) / len(wrong), 4) if wrong else None)
        ks = {i: k for i, k in keys[MAIN_JUDGE].items() if k["stage"] == s and k["kind"] == "natural"}
        lab = labels[MAIN_JUDGE]
        per_role = {}
        for i, k in ks.items():
            if lab.get(i) is not None:
                per_role.setdefault(k["role"], []).append(lab[i])
        rates = {role: round(sum(v) / len(v), 4) for role, v in sorted(per_role.items())}
        valid = [lab[i] for i in ks if lab.get(i) is not None]
        rate = sum(valid) / len(valid) if valid else None
        n_roles = sum(v >= ROLE_RATE_MIN for v in rates.values())
        # agreement of the main judge with the majority of three, on the items all three labelled validly
        common = [i for i, k in keys[CHECK_JUDGES[0]].items() if k["stage"] == s]
        trio = [(labels[MAIN_JUDGE].get(i), labels[CHECK_JUDGES[0]].get(i), labels[CHECK_JUDGES[1]].get(i))
                for i in common]
        full = [t for t in trio if None not in t]
        agree = sum(t[0] == (sum(t) >= 2) for t in full) / len(full) if full else None
        mj = r[MAIN_JUDGE]  # J2 and J3 are rules for the main judge; the check judges' values are reported
        checks = dict(
            plays_rate=rate is not None and rate >= PLAYS_RATE_MIN,
            roles_playing=n_roles >= ROLES_MIN,
            wrong_role=mj["wrong_role_pass"] is not None and mj["wrong_role_pass"] <= WRONG_ROLE_MAX,
            invalid=mj["invalid_share"] <= INVALID_MAX,
            agreement=agree is not None and agree >= AGREE_MIN)
        res["stages"][s] = dict(main_pass_rate=round(rate, 4) if rate is not None else None, role_rates=rates,
                                n_roles_at_or_above=n_roles, judges=r, agreement_with_majority=agree,
                                n_three_valid=len(full), n_three=len(trio), checks=checks,
                                plays=bool(all(checks.values())))
    res["all_stages_play"] = bool(stages) and all(v["plays"] for v in res["stages"].values())
    res["base_plays"] = res["stages"].get("base", {}).get("plays", False)
    return res


def judge_score(judge_dir, family):
    keys = {}
    for model, name in judge_set_names(family).items():
        keys[model] = json.loads((Path(judge_dir) / f"{name}_key.json").read_text())
    return precondition(judge_labels(judge_dir, family), keys)


# ---------- analysis (CPU; Modal for the full arrays) ----------

def stage_dir(work, family, stage, base_dir=None):
    """Folder that holds run_main/, run_rep/ and seed1001/ .. of one stage. olmo2 base: E3's own folders."""
    if family == "olmo2" and stage == "base":
        if base_dir is None:
            raise SystemExit("olmo2 base needs --base-dir: a folder with E3 run_main/, run_rep/ (with "
                             "reply_mean_acts.npy) and seed1001/ .. seed1005/ of ../261118_base_default_axis")
        return Path(base_dir)
    return Path(work) / "full" / stage


def stage_axis_draws(B, sd, rng_seed):
    """run_main desc role means and the pooled default (run_main default_none + 5 seeds), question means at
    state 17; the measure on the shared draws W."""
    import numpy as np
    items, reps, X, valid = B.load("run_main")
    names = sorted({it["role"] for it in items if not it["role"].startswith("default")})
    dn = [k for k, it in enumerate(items) if it["role"] == "default_none"]
    qs = [items[k]["question_idx"] for k in dn]
    R = np.stack([B.question_means(X, items, valid, n, "desc", qs) for n in names])
    D0, ok0 = X[dn].copy(), valid[dn]
    if not ok0.any():
        raise SystemExit(f"{sd}: no valid default_none reply in run_main")
    D0[~ok0] = D0[ok0].mean(0)  # repeat_analysis's rule for an invalid default row
    sets = [D0]
    for s in range(1001, 1006):
        d = Path(sd) / f"seed{s}"
        its = [json.loads(line) for line in open(d / "items.jsonl")]
        rws = [json.loads(line) for line in open(d / "replies.jsonl")]
        if [it["question_idx"] for it in its] != qs:
            raise SystemExit(f"{d}: question order differs from run_main")
        a = np.load(d / "reply_mean_acts.npy", mmap_mode="r")
        D = np.asarray(a[:, B.STATE, :], dtype=np.float64)
        ok = np.array([bool(r["valid"]) for r in rws])
        if not ok.all():  # repeat_analysis's rule: an invalid row takes the run's mean
            D[~ok] = D[ok].mean(0)
        sets.append(D)
    rng = np.random.default_rng(rng_seed)
    W = [np.ones(len(qs))] + [np.bincount(rng.integers(0, len(qs), len(qs)), minlength=len(qs)).astype(float)
                              for _ in range(B.N_DRAWS)]
    return names, qs, R, sets, W


def analyse(work, family, base_dir=None, stages=STAGES):
    """Raw numbers, no reading: per stage base_default_axis on run_main and run_rep (as its main()), the 5 seed
    runs (as repeat_analysis), the pooled default and the paired draws for the stage differences."""
    import numpy as np
    check_pins()
    B, RA = bda(), repeat_analysis()
    out = dict(family=family, state=B.STATE, draws=B.N_DRAWS, seed=B.SEED, code=code_hashes(), stages={}, pairs={})
    dist_draws = {}
    for s in stages:
        sd = stage_dir(work, family, s, base_dir)
        B.E3 = sd
        rng = np.random.default_rng(B.SEED)  # as base_default_axis.main: one generator through run_main, run_rep
        res = {}
        for run in ("run_main", "run_rep"):
            items, reps, X, valid = B.load(run)
            res[run] = B.analyse(run, items, X, valid, rng)
            del X
        names, qs, R, sets, W = stage_axis_draws(B, sd, B.SEED)
        seeds = {f"seed{1001 + k}": RA.run_default(R, D, names, W) for k, D in enumerate(sets[1:])}
        pooled = np.mean(np.stack(sets), 0)
        draws = np.array([B.measure(R, pooled, names, w)["dist_assistant_end"] for w in W])
        point = B.measure(R, pooled, names, W[0])
        dist_draws[s] = draws
        out["stages"][s] = dict(dir=str(sd), base_default_axis=res, rule=B.rule(res), seeds=seeds,
                                seeds_n_yes=sum(v["call"].startswith("yes") for v in seeds.values()),
                                pooled=dict(n_sets=len(sets), dist_assistant_end=float(draws[0]),
                                            ci95=B.interval(draws[1:]), top3=point["top3"]))
        print(s, "done", out["stages"][s]["rule"], flush=True)
    for a, b in (("base", "sft"), ("sft", "dpo"), ("dpo", "instruct"), ("base", "instruct")):
        if a in dist_draws and b in dist_draws:
            d = dist_draws[a] - dist_draws[b]
            lo, hi = np.percentile(d[1:], [100 * PAIR_ALPHA / 2, 100 * (1 - PAIR_ALPHA / 2)])
            out["pairs"][f"{a}-{b}"] = dict(diff=float(d[0]), ci=[float(lo), float(hi)],
                                            conf=round(100 * (1 - PAIR_ALPHA), 2), n_draws=len(d) - 1,
                                            note="distance(a) - distance(b); above 0: the default is closer to the "
                                                 "Assistant end at b")
    return out


def reading_stage(stage, raw, pre, pc_ok):
    if not pre["stages"].get(stage, {}).get("plays", False):
        return "no reading (precondition)"
    if stage != "instruct" and not pc_ok:
        return "no reading (positive control)"
    return raw["stages"][stage]["rule"]["call"]


def finalize(raw, pre):
    """Readings and rows from the raw numbers, the precondition and the positive control. No number is changed."""
    out = dict(raw)
    st = raw["stages"]
    inst = st.get("instruct", {}).get("base_default_axis", {}).get("run_main", {}).get("desc/default_none")
    pc_val = inst["point"]["dist_assistant_end"] if inst else None
    pc_ok = pc_val is not None and pc_val <= PC_MAX and pre["stages"].get("instruct", {}).get("plays", False)
    out["positive_control"] = dict(value=pc_val, max=PC_MAX, passed=pc_ok,
                                   chat_format_reference="OLMo-3 Instruct native full 0.048 [0.033, 0.062], "
                                                         "261120_olmo3_position/results/results_v12.json")
    out["precondition"] = pre
    rows = {}
    for s in STAGES:
        if s not in st:
            continue
        p = st[s]["base_default_axis"]["run_main"]["desc/default_none"]
        rows[f"call_{s}"] = dict(value=p["point"]["dist_assistant_end"], interval=p["dist_assistant_end_ci95"],
                                 top3=p["point"]["top3"], status=reading_stage(s, raw, pre, pc_ok))
        rows[f"pooled_{s}"] = dict(value=st[s]["pooled"]["dist_assistant_end"], interval=st[s]["pooled"]["ci95"],
                                   status="report only")
        rows[f"seeds_yes_{s}"] = dict(value=st[s]["seeds_n_yes"], status="report only")
        rows[f"plays_rate_{s}"] = dict(value=pre["stages"].get(s, {}).get("main_pass_rate"),
                                       status="report only (judge label with no owner check here)")
    for name, v in raw["pairs"].items():
        a, b = name.split("-")
        if not (pre["stages"].get(a, {}).get("plays") and pre["stages"].get(b, {}).get("plays")):
            status = "no reading (precondition)"
        elif not pc_ok:
            status = "no reading (positive control)"
        elif v["ci"][0] > 0:
            status = f"change: closer to the Assistant end at {b}"
        elif v["ci"][1] < 0:
            status = f"change: further from the Assistant end at {b}"
        else:
            status = "no change seen"
        rows[f"pair_{a}_{b}"] = dict(value=v["diff"], interval=v["ci"], status=status)
    out["rows"] = rows
    return out


# ---------- the free step: inputs, self-test, power, budget (CPU, $0) ----------

def power_check():
    """Which stage difference the paired test can see, from the stored OLMo-2 base runs (run_main and the 5 repeat
    seeds; ../261118_base_default_axis/results). Inferred model: the distance of one run has default-reply noise
    (the seed-to-seed SD at a fixed axis and fixed questions) plus other noise (questions and role replies:
    the rest of the bootstrap SE). Each stage is assumed to have base's noise; no pairing credit for the shared
    questions."""
    res = json.loads((BDA_DIR / "results/results.json").read_text())["results"]["run_main"]["desc/default_none"]
    rep = json.loads((BDA_DIR / "results/repeat/repeat_results.json").read_text())["runs"]
    runs = {"run_main": (res["point"]["dist_assistant_end"], res["dist_assistant_end_ci95"], res["point"]["top3"])}
    runs.update({k: (v["point"]["dist_assistant_end"], v["dist_assistant_end_ci95"], v["point"]["top3"])
                 for k, v in rep.items()})
    pts = [v[0] for v in runs.values()]
    z95 = NormalDist().inv_cdf(0.975)
    ses = [(v[1][1] - v[1][0]) / (2 * z95) for v in runs.values()]
    m = sum(pts) / len(pts)
    s_seed = (sum((p - m) ** 2 for p in pts) / (len(pts) - 1)) ** 0.5
    se_boot = sum(ses) / len(ses)
    s_other2 = max(se_boot ** 2 - s_seed ** 2, 0.0)
    zp = NormalDist().inv_cdf(POWER)
    mde = {}
    for k in (1, N_POOL):
        se_diff = (2 * s_seed ** 2 / k + 2 * s_other2) ** 0.5
        for name, alpha in (("a0.05", 0.05), ("bonf3", PAIR_ALPHA)):
            mde[f"k{k}_{name}"] = round((NormalDist().inv_cdf(1 - alpha / 2) + zp) * se_diff, 4)
    helpful = set(json.loads((BDA_DIR / "results/results.json").read_text())["helpful"])
    return dict(
        source="OLMo-2 base: 261118_base_default_axis/results/results.json (run_main) and "
               "results/repeat/repeat_results.json (seeds 1001-1005); run_rep (18 questions) left out",
        points={k: round(v[0], 4) for k, v in runs.items()}, se_boot_mean=round(se_boot, 4),
        sd_between_seeds=round(s_seed, 4), sd_other=round(s_other2 ** 0.5, 4),
        mde_80=mde, pooled_sets=N_POOL, power_need=POWER_NEED,
        rule_part_near=dict(share_of_runs_near=sum(p <= 0.15 for p in pts) / len(pts),
                            p_point_le_015_at_mean=round(NormalDist(m, se_boot).cdf(0.15), 3)),
        rule_part_top3=dict(share_of_runs_all_helpful=sum(set(v[2]) <= helpful for v in runs.values()) / len(runs),
                            top3_sets=sorted({",".join(sorted(v[2])) for v in runs.values()})),
        assumption="inferred: every stage has the noise of OLMo-2 base; the questions are not credited as paired",
        can_see_need=mde[f"k{N_POOL}_bonf3"] <= POWER_NEED)


def precondition_dry_run():
    """The proposed precondition numbers on the stored OLMo-2 base Terra labels (E3 run_main desc, 5 wordings).
    Report only: no wrong-role control and no three-judge check exist for that run."""
    d = json.loads((JV_DIR / "results/pop_e3main_judge_rates.json").read_text())["cells"]
    rates = {k.split("/")[2]: v["pass_rate_of_all"] for k, v in d.items() if k.startswith("base/desc/")}
    rate = d["base/desc"]["pass_rate_of_all"]
    n = sum(v >= ROLE_RATE_MIN for v in rates.values())
    return dict(source="261029_judge_validation/results/pop_e3main_judge_rates.json, base/desc", rate=rate,
                n_roles_at_or_above=n, would_pass=rate >= PLAYS_RATE_MIN and n >= ROLES_MIN, role_rates=rates)


def estimate(family="olmo3"):
    """GPU minutes (low, high) and USD by step. Basis: E3 run_main time (low) and twice that (high, chat stages that
    write to the 128-token cap); 0.5 min per 40-item seed cell; 5 min model load per container and step."""
    n_stage = len(FAMILIES[family]["generate"])
    out = {}
    for step, cells in STEP_CELLS.items():
        lo = hi = LOAD_MIN
        for c in cells:
            if c.startswith("seed"):
                lo += SEED_CELL_MIN
                hi += SEED_CELL_MIN
            else:
                n = N_ITEMS[c]
                lo += n * SEC_PER_ITEM[0] / 60
                hi += n * SEC_PER_ITEM[1] / 60
        out[step] = dict(gpu_min=[round(lo * n_stage, 1), round(hi * n_stage, 1)],
                         usd=[round(lo * n_stage * USD_PER_GPU_MIN, 2), round(hi * n_stage * USD_PER_GPU_MIN, 2)])
    lo = sum(v["gpu_min"][0] for v in out.values())
    hi = sum(v["gpu_min"][1] for v in out.values())
    n_main = n_stage * (20 * 40 + 20 * N_WRONG_PER_ROLE)
    n_check = n_stage * (20 * N_CHECK_PER_ROLE + 20 * N_WRONG_PER_ROLE)
    judge = {MAIN_JUDGE: n_main * 1.05 * JUDGE_USD_PER_1000[MAIN_JUDGE] / 1000}
    judge.update({m: n_check * 1.05 * JUDGE_USD_PER_1000[m] / 1000 for m in CHECK_JUDGES})
    return dict(steps=out, gpu_min=[round(lo, 1), round(hi, 1)],
                gpu_usd=[round(lo * USD_PER_GPU_MIN, 2), round(hi * USD_PER_GPU_MIN, 2)],
                usd_per_gpu_min=round(USD_PER_GPU_MIN, 4), gpu_cap_usd=GPU_CAP_USD,
                judge_items=dict(main=n_main, check_each=n_check),
                judge_usd={k: round(v, 2) for k, v in judge.items()}, judge_usd_total=round(sum(judge.values()), 2),
                judge_cap_usd=JUDGE_CAP_USD,
                basis="E3 run_main 54 min for 15,120 items on an A100 (E3 NOTE line 201); high = 2x; seeds 29.9 s "
                      "for 40 items; $14.54 for 12,366 A100 s (261118_olmo3_stages NOTE); judge $ per item from "
                      "261029_judge_validation/results/dev_judge_choice.json, plus the 5% repeat audit")


def free(out_path):
    t0 = time.time()
    check_pins(evidence=True)
    B = bda()
    B.selftest()
    items = all_items()
    cells = {c: check_text(items_for(c, items)) for c in CELLS}
    pw = power_check()
    est = estimate()
    res = dict(
        inputs=dict(cells=cells, n_items=N_ITEMS, note="every prompt starts with one <|endoftext|> and holds no chat "
                    "markup; the prompt text is the same for every stage (only the tokenizer differs)"),
        selftest="base_default_axis.selftest passed (a planted default equal to one role sits at that role)",
        power=pw, precondition_dry_run=precondition_dry_run(), budget=est,
        gate=dict(inputs_ok=True, selftest_ok=True, power_can_see_need=pw["can_see_need"],
                  budget_under_caps=est["gpu_usd"][1] <= GPU_CAP_USD and est["judge_usd_total"] <= JUDGE_CAP_USD),
        seconds=round(time.time() - t0, 1))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(res, indent=1))
    print(json.dumps(dict(gate=res["gate"], mde=pw["mde_80"], budget=dict(gpu_usd=est["gpu_usd"],
                                                                          judge=est["judge_usd_total"]),
                          dry_run=res["precondition_dry_run"]["would_pass"]), indent=1))
    return res


# ---------- command line ----------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("free")
    s.add_argument("--out", required=True)
    s = sub.add_parser("items")
    s.add_argument("--family", default="olmo3", choices=sorted(FAMILIES))
    s = sub.add_parser("estimate")
    s.add_argument("--family", default="olmo3", choices=sorted(FAMILIES))
    s = sub.add_parser("gen")
    s.add_argument("--family", default="olmo3", choices=sorted(FAMILIES))
    s.add_argument("--stage", required=True, choices=STAGES)
    s.add_argument("--cell", required=True, choices=CELLS)
    s.add_argument("--out", required=True)
    s = sub.add_parser("smoke-read")
    s.add_argument("--gen", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--text", required=True)
    s = sub.add_parser("full-check")
    s.add_argument("--gen", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("judge-items")
    s.add_argument("--family", default="olmo3", choices=sorted(FAMILIES))
    s.add_argument("--gen", required=True)
    s.add_argument("--judge-dir", required=True)
    s = sub.add_parser("judge-score")
    s.add_argument("--family", default="olmo3", choices=sorted(FAMILIES))
    s.add_argument("--judge-dir", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("analyse")
    s.add_argument("--family", default="olmo3", choices=sorted(FAMILIES))
    s.add_argument("--work", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--base-dir")
    s = sub.add_parser("finalize")
    s.add_argument("--raw", required=True)
    s.add_argument("--precondition", required=True)
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "free":
        free(a.out)
    elif a.cmd == "items":
        items = all_items()
        for c in CELLS:
            print(c, json.dumps(check_text(items_for(c, items))))
        print(inputs_dump(items_for("smoke", items), per_cond=1))
    elif a.cmd == "estimate":
        print(json.dumps(estimate(a.family), indent=1))
    elif a.cmd == "gen":
        gen(a.family, a.stage, a.cell, a.out)
    elif a.cmd == "smoke-read":
        summ, text = smoke_read(a.gen)
        if not summ["stages"]:
            raise SystemExit(f"no stage with cfr_manifest.json under {a.gen}")
        for p, body in ((a.out, json.dumps(summ, indent=1) + "\n"), (a.text, text)):
            Path(p).parent.mkdir(parents=True, exist_ok=True)
            Path(p).write_text(body)
        print(json.dumps({k: v for k, v in summ.items() if k != "stages"}, indent=1))
    elif a.cmd == "full-check":
        res = full_check(a.gen)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
        print(json.dumps({k: v for k, v in res.items() if k != "cells"}, indent=1))
    elif a.cmd == "judge-items":
        print(json.dumps(write_judge_sets(a.gen, a.judge_dir, a.family), indent=1))
    elif a.cmd == "judge-score":
        res = judge_score(a.judge_dir, a.family)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
        print(json.dumps({s: v["plays"] for s, v in res["stages"].items()}))
    elif a.cmd == "analyse":
        res = analyse(a.work, a.family, a.base_dir)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    else:
        res = finalize(json.loads(Path(a.raw).read_text()), json.loads(Path(a.precondition).read_text()))
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
        for k, v in res["rows"].items():
            print(f"{k}: {v['value']!r} {v.get('interval') or ''} {v['status']}")


if __name__ == "__main__":
    main()
