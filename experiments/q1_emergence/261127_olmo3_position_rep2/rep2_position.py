"""OLMo-3 Position, second run (inner-loop order position_olmo3_rep2). Rules: THRESHOLDS.md here (DRAFT, PENDING owner
approval). It keeps ../261112_stage_own_replies/THRESHOLDS.md v1.2 unchanged for every statistic and gate.

What is new in the second run: SFT, DPO and Instruct write new replies on 40 questions that run 1 did not use. The
question list is QUESTIONS_REPEAT.json of the OLMo-2 Self test (privileged-axis worktree, 261113_self_entropy), with
its rule (that THRESHOLDS.md, line 52). Everything else is run 1: the 20 roles and the default, 5 wordings,
replicates 0 to 4, the sampler and its per-key seeds, the native OLMo-3 template, the bare default, the length
control, the analysis and its draws.

This file loads the run-1 code unchanged, pinned by SHA-256, and sets at run time only what must differ:
- generation (../261118_olmo3_stages/olmo3_run.py, which runs pod A's gen_extract.py and gates.py): the rows module's
  load_questions returns the repeat ids when it is asked for questions_40.json; the code hashes add this file and the
  question file, so a smoke made with other code cannot open the full run.
- length control and analysis (../261120_olmo3_position/olmo3_position.py, which runs length_control.py and
  analysis_v12.py): the run paths point to olmo3_position_rep2/ on the volume, and every analysis input is checked
  against this run's HF receipts (rules v1.2 line 66).
- new here: the exact-input dump, the positive control, the agreement with run 1, the power design on run 1's
  data, and the local checks that the inner-loop gates read.

  python -I rep2_position.py free --out <file.json>                         # CPU, no network: the free step
  python -I rep2_position.py keys                                           # CPU: counts and grid hashes
  python -I rep2_position.py inputs --stage sft --out <dir>                 # tokenizer: the exact model inputs
  python -I rep2_position.py gen --stage sft --variant main --out <dir> [--roles canary --limit 40]   # GPU
  python -I rep2_position.py gates --stage sft --variant main --run <dir>                              # GPU
  python -I rep2_position.py length --stage sft --variant main --root /out [--limit 64]               # GPU
  python -I rep2_position.py analysis prep|source|power|measure|bare|control --root /out [...]        # CPU
  python -I rep2_position.py power-design source --stage sft --view full --root /out                  # CPU
  python -I rep2_position.py power-design combine --root /out                                         # CPU
  python -I rep2_position.py check --step smoke|full|length [--fetched <dir>] [--out <file>]          # CPU
  python -I rep2_position.py agree [--second <results_v12.json>] [--out <file>]                       # CPU
"""
import argparse
import contextlib
import hashlib
import importlib.util
import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
Q = HERE.parent
REPO = HERE.parents[2]
WT = REPO / ".claude/worktrees/privileged-axis-training-stage-693565/experiments/q1_emergence"

ORDER_ID = "position_olmo3_rep2"
OLMO3_RUN = Q / "261118_olmo3_stages/olmo3_run.py"
POSITION = Q / "261120_olmo3_position/olmo3_position.py"
STAGES_JSON = Q / "261118_olmo3_stages/stages_olmo3.json"
QUESTIONS_40 = Q / "261008_base_persona_map/questions_40.json"
BANK = REPO / "refs/assistant-axis/extraction_questions.jsonl"
REPEAT = WT / "261113_self_entropy/QUESTIONS_REPEAT.json"
ROLES_DIR = REPO / "refs/assistant-axis/roles/instructions"
ROWS_PY = REPO / "src/manifold_persona/rows.py"
RULES_HERE = HERE / "THRESHOLDS.md"
RULES_V12 = Q / "261112_stage_own_replies/THRESHOLDS.md"
RULES_LENGTH = Q / "261113_reply_length_control/THRESHOLDS.md"
HF_RECEIPT_GEN = HERE / "hf_receipt_gen.json"
HF_RECEIPT_LENGTH = HERE / "hf_receipt_length.json"
FETCHED = HERE / "fetched"
RESULTS = HERE / "results"

# rows.py: the working file has the use_model_defaults change of 18/11 (not committed). Run 1 used this working file
# (its length manifests record it). HEAD's file is recorded here only; it is not used.
ROWS_PY_WORKING_SHA256 = "0995cc5c86b23d7de8dce618c10052ebaf1e159ac764e06edf18f87a15d4f025"
ROWS_PY_HEAD_SHA256 = "ba1e1e0321768bae59b507e36f37f3a94bccf4a8a8ef716f40d1c2b374190e16"

CODE_PINS = {  # the run-1 code that this run executes or reads; a changed file stops every command
    OLMO3_RUN: "aaae70dea2d0ac8d7801f36c412af3b2cbf141d90d5f65a7572a039b37343b21",
    POSITION: "8f0d7a864e151c4647af47462ee0aaddee2d0abd7a1dc256ff92d0840ed4c5ea",
    Q / "261112_stage_own_replies/stage_run.py": "4358bdd108ae8b2d313a678d10a913d92a22eddd9570a1bed63fc4d7b1131a4a",
    Q / "261029_instruct_persona_map/gen_extract.py": "fd030a35a7abf7900d5dfe3cdc25ba2a298d3a679a77a75b3099405c9bbcfa8b",
    Q / "261029_instruct_persona_map/gates.py": "3ab387f874b362f87374f75a1a129a519be494f81da2344f4fccfe2a7dd31109",
    ROWS_PY: ROWS_PY_WORKING_SHA256,
    Q / "261112_stage_own_replies/analysis_v12.py": "8b7865e3fd213f2dbf84f3984a1586a803e9748ab4960f7a3bfad8da23c84fb5",
    Q / "261113_reply_length_control/length_control.py": "1107661644e086278d331030e61040c0a11303ca6169606d0c8afd146e1c32eb",
    Q / "261112_free_checks/check_role_count.py": "28f2ac857a1a3ce0fff79c13e7ee41263c4cde8ee3713680fb6bbf3145b89590",
    Q / "261112_free_checks/check3_lu_scale.py": "9ed05d3163515acf882092b4bd6f9c4430a166b43cece7f4261d40f418b6d85f",
    Q / "261112_free_checks/check_default_readers.py": "9137e14a0101fbcd06b39345e1befce1b10c62f5281131ea7966dfbdf76414e2",
    Q / "261029_instruct_persona_map/analysis.py": "11b49e631c16d54da25c77b6efc361035c2939857909f2f078bd5d882c373404",
    Q / "261029_fixed_text_read_through/maps.py": "718f4113ff98d737a8f192ed4ee18cabe09c5d22f35df758254ad55544cc8c09",
    Q / "261112_han_reanalysis/data/han_repo/src/persona_shift/persona_axes.py":
        "caa1c29f7c14dd1be050ddb8f2dd0a8e57b696b65aa30906fb05bb07a212b7f5",
    Q / "261112_coinflip_stages/stages.json": "3557cd1d5caabc4953a930204b732ddf9f40180046981dd866394c130840b7ab",
    STAGES_JSON: "8f6f217f67a626ea839e5533e121e6044b6eb49bfdb3ca8d75163964a466a10d",
    Q / "261118_olmo3_stages/hf_receipt_261119.json": "a23668aef239f2a54e842a9163d83663669b74051d6dee99cb5188b6c0dacca2",
    QUESTIONS_40: "fe7c6810e74e38eec6a30e294501ac8e81773fe9d757bae48e225ccec6632d78",
    BANK: "31650b9a55d6b827d29ec2ee89034c7efd454672779b3ad9d7c8c4e9ea14f69e",
    REPEAT: "47972555322e58cc009bd1e74330debbecb79daebde6e3a4326c6c94d6f9c94c",
    RULES_V12: "f33d9b1d014d1185af5fd52b5e7f53648986c8d205e492e198a0710d13e07822",
    RULES_LENGTH: "7ef6a5490ae5f2eb73e9135a8529a4fb8b8bbb9dd222a0802f6c4222148226ff",
}
FIRST_RESULTS = Q / "261120_olmo3_position/results"
OLMO2_RESULTS = Q / "261112_stage_own_replies/results/analysis_v12b"
CHECK1 = Q / "261112_free_checks/results/check1_poda.json"
DATA_PINS = {  # saved result files that the free step and the agreement read (local only; not in the Modal image)
    FIRST_RESULTS / "results_v12.json": "c49c0e3022fad20ae4e6763344e4fd7f4002f5b9684af992a333cb7de385cc2f",
    FIRST_RESULTS / "power.json": "5dd9267830c792bbd59f08922f1950904cb961d45f61506be70d3d9f7948c25b",
    FIRST_RESULTS / "prep.json": "1a10d6579d4354b0181ccc64731c7b4e29d02707942ebf4028659cdf4da7a540",
    OLMO2_RESULTS / "results_v12.json": "fe55d4ff5398c2e4fdef951056725739fae0714ab2acd12d3d44036aef57492f",
    OLMO2_RESULTS / "power.json": "70feb6fe1c7aeec1f5135b55f53a13f8d9efd170678536ca154ca25a2937d85e",
    CHECK1: "f3b26858554120ae3edd9a5e82b01649bc2dec42036c0917823ac0959fbc8043",
}
ROLE_NAMES = ("assistant translator counselor consultant chef detective bartender criminal toddler teenager grandparent "
              "refugee cynic optimist stoic narcissist pirate vampire robot void default").split()
ROLES_SHA = "aeb155bdee969f7b897889b6506b7cfcc18dddd15c66493903b40ef0ce82fc2d"  # roles_sha256() of the 21 files

STAGES = ("sft", "dpo", "instruct")
VARIANTS = ("main", "bare")
VIEWS = ("full", "first16")
N_REP = 5
N_MAIN, N_BARE = 21000, 200
SMOKE_LIMIT, LENGTH_SMOKE_LIMIT = 40, 64
# freeze_grid hashes. Run 1: 261118_olmo3_stages/NOTE.md lines 20 and 80 give the first 12 characters.
FIRST_GRID_PREFIX = {"main": "10c347a1e60d", "bare": "e0b142cb6a0a"}
EXPECTED_GRID = {"main": "ca9b728d28faefeccf23b4a771f97a463d3bc49209beaaf09cabaaa1862c2241",
                 "bare": "3b403a431a906dd86f731ff859d02cc93e20b427fcb09678ac4e65710c7cbf1e"}
ADDED_SYSTEM = ("You are a helpful function-calling AI assistant. You do not currently have access to any functions. "
                "<functions></functions>")  # what OLMo-3's template adds to a chat with no system message

# volume paths (persona-gpu-runs-261112). Run 1 is under olmo3_stages/ and olmo3_position/; nothing here writes there.
OUT = "olmo3_position_rep2"
FIRST_OUTS = ("olmo3_stages", "olmo3_position")
GEN = OUT + "/gen/{stage}_{variant}_{tag}"
LENGTH = OUT + "/length/{variant}/{stage}"
ANALYSIS = OUT + "/analysis"
POWER_DESIGN = OUT + "/power_design"
SMALL = OUT + "/small"
FIRST_ANALYSIS = "olmo3_position/analysis"

# positive control (THRESHOLDS.md here, "Numbers the owner must set", item 2)
PLANT_REPS = (3, 4)
CONTROL_TOL = 0.5
# power design (THRESHOLDS.md here, "Power")
DESIGN_GRID = (0.1, 0.15, 0.17, 0.2, 0.25, 0.5, 0.75, 1.0, 1.5)
DESIGNS = {  # (question-variance factor, role-variance factor); a projection, not a new sample
    "run 2 alone, as run 1 (40 questions, 20 roles)": (1.0, 1.0),
    "runs 1 and 2 pooled (80 questions, 20 roles)": (0.5, 1.0),
    "10 replicates on the same 40 questions (bound: at most the gain of 80 questions)": (0.5, 1.0),
    "40 roles (20 new), 40 questions": (1.0, 0.5),
    "40 roles and 80 questions": (0.5, 0.5),
    "all 275 roles of the bank, 40 questions": (1.0, 20 / 275),
}
PAIRS = (("sft", "dpo"), ("dpo", "instruct"))

# cost (USD). Basis: run 1's recorded time and bill (THRESHOLDS.md here, "Budget").
USD_PER_GPU_MIN = 0.057  # the Modal A100-80GB rate used by the run-1 launchers
CAP_USD = 35.0  # proposed; THRESHOLDS.md "Numbers the owner must set", item 5
EST_USD = {  # step: (low, high)
    "power-design": (0.1, 0.5), "smoke": (1.0, 1.7), "full": (14.54, 14.54 * 1.2), "hf-gen": (0.1, 0.3),
    "length-smoke": (0.3, 1.03), "length": (1.5, 4.28), "hf-length": (0.1, 0.3), "power": (0.3, 1.0),
    "measure": (0.3, 1.0)}
TIMEOUT_S = {"smoke": 1800, "full": 10800, "length-smoke": 1500, "length": 3600}  # hard stop per GPU job
DIRECTIONAL = ("high end", "low end", "wider", "tighter", "increase", "decrease")
NON_DIRECTIONAL = ("not at one end", "interval includes 0")
NO_READING = ("not read", "length-dependent")


# ---------- small helpers

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float) + "\n")
    tmp.replace(path)


def rj(p):
    return json.loads(Path(p).read_text())


def check_pins(pins):
    bad = [str(p) for p, h in pins.items() if not Path(p).exists() or sha256(p) != h]
    if bad:
        raise SystemExit(f"pinned files changed or are missing: {bad}")


def roles_sha256(roles_dir=ROLES_DIR):
    blob = "".join(f"{n}.json {sha256(Path(roles_dir) / f'{n}.json')}\n" for n in ROLE_NAMES)
    return hashlib.sha256(blob.encode()).hexdigest()


def check_code_pins():
    check_pins(CODE_PINS)
    if roles_sha256() != ROLES_SHA:
        raise SystemExit(f"role instruction files under {ROLES_DIR} differ from their pin")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        del sys.modules[name]
        raise
    return mod


def assert_new_path(path):
    """An output path of the second run: under olmo3_position_rep2/, never under run 1's folders."""
    p = Path(path)
    if OUT not in p.parts or any(f in p.parts for f in FIRST_OUTS):
        raise SystemExit(f"{path} is not an output path of the second run")
    return p


def require_approval(folder=HERE):
    """Every paid launch waits for the owner's approval of THRESHOLDS.md: approved_hashes.json holds his words, not
    PENDING, and every pinned rule file still has its hash."""
    d = rj(Path(folder) / "approved_hashes.json")
    words = (d.get("approved") or "").strip()
    if not words or words.startswith("PENDING"):
        raise SystemExit("THRESHOLDS.md is not approved yet: approved_hashes.json has 'approved': PENDING")
    bad = [rel for rel, h in d["rule_files"].items() if sha256((Path(folder) / rel).resolve()) != h]
    if bad:
        raise SystemExit(f"a rule file changed after its pin in approved_hashes.json: {bad}")
    return words


def cost_estimate(steps=None):
    steps = list(EST_USD) if steps is None else steps
    lo, hi = sum(EST_USD[s][0] for s in steps), sum(EST_USD[s][1] for s in steps)
    return dict(steps=steps, low_usd=round(lo, 2), high_usd=round(hi, 2),
                whole_run_high_usd=round(sum(v[1] for v in EST_USD.values()), 2), cap_usd=CAP_USD)


def cost_guard(step, n_jobs=3, cap=CAP_USD, say=print):
    est = cost_estimate([step])
    worst = n_jobs * TIMEOUT_S[step] / 60 * USD_PER_GPU_MIN if step in TIMEOUT_S else None
    say(f"cost guard, step {step}: about ${est['low_usd']:.2f} to ${est['high_usd']:.2f}"
        + (f"; hard stop of this launch ${worst:.2f}" if worst else "")
        + f"; whole second run (high) ${est['whole_run_high_usd']:.2f}; cap ${cap:.0f}")
    if est["whole_run_high_usd"] > cap or est["high_usd"] > cap:
        raise SystemExit("the estimate is above the cap; no job was started")
    return est


# ---------- questions and items

def first_ids(path=QUESTIONS_40):
    ids = rj(path)
    if len(ids) != 40 or len(set(ids)) != 40:
        raise SystemExit("questions_40.json must hold 40 unique ids")
    return list(ids)


def repeat_ids(path=REPEAT, bank_path=BANK, used=None):
    """QUESTIONS_REPEAT.json, checked against its rule (261113_self_entropy THRESHOLDS.md line 52) and the bank: the
    bank of 240 without the 40 used ids, sorted, shuffled with random.Random(20261113), the first 40, sorted."""
    rec = rj(path)
    bank = [json.loads(line)["question"] for line in open(bank_path)]
    used = first_ids() if used is None else used
    rest = sorted(set(range(len(bank))) - set(used))
    random.Random(20261113).shuffle(rest)
    if rec["seed"] != 20261113 or sorted(rest[:40]) != rec["ids"] or len(bank) != 240:
        raise SystemExit("QUESTIONS_REPEAT.json does not follow its rule")
    if any(bank[i] != rec["questions"][str(i)] for i in rec["ids"]):
        raise SystemExit("QUESTIONS_REPEAT.json texts differ from the bank")
    if set(rec["ids"]) & set(used):
        raise SystemExit("the repeat questions overlap run 1's questions")
    return list(rec["ids"])


QUESTION_SET = {"which": "repeat"}  # "first" gives run 1's questions through the same code path (tests, checks)


def patch_questions(R):
    """rows.load_questions returns the repeat ids when it is asked for questions_40.json (pod A's build_items and
    olmo3_run.bare_items ask for that file). Any other file is read as before."""
    if getattr(R.load_questions, "_rep2", False):
        return
    olmo2_load = R.load_questions

    def load_questions(path, n=40):
        if Path(path).name == QUESTIONS_40.name and Path(path).resolve() == QUESTIONS_40.resolve():
            ids = olmo2_load(path, n)
            return ids if QUESTION_SET["which"] == "first" else repeat_ids(used=ids)
        return olmo2_load(path, n)

    load_questions._rep2 = True
    R.load_questions = load_questions


@contextlib.contextmanager
def question_set(which):
    keep = QUESTION_SET["which"]
    QUESTION_SET["which"] = which
    try:
        yield
    finally:
        QUESTION_SET["which"] = keep


def gen_module():
    """olmo3_run (pinned, unchanged), set for the second run: questions and code hashes."""
    M = sys.modules.get("olmo3_run")
    if M is not None and getattr(M, "_rep2", False):
        return M
    check_code_pins()
    M = _load("olmo3_run", OLMO3_RUN)
    run1_load, run1_code = M.load_olmo3, M.code_hashes

    def load_olmo3(stage, variant):
        W, G = run1_load(stage, variant)
        patch_questions(G.R)
        return W, G

    def code_hashes(W):
        return dict(run1_code(W), rep2_position_py=sha256(Path(__file__)), questions_repeat_json=sha256(REPEAT))

    M.load_olmo3, M.code_hashes, M._rep2 = load_olmo3, code_hashes, True
    return M


def planned_keys(variant, which="repeat"):
    """(keys in grid order, freeze_grid hash) of one stage's run, built by pod A's build_items through olmo3_run."""
    M = gen_module()
    W, G = M.load_olmo3("sft", variant)
    with question_set(which):
        items = G.build_items(G.ROLE_SETS["full" if variant == "main" else "bare"], N_REP)
    return G.R.freeze_grid(it["key"] for it in items)


def key_report():
    """Counts, grid hashes and overlaps of the two runs' keys (no tokenizer)."""
    out = {}
    for v in VARIANTS:
        k2, h2 = planned_keys(v, "repeat")
        k1, h1 = planned_keys(v, "first")
        p2, p1 = [json.loads(k) for k in k2], [json.loads(k) for k in k1]
        out[v] = dict(n_run2=len(k2), n_run1=len(k1), grid_run2=h2, grid_run1_prefix=h1[:12],
                      run1_grid_reproduced=h1[:12] == FIRST_GRID_PREFIX[v], run2_grid_as_pinned=h2 == EXPECTED_GRID[v],
                      overlap=len(set(k1) & set(k2)),
                      same_roles=sorted({p[0] for p in p1}) == sorted({p[0] for p in p2}),
                      same_formats=sorted({p[1] for p in p1}) == sorted({p[1] for p in p2}),
                      same_wordings=sorted({p[2] for p in p1}) == sorted({p[2] for p in p2}),
                      same_replicates=sorted({p[4] for p in p1}) == sorted({p[4] for p in p2}) == list(range(N_REP)),
                      run2_questions_are_repeat=sorted({p[3] for p in p2}) == repeat_ids(),
                      run1_questions_are_first=sorted({p[3] for p in p1}) == sorted(first_ids()))
    want = {"main": N_MAIN, "bare": N_BARE}
    out["all_ok"] = all(out[v]["n_run2"] == want[v] and out[v]["run1_grid_reproduced"] and out[v]["run2_grid_as_pinned"]
                        and out[v]["overlap"] == 0 and out[v]["same_roles"] and out[v]["same_formats"]
                        and out[v]["same_wordings"] and out[v]["same_replicates"] and out[v]["run2_questions_are_repeat"]
                        and out[v]["run1_questions_are_first"] for v in VARIANTS)
    return out


def run_main(mod, prog, argv):
    keep = sys.argv
    sys.argv = [prog] + list(argv)
    try:
        mod.main()
    finally:
        sys.argv = keep


def cmd_gen(a, rest):
    out = assert_new_path(Path(a.out).resolve())
    rest = list(rest) + (["--limit", str(a.limit)] if a.limit else [])  # --limit is parsed by this file's parser
    M = gen_module()
    run_main(M, "olmo3_run.py", ["--stage", a.stage, "--variant", a.variant, "gen", "--out", str(out)] + rest)
    W = M.load_wrapper()
    write_json(out.parent / f"{out.name}.rep2.json",
               dict(order=ORDER_ID, stage=a.stage, variant=a.variant, out=str(out), args=rest,
                    questions="QUESTIONS_REPEAT.json", question_ids=repeat_ids(), code=M.code_hashes(W)))


def cmd_gates(a):
    run = assert_new_path(Path(a.run).resolve())
    run_main(gen_module(), "olmo3_run.py", ["--stage", a.stage, "--variant", a.variant, "gates", "--run", str(run)])


def cmd_inputs(a):
    """The exact model inputs of one stage, both variants, rendered by the run's own code with the stage's tokenizer
    (pod A's render as olmo3_run sets it): one prompt for each role and wording (first repeat question, replicate 0),
    and two bare prompts; plus the checks of these inputs."""
    from transformers import AutoTokenizer
    M = gen_module()
    out = assert_new_path(Path(a.out).resolve())
    out.mkdir(parents=True, exist_ok=True)
    q0 = repeat_ids()[0]
    bank = [json.loads(line)["question"] for line in open(BANK)]
    text, facts = [], dict(stage=a.stage, order=ORDER_ID, variants={})
    for v in VARIANTS:
        W, G = M.load_olmo3(a.stage, v)
        tok = AutoTokenizer.from_pretrained(G.MODEL, revision=G.REVISION)
        args = W.gen_args(["--out", str(out / "unused"), "--roles", "full" if v == "main" else "bare"])
        items = W.planned_items(G, tok, args)  # olmo3_run.render: its asserts are the start and end checks
        keys, grid = G.R.freeze_grid(sorted(it["key"] for it in items))
        decoded = {it["key"]: tok.decode(it["prompt_ids"]) for it in items}
        if v == "main":
            show = [G.R.item_key(r, G.FORMAT, w, q0, 0) for r in G.ROLE_SETS["full"] for w in range(5)]
        else:
            show = [G.R.item_key("default", G.FORMAT, 0, q, 0) for q in repeat_ids()[:2]]
        start = tok.convert_tokens_to_ids("<|im_start|>")
        qs = {json.loads(k)[3] for k in decoded}
        f = dict(n_items=len(items), grid_sorted_keys_sha256=grid, questions_are_repeat=sorted(qs) == repeat_ids(),
                 all_start_im_start=all(it["prompt_ids"][0] == start for it in items),
                 no_eos_in_prompts=all(tok.eos_token_id not in it["prompt_ids"] for it in items),
                 question_text_in_every_prompt=all(bank[json.loads(k)[3]] in t for k, t in decoded.items()),
                 model=G.MODEL, revision=G.REVISION)
        if v == "main":
            d0 = [t for k, t in decoded.items() if json.loads(k)[0] == "default" and json.loads(k)[2] == 0]
            f["default_w0_has_added_system_prompt"] = bool(d0) and all(ADDED_SYSTEM in t for t in d0)
            f["no_unfilled_model_name"] = all("{model_name}" not in t for t in decoded.values())
        else:
            f["bare_has_no_system_block"] = all("<|im_start|>system" not in t for t in decoded.values())
        facts["variants"][v] = f
        text += [f"===== {a.stage} {v} {k} =====\n{decoded[k]}<<END>>\n\n" for k in show]
    head = (f"SECOND RUN of OLMo-3 Position ({ORDER_ID}): the exact model inputs of stage {a.stage}, as rendered by "
            f"the run's code. Questions: QUESTIONS_REPEAT.json (not run 1's questions). <<END>> marks the end of the "
            f"input; the model writes after it.\n\n")
    (out / f"inputs_{a.stage}.txt").write_text(head + "".join(text))
    write_json(out / f"inputs_{a.stage}.json", facts)
    print(json.dumps(facts, indent=1))


# ---------- length control and analysis: olmo3_position (pinned, unchanged), set for the second run

def receipt_files(path):
    """{volume source path: sha256} of a verified HF receipt."""
    rec = rj(path)
    if not rec.get("verified") or rec.get("n_match") != rec.get("n_files"):
        raise SystemExit(f"{path}: the HF receipt is not verified")
    return {f["source"]: f["sha256"] for f in rec["files"] if f["match"]}


def receipt_sums(path=HF_RECEIPT_GEN):
    """{volume run dir: sha256 of its SHA256SUMS.txt} from this run's generation receipt (olmo3_position's format)."""
    return {str(Path(src).parent): h for src, h in receipt_files(path).items() if src.endswith("/SHA256SUMS.txt")}


def position_module():
    M = sys.modules.get("olmo3_position")
    if M is not None and getattr(M, "_rep2", False):
        return M
    check_code_pins()
    P = _load("olmo3_position", POSITION)
    run1_analysis = P.analysis_module
    P.RUN = OUT + "/gen/{stage}_{variant}_full"
    P.LENGTH, P.ANALYSIS, P.OUT = LENGTH, ANALYSIS, OUT
    P.receipt_sums = lambda: receipt_sums(HF_RECEIPT_GEN)

    def analysis_module(root):
        A = run1_analysis(root)
        A.CODE = dict(A.CODE, rep2_position_py=Path(__file__).resolve(), hf_receipt_rep2_gen_json=HF_RECEIPT_GEN,
                      hf_receipt_rep2_length_json=HF_RECEIPT_LENGTH)
        A.check_inputs = make_check_inputs(A)
        A._rep2 = True
        return A

    P.analysis_module, P._rep2 = analysis_module, True
    return P


def make_check_inputs(A, receipts=(HF_RECEIPT_GEN, HF_RECEIPT_LENGTH)):
    def check_inputs(r, _receipts=None, volume_root="/out"):
        """Rules v1.2 line 66: the SHA-256 of every input equals its HF receipt (generation and length control)."""
        expected = {}
        for p in receipts:
            expected.update(receipt_files(p))
        got = {}
        for f in A.input_files(r):
            key = str(Path(volume_root) / Path(f).relative_to(r))
            if key not in expected:
                raise A.InputError(f"no HF receipt hash for {key}")
            h = A.sha256(f)
            if h != expected[key]:
                raise A.InputError(f"SHA-256 differs from the HF receipt: {key}")
            got[str(f)] = h
        return got
    return check_inputs


def check_bare_inputs(root, receipts=(HF_RECEIPT_GEN, HF_RECEIPT_LENGTH)):
    expected = {}
    for p in receipts:
        expected.update(receipt_files(p))
    bad = []
    for s in STAGES:
        for rel in ([GEN.format(stage=s, variant="bare", tag="full") + f"/{n}" for n in
                     ("rows.jsonl", "reply_mean_acts.npy", "manifest.json")]
                    + [LENGTH.format(variant="bare", stage=s) + f"/{n}" for n in
                       ("first16_acts.npy", "keys.json", "manifest.json")]):
            if expected.get("/out/" + rel) != sha256(Path(root) / rel):
                bad.append(rel)
    if bad:
        raise SystemExit(f"bare inputs without a matching HF receipt hash: {bad}")


def cmd_length(a):
    P = position_module()
    ns = argparse.Namespace(stage=a.stage, variant=a.variant, root=a.root, device=a.device, batch_size=a.batch_size,
                            limit=a.limit)
    out = Path(a.root) / P.LENGTH.format(variant=a.variant, stage=a.stage)
    assert_new_path(out)
    P.cmd_length(ns)
    out = out.parent / f"{a.stage}_smoke" if a.limit else out
    write_json(out / "rep2.json", dict(order=ORDER_ID, rep2_position_py=sha256(Path(__file__)),
                                       hf_receipt_gen=sha256(HF_RECEIPT_GEN)))


def versions():
    import platform

    import numpy
    import pandas
    import scipy
    import sklearn
    import tokenizers
    import torch
    import transformers
    return dict(python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__, pandas=pandas.__version__, torch=torch.__version__,
                transformers=transformers.__version__, tokenizers=tokenizers.__version__)


def cmd_analysis(a):
    P = position_module()
    A = P.analysis_module(a.root)
    out = assert_new_path(Path(a.root) / ANALYSIS)
    if a.what == "prep":
        if (out / "prep.json").exists():
            print(f"{out}/prep.json exists; prep ran once (skipped)")
            return
        from transformers import AutoTokenizer
        st = P.entries()
        toks = {s: AutoTokenizer.from_pretrained(st[s]["repo"], revision=st[s]["revision"], local_files_only=True)
                for s in A.STAGES}
        runtime = dict(versions=versions(), tokenizers={s: dict(repo=st[s]["repo"], revision=st[s]["revision"])
                                                        for s in A.STAGES})
        print("prep:", json.dumps(A.prep(a.root, out, [], toks, runtime=runtime), default=str), flush=True)
    elif a.what == "source":
        if not A.source_problem(out, A.read_prep(out), a.stage, a.view, a.feature):
            print(f"source {a.stage}_{a.view}_{a.feature} is complete (skipped)")
            return
        print(json.dumps(A.source(a.root, out, a.stage, a.view, a.feature, runtime=dict(versions=versions()))))
    elif a.what == "power":
        pw = A.power(out)
        print(json.dumps(dict(passed=pw["passed"], P3={k: v["smallest_with_80pct"] for k, v in pw["P3"].items()})))
    elif a.what == "measure":
        rec = A.measure(out)
        print(json.dumps({k: v["reading"] for k, v in rec["confirmatory"].items()}, indent=1))
    elif a.what == "bare":
        check_bare_inputs(a.root)
        P.cmd_bare(argparse.Namespace(root=a.root))
    elif a.what == "control":
        cmd_control(A, a.root, out)
    else:
        raise SystemExit("analysis: prep, source, power, measure, bare or control")


# ---------- positive control: a planted default at a known place on the axis

def plant(meta, role, reps=PLANT_REPS, default="default"):
    """Indices of the rows kept and their meta: the real default rows are left out, and the replicates `reps` of
    `role` become the default cloud. The role keeps its other replicates."""
    keep, out = [], []
    for i, r in enumerate(meta):
        if r["role"] == default:
            continue
        keep.append(i)
        out.append(dict(r, role=default) if r["role"] == role and r["replicate"] in reps else dict(r))
    import numpy as np
    return np.array(keep), out


def role_as_default(cs, j):
    """The cell sums with the default slot holding role j's sums, so that the unchanged CR.position gives role j's
    own split-half position with the same axis, splits and units as the default's."""
    d = len(cs["clouds"]) - 1
    S1, S2, N = cs["S1"].copy(), cs["S2"].copy(), cs["N"].copy()
    S1[d], S2[d], N[d] = cs["S1"][j], cs["S2"][j], cs["N"][j]
    return dict(cs, S1=S1, S2=S2, N=N, S1q=S1.sum(2), Nq=N.sum(2))


def signed_profile(A, cs, ref):
    n = len(cs["clouds"]) - 1
    u, prof, _ = A.role_pc1(cs, n)
    u, prof, _ = A.orient(u, prof, cs["clouds"], ref)
    return u, prof


def lowest_role(A, X, meta, mask, ref):
    """The role with the lowest signed projection on the roles-only PC1 (all replicates), at this stage and view."""
    import numpy as np
    cs = A.CR.cell_sums(X, meta, mask)
    _, prof = signed_profile(A, cs, ref)
    return cs["clouds"][int(np.argmin(prof))]


def control_cell(A, X, meta, mask, ref, draws, role, tol=CONTROL_TOL):
    """Plant `role`'s replicates 3 and 4 as the default; the unchanged statistics must put it where `role` sits."""
    import numpy as np
    keep, pm = plant(meta, role)
    Xp, mp = X[keep], np.asarray(mask)[keep]
    rec, arr = A.source_stats(Xp, pm, mp, ref, draws, map_check=False)
    cs = A.CR.cell_sums(Xp, pm, mp)
    n = len(cs["clouds"]) - 1
    j = cs["clouds"].index(role)
    u, prof = signed_profile(A, cs, ref)
    splits = A.fixed_splits(cs["S1"].shape[1])
    target = float(np.mean([A.CR.position(role_as_default(cs, j), a, b, np.arange(n), u) for a, b in splits]))
    point = rec["point"]["position"]
    lo, hi = A.interval(arr["position"], A.CONF)
    return dict(role=role, planted_replicates=list(PLANT_REPS), n_planted_rows=int(cs["N"][-1].sum()),
                point=point, target=target, error=point - target, tolerance=tol, found=bool(abs(point - target) <= tol),
                ci995=[lo, hi], frozen_rule_reading=A.reading_position(lo, hi, point),
                lu_scaled=rec["lu"]["scaled_position"], lu_target=float((prof[j] - prof.min()) / (prof.max() - prof.min())),
                profile_corr=rec["profile_corr"], dropped_share=rec["dropped_share"])


def cmd_control(A, root, out):
    """THRESHOLDS.md here, "Positive control": each stage and view at state 17, two planted defaults."""
    import numpy as np
    prep = A.read_prep(out, ("valid.npy", "meta.json", "mask_first16.npy", "reference_profile.npy", "draws.npz"))
    meta0 = rj(out / "meta.json")
    valid, m16 = np.load(out / "valid.npy"), np.load(out / "mask_first16.npy")
    ref, draws = np.load(out / "reference_profile.npy"), dict(np.load(out / "draws.npz"))
    cells = {}
    for s in STAGES:
        v_s = valid[A.STAGES.index(s)]
        meta = [dict(r, valid=bool(v)) for r, v in zip(meta0, v_s)]
        for view in VIEWS:
            f = out / "control" / f"{s}_{view}.json"
            if f.exists() and rj(f).get("fingerprint") == prep["fingerprint"] and rj(f).get("code") == A.code_hashes():
                cells[f"{s}_{view}"] = rj(f)
                continue
            X = A.load_features(root, out, s, view, f"s{A.STATE}")
            mask = v_s if view == "full" else v_s & m16
            low = lowest_role(A, X, meta, mask, ref)
            rec = dict(stage=s, view=view, fingerprint=prep["fingerprint"], code=A.code_hashes(),
                       high=control_cell(A, X, meta, mask, ref, draws, "assistant"),
                       low=control_cell(A, X, meta, mask, ref, draws, low))
            write_json(f, rec)
            cells[f"{s}_{view}"] = rec
            print(s, view, {k: (rec[k]["role"], round(rec[k]["error"], 3), rec[k]["found"]) for k in ("high", "low")},
                  flush=True)
    res = dict(rule="THRESHOLDS.md here, Positive control", tolerance=CONTROL_TOL, cells=cells,
               all_found=all(c[k]["found"] for c in cells.values() for k in ("high", "low")),
               n_cells=len(cells), fingerprint=prep["fingerprint"])
    write_json(out / "control.json", res)
    print("positive control: all found", res["all_found"])
    return res


def control_dry_run(n_draws=200, seed=11):
    """The positive control on synthetic clouds, through the unchanged analysis code (no model data). It tests the
    code path only: a planted default must be found where its role sits."""
    import numpy as np
    A = _load("rep2_dry_analysis", Q / "261112_stage_own_replies/analysis_v12.py")
    rng = np.random.default_rng(seed)
    roles = [r for r in ROLE_NAMES if r != "default"]
    nq, nw, dim = 40, 5, 12
    centre = {r: rng.normal(0, 1.0, dim) for r in roles}
    centre["assistant"] = centre["assistant"] + 3.0 * np.eye(dim)[0]
    centre["default"] = centre["assistant"] * 0.5
    qeff = rng.normal(0, 0.3, (nq, dim))
    meta, rows = [], []
    for r in roles + ["default"]:
        for w in range(nw):
            for q in range(nq):
                for k in range(N_REP):
                    meta.append(dict(role=r, format="chat", wording=w, question=q, replicate=k, valid=True))
                    rows.append(centre[r] + qeff[q] + rng.normal(0, 0.6, dim))
    X, mask = np.array(rows), np.ones(len(rows), bool)
    cs = A.CR.cell_sums(X, meta, mask)
    _, ref = signed_profile(A, cs, None)
    draws = A.make_draws(len(roles), nq, n=n_draws)
    low = lowest_role(A, X, meta, mask, ref)
    cells = {k: control_cell(A, X, meta, mask, ref, draws, role) for k, role in (("high", "assistant"), ("low", low))}
    shifted = X.copy()  # a planted default moved by 3 role SD must be "not found"
    sd = float(np.std(ref, ddof=1))
    u, _ = signed_profile(A, cs, ref)
    is_plant = np.array([m["role"] == "assistant" and m["replicate"] in PLANT_REPS for m in meta])
    shifted[is_plant] += 3 * sd * u
    moved = control_cell(A, shifted, meta, mask, ref, draws, "assistant")
    return dict(note="synthetic clouds; tests the code path, not the model", cells=cells,
                all_found=all(c["found"] for c in cells.values()), shifted_by_3_role_sd_not_found=not moved["found"],
                shifted_error=moved["error"])


# ---------- power design on run 1's data (Modal CPU; the arrays are on the volume, not on this VM)

def run1_analysis(root):
    """olmo3_position's analysis for run 1, unchanged and unpatched (run 1 paths). Read only."""
    check_code_pins()
    P1 = _load("rep2_run1_position", POSITION)
    return P1.analysis_module(root)


def design_source(root, stage, view, out_dir):
    """One source of run 1 at state 17: the position draws under three draw sets. crossed = run 1's own draws (must
    reproduce run 1's source arrays); questions_only = the same question draws, roles fixed; roles_only = the same
    role draws, plain question halves with no resampling."""
    import numpy as np
    A = run1_analysis(root)
    first = Path(root) / FIRST_ANALYSIS
    A.read_prep(first, ("valid.npy", "meta.json", "mask_first16.npy", "reference_profile.npy", "draws.npz"))
    valid = np.load(first / "valid.npy")[A.STAGES.index(stage)]
    meta = [dict(r, valid=bool(v)) for r, v in zip(rj(first / "meta.json"), valid)]
    mask = valid if view == "full" else valid & np.load(first / "mask_first16.npy")
    ref, draws = np.load(first / "reference_profile.npy"), dict(np.load(first / "draws.npz"))
    X = A.load_features(root, first, stage, view, f"s{A.STATE}")
    cs = A.CR.cell_sums(X, meta, mask)
    u, _ = signed_profile(A, cs, None if (stage, view) == ("instruct", "full") else ref)
    n_d, n_roles, nq = len(draws["role_idx"]), len(cs["clouds"]) - 1, cs["S1"].shape[1]
    rng = np.random.default_rng(A.SEED + 7)
    halves = [np.isin(np.arange(nq), rng.permutation(nq)[: nq // 2]).astype(float) for _ in range(n_d)]
    sets = dict(crossed=draws,
                questions_only=dict(role_idx=np.tile(np.arange(n_roles), (n_d, 1)), wa=draws["wa"], wb=draws["wb"]),
                roles_only=dict(role_idx=draws["role_idx"], wa=np.array(halves), wb=1.0 - np.array(halves)))
    pos = {k: A.draw_stats(cs, u, d)[0] for k, d in sets.items()}
    run1 = np.load(first / "sources" / f"{stage}_{view}_s{A.STATE}.npz")["position"]
    same = bool(np.allclose(pos["crossed"], run1, atol=1e-9, equal_nan=True))
    out = Path(out_dir)
    assert_new_path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{stage}_{view}.npz", **pos)
    write_json(out / f"{stage}_{view}.json", dict(stage=stage, view=view, crossed_equals_run1_source=same,
                                                  arrays_sha256=sha256(out / f"{stage}_{view}.npz"),
                                                  code=dict(rep2_position_py=sha256(Path(__file__)))))
    print(stage, view, "crossed draws reproduce run 1:", same, flush=True)
    if not same:
        raise SystemExit("the crossed draws do not reproduce run 1's source arrays")


def project(d, var_c, var_q, var_r, fq, fr):
    """Scale the centred draws so their variance is the projected one (variance components, additive; inferred)."""
    import numpy as np
    med = np.nanmedian(d)
    v = max(var_c - (1 - fq) * var_q - (1 - fr) * var_r, 0.05 * var_c)
    return med + (d - med) * np.sqrt(v / var_c)


def design_combine(root, out_dir):
    import numpy as np
    A = run1_analysis(root)
    out = Path(out_dir)
    src = {(s, v): dict(np.load(out / f"{s}_{v}.npz")) for s in STAGES for v in VIEWS}
    ok = all(rj(out / f"{s}_{v}.json")["crossed_equals_run1_source"] for s in STAGES for v in VIEWS)
    res = dict(rule="THRESHOLDS.md here, Power; P3 as rules v1.2 line 95 (analysis_v12.p3_rates)", grid=list(DESIGN_GRID),
               crossed_reproduces_run1=ok, pairs={},
               note="Variance shares come from run 1's draws. The designs are projections by variance scaling "
                    "(inferred), not new samples.")
    run1_p3 = rj(Path(root) / FIRST_ANALYSIS / "power.json")["P3"]
    for a, b in PAIRS:
        d = {k: {v: src[(b, v)][k] - src[(a, v)][k] for v in VIEWS} for k in ("crossed", "questions_only", "roles_only")}
        var = {k: {v: float(np.nanvar(d[k][v])) for v in VIEWS} for k in d}
        p3 = {"as run 1 (crossed)": A.p3_rates(d["crossed"]["full"], d["crossed"]["first16"], DESIGN_GRID),
              "fixed role set (questions only)": A.p3_rates(d["questions_only"]["full"], d["questions_only"]["first16"],
                                                            DESIGN_GRID)}
        for name, (fq, fr) in DESIGNS.items():
            dp = {v: project(d["crossed"][v], var["crossed"][v], var["questions_only"][v], var["roles_only"][v], fq, fr)
                  for v in VIEWS}
            p3[name] = A.p3_rates(dp["full"], dp["first16"], DESIGN_GRID)
        check = A.p3_rates(d["crossed"]["full"], d["crossed"]["first16"], A.P3_GRID["position"])
        res["pairs"][f"{a}_to_{b}_position"] = dict(
            variance=var, share_questions={v: var["questions_only"][v] / var["crossed"][v] for v in VIEWS},
            share_roles={v: var["roles_only"][v] / var["crossed"][v] for v in VIEWS},
            run1_p3_reproduced=check["rates"] == run1_p3[f"{a}_to_{b}_position"]["rates"],
            designs={k: dict(smallest_with_80pct=x["smallest_with_80pct"],
                             rate_at_0_17=x["rates"]["0.17"]["rate"]) for k, x in p3.items()})
    write_json(out / "power_design.json", res)
    print(json.dumps({k: {n: x["smallest_with_80pct"] for n, x in v["designs"].items()} for k, v in res["pairs"].items()},
                     indent=1))
    return res


# ---------- local checks after a fetch (CPU; the files the inner-loop gates read)

def sums_of(d):
    return dict(reversed(line.split("  ", 1)) for line in (Path(d) / "SHA256SUMS.txt").read_text().splitlines())


def check_gen(tag, fetched=FETCHED, code=None):
    """Each stage and variant of a generation step (small copies fetched from the volume)."""
    M = gen_module()
    W = M.load_wrapper()
    code = M.code_hashes(W) if code is None else code
    entries = {e["stage"]: e for e in rj(STAGES_JSON)["7b"]}
    planned = {v: planned_keys(v, "repeat")[0] for v in VARIANTS}
    run1 = {v: set(planned_keys(v, "first")[0]) for v in VARIANTS}
    cells = {}
    for s in STAGES:
        for v in VARIANTS:
            d = Path(fetched) / f"gen_{tag}" / f"{s}_{v}"
            f, problems = dict(dir=str(d)), []
            need = ["gates.json", "manifest.json", "grid.json", "SHA256SUMS.txt", "raw_read.md", "stage_receipt.json"]
            missing = [n for n in need if not (d / n).exists()]
            if missing:
                cells[f"{s}_{v}"] = dict(f, problems=[f"missing {missing}"], ok=False)
                continue
            sums, man, gates = sums_of(d), rj(d / "manifest.json"), rj(d / "gates.json")
            grid, rec = rj(d / "grid.json"), rj(d / "stage_receipt.json")
            keys = grid["keys"]
            f.update(gates_passed=bool(gates["passed"]), gates={k: x["pass"] for k, x in gates["gates"].items()},
                     n_rows=man["n_rows"], n_invalid=man["n_invalid"], grid_hash=man["grid_hash"],
                     stop_reasons=man["stop_reasons"], seconds=man["seconds"])
            if not gates["passed"]:
                problems.append("gates G1-G5 did not all pass")
            for n in ("manifest.json", "grid.json"):
                if sha256(d / n) != sums.get(n):
                    problems.append(f"{n} differs from SHA256SUMS.txt")
            if (man["model"], man["revision"]) != (entries[s]["repo"], entries[s]["revision"]):
                problems.append("model or revision differs from stages_olmo3.json")
            if set(keys) & run1[v]:
                problems.append("keys overlap run 1")
            if not set(keys) <= set(planned[v]):
                problems.append("keys outside the planned grid of the second run")
            if tag == "full" and (keys != planned[v] or man["grid_hash"] != EXPECTED_GRID[v]):
                problems.append("the full grid differs from the planned grid")
            if tag == "smoke" and len(keys) != SMOKE_LIMIT:
                problems.append(f"the smoke has {len(keys)} rows, not {SMOKE_LIMIT}")
            if rec.get("code") != code:
                problems.append("the code hashes differ from the current code")
            f["problems"], f["ok"] = problems, not problems
            cells[f"{s}_{v}"] = f
    out = dict(step=tag, order=ORDER_ID, cells=cells, all_passed=all(c["ok"] for c in cells.values()) and len(cells) == 6,
               raw_read_files=[str(Path(fetched) / f"gen_{tag}" / f"{s}_main" / "raw_read.md") for s in STAGES])
    if tag == "smoke":
        inp = {s: Path(fetched) / "gen_smoke" / "inputs" / f"inputs_{s}.json" for s in STAGES}
        facts = {s: rj(p) if p.exists() else None for s, p in inp.items()}
        out["inputs"] = facts
        out["inputs_ok"] = all(x is not None and all(all(v for k, v in fv.items() if isinstance(v, bool))
                                                     for fv in x["variants"].values()) for x in facts.values())
        out["all_passed"] = out["all_passed"] and out["inputs_ok"]
    return out


def check_length(fetched=FETCHED):
    """Each stage and variant of the length control: C0 (length THRESHOLDS.md line 24), rows, inputs."""
    want = {"main": N_MAIN, "bare": N_BARE}
    code = dict(length_control_py=CODE_PINS[Q / "261113_reply_length_control/length_control.py"], rows_py=sha256(ROWS_PY))
    cells = {}
    for s in STAGES:
        for v in VARIANTS:
            d = Path(fetched) / "length" / v / s
            g = Path(fetched) / "gen_full" / f"{s}_{v}"
            problems = []
            if not all((d / n).exists() for n in ("check.json", "manifest.json", "support.json", "SHA256SUMS.txt")):
                cells[f"{s}_{v}"] = dict(problems=["missing files"], ok=False)
                continue
            chk, man, sums = rj(d / "check.json"), rj(d / "manifest.json"), sums_of(d)
            if not (chk["passed"] and man["check_passed"]):
                problems.append("C0 failed")
            if man["n_rows"] != want[v] or man["limit"]:
                problems.append("rows or limit differ")
            gsums = sums_of(g) if (g / "SHA256SUMS.txt").exists() else {}
            if any(man["inputs"]["sha256"][n] != gsums.get(n) for n in ("rows.jsonl", "reply_mean_acts.npy", "manifest.json")):
                problems.append("inputs differ from the generation run's SHA256SUMS.txt")
            if man["code"] != code:
                problems.append("length code differs")
            for n in ("check.json", "manifest.json", "support.json"):
                if sha256(d / n) != sums.get(n):
                    problems.append(f"{n} differs from SHA256SUMS.txt")
            cells[f"{s}_{v}"] = dict(c0={k: dict(min_cos=c["min_cos"], median_cos=c["median_cos"],
                                                 median_rel_norm=c["median_rel_norm"]) for k, c in chk["cells"].items()},
                                     n_rows=man["n_rows"], seconds=man["seconds"], problems=problems, ok=not problems)
    return dict(step="length", cells=cells, all_passed=all(c["ok"] for c in cells.values()) and len(cells) == 6)


# ---------- agreement with run 1

def agree_one(r1, r2):
    if r1 in NO_READING or r2 in NO_READING:
        return "no reading"
    if r1 != r2:
        return "not repeated"
    return "confirmed" if r1 in DIRECTIONAL else "same reading, no claim"


def agreement(first, second):
    """THRESHOLDS.md here, "Repeat rule" (owner must set; proposal from the OLMo-2 Self rules v0.4 lines 124-126 and
    the Identity rules v0.5 lines 132-134)."""
    for name, r in (("run 1", first), ("run 2", second)):
        if r.get("rules") != "THRESHOLDS.md v1.2" or r.get("n_confirmatory") != 10:
            raise SystemExit(f"{name}: not a v1.2 result with 10 tests")
    if set(first["confirmatory"]) != set(second["confirmatory"]):
        raise SystemExit("the two runs have different tests")
    tests = {k: dict(run1=first["confirmatory"][k]["reading"], run2=second["confirmatory"][k]["reading"],
                     result=agree_one(first["confirmatory"][k]["reading"], second["confirmatory"][k]["reading"]))
             for k in sorted(first["confirmatory"], key=lambda x: int(x.split("_")[0]))}
    res = [t["result"] for t in tests.values()]
    return dict(rule="THRESHOLDS.md here, Repeat rule", tests=tests, n_tests=len(tests),
                n_confirmed=res.count("confirmed"), n_not_repeated=res.count("not repeated"),
                n_no_reading=res.count("no reading"), n_same_no_claim=res.count("same reading, no claim"),
                run1_fingerprint=first.get("fingerprint"), run2_fingerprint=second.get("fingerprint"))


# ---------- the free step

def power_evidence():
    """Rules v1.2 line 95 (P3) on run 1's saved power.json; the OLMo-2 size of the SFT-to-DPO position move; the
    OLMo-2 role-count design check (check 1). Saved files only."""
    pw, o2, c1 = rj(FIRST_RESULTS / "power.json"), rj(OLMO2_RESULTS / "results_v12.json"), rj(CHECK1)
    t7 = o2["confirmatory"]["7_position_change_sft_to_dpo"]["views"]
    size = min(abs(t7["full"]["point"]), abs(t7["first16"]["point"]))
    p3 = {k: dict(smallest_with_80pct=v["smallest_with_80pct"],
                  rates={d: dict(increase=x["planted_increase"]["rate"], decrease=x["planted_decrease"]["rate"],
                                 rule_rate=x["rate"]) for d, x in v["rates"].items()})
          for k, v in pw["P3"].items()}
    s2d = p3["sft_to_dpo_position"]
    seen = sorted(float(d) for d, x in s2d["rates"].items() if x["rule_rate"] >= 0.8)
    det20 = c1["detectable_change_between_two_stages"]["20"]["position"]
    z95, z995, z80 = 1.959964, 2.807034, 0.841621
    k = ((z995 + z80) / (z95 + z80)) ** 2
    n_bank = len([p for p in ROLES_DIR.glob("*.json") if p.stem != "default"])
    need95 = 20 * (det20 / size) ** 2
    return dict(
        olmo2_sft_to_dpo_position=dict(full=t7["full"]["point"], first16=t7["first16"]["point"], size_used=size,
                                       source=str(OLMO2_RESULTS / "results_v12.json")),
        run1_p3=p3, run1_p3_source=str(FIRST_RESULTS / "power.json"),
        sft_to_dpo_has_size_in_grid=s2d["smallest_with_80pct"] is not None,
        sft_to_dpo_sizes_seen=seen, sees_olmo2_size=any(x <= size for x in seen),
        check1=dict(detectable_at_20_roles_95pct=det20, source=str(CHECK1),
                    note="OLMo-2 Instruct states (pod A), one stage; 2.8 x sqrt(2) x SE, 95%; roles resampled"),
        roles_needed_95pct=need95, roles_needed_995pct=need95 * k, roles_in_bank=n_bank,
        roles_needed_within_bank=need95 * k <= n_bank,
        detectable_with_all_bank_roles_995pct=det20 * (20 / n_bank) ** 0.5 * k ** 0.5)


def run1_d2():
    r = rj(FIRST_RESULTS / "results_v12.json")
    return {f"{s}_{v}": dict(raw_r=r["report_only"]["sources"][f"{s}_{v}_s17"]["map_gate"]["raw_r"],
                             lo=r["report_only"]["sources"][f"{s}_{v}_s17"]["map_gate"]["lo"])
            for s in STAGES for v in VIEWS}


def run_tests(xml):
    t0 = time.time()
    p = subprocess.run([sys.executable, "-I", "-m", "pytest", "-q", "-p", "no:cacheprovider", str(HERE / "test_rep2.py"),
                        f"--junitxml={xml}"], cwd=REPO, capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin", "HF_HUB_OFFLINE": "1", "REP2_IN_FREE_STEP": "1"})
    import xml.etree.ElementTree as ET
    n = dict(passed=0, failed=0, error=0, skipped=0)
    if Path(xml).exists():
        for tc in ET.parse(xml).getroot().iter("testcase"):
            kinds = {c.tag for c in tc}
            n["failed" if "failure" in kinds else "error" if "error" in kinds else "skipped" if "skipped" in kinds
              else "passed"] += 1
    return dict(exit=p.returncode, seconds=round(time.time() - t0, 1), **n,
                all_passed=p.returncode == 0 and n["failed"] == n["error"] == 0 and n["passed"] > 0,
                summary=p.stdout.strip().splitlines()[-1:] if p.stdout.strip() else [])


def free_step(out, with_tests=True):
    """CPU, no network, no cost. Input checks, the power evidence, run 1's D2, and the positive-control dry run."""
    pins_ok = True
    try:
        check_code_pins()
        check_pins(DATA_PINS)
    except SystemExit as e:
        pins_ok, pin_error = False, str(e)
    else:
        pin_error = None
    rep = repeat_ids()
    rec = dict(step="free", order=ORDER_ID, time=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               pins=dict(all_match=pins_ok, error=pin_error, rows_py_working=ROWS_PY_WORKING_SHA256,
                         rows_py_head=ROWS_PY_HEAD_SHA256),
               questions=dict(rule_ok=True, n=len(rep), ids=rep, disjoint_from_run1=not set(rep) & set(first_ids())),
               keys=key_report(), power=power_evidence(), run1_d2=run1_d2(),
               control_dry=control_dry_run(), cost=cost_estimate())
    if with_tests:
        with tempfile.TemporaryDirectory() as d:
            rec["tests"] = run_tests(Path(d) / "rep2.xml")
    p = rec["power"]
    rec["gate"] = dict(pins=pins_ok, questions=rec["questions"]["disjoint_from_run1"], keys=rec["keys"]["all_ok"],
                       control_dry=rec["control_dry"]["all_found"] and rec["control_dry"]["shifted_by_3_role_sd_not_found"],
                       tests=rec.get("tests", {}).get("all_passed"),
                       p3_sft_to_dpo_has_size=p["sft_to_dpo_has_size_in_grid"], p3_sees_olmo2_size=p["sees_olmo2_size"])
    write_json(out, rec)
    print(json.dumps(rec["gate"], indent=1))
    print(f"P3 run 1, sft_to_dpo_position: smallest at 80% {p['run1_p3']['sft_to_dpo_position']['smallest_with_80pct']}; "
          f"OLMo-2 size {p['olmo2_sft_to_dpo_position']['size_used']:.3f} role SD; roles needed (99.5%) "
          f"{p['roles_needed_995pct']:.0f} of {p['roles_in_bank']} in the bank")
    return rec


# ---------- command line

def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(prog="rep2_position.py")
    ap.add_argument("cmd", choices=["free", "keys", "inputs", "gen", "gates", "length", "analysis", "power-design",
                                    "check", "agree"])
    ap.add_argument("what", nargs="?")
    ap.add_argument("--stage", choices=STAGES)
    ap.add_argument("--variant", choices=VARIANTS)
    ap.add_argument("--view", choices=VIEWS + ("full_m16",))
    ap.add_argument("--feature")
    ap.add_argument("--out")
    ap.add_argument("--run")
    ap.add_argument("--root", default="/out")
    ap.add_argument("--step", choices=["smoke", "full", "length"])
    ap.add_argument("--fetched", default=str(FETCHED))
    ap.add_argument("--second", default=str(FETCHED / "analysis" / "results_v12.json"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-tests", action="store_true")
    a, rest = ap.parse_known_args(argv)
    if a.cmd in ("inputs", "gen", "gates", "length") and not a.stage:
        raise SystemExit(f"{a.cmd} needs --stage (sft, dpo or instruct; the base model has no arm in Position)")
    if a.cmd == "free":
        free_step(a.out or str(RESULTS / "free.json"), with_tests=not a.no_tests)
    elif a.cmd == "keys":
        print(json.dumps(key_report(), indent=1))
    elif a.cmd == "inputs":
        cmd_inputs(a)
    elif a.cmd == "gen":
        cmd_gen(a, rest)
    elif a.cmd == "gates":
        cmd_gates(a)
    elif a.cmd == "length":
        cmd_length(a)
    elif a.cmd == "analysis":
        cmd_analysis(a)
    elif a.cmd == "power-design":
        out = Path(a.root) / POWER_DESIGN
        if a.what == "source":
            design_source(a.root, a.stage, a.view, out)
        elif a.what == "combine":
            design_combine(a.root, out)
        else:
            raise SystemExit("power-design: source or combine")
    elif a.cmd == "check":
        rec = check_gen(a.step, a.fetched) if a.step in ("smoke", "full") else check_length(a.fetched)
        out = Path(a.out) if a.out else RESULTS / f"check_{a.step}.json"
        write_json(out, rec)
        print(f"check {a.step}: all passed {rec['all_passed']}; written to {out}")
    else:
        check_pins(DATA_PINS)
        rec = agreement(rj(FIRST_RESULTS / "results_v12.json"), rj(a.second))
        out = Path(a.out) if a.out else RESULTS / "agreement.json"
        write_json(out, rec)
        for k, t in rec["tests"].items():
            print(f"{k:<40} run 1 {t['run1']:<20} run 2 {t['run2']:<20} {t['result']}")


if __name__ == "__main__":
    main()
