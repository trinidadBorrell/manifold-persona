"""OLMo-3 7B Instruct line (SFT, DPO, Instruct) writes its own role replies on pod A's grid. Pod A's generator
(../261029_instruct_persona_map/gen_extract.py) and gates run unchanged except for these OLMo-3 settings:

- Native chat template. OLMo-3's template puts no <|endoftext|> at the start (OLMo-2's does), so the start check
  of pod A's render is replaced by an OLMo-3 one.
- A reply ends at the tokenizer's eos, <|endoftext|>: OLMo-3's template ends an assistant message with it, and the
  smoke of 18/11 showed the models end their turn with it. <|im_start|> and <|im_end|> are stop markers. The
  end-of-turn token and the renderer are recorded in the manifest's sampling settings.
- "{model_name}" in the role and default wordings is "Olmo", the model's own name.
- Variant "bare": the default with no system message (wording 0), rendered without the system prompt that the
  OLMo-3 template adds when a chat has none. Its keys use the format "chat_bare". The main grid keeps the
  native template, so default wording 0 there carries the added system prompt.

Pod A's files cannot change for this run (project rule: old research files stay as they are), so the settings are
set on the loaded modules. POD_CODE pins the files they rely on; a changed file stops the run.
Receipts, resume and crash repair are the OLMo-2 wrapper's (../261112_stage_own_replies/stage_run.py).

  python -I olmo3_run.py --stage sft gen --out /abs/run_sft_full                               # 21,000 replies
  python -I olmo3_run.py --stage sft --variant bare gen --out /abs/run_sft_bare                # 200 replies
  python -I olmo3_run.py --stage sft gen --roles canary --limit 40 --out /abs/smoke            # smoke test
  python -I olmo3_run.py --stage sft gates --run /abs/run_sft_full                             # pod A's G1-G5
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
POD_A = HERE.parent / "261029_instruct_persona_map"
OLD = HERE.parent / "261112_stage_own_replies"
STAGES = {e["stage"]: e for e in json.loads((HERE / "stages_olmo3.json").read_text())["7b"]}
CHAT_STAGES = ("sft", "dpo", "instruct")
POD_CODE = {
    POD_A / "gen_extract.py": "fd030a35a7abf7900d5dfe3cdc25ba2a298d3a679a77a75b3099405c9bbcfa8b",
    POD_A / "gates.py": "3ab387f874b362f87374f75a1a129a519be494f81da2344f4fccfe2a7dd31109",
    OLD / "stage_run.py": "4358bdd108ae8b2d313a678d10a913d92a22eddd9570a1bed63fc4d7b1131a4a",
}

MODEL_NAME_FILL = "Olmo"
END_TURN = "<|endoftext|>"
MARKERS = ("<|im_start|>", "<|im_end|>")
GEN_PROMPT = "<|im_start|>assistant\n"
BARE_TEMPLATE = "<|im_start|>user\n{question}<|im_end|>\n" + GEN_PROMPT
BARE_FORMAT = "chat_bare"
RENDERER = "olmo3_run.render: native chat template; bare = BARE_TEMPLATE"


def check_pod_code():
    """Stop if a pod A file that this wrapper relies on differs from the pinned one."""
    bad = [p.name for p, h in POD_CODE.items() if hashlib.sha256(p.read_bytes()).hexdigest() != h]
    if bad:
        raise SystemExit(f"pinned pod A code changed: {bad}; check the OLMo-3 settings still apply, then update POD_CODE")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_wrapper():
    """The OLMo-2 wrapper, for its receipt, resume and repair helpers."""
    return load_module("stage_run", OLD / "stage_run.py")


def bare_items(n_rep, repo=REPO):
    """The default with no system message: wording 0, 40 questions, n_rep replicates."""
    G = sys.modules["gen_extract"]
    R = G.R
    lines = [d["pos"] for d in json.load(open(repo / "refs/assistant-axis/roles/instructions/default.json"))["instruction"]]
    assert lines[0] == "", "default wording 0 must be the empty instruction"
    bank = [json.loads(l)["question"] for l in open(repo / "refs/assistant-axis/extraction_questions.jsonl")]
    qs = R.load_questions(G.HERE.parent / "261008_base_persona_map/questions_40.json")
    return [dict(key=R.item_key("default", BARE_FORMAT, 0, q, r), system="", question=bank[q], bare=True)
            for q in qs for r in range(n_rep)]


def render(tok, items):
    """Prompt ids: the native template, or BARE_TEMPLATE for bare items. Sorted as pod A sorts them."""
    G = sys.modules["gen_extract"]
    assert tok.eos_token == END_TURN, f"the tokenizer's eos is {tok.eos_token!r}, not {END_TURN!r}"
    start = tok.convert_tokens_to_ids("<|im_start|>")
    eot = tok.eos_token_id
    gen_prompt = tok.encode(GEN_PROMPT, add_special_tokens=False)
    for it in items:
        if it.get("bare"):
            ids = tok.encode(BARE_TEMPLATE.format(question=it["question"]), add_special_tokens=False)
        else:
            ids = tok.apply_chat_template(G.messages(it), add_generation_prompt=True, tokenize=True)
        ids = list(ids)
        assert ids[0] == start and eot not in ids, it["key"]
        assert ids[-len(gen_prompt):] == gen_prompt, it["key"]
        it["prompt_ids"] = ids
    return sorted(items, key=lambda it: (len(it["prompt_ids"]), it["key"]))


def load_olmo3(stage, variant):
    """Pod A's gen_extract with this stage's model and the OLMo-3 settings above."""
    check_pod_code()
    W = load_wrapper()
    G = W.load_pod_a("sft")  # registers pod A's gen_extract; model and revision are replaced next
    entry = STAGES[stage]
    G.MODEL, G.REVISION = entry["repo"], entry["revision"]
    G.MODEL_NAME_FILL, G.MARKERS = MODEL_NAME_FILL, MARKERS
    G.render = render
    settings = getattr(G.R, "_olmo3_original_settings", None) or G.R.sampling_settings
    G.R._olmo3_original_settings = settings
    G.R.sampling_settings = lambda *a: dict(settings(*a), end_turn=END_TURN, renderer=RENDERER)
    if variant == "bare":
        G.FORMAT = BARE_FORMAT
        G.build_items = lambda roles, n_rep, repo=REPO: bare_items(n_rep, repo)
        G.ROLE_SETS = dict(G.ROLE_SETS, bare=["default"])
    return W, G


def code_hashes(W):
    return dict(W.code_hashes(), olmo3_run_py=W.sha256_file(__file__),
                stages_olmo3_json=W.sha256_file(HERE / "stages_olmo3.json"))


def runtime_mismatch(old, new):
    """Runtime fields that differ between two receipts. The GPU card form is recorded but not compared: Modal
    serves an "A100-80GB" request as PCIe or SXM4, and the card form did not change states in the OLMo-2 runs."""
    return sorted(k for k in (set(old) | set(new)) - {"device"} if old.get(k) != new.get(k))


def make_receipt(W, stage, variant, G, items, args):
    blob = json.dumps([[it["key"], it["prompt_ids"]] for it in sorted(items, key=lambda it: it["key"])])
    return dict(stage=stage, variant=variant, model=G.MODEL, revision=G.REVISION, roles=args.roles,
                replicates=args.replicates, limit=args.limit, batch_size=args.batch_size, n_items=len(items),
                model_name_fill=G.MODEL_NAME_FILL, markers=list(G.MARKERS), end_turn=END_TURN,
                prompts_sha256=hashlib.sha256(blob.encode()).hexdigest(), code=code_hashes(W), runtime=W.runtime())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=CHAT_STAGES)
    ap.add_argument("--variant", default="main", choices=["main", "bare"])
    ap.add_argument("cmd", choices=["gen", "gates"])
    a, rest = ap.parse_known_args()
    for flag in ("--out", "--run"):
        if flag in rest:
            i = rest.index(flag) + 1
            rest[i] = str(Path(rest[i]).resolve())
    if a.variant == "bare" and a.cmd == "gen":
        if "--roles" not in rest:
            rest += ["--roles", "bare"]
        elif rest[rest.index("--roles") + 1] != "bare":
            raise SystemExit("the bare variant has one role set: leave out --roles or pass --roles bare")
    W, G = load_olmo3(a.stage, a.variant)
    record = dict(stage=a.stage, variant=a.variant, model=G.MODEL, revision=G.REVISION, cmd=a.cmd, args=rest,
                  code=code_hashes(W))
    print(json.dumps(record), flush=True)
    if a.cmd == "gen":
        args = W.gen_args(rest)
        out = Path(args.out)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(G.MODEL, revision=G.REVISION)
        items = W.planned_items(G, tok, args)
        state = W.check_receipt(out, make_receipt(W, a.stage, a.variant, G, items, args))
        repairs = W.repair_partial(out, items, args.batch_size, G.R.row_key) if state == "resume" else []
        print(json.dumps(dict(start=state, repairs=repairs)), flush=True)
        sys.argv = [str(POD_A / "gen_extract.py")] + rest
        G.main()
        if (out / "manifest.json").exists():
            (out / "olmo3_run.json").write_text(json.dumps(dict(record, start=state, repairs=repairs), indent=1))
    else:
        gates = load_module("poda_gates", POD_A / "gates.py")
        sys.argv = [str(POD_A / "gates.py")] + rest
        gates.main()


if __name__ == "__main__":
    main()
