"""Fixed-reply variants of the Instruct prompt-only control (rules: THRESHOLDS.md).

Each stored pod A prompt is followed by one fixed reply from replies.json; the state is the mean over that reply,
pooled with pod A's own function. Forward passes only; no text is generated. The control's extract_c3.py and
inputs/ are used as they are.

  python extract_replies.py --old_c3 ../261112_instruct_prompt_only/run_c3_full --out run_full [--limit 32]   # GPU
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CONTROL = HERE.parent / "261112_instruct_prompt_only"
STATES = [9, 17, 23]
ORDER = ["old", "short", "long", "words", "role"]
OLD_MIN_COS = 0.99
EXAMPLE_ROLES = ["pirate", "toddler", "counselor", "default"]


def control():
    spec = importlib.util.spec_from_file_location("_extract_c3", CONTROL / "extract_c3.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_replies(tok, c3, path=None):
    """Token ids of each reply after the text checks: token count, tokenizer round trip, prefix relations."""
    spec = json.loads((path or HERE / "replies.json").read_text())
    if list(spec) != ORDER:
        raise SystemExit(f"replies.json must hold {ORDER} in this order")
    ids = {}
    for name, r in spec.items():
        ids[name] = tok.encode(r["text"], add_special_tokens=False)
        if tok.decode(ids[name]) != r["text"]:
            raise SystemExit(f"reply {name} does not round-trip through the tokenizer")
        if len(ids[name]) != r["n_tokens"]:
            raise SystemExit(f"reply {name} has {len(ids[name])} tokens, expected {r['n_tokens']}")
    if spec["old"]["text"] != c3.NEUTRAL_SPEECH:
        raise SystemExit("reply old differs from the control's neutral reply")
    if ids["short"] != ids["old"][:len(ids["short"])] or ids["long"][:len(ids["old"])] != ids["old"]:
        raise SystemExit("short must be a prefix of old, and old a prefix of long")
    return spec, ids


def cosines(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


def pool_reply(R, model, prompts, reply_ids, pad, batch_size):
    seqs = [p["prompt_ids"] + reply_ids for p in prompts]
    spans = [[len(p["prompt_ids"]), len(p["prompt_ids"]) + len(reply_ids)] for p in prompts]
    acts = np.zeros((len(seqs), len(STATES), model.config.hidden_size), dtype=np.float32)
    for b0 in range(0, len(seqs), batch_size):
        acts[b0:b0 + batch_size] = R.pool_spans(model, seqs[b0:b0 + batch_size], spans[b0:b0 + batch_size],
                                                pad, layers=STATES)
    if not np.isfinite(acts).all() or np.abs(acts).max() >= 6.0e4:
        raise SystemExit("states are non-finite or do not fit float16")
    return acts


def old_check(acts, stored, stored_states):
    """This job's `old` states against the control's stored states, for each saved state."""
    out = {}
    for i, s in enumerate(STATES):
        cos = cosines(acts[:, i], np.asarray(stored[:len(acts), stored_states.index(s)]))
        out[str(s)] = dict(min=float(cos.min()), median=float(np.median(cos)))
    return out


def examples(tok, prompts, ids):
    """The exact model input of the first prompt of a few roles, for each reply."""
    out = []
    for role in EXAMPLE_ROLES:
        j = next((i for i, p in enumerate(prompts) if p["role"] == role), None)
        if j is None:
            continue
        p = prompts[j]
        for name in ORDER:
            seq = p["prompt_ids"] + ids[name]
            out.append(dict(reply=name, prompt_index=j, role=role, wording=p["wording"], question=p["question"],
                            span=[len(p["prompt_ids"]), len(seq)], input_ids=seq, input_text=tok.decode(seq),
                            span_text=tok.decode(seq[len(p["prompt_ids"]):])))
    return out


def extract(model, tok, R, c3, prompts, check_rows, check_stored, old_stored, out, batch_size):
    """The two checks, then the states of each reply. Returns the manifest fields that depend on the model."""
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    spec, ids = load_replies(tok, c3)
    got = R.pool_spans(model, [c["prompt_ids"] + c["kept_ids"] for c in check_rows],
                       [[len(c["prompt_ids"]), len(c["prompt_ids"]) + len(c["kept_ids"])] for c in check_rows],
                       pad, layers=[c3.CHECK_STATE])[:, 0]
    env = cosines(got, check_stored)
    print("environment check cosines:", np.round(env, 5).tolist(), flush=True)
    if not (env >= c3.CHECK_MIN_COS).all():
        raise SystemExit(f"environment check failed: min cosine {env.min():.4f} < {c3.CHECK_MIN_COS}")
    for p in prompts:
        if not tok.decode(p["prompt_ids"]).endswith("<|assistant|>\n"):
            raise SystemExit(f"prompt {p['role']} {p['wording']} {p['question']} does not end with the assistant opening")
    out.mkdir(parents=True, exist_ok=True)
    seconds, old = {}, None
    for name in ORDER:
        t0 = time.time()
        acts = pool_reply(R, model, prompts, ids[name], pad, batch_size)
        if name == "old":
            old = old_check(acts, old_stored, c3.STATES)
            print("old check:", json.dumps(old), flush=True)
            if min(v["min"] for v in old.values()) < OLD_MIN_COS:
                raise SystemExit(f"old check failed: a cosine with the control's stored states is below {OLD_MIN_COS}")
        else:
            np.save(out / f"acts_{name}.npy", acts.astype(np.float16))
        seconds[name] = round(time.time() - t0, 1)
        print(f"{name}: {len(ids[name])} tokens, {acts.shape}, {seconds[name]}s", flush=True)
    (out / "examples.json").write_text(json.dumps(examples(tok, prompts, ids), indent=1))
    return dict(replies={n: dict(text=spec[n]["text"], ids=ids[n]) for n in ORDER},
                environment_check=dict(state=c3.CHECK_STATE, cosines=env.tolist(), min_required=c3.CHECK_MIN_COS),
                old_check=dict(states=old, min_required=OLD_MIN_COS, n_prompts=len(prompts)),
                seconds_per_reply=seconds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old_c3", required=True, type=Path, help="the control's run_c3_full folder (stored states)")
    ap.add_argument("--old_sums", type=Path, default=CONTROL / "run_c3_full/SHA256SUMS.txt")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import torch
    import transformers
    t0 = time.time()
    c3 = control()
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} exists and is not empty")
    inp = CONTROL / "inputs"
    for line in (inp / "SHA256SUMS.txt").read_text().splitlines():
        h, name = line.split("  ", 1)
        if c3.sha256(inp / name) != h:
            raise SystemExit(f"input {name} does not match its checksum")
    sums = dict(reversed(line.split("  ", 1)) for line in a.old_sums.read_text().splitlines())
    for name in ("c3_acts.npy", "c3_keys.json"):
        if c3.sha256(a.old_c3 / name) != sums[name]:
            raise SystemExit(f"the control's {name} does not match its checksum")
    meta = json.loads((inp / "inputs_meta.json").read_text())
    prompts = [json.loads(line) for line in (inp / "c3_prompts.jsonl").open()]
    keys = [[p["role"], p["format"], p["wording"], p["question"]] for p in prompts]
    if keys != json.loads((a.old_c3 / "c3_keys.json").read_text()):
        raise SystemExit("the prompt order differs from the control's stored states")
    if a.limit:
        prompts, keys = prompts[:a.limit], keys[:a.limit]
    model, tok = c3.load_model(meta, a.device)
    fields = extract(model, tok, c3.rows_module(), c3, prompts, json.loads((inp / "check_rows.json").read_text()),
                     np.load(inp / "check_states.npy"), np.load(a.old_c3 / "c3_acts.npy", mmap_mode="r"),
                     a.out, a.batch_size)
    (a.out / "keys.json").write_text(json.dumps(keys))
    man = dict(model=c3.MODEL, revision=c3.REVISION, dtype="bfloat16", attn_implementation="sdpa", states=STATES,
               n_prompts=len(prompts), limit=a.limit, batch_size=a.batch_size, **fields,
               inputs_sha256=(inp / "SHA256SUMS.txt").read_text(), old_c3_sha256=a.old_sums.read_text(),
               poda_rows_sha256=meta["poda_rows_sha256"],
               code=dict(extract_replies_py=c3.sha256(Path(__file__)), replies_json=c3.sha256(HERE / "replies.json"),
                         extract_c3_py=c3.sha256(CONTROL / "extract_c3.py"), rows_py=c3.sha256(c3.ROWS_PY)),
               versions=dict(torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__,
                             device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else a.device),
               seconds=round(time.time() - t0, 1))
    (a.out / "manifest.json").write_text(json.dumps(man, indent=1))
    files = [f"acts_{n}.npy" for n in ORDER if n != "old"] + ["keys.json", "examples.json", "manifest.json"]
    (a.out / "SHA256SUMS.txt").write_text("".join(f"{c3.sha256(a.out / n)}  {n}\n" for n in files))
    print(f"done: {len(prompts)} prompts, {man['seconds']}s")


if __name__ == "__main__":
    main()
