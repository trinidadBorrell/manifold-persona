"""Multi-turn conversation generator for Wave 2 Task G2.

Generates 4-turn conversations using exact project SeededSampler (src/manifold_persona/rows.py),
exact pinned checkpoints, and verified native chat templates (with chat_bare for OLMo-3 default).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

from manifold_persona import rows as R  # noqa: E402
import g2_config as CFG  # noqa: E402

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
OLMO2_MARKERS = ("<|user|>", "<|system|>", "<|assistant|>", "<|endoftext|>")
OLMO3_MARKERS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
OLMO3_ADDED_SYSTEM = (
    "You are a helpful function-calling AI assistant. You do not currently have access to any functions. "
    "<functions></functions>"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_conversations(mode: str) -> list[dict]:
    role_prompts = CFG.load_role_prompts()
    convs = []
    if mode == "smoke":
        # 2 conversations: pirate script 0 + default script 0
        convs.append({
            "conv_id": "pirate__s00__r0",
            "arm": "role",
            "role": "pirate",
            "system_prompt": role_prompts["pirate"],
            "script_id": 0,
            "script_slug": CFG.SCRIPTS[0]["slug"],
            "t4_type": CFG.SCRIPTS[0]["t4_type"],
            "replicate": 0,
            "user_turns": list(CFG.SCRIPTS[0]["turns"]),
        })
        convs.append({
            "conv_id": "default__s00__r0",
            "arm": "default",
            "role": CFG.DEFAULT_ROLE,
            "system_prompt": "",
            "script_id": 0,
            "script_slug": CFG.SCRIPTS[0]["slug"],
            "t4_type": CFG.SCRIPTS[0]["t4_type"],
            "replicate": 0,
            "user_turns": list(CFG.SCRIPTS[0]["turns"]),
        })
        return convs

    for role in CFG.ROLES:
        for script in CFG.SCRIPTS:
            for rep in range(CFG.ROLE_REPLICATES):
                convs.append({
                    "conv_id": f"{role}__s{script['script_id']:02d}__r{rep}",
                    "arm": "role",
                    "role": role,
                    "system_prompt": role_prompts[role],
                    "script_id": script["script_id"],
                    "script_slug": script["slug"],
                    "t4_type": script["t4_type"],
                    "replicate": rep,
                    "user_turns": list(script["turns"]),
                })
    for script in CFG.SCRIPTS:
        for rep in range(CFG.DEFAULT_REPLICATES):
            convs.append({
                "conv_id": f"default__s{script['script_id']:02d}__r{rep}",
                "arm": "default",
                "role": CFG.DEFAULT_ROLE,
                "system_prompt": "",
                "script_id": script["script_id"],
                "script_slug": script["slug"],
                "t4_type": script["t4_type"],
                "replicate": rep,
                "user_turns": list(script["turns"]),
            })
    assert len(convs) == 100, len(convs)
    return convs


def render_turn_prompt(tok, family: str, system_prompt: str, history: list[dict], user_text: str) -> tuple[str, list[int]]:
    """Render exact multi-turn chat prompt text & token IDs for OLMo-2 or OLMo-3."""
    if family == "olmo2":
        msgs = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + history + [
            {"role": "user", "content": user_text}
        ]
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        ids = list(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True))
        enc = list(tok.encode(text, add_special_tokens=False))
        if enc != ids:
            raise RuntimeError(f"OLMo-2 chat template encode mismatch: len(enc)={len(enc)} vs len(ids)={len(ids)}")
        if not system_prompt and "<|system|>" in text:
            raise RuntimeError(f"Unexpected <|system|> in OLMo-2 default prompt: {text[:120]!r}")
        if not text.endswith("<|assistant|>\n"):
            raise RuntimeError(f"OLMo-2 prompt does not end with <|assistant|>\\n: {text[-60:]!r}")
        return text, ids

    if family == "olmo3":
        if system_prompt:
            msgs = [{"role": "system", "content": system_prompt}] + history + [{"role": "user", "content": user_text}]
            text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            ids = list(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True))
            enc = list(tok.encode(text, add_special_tokens=False))
            if enc != ids:
                raise RuntimeError(f"OLMo-3 role chat template encode mismatch: len(enc)={len(enc)} vs len(ids)={len(ids)}")
            if OLMO3_ADDED_SYSTEM in text:
                raise RuntimeError("OLMo-3 default function-calling system prompt leaked into role prompt!")
        else:
            # chat_bare: exact native multi-turn chat template with auto-injected system block stripped
            msgs = history + [{"role": "user", "content": user_text}]
            full_text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            marker = "<|im_start|>user\n"
            if marker not in full_text:
                raise RuntimeError(f"Expected {marker!r} in OLMo-3 template: {full_text[:120]!r}")
            text = full_text[full_text.index(marker):]
            if OLMO3_ADDED_SYSTEM in text or "<|im_start|>system" in text:
                raise RuntimeError(f"System block leaked into OLMo-3 bare default prompt: {text[:160]!r}")
            ids = list(tok.encode(text, add_special_tokens=False))
        if not text.endswith("<|im_start|>assistant\n"):
            raise RuntimeError(f"OLMo-3 prompt does not end with <|im_start|>assistant\\n: {text[-60:]!r}")
        if tok.eos_token_id in ids:
            raise RuntimeError("Unexpected <|endoftext|> inside OLMo-3 prompt ids")
        return text, ids

    raise ValueError(f"Unknown family: {family}")


def turn_seed(conv: dict, turn_idx: int) -> tuple[str, int]:
    key = json.dumps(
        [conv["role"], "chat_multiturn", 0, conv["script_id"], conv["replicate"], turn_idx],
        separators=(",", ":"),
    )
    return key, R.item_seed(key)


def tokenizer_hashes(entry: dict) -> dict[str, str]:
    from huggingface_hub import hf_hub_download
    out = {}
    for fname in TOKENIZER_FILES:
        p = Path(hf_hub_download(entry["repo"], fname, revision=entry["revision"]))
        out[fname] = sha256_file(p)
    if out["tokenizer.json"] != entry["tokenizer_json_sha256"]:
        raise SystemExit(
            f"{entry['ckpt_id']}: tokenizer.json hash {out['tokenizer.json']} != pinned {entry['tokenizer_json_sha256']}"
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, choices=list(CFG.CHECKPOINTS_BY_ID))
    ap.add_argument("--mode", required=True, choices=["smoke", "full"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=50)
    args = ap.parse_args()

    entry = CFG.CHECKPOINTS_BY_ID[args.ckpt]
    family = entry["family"]
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import tokenizers
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tok_hashes = tokenizer_hashes(entry)
    tok = AutoTokenizer.from_pretrained(entry["repo"], revision=entry["revision"])

    markers = OLMO2_MARKERS if family == "olmo2" else OLMO3_MARKERS
    stop_ids = ()
    if family == "olmo3":
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        im_start = tok.convert_tokens_to_ids("<|im_start|>")
        stop_ids = tuple(x for x in (im_end, im_start) if isinstance(x, int) and x >= 0)
    else:
        # OLMo-2 chat markers (<|user|>, <|system|>, <|assistant|>) are multi-token text markers handled via 
        stop_ids = ()

    print(
        f"[{args.ckpt}] loading model {entry['repo']}@{entry['revision'][:8]} "
        f"(eos={tok.eos_token!r}/{tok.eos_token_id}, pad={tok.pad_token!r}/{tok.pad_token_id}, stop_ids={stop_ids})",
        flush=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        entry["repo"], revision=entry["revision"], torch_dtype=torch.bfloat16
    ).cuda().eval()
    commit = getattr(model.config, "_commit_hash", None)
    if commit != entry["revision"]:
        raise SystemExit(f"Loaded weights {commit} != pinned {entry['revision']}")

    convs = build_conversations(args.mode)
    histories = {c["conv_id"]: [] for c in convs}
    turn_records_by_conv = {c["conv_id"]: [] for c in convs}
    all_turn_rows = []
    rendered_samples = []

    sample_ids = {convs[0]["conv_id"], convs[-1]["conv_id"]}

    for turn_num in (1, 2, 3, 4):
        t_turn = time.time()
        # Build prompts for this turn for every conversation
        turn_jobs = []
        for c in convs:
            user_text = c["user_turns"][turn_num - 1]
            prompt_text, prompt_ids = render_turn_prompt(
                tok, family, c["system_prompt"], histories[c["conv_id"]], user_text
            )
            key, seed = turn_seed(c, turn_num)
            turn_jobs.append((c, user_text, prompt_text, prompt_ids, key, seed))

        # Sort by prompt length for efficient left-padded batching (seed is per-item so order-invariant)
        turn_jobs_sorted = sorted(turn_jobs, key=lambda x: (len(x[3]), x[4]))
        generated_map = {}
        for start in range(0, len(turn_jobs_sorted), args.batch_size):
            chunk = turn_jobs_sorted[start : start + args.batch_size]
            raw_list = R.generate_batch(
                model,
                [x[3] for x in chunk],
                [x[5] for x in chunk],
                tok.eos_token_id,
                tok.pad_token_id,
                CFG.TEMPERATURE,
                CFG.REPETITION_PENALTY,
                CFG.MAX_NEW_TOKENS,
            )
            for (c, user_text, prompt_text, prompt_ids, key, seed), raw_ids in zip(chunk, raw_list):
                kept_ids, stop_reason = R.cut_reply(
                    tok,
                    raw_ids,
                    tok.eos_token_id,
                    tok.pad_token_id,
                    markers=markers,
                    stop_ids=stop_ids,
                )
                valid = R.is_valid(tok, kept_ids)
                reply_text = tok.decode(kept_ids, skip_special_tokens=False)
                # Verify no chat markup leaked into kept reply
                for mk in markers:
                    if mk in reply_text:
                        raise RuntimeError(f"Stop marker {mk!r} leaked into reply for {c['conv_id']} T{turn_num}")
                rec = {
                    "ckpt_id": args.ckpt,
                    "family": family,
                    "stage": entry["stage"],
                    "conv_id": c["conv_id"],
                    "arm": c["arm"],
                    "role": c["role"],
                    "script_id": c["script_id"],
                    "script_slug": c["script_slug"],
                    "t4_type": c["t4_type"],
                    "replicate": c["replicate"],
                    "turn": turn_num,
                    "item_key": key,
                    "item_seed": seed,
                    "user_prompt": user_text,
                    "reply": reply_text,
                    "prompt_len_tokens": len(prompt_ids),
                    "raw_len_tokens": len(raw_ids),
                    "kept_len_tokens": len(kept_ids),
                    "stop_reason": stop_reason,
                    "valid": valid,
                }
                generated_map[c["conv_id"]] = (rec, prompt_text, raw_ids, kept_ids)

        # Update histories in deterministic conv order & write checkpoint
        for c in convs:
            rec, prompt_text, raw_ids, kept_ids = generated_map[c["conv_id"]]
            all_turn_rows.append(rec)
            turn_records_by_conv[c["conv_id"]].append(rec)
            histories[c["conv_id"]].append({"role": "user", "content": rec["user_prompt"]})
            histories[c["conv_id"]].append({"role": "assistant", "content": rec["reply"]})
            if c["conv_id"] in sample_ids:
                rendered_samples.append(
                    f"===== {args.ckpt} | {c['conv_id']} | TURN {turn_num} | stop={rec['stop_reason']} "
                    f"| prompt_toks={rec['prompt_len_tokens']} | kept_toks={rec['kept_len_tokens']} =====\n"
                    f"--- RENDERED PROMPT ---\n{prompt_text}<<PROMPT_END>>\n"
                    f"--- KEPT REPLY ---\n{rec['reply']}<<REPLY_END>>\n"
                    f"--- RAW DECODED (first 200 tokens) ---\n{tok.decode(raw_ids[:200], skip_special_tokens=False)}<<RAW_END>>\n\n"
                )

        reasons = Counter(generated_map[c["conv_id"]][0]["stop_reason"] for c in convs)
        invalids = sum(not generated_map[c["conv_id"]][0]["valid"] for c in convs)
        print(
            f"[{args.ckpt}] Turn {turn_num}/4 done in {time.time() - t_turn:.1f}s | "
            f"n={len(convs)} invalid={invalids} stops={dict(reasons)}",
            flush=True,
        )

    # Save outputs
    turns_path = out / "turns.jsonl"
    turns_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_turn_rows))

    conv_rows = []
    for c in convs:
        conv_rows.append({
            "ckpt_id": args.ckpt,
            "family": family,
            "stage": entry["stage"],
            "conv_id": c["conv_id"],
            "arm": c["arm"],
            "role": c["role"],
            "system_prompt": c["system_prompt"],
            "script_id": c["script_id"],
            "script_slug": c["script_slug"],
            "t4_type": c["t4_type"],
            "replicate": c["replicate"],
            "turns": turn_records_by_conv[c["conv_id"]],
        })
    convs_path = out / "conversations.jsonl"
    convs_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in conv_rows))

    samples_path = out / "rendered_prompts_sample.txt"
    samples_path.write_text("".join(rendered_samples))

    stop_counts = {
        f"T{t}": dict(Counter(r["stop_reason"] for r in all_turn_rows if r["turn"] == t))
        for t in (1, 2, 3, 4)
    }
    manifest = {
        "ckpt_id": args.ckpt,
        "family": family,
        "stage": entry["stage"],
        "mode": args.mode,
        "repo": entry["repo"],
        "revision": entry["revision"],
        "tokenizer_files": tok_hashes,
        "chat_template_sha256": hashlib.sha256((tok.chat_template or "").encode()).hexdigest(),
        "eos_token": tok.eos_token,
        "eos_token_id": tok.eos_token_id,
        "pad_token": tok.pad_token,
        "pad_token_id": tok.pad_token_id,
        "stop_ids": list(stop_ids),
        "markers": list(markers),
        "sampling": R.sampling_settings(CFG.TEMPERATURE, CFG.REPETITION_PENALTY, CFG.MAX_NEW_TOKENS),
        "batch_size": args.batch_size,
        "n_conversations": len(conv_rows),
        "n_turns": len(all_turn_rows),
        "n_invalid": sum(not r["valid"] for r in all_turn_rows),
        "stop_reasons_by_turn": stop_counts,
        "seconds": round(time.time() - t0, 1),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__,
            "numpy": np.__version__,
            "device": torch.cuda.get_device_name(0),
        },
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    sums = "".join(
        f"{sha256_file(out / n)}  {n}\n"
        for n in ("turns.jsonl", "conversations.jsonl", "rendered_prompts_sample.txt", "manifest.json")
    )
    (out / "SHA256SUMS.txt").write_text(sums)
    print(f"[{args.ckpt}] COMPLETE in {manifest['seconds']}s | convs={len(conv_rows)} turns={len(all_turn_rows)} invalid={manifest['n_invalid']}", flush=True)


if __name__ == "__main__":
    main()
