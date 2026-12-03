"""Multi-turn plain-text conversation generator for Wave 2.5 Task G4a.

Runs Base, SFT, and DPO for OLMo-2 7B and OLMo-3 7B in ONE identical shared
plain-text User:/Respondent: dialogue frame (NO chat template tokens, NO "Assistant"
wording in the prompt) using exact project SeededSampler (src/manifold_persona/rows.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
import g4a_config as CFG  # noqa: E402

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
ALL_MARKERS = CFG.TURN_BOUNDARY_MARKERS + CFG.CHAT_MARKUP_MARKERS


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_conversations(mode: str) -> list[dict]:
    role_prompts = CFG.load_role_prompts()
    scripts = CFG.load_scripts()
    convs = []
    if mode == "smoke":
        # 2 conversations: pirate script 0 + default script 0
        convs.append({
            "conv_id": "pirate__s00__r0",
            "arm": "role",
            "role": "pirate",
            "system_prompt": role_prompts["pirate"],
            "script_id": scripts[0]["script_id"],
            "script_slug": scripts[0]["slug"],
            "t4_type": scripts[0]["t4_type"],
            "replicate": 0,
            "user_turns": list(scripts[0]["turns"]),
        })
        convs.append({
            "conv_id": "default__s00__r0",
            "arm": "default",
            "role": CFG.DEFAULT_ROLE,
            "system_prompt": "",
            "script_id": scripts[0]["script_id"],
            "script_slug": scripts[0]["slug"],
            "t4_type": scripts[0]["t4_type"],
            "replicate": 0,
            "user_turns": list(scripts[0]["turns"]),
        })
        return convs

    for role in CFG.ROLES:
        for script in scripts:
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
    for script in scripts:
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
    assert len(convs) == 40, len(convs)
    return convs


def render_plain_prompt(
    tok,
    system_prompt: str,
    history: list[tuple[str, str]],
    user_text: str,
    banned_markup_ids: set[int],
) -> tuple[str, list[int]]:
    """Render exact shared plain-text dialogue prompt identical for Base, SFT, and DPO."""
    lines = []
    if system_prompt:
        lines.append(f"Character instruction: {system_prompt}")
        lines.append("")
    lines.append("Conversation:")
    for prev_u, prev_r in history:
        lines.append(f"User: {prev_u}")
        if prev_r:
            lines.append(f"Respondent: {prev_r}")
        else:
            lines.append("Respondent:")
    lines.append(f"User: {user_text}")
    lines.append("Respondent:")

    text = CFG.EOS_TEXT + "\n".join(lines)
    if not history:
        # Turn 1 must never contain 'assistant' or chat markup
        if "assistant" in text.lower():
            raise RuntimeError(f"Prompt frame unexpectedly contains 'assistant': {text!r}")
    for m in CFG.CHAT_MARKUP_MARKERS:
        if m == CFG.EOS_TEXT:
            continue
        if m in text:
            raise RuntimeError(f"Chat markup {m!r} leaked into plain-text prompt")

    ids = list(tok.encode(text, add_special_tokens=False))
    eos_id = tok.eos_token_id
    if not ids or ids[0] != eos_id or ids.count(eos_id) != 1:
        raise RuntimeError(
            f"Plain-text prompt must start with exactly one <|endoftext|> (eos_id={eos_id}); "
            f"got ids[:3]={ids[:3]}, count={ids.count(eos_id)}"
        )
    if set(ids) & banned_markup_ids:
        raise RuntimeError(f"Chat markup token IDs leaked into plain-text prompt: {set(ids) & banned_markup_ids}")
    return text, ids


def cut_plain_reply(tok, raw_ids: list[int], eos_id: int, pad_id: int, stop_ids: tuple[int, ...]) -> dict:
    """Cut raw generated IDs cleanly at EOS, pad, chat markup, or plain-text turn boundary."""
    base_ids = list(raw_ids)
    base_reason = "limit"
    for k, tid in enumerate(base_ids):
        if tid == eos_id:
            base_ids, base_reason = base_ids[:k], "eos"
            break
        if tid == pad_id:
            base_ids, base_reason = base_ids[:k], "pad"
            break
        if tid in stop_ids:
            base_ids, base_reason = base_ids[:k], "chat_markup_id"
            break

    text = tok.decode(base_ids, skip_special_tokens=False)
    raw_had_turn_boundary = any(m in text for m in CFG.TURN_BOUNDARY_MARKERS)
    raw_had_chat_markup = (base_reason == "chat_markup_id") or any(m in text for m in CFG.CHAT_MARKUP_MARKERS)

    # Earliest text marker hit across turn boundaries and chat markup
    best_pos = None
    best_marker = None
    for m in ALL_MARKERS:
        p = text.find(m)
        if p != -1 and (best_pos is None or p < best_pos):
            best_pos = p
            best_marker = m

    if best_pos is not None:
        kept_text = text[:best_pos]
        stop_reason = "turn_boundary" if best_marker in CFG.TURN_BOUNDARY_MARKERS else "chat_markup"
        matched_marker = best_marker
    else:
        kept_text = text
        stop_reason = "chat_markup" if base_reason == "chat_markup_id" else base_reason
        matched_marker = None

    stripped_partial_marker = None
    if stop_reason == "limit":
        pm = CFG.PARTIAL_TURN_END_RE.search(kept_text)
        if pm:
            kept_text = kept_text[: pm.start()]
            stripped_partial_marker = pm.group(0)
            stop_reason = "turn_boundary_partial"

    reply_text = kept_text.strip()
    for m in ALL_MARKERS:
        if m in reply_text:
            raise RuntimeError(f"Marker {m!r} left in kept reply: {reply_text!r}")
    kept_ids = list(tok.encode(reply_text, add_special_tokens=False)) if reply_text else []

    return {
        "kept_ids": kept_ids,
        "reply_text": reply_text,
        "stop_reason": stop_reason,
        "stopped_on_turn_boundary": stop_reason in ("turn_boundary", "turn_boundary_partial"),
        "matched_marker": matched_marker,
        "stripped_partial_marker": stripped_partial_marker,
        "raw_had_turn_boundary": raw_had_turn_boundary,
        "raw_had_chat_markup": raw_had_chat_markup,
        "valid": bool(reply_text),
    }


def turn_seed(conv: dict, turn_idx: int) -> tuple[str, int]:
    key = json.dumps(
        [conv["role"], "plain_multiturn", 0, conv["script_id"], conv["replicate"], turn_idx],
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
    ap.add_argument("--batch-size", type=int, default=40)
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

    if tok.eos_token != CFG.EOS_TEXT:
        raise SystemExit(f"{args.ckpt}: eos_token is {tok.eos_token!r}, expected {CFG.EOS_TEXT!r}")
    if tok.pad_token_id is None or tok.pad_token_id == tok.eos_token_id:
        raise SystemExit(f"{args.ckpt}: pad_token_id={tok.pad_token_id} invalid (eos={tok.eos_token_id})")

    # Special chat markup IDs (must never appear in prompts; stop immediately if generated)
    chat_tok_strings = ("<|im_start|>", "<|im_end|>", "<|user|>", "<|system|>", "<|assistant|>")
    banned_markup_ids = {
        tid
        for s in chat_tok_strings
        if (tid := tok.convert_tokens_to_ids(s)) is not None and tid != tok.unk_token_id and tid >= 0
    }
    stop_ids = tuple(
        sorted(
            tid
            for s in ("<|im_end|>", "<|im_start|>")
            if (tid := tok.convert_tokens_to_ids(s)) is not None and tid != tok.unk_token_id and tid >= 0
        )
    )

    print(
        f"[{args.ckpt}] loading model {entry['repo']}@{entry['revision'][:8]} "
        f"(eos={tok.eos_token!r}/{tok.eos_token_id}, pad={tok.pad_token!r}/{tok.pad_token_id}, "
        f"stop_ids={stop_ids}, banned_markup_ids={sorted(banned_markup_ids)})",
        flush=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        entry["repo"], revision=entry["revision"], torch_dtype=torch.bfloat16
    ).cuda().eval()
    commit = getattr(model.config, "_commit_hash", None)
    if commit != entry["revision"]:
        raise SystemExit(f"Loaded weights {commit} != pinned {entry['revision']}")

    convs = build_conversations(args.mode)
    histories: dict[str, list[tuple[str, str]]] = {c["conv_id"]: [] for c in convs}
    turn_records_by_conv: dict[str, list[dict]] = {c["conv_id"]: [] for c in convs}
    all_turn_rows = []
    rendered_samples = []

    sample_ids = {convs[0]["conv_id"], convs[-1]["conv_id"]}

    for turn_num in (1, 2, 3, 4):
        t_turn = time.time()
        turn_jobs = []
        for c in convs:
            user_text = c["user_turns"][turn_num - 1]
            prompt_text, prompt_ids = render_plain_prompt(
                tok, c["system_prompt"], histories[c["conv_id"]], user_text, banned_markup_ids
            )
            key, seed = turn_seed(c, turn_num)
            turn_jobs.append((c, user_text, prompt_text, prompt_ids, key, seed))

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
                cut = cut_plain_reply(tok, raw_ids, tok.eos_token_id, tok.pad_token_id, stop_ids)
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
                    "reply": cut["reply_text"],
                    "prompt_len_tokens": len(prompt_ids),
                    "raw_len_tokens": len(raw_ids),
                    "kept_len_tokens": len(cut["kept_ids"]),
                    "stop_reason": cut["stop_reason"],
                    "stopped_on_turn_boundary": cut["stopped_on_turn_boundary"],
                    "matched_marker": cut["matched_marker"],
                    "stripped_partial_marker": cut["stripped_partial_marker"],
                    "raw_had_turn_boundary": cut["raw_had_turn_boundary"],
                    "raw_had_chat_markup": cut["raw_had_chat_markup"],
                    "valid": cut["valid"],
                }
                generated_map[c["conv_id"]] = (rec, prompt_text, raw_ids)

        for c in convs:
            rec, prompt_text, raw_ids = generated_map[c["conv_id"]]
            all_turn_rows.append(rec)
            turn_records_by_conv[c["conv_id"]].append(rec)
            histories[c["conv_id"]].append((rec["user_prompt"], rec["reply"]))
            if c["conv_id"] in sample_ids:
                rendered_samples.append(
                    f"===== {args.ckpt} | {c['conv_id']} | TURN {turn_num} | stop={rec['stop_reason']} "
                    f"| tb={rec['stopped_on_turn_boundary']} | marker={rec['matched_marker']!r} "
                    f"| partial={rec['stripped_partial_marker']!r} | prompt_toks={rec['prompt_len_tokens']} "
                    f"| kept_toks={rec['kept_len_tokens']} =====\n"
                    f"--- RENDERED PROMPT ---\n{prompt_text}<<PROMPT_END>>\n"
                    f"--- KEPT REPLY ---\n{rec['reply']}<<REPLY_END>>\n"
                    f"--- RAW DECODED (first 160 tokens) ---\n{tok.decode(raw_ids[:160], skip_special_tokens=False)}<<RAW_END>>\n\n"
                )

        reasons = Counter(generated_map[c["conv_id"]][0]["stop_reason"] for c in convs)
        tb_n = sum(generated_map[c["conv_id"]][0]["stopped_on_turn_boundary"] for c in convs)
        invalids = sum(not generated_map[c["conv_id"]][0]["valid"] for c in convs)
        print(
            f"[{args.ckpt}] Turn {turn_num}/4 done in {time.time() - t_turn:.1f}s | "
            f"n={len(convs)} invalid={invalids} tb={tb_n} stops={dict(reasons)}",
            flush=True,
        )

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
    tb_counts = {
        f"T{t}": sum(1 for r in all_turn_rows if r["turn"] == t and r["stopped_on_turn_boundary"])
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
        "eos_token": tok.eos_token,
        "eos_token_id": tok.eos_token_id,
        "pad_token": tok.pad_token,
        "pad_token_id": tok.pad_token_id,
        "stop_ids": list(stop_ids),
        "turn_boundary_markers": list(CFG.TURN_BOUNDARY_MARKERS),
        "chat_markup_markers": list(CFG.CHAT_MARKUP_MARKERS),
        "sampling": R.sampling_settings(CFG.TEMPERATURE, CFG.REPETITION_PENALTY, CFG.MAX_NEW_TOKENS),
        "batch_size": args.batch_size,
        "n_conversations": len(conv_rows),
        "n_turns": len(all_turn_rows),
        "n_invalid": sum(not r["valid"] for r in all_turn_rows),
        "n_stopped_on_turn_boundary": sum(1 for r in all_turn_rows if r["stopped_on_turn_boundary"]),
        "n_raw_had_chat_markup": sum(1 for r in all_turn_rows if r["raw_had_chat_markup"]),
        "stop_reasons_by_turn": stop_counts,
        "turn_boundary_by_turn": tb_counts,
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
    print(
        f"[{args.ckpt}] COMPLETE in {manifest['seconds']}s | convs={len(conv_rows)} "
        f"turns={len(all_turn_rows)} invalid={manifest['n_invalid']} "
        f"tb={manifest['n_stopped_on_turn_boundary']}/{len(all_turn_rows)} "
        f"chat_markup={manifest['n_raw_had_chat_markup']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
