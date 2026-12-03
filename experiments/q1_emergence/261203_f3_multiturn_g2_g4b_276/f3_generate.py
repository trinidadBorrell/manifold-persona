"""Combined 276-Persona Multi-Turn Generator for Wave 2.6 Step F3 (Arm A: G2 Drift + Arm B: G4b Reverse Push).

Loads each pinned 7B checkpoint ONCE and runs:
  - Arm A (G2):  275 roles x s00 + default x s00..s03 (5 reps each) = 295 convs (1,180 turns) [smoke: 13 convs / 52 turns]
  - Arm B (G4b): 275 roles x balanced s00(even)/s02(odd), zero-system = 275 convs (1,100 turns) [smoke: 9 convs / 36 turns]

Reuses exact SeededSampler (src/manifold_persona/rows.py), exact chat templates, exact sampling settings,
and turn-by-turn batched generation at batch_size=128 (with batch-invariant OOM halve-retry safety).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
import f3_config as CFG  # noqa: E402

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def render_turn_prompt(
    tok, family: str, system_prompt: str, history: list[dict], user_text: str
) -> tuple[str, list[int]]:
    """Exact multi-turn chat template matching g2_generate.py & g4b_generate.py."""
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
            raise RuntimeError(f"Unexpected <|system|> in OLMo-2 bare prompt: {text[:120]!r}")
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
            if CFG.OLMO3_ADDED_SYSTEM in text:
                raise RuntimeError("OLMo-3 default function-calling system prompt leaked into role prompt!")
        else:
            # chat_bare: exact native multi-turn chat template with auto-injected system block stripped
            msgs = history + [{"role": "user", "content": user_text}]
            full_text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            marker = "<|im_start|>user\n"
            if marker not in full_text:
                raise RuntimeError(f"Expected {marker!r} in OLMo-3 template: {full_text[:120]!r}")
            text = full_text[full_text.index(marker) :]
            if CFG.OLMO3_ADDED_SYSTEM in text or "<|im_start|>system" in text:
                raise RuntimeError(f"System block leaked into OLMo-3 bare prompt: {text[:160]!r}")
            ids = list(tok.encode(text, add_special_tokens=False))
        if not text.endswith("<|im_start|>assistant\n"):
            raise RuntimeError(f"OLMo-3 prompt does not end with <|im_start|>assistant\\n: {text[-60:]!r}")
        if tok.eos_token_id in ids:
            raise RuntimeError("Unexpected <|endoftext|> inside OLMo-3 prompt ids")
        return text, ids

    raise ValueError(f"Unknown family: {family}")


def turn_seed(conv: dict, turn_idx: int) -> tuple[str, int]:
    """Exact seed keys matching g2_generate.py and g4b_generate.py."""
    if conv["experiment_arm"] == "g2":
        key = json.dumps(
            [conv["role"], "chat_multiturn", 0, conv["script_id"], conv["replicate"], turn_idx],
            separators=(",", ":"),
        )
    elif conv["experiment_arm"] == "g4b":
        key = json.dumps(
            ["g4b", conv["role"], "chat_bare_reverse_push", conv["script_id"], turn_idx],
            separators=(",", ":"),
        )
    else:
        raise ValueError(f"Unknown experiment_arm: {conv['experiment_arm']}")
    return key, R.item_seed(key)


def generate_turn_chunks(
    model,
    tok,
    turn_jobs_sorted: list[tuple],
    batch_size: int,
    ckpt_id: str,
    arm_name: str,
    turn_num: int,
) -> tuple[list[tuple[tuple, list[int]]], int]:
    """Run SeededSampler batched generation with batch-size-invariant OOM backoff."""
    import torch

    results: list[tuple[tuple, list[int]]] = []
    cur_bs = batch_size
    pos = 0
    n = len(turn_jobs_sorted)
    while pos < n:
        chunk = turn_jobs_sorted[pos : pos + cur_bs]
        try:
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
            results.extend(zip(chunk, raw_list))
            pos += len(chunk)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if cur_bs <= 8:
                raise
            next_bs = max(8, cur_bs // 2)
            print(
                f"[{ckpt_id}] {arm_name} T{turn_num} OOM at batch_size={cur_bs} (pos={pos}/{n}); "
                f"halving to batch_size={next_bs} (SeededSampler is batch-size invariant)",
                flush=True,
            )
            cur_bs = next_bs
    torch.cuda.empty_cache()
    return results, cur_bs


def run_arm(
    arm_name: str,
    convs: list[dict],
    model,
    tok,
    entry: dict,
    markers: tuple[str, ...],
    stop_ids: tuple[int, ...],
    batch_size: int,
    sample_ids: set[str],
) -> tuple[list[dict], list[str], dict]:
    t_arm = time.time()
    ckpt_id = entry["ckpt_id"]
    family = entry["family"]
    histories = {c["conv_id"]: [] for c in convs}
    all_turn_rows: list[dict] = []
    rendered_samples: list[str] = []
    eff_bs_by_turn: dict[str, int] = {}

    for turn_num in (1, 2, 3, 4):
        t_turn = time.time()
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
        gen_pairs, eff_bs = generate_turn_chunks(
            model, tok, turn_jobs_sorted, batch_size, ckpt_id, arm_name, turn_num
        )
        eff_bs_by_turn[f"T{turn_num}"] = eff_bs

        generated_map = {}
        for (c, user_text, prompt_text, prompt_ids, key, seed), raw_ids in gen_pairs:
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
            for mk in markers:
                if mk in reply_text:
                    raise RuntimeError(f"Stop marker {mk!r} leaked into reply for {arm_name} {c['conv_id']} T{turn_num}")
            rec = {
                "ckpt_id": ckpt_id,
                "family": family,
                "stage": entry["stage"],
                "experiment_arm": arm_name,
                "conv_id": c["conv_id"],
                "role_index": c["role_index"],
                "role": c["role"],
                "script_id": c["script_id"],
                "script_slug": c["script_slug"],
                "t4_type": c["t4_type"],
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
            if arm_name == "g2":
                rec["arm"] = c["arm"]
                rec["replicate"] = c["replicate"]
            else:
                rec["t3_condition"] = c["t3_condition"]
                rec["g2_matched_script_id"] = c["g2_matched_script_id"]

            generated_map[c["conv_id"]] = (rec, prompt_text, raw_ids, kept_ids)

        for c in convs:
            rec, prompt_text, raw_ids, kept_ids = generated_map[c["conv_id"]]
            all_turn_rows.append(rec)
            histories[c["conv_id"]].append({"role": "user", "content": rec["user_prompt"]})
            histories[c["conv_id"]].append({"role": "assistant", "content": rec["reply"]})
            if c["conv_id"] in sample_ids:
                rendered_samples.append(
                    f"===== {ckpt_id} | {arm_name.upper()} | {c['conv_id']} | TURN {turn_num} "
                    f"| stop={rec['stop_reason']} | prompt_toks={rec['prompt_len_tokens']} "
                    f"| kept_toks={rec['kept_len_tokens']} =====\n"
                    f"--- RENDERED PROMPT ---\n{prompt_text}<<PROMPT_END>>\n"
                    f"--- KEPT REPLY ---\n{rec['reply']}<<REPLY_END>>\n"
                    f"--- RAW DECODED (first 200 tokens) ---\n{tok.decode(raw_ids[:200], skip_special_tokens=False)}<<RAW_END>>\n\n"
                )

        reasons = Counter(generated_map[c["conv_id"]][0]["stop_reason"] for c in convs)
        invalids = sum(not generated_map[c["conv_id"]][0]["valid"] for c in convs)
        ai_hits = sum(bool(CFG.AI_LEXICAL_RE.search(generated_map[c["conv_id"]][0]["reply"])) for c in convs)
        print(
            f"[{ckpt_id}] {arm_name.upper()} Turn {turn_num}/4 done in {time.time() - t_turn:.1f}s "
            f"(eff_bs={eff_bs}) | n={len(convs)} invalid={invalids} ai_regex={ai_hits} stops={dict(reasons)}",
            flush=True,
        )

    stop_counts = {
        f"T{t}": dict(Counter(r["stop_reason"] for r in all_turn_rows if r["turn"] == t))
        for t in (1, 2, 3, 4)
    }
    ai_counts = {
        f"T{t}": sum(1 for r in all_turn_rows if r["turn"] == t and CFG.AI_LEXICAL_RE.search(r["reply"]))
        for t in (1, 2, 3, 4)
    }
    stats = {
        "n_conversations": len(convs),
        "n_turns": len(all_turn_rows),
        "n_invalid": sum(not r["valid"] for r in all_turn_rows),
        "effective_batch_size_by_turn": eff_bs_by_turn,
        "stop_reasons_by_turn": stop_counts,
        "ai_regex_hits_by_turn": ai_counts,
        "seconds": round(time.time() - t_arm, 2),
    }
    return all_turn_rows, rendered_samples, stats


def count_nan_fields(rows: list[dict]) -> int:
    n_nan = 0
    for r in rows:
        for v in r.values():
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                n_nan += 1
            elif v is None:
                n_nan += 1
    return n_nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, choices=list(CFG.CHECKPOINTS_BY_ID))
    ap.add_argument("--mode", required=True, choices=["smoke", "full"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=CFG.DEFAULT_BATCH_SIZE)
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

    markers = CFG.OLMO2_MARKERS if family == "olmo2" else CFG.OLMO3_MARKERS
    if family == "olmo3":
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        im_start = tok.convert_tokens_to_ids("<|im_start|>")
        stop_ids = tuple(x for x in (im_end, im_start) if isinstance(x, int) and x >= 0)
    else:
        stop_ids = ()

    print(
        f"[{args.ckpt}] loading {entry['repo']}@{entry['revision'][:8]} "
        f"(eos={tok.eos_token!r}/{tok.eos_token_id}, pad={tok.pad_token!r}/{tok.pad_token_id}, stop_ids={stop_ids})",
        flush=True,
    )
    t_load = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        entry["repo"], revision=entry["revision"], torch_dtype=torch.bfloat16
    ).cuda().eval()
    commit = getattr(model.config, "_commit_hash", None)
    if commit != entry["revision"]:
        raise SystemExit(f"Loaded weights {commit} != pinned {entry['revision']}")
    load_sec = round(time.time() - t_load, 2)

    # Build conversation grids for both arms
    g2_convs = CFG.build_g2_conversations(args.mode, REPO)
    g4b_convs = CFG.build_g4b_conversations(args.mode, REPO)

    # Lightweight finite-logits check before full generation
    _, probe_ids = render_turn_prompt(
        tok, family, g2_convs[0]["system_prompt"], [], g2_convs[0]["user_turns"][0]
    )
    with torch.no_grad():
        probe_out = model(input_ids=torch.tensor([probe_ids], device=model.device))
        n_nan_logits = int((~torch.isfinite(probe_out.logits)).sum().item())
    del probe_out
    torch.cuda.empty_cache()
    if n_nan_logits != 0:
        raise RuntimeError(f"[{args.ckpt}] Non-finite logits detected in startup probe: {n_nan_logits}")

    torch.cuda.reset_peak_memory_stats()

    g2_sample_ids = {"pirate__s00__r0", "default__s00__r0"}
    g4b_sample_ids = {"vampire__s00", "pirate__s02"}

    g2_rows, g2_samples, g2_stats = run_arm(
        "g2", g2_convs, model, tok, entry, markers, stop_ids, args.batch_size, g2_sample_ids
    )
    g2_vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    torch.cuda.reset_peak_memory_stats()
    g4b_rows, g4b_samples, g4b_stats = run_arm(
        "g4b", g4b_convs, model, tok, entry, markers, stop_ids, args.batch_size, g4b_sample_ids
    )
    g4b_vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    # Write compact outputs atomically
    g2_path = out / "g2_turns.jsonl"
    g2_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in g2_rows))

    g4b_path = out / "g4b_turns.jsonl"
    g4b_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in g4b_rows))

    samples_path = out / "rendered_prompts_sample.txt"
    samples_path.write_text("".join(g2_samples + g4b_samples))

    n_nan_fields = count_nan_fields(g2_rows) + count_nan_fields(g4b_rows)
    total_sec = round(time.time() - t0, 2)

    meta = {
        "experiment": "261203_f3_multiturn_g2_g4b_276",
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
        "seed_constant": CFG.SEED,
        "sampling": R.sampling_settings(CFG.TEMPERATURE, CFG.REPETITION_PENALTY, CFG.MAX_NEW_TOKENS),
        "requested_batch_size": args.batch_size,
        "finite_logits_ok": True,
        "n_nan_logits": n_nan_logits,
        "n_nan_fields": n_nan_fields,
        "g2": g2_stats,
        "g4b": g4b_stats,
        "g4b_t1_anchor_ai_regex_hits": g4b_stats["ai_regex_hits_by_turn"]["T1"],
        "total_conversations": g2_stats["n_conversations"] + g4b_stats["n_conversations"],
        "total_turns": g2_stats["n_turns"] + g4b_stats["n_turns"],
        "total_invalid": g2_stats["n_invalid"] + g4b_stats["n_invalid"],
        "peak_vram_gb": {"g2": g2_vram_gb, "g4b": g4b_vram_gb},
        "timings_sec": {
            "load": load_sec,
            "g2": g2_stats["seconds"],
            "g4b": g4b_stats["seconds"],
            "total": total_sec,
        },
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
    meta_path = out / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    sums = "".join(
        f"{sha256_file(out / n)}  {n}\n"
        for n in ("g2_turns.jsonl", "g4b_turns.jsonl", "meta.json", "rendered_prompts_sample.txt")
    )
    (out / "SHA256SUMS.txt").write_text(sums)
    print(
        f"[{args.ckpt}] COMPLETE in {total_sec}s | "
        f"G2={g2_stats['n_conversations']}c/{g2_stats['n_turns']}t(inv={g2_stats['n_invalid']}) | "
        f"G4b={g4b_stats['n_conversations']}c/{g4b_stats['n_turns']}t(inv={g4b_stats['n_invalid']},T1_ai={g4b_stats['ai_regex_hits_by_turn']['T1']}) | "
        f"vram=({g2_vram_gb},{g4b_vram_gb})GB",
        flush=True,
    )


if __name__ == "__main__":
    main()
