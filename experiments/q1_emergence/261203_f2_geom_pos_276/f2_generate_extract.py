"""GPU generator & dual-pass activation extractor for Wave 2.6 Step F2.

Generates greedy (do_sample=False, max_new_tokens=96) replies for all 276 personas x 20 questions
(5,520 replies/ckpt; 10 x 20 = 200 in smoke mode), then extracts reply-token-mean activations at
hidden states (9, 17, 23) in float32 (saved float16) under TWO passes:
  (a) with_prompt  : system prompt + question + reply
  (b) reread_empty : empty system prompt + question + reply
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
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
import f2_config as CFG  # noqa: E402

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
F16_MAX = 65504.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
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


def render_prompt(tok, family: str, system_prompt: str, user_text: str) -> tuple[str, list[int]]:
    """Render single-turn prompt text & token IDs matching g2_generate.py."""
    if family == "olmo2":
        msgs = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + [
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
            msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_text}]
            text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            ids = list(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True))
            enc = list(tok.encode(text, add_special_tokens=False))
            if enc != ids:
                raise RuntimeError(
                    f"OLMo-3 role chat template encode mismatch: len(enc)={len(enc)} vs len(ids)={len(ids)}"
                )
            if CFG.OLMO3_ADDED_SYSTEM in text:
                raise RuntimeError("OLMo-3 default function-calling system prompt leaked into role prompt!")
        else:
            msgs = [{"role": "user", "content": user_text}]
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


def generate_greedy_batch(
    model,
    prompts: list[list[int]],
    gen_eos_ids: int | list[int],
    pad_id: int,
    max_new_tokens: int,
) -> list[list[int]]:
    """Left-padded greedy batch decoding (do_sample=False, num_beams=1)."""
    import torch
    from transformers import GenerationConfig

    bsz = len(prompts)
    max_p = max(len(x) for x in prompts)
    ids = torch.full((bsz, max_p), pad_id, dtype=torch.long)
    mask = torch.zeros((bsz, max_p), dtype=torch.long)
    for j, x in enumerate(prompts):
        ids[j, max_p - len(x) :] = torch.tensor(x, dtype=torch.long)
        mask[j, max_p - len(x) :] = 1

    cfg = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=max_new_tokens,
        eos_token_id=gen_eos_ids,
        pad_token_id=pad_id,
    )
    extra = (
        {"use_model_defaults": False}
        if "use_model_defaults" in inspect.signature(model.generate).parameters
        else {}
    )
    with torch.inference_mode():
        out = model.generate(
            ids.to(model.device),
            attention_mask=mask.to(model.device),
            generation_config=cfg,
            **extra,
        )
    return out[:, max_p:].cpu().tolist()


def extract_pass(
    model,
    seqs: list[list[int]],
    spans: list[tuple[int, int]],
    valids: list[bool],
    pad_id: int,
    batch_size: int,
    layers: tuple[int, ...],
    label: str,
):
    """Run right-padded forward passes sorted by length, returning float16 [N, len(layers), hidden]."""
    import numpy as np

    n = len(seqs)
    hidden = int(model.config.hidden_size)
    acts_f32 = np.full((n, len(layers), hidden), np.nan, dtype=np.float32)

    order = sorted(range(n), key=lambda i: (len(seqs[i]), i))
    t0 = time.time()
    n_batches = (n + batch_size - 1) // batch_size
    for b_idx, start in enumerate(range(0, n, batch_size)):
        idxs = order[start : start + batch_size]
        b_seqs = [seqs[i] for i in idxs]
        b_spans = [spans[i] for i in idxs]
        pooled = R.pool_spans(model, b_seqs, b_spans, pad_id, layers=layers)
        for j, orig_i in enumerate(idxs):
            acts_f32[orig_i] = pooled[j]
        if (b_idx + 1) % 25 == 0 or (b_idx + 1) == n_batches:
            print(
                f"  [{label}] batch {b_idx + 1}/{n_batches} ({time.time() - t0:.1f}s)",
                flush=True,
            )

    valid_arr = np.asarray(valids, dtype=bool)
    if valid_arr.any() and not np.isfinite(acts_f32[valid_arr]).all():
        n_bad = int((~np.isfinite(acts_f32[valid_arr])).any(axis=(1, 2)).sum())
        raise RuntimeError(f"[{label}] {n_bad} valid rows have non-finite activations!")
    if (~valid_arr).any() and not np.isnan(acts_f32[~valid_arr]).all():
        raise RuntimeError(f"[{label}] invalid rows must have NaN activations!")

    max_abs = float(np.abs(acts_f32[valid_arr]).max()) if valid_arr.any() else 0.0
    if max_abs > F16_MAX:
        raise RuntimeError(f"[{label}] activation magnitude {max_abs} exceeds float16 max {F16_MAX}!")

    return acts_f32.astype(np.float16), round(time.time() - t0, 2), max_abs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, choices=list(CFG.CHECKPOINTS_BY_ID))
    ap.add_argument("--mode", required=True, choices=["smoke", "full"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--gen-batch-size", type=int, default=CFG.DEFAULT_GEN_BATCH)
    ap.add_argument("--extract-batch-size", type=int, default=CFG.DEFAULT_EXTRACT_BATCH)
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

    t_start = time.time()
    tok_hashes = tokenizer_hashes(entry)
    tok = AutoTokenizer.from_pretrained(entry["repo"], revision=entry["revision"])
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    if pad_id is None:
        raise RuntimeError("Tokenizer has neither pad_token_id nor eos_token_id")

    markers = CFG.OLMO2_MARKERS if family == "olmo2" else CFG.OLMO3_MARKERS
    if family == "olmo3":
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        im_start = tok.convert_tokens_to_ids("<|im_start|>")
        stop_ids = tuple(x for x in (im_end, im_start) if isinstance(x, int) and x >= 0)
        gen_eos_ids: int | list[int] = [tok.eos_token_id, im_end]
    else:
        stop_ids = ()
        gen_eos_ids = tok.eos_token_id

    personas = CFG.load_personas(REPO, args.mode)
    questions = CFG.load_questions(REPO, CFG.N_QUESTIONS)
    n_items = len(personas) * len(questions)

    print(
        f"[{args.ckpt}] mode={args.mode} | {len(personas)} personas x {len(questions)} Qs = {n_items} items | "
        f"repo={entry['repo']}@{entry['revision'][:8]} | gen_bs={args.gen_batch_size} ext_bs={args.extract_batch_size}",
        flush=True,
    )

    # Pre-render empty-system-prompt templates for all 20 questions (used for default & reread_empty)
    empty_prompt_texts: dict[int, str] = {}
    empty_prompt_ids: dict[int, list[int]] = {}
    for qid, qtext in questions:
        pt, pids = render_prompt(tok, family, "", qtext)
        empty_prompt_texts[qid] = pt
        empty_prompt_ids[qid] = pids

    # Build canonical grid items in deterministic order: (persona_idx, qid)
    items = []
    grid_idx = 0
    for p_idx, (role, sys_prompt) in enumerate(personas):
        for qid, qtext in questions:
            pt, pids = render_prompt(tok, family, sys_prompt, qtext)
            if role == "default" and pids != empty_prompt_ids[qid]:
                raise RuntimeError(f"default prompt_ids mismatch empty_prompt_ids on qid={qid}")
            items.append(
                {
                    "grid_idx": grid_idx,
                    "persona_idx": p_idx,
                    "role": role,
                    "system_prompt": sys_prompt,
                    "question_id": qid,
                    "question": qtext,
                    "prompt_text": pt,
                    "prompt_ids": pids,
                }
            )
            grid_idx += 1
    assert len(items) == n_items

    t_load = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        entry["repo"], revision=entry["revision"], torch_dtype=torch.bfloat16
    ).cuda().eval()
    commit = getattr(model.config, "_commit_hash", None)
    if commit != entry["revision"]:
        raise SystemExit(f"Loaded weights {commit} != pinned {entry['revision']}")
    load_sec = round(time.time() - t_load, 2)
    print(f"[{args.ckpt}] model loaded in {load_sec:.1f}s (device={torch.cuda.get_device_name(0)})", flush=True)

    torch.cuda.reset_peak_memory_stats()

    # Step 1: Greedy batched generation (sorted by prompt length for minimal padding)
    t_gen = time.time()
    gen_order = sorted(range(n_items), key=lambda i: (len(items[i]["prompt_ids"]), i))
    raw_by_idx: list[list[int] | None] = [None] * n_items
    n_gen_batches = (n_items + args.gen_batch_size - 1) // args.gen_batch_size
    for b_idx, start in enumerate(range(0, n_items, args.gen_batch_size)):
        idxs = gen_order[start : start + args.gen_batch_size]
        raw_list = generate_greedy_batch(
            model,
            [items[i]["prompt_ids"] for i in idxs],
            gen_eos_ids,
            pad_id,
            CFG.MAX_NEW_TOKENS,
        )
        for i, raw_ids in zip(idxs, raw_list):
            raw_by_idx[i] = raw_ids
        if (b_idx + 1) % 10 == 0 or (b_idx + 1) == n_gen_batches:
            elapsed = time.time() - t_gen
            done_n = min(start + len(idxs), n_items)
            print(
                f"  [gen] batch {b_idx + 1}/{n_gen_batches} ({done_n}/{n_items}, "
                f"{elapsed:.1f}s, {done_n / max(elapsed, 1e-6):.1f} replies/s)",
                flush=True,
            )
    gen_sec = round(time.time() - t_gen, 2)
    gen_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    torch.cuda.empty_cache()

    # Cut replies and build row records
    rows_out = []
    seqs_with: list[list[int]] = []
    spans_with: list[tuple[int, int]] = []
    seqs_empty: list[list[int]] = []
    spans_empty: list[tuple[int, int]] = []
    valids: list[bool] = []
    sample_roles = {"default", "assistant", "pirate", "widow"}
    sample_qids = {0, 10}
    rendered_samples = []

    for i, it in enumerate(items):
        raw_ids = raw_by_idx[i]
        assert raw_ids is not None
        kept_ids, stop_reason = R.cut_reply(
            tok, raw_ids, tok.eos_token_id, pad_id, markers=markers, stop_ids=stop_ids
        )
        valid = R.is_valid(tok, kept_ids)
        reply_text = tok.decode(kept_ids, skip_special_tokens=False)
        for mk in markers:
            if mk in reply_text:
                raise RuntimeError(f"Stop marker {mk!r} leaked into reply for {it['role']} q={it['question_id']}")

        valids.append(valid)
        p_ids = it["prompt_ids"]
        e_ids = empty_prompt_ids[it["question_id"]]
        seqs_with.append(p_ids + kept_ids)
        spans_with.append((len(p_ids), len(p_ids) + len(kept_ids)) if valid else (len(p_ids), len(p_ids)))
        seqs_empty.append(e_ids + kept_ids)
        spans_empty.append((len(e_ids), len(e_ids) + len(kept_ids)) if valid else (len(e_ids), len(e_ids)))

        rows_out.append(
            {
                "grid_idx": i,
                "persona_idx": it["persona_idx"],
                "role": it["role"],
                "question_id": it["question_id"],
                "ckpt_id": args.ckpt,
                "family": family,
                "stage": entry["stage"],
                "prompt_len_tokens": len(p_ids),
                "empty_prompt_len_tokens": len(e_ids),
                "raw_len_tokens": len(raw_ids),
                "kept_len_tokens": len(kept_ids),
                "stop_reason": stop_reason,
                "valid": valid,
                "reply": reply_text,
            }
        )
        if it["role"] in sample_roles and it["question_id"] in sample_qids:
            rendered_samples.append(
                f"===== {args.ckpt} | role={it['role']} | qid={it['question_id']} | "
                f"stop={stop_reason} | valid={valid} | p_toks={len(p_ids)} | kept_toks={len(kept_ids)} =====\n"
                f"--- PROMPT (with_prompt) ---\n{it['prompt_text']}<<PROMPT_END>>\n"
                f"--- PROMPT (reread_empty) ---\n{empty_prompt_texts[it['question_id']]}<<EMPTY_END>>\n"
                f"--- REPLY ---\n{reply_text}<<REPLY_END>>\n\n"
            )

    n_invalid = sum(not v for v in valids)
    stop_counts = dict(Counter(r["stop_reason"] for r in rows_out))
    mean_kept = round(sum(r["kept_len_tokens"] for r in rows_out) / max(n_items, 1), 2)
    print(
        f"[{args.ckpt}] gen done in {gen_sec:.1f}s ({n_items / max(gen_sec, 1e-6):.1f} replies/s, "
        f"peak VRAM {gen_vram_gb:.2f} GB) | invalid={n_invalid} | mean_kept_toks={mean_kept} | stops={stop_counts}",
        flush=True,
    )

    # Step 2: Activation extraction (with_prompt + reread_empty) at Layers (9, 17, 23)
    torch.cuda.reset_peak_memory_stats()
    acts_with, ext_with_sec, max_abs_with = extract_pass(
        model, seqs_with, spans_with, valids, pad_id, args.extract_batch_size, CFG.LAYERS, "with_prompt"
    )
    torch.cuda.empty_cache()
    acts_empty, ext_empty_sec, max_abs_empty = extract_pass(
        model, seqs_empty, spans_empty, valids, pad_id, args.extract_batch_size, CFG.LAYERS, "reread_empty"
    )
    ext_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

    # Built-in sanity check: default has identical prompt in with_prompt vs reread_empty
    def_idxs = [r["grid_idx"] for r in rows_out if r["role"] == "default" and r["valid"]]
    def_check = {}
    if def_idxs:
        w_def = acts_with[def_idxs].astype(np.float64)
        e_def = acts_empty[def_idxs].astype(np.float64)
        for li, L in enumerate(CFG.LAYERS):
            a, b = w_def[:, li, :], e_def[:, li, :]
            cos = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
            rel = np.linalg.norm(a - b, axis=1) / np.linalg.norm(a, axis=1)
            def_check[f"L{L}"] = {
                "n": len(def_idxs),
                "min_cos": float(cos.min()),
                "max_rel_l2": float(rel.max()),
            }
            if float(cos.min()) < 0.999:
                raise RuntimeError(f"default with_prompt vs reread_empty mismatch at L{L}: {def_check[f'L{L}']}")

    # Save outputs
    np.save(out / "acts_with_prompt.npy", acts_with)
    np.save(out / "acts_reread_empty.npy", acts_empty)
    (out / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows_out))
    (out / "rendered_prompts_sample.txt").write_text("".join(rendered_samples))

    total_sec = round(time.time() - t_start, 2)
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
        "pad_token_id": pad_id,
        "stop_ids": list(stop_ids),
        "markers": list(markers),
        "decoding": {"do_sample": False, "num_beams": 1, "max_new_tokens": CFG.MAX_NEW_TOKENS},
        "layers": list(CFG.LAYERS),
        "n_personas": len(personas),
        "n_questions": len(questions),
        "n_items": n_items,
        "n_invalid": n_invalid,
        "n_nan_valid_with_prompt": int((~np.isfinite(acts_with[np.asarray(valids, dtype=bool)])).sum())
        if any(valids)
        else 0,
        "n_nan_valid_reread_empty": int((~np.isfinite(acts_empty[np.asarray(valids, dtype=bool)])).sum())
        if any(valids)
        else 0,
        "max_abs_with_prompt": max_abs_with,
        "max_abs_reread_empty": max_abs_empty,
        "acts_shape": list(acts_with.shape),
        "acts_dtype": str(acts_with.dtype),
        "personas": [r for r, _ in personas],
        "question_ids": [q for q, _ in questions],
        "stop_reasons": stop_counts,
        "mean_kept_tokens": mean_kept,
        "default_reread_sanity": def_check,
        "gen_batch_size": args.gen_batch_size,
        "extract_batch_size": args.extract_batch_size,
        "timings_sec": {
            "load": load_sec,
            "generate": gen_sec,
            "extract_with_prompt": ext_with_sec,
            "extract_reread_empty": ext_empty_sec,
            "total": total_sec,
        },
        "throughput_replies_per_sec": round(n_items / max(gen_sec, 1e-6), 2),
        "peak_vram_gb": {"generate": gen_vram_gb, "extract": ext_vram_gb},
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
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    sums = "".join(
        f"{sha256_file(out / n)}  {n}\n"
        for n in (
            "rows.jsonl",
            "acts_with_prompt.npy",
            "acts_reread_empty.npy",
            "rendered_prompts_sample.txt",
            "manifest.json",
        )
    )
    (out / "SHA256SUMS.txt").write_text(sums)
    print(
        f"[{args.ckpt}] COMPLETE in {total_sec:.1f}s (gen={gen_sec:.1f}s, ext_w={ext_with_sec:.1f}s, "
        f"ext_e={ext_empty_sec:.1f}s) | invalid={n_invalid} | def_sanity={def_check}",
        flush=True,
    )


if __name__ == "__main__":
    main()
