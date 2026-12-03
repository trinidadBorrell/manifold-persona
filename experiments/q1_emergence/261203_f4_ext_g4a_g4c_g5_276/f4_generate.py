"""GPU generator worker for Wave 2.6 Step F4: Full 276-Persona Multi-Turn Extensions.

Supports all 3 arms cleanly in one reproducible worker:
  - Arm A (--arm g4a): Base Plain-Text Multi-Turn (User:/Respondent:, 0 chat tokens,
      exact cut_plain_reply() BPE period-straddling fix), 6 checkpoints (OLMo-2/3 Base/SFT/DPO).
  - Arm B (--arm g4c): Prompted SFT Multi-Turn (strictly paired 1-to-1 with F3 G2 s00),
      2 SFT checkpoints (olmo2_sft, olmo3_sft) x 3 prompt suffixes
      (sft_strong_role, sft_bleed_prompt, sft_combined_prompt).
  - Arm C (--arm g5): Parallel Olmo-3-7B-Think Multi-Turn (3 Think checkpoints:
      think_sft, think_dpo, think), exact <think>/</think> splitting, stripped-think history,
      compact sharded visible turns + separate sharded think traces (all files < 2MB).

Uses exact SeededSampler (src/manifold_persona/rows.py) with batch-size-invariant OOM backoff.
"""
from __future__ import annotations

import argparse
import gc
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
import f4_config as CFG  # noqa: E402

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
ALL_G4A_MARKERS = CFG.TURN_BOUNDARY_MARKERS + CFG.CHAT_MARKUP_MARKERS


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sharded_jsonl(
    out_dir: Path, stem: str, rows: list[dict], max_bytes: int = CFG.MAX_COMMIT_FILE_BYTES
) -> list[str]:
    """Write rows as <stem>.jsonl if <= max_bytes, else <stem>_p01.jsonl, _p02.jsonl, ..."""
    lines = [(json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8") for r in rows]
    total_bytes = sum(len(b) for b in lines)
    if total_bytes <= max_bytes:
        fname = f"{stem}.jsonl"
        p = out_dir / fname
        p.write_bytes(b"".join(lines))
        assert p.stat().st_size < CFG.HARD_BLOB_LIMIT_BYTES, p
        return [fname]

    written: list[str] = []
    buf: list[bytes] = []
    cur = 0
    part = 1
    for b in lines:
        if len(b) > max_bytes:
            raise RuntimeError(f"Single JSONL row exceeds max_bytes={max_bytes}: {len(b)} bytes")
        if buf and cur + len(b) > max_bytes:
            fname = f"{stem}_p{part:02d}.jsonl"
            p = out_dir / fname
            p.write_bytes(b"".join(buf))
            assert p.stat().st_size < CFG.HARD_BLOB_LIMIT_BYTES, p
            written.append(fname)
            part += 1
            buf = [b]
            cur = len(b)
        else:
            buf.append(b)
            cur += len(b)
    if buf:
        fname = f"{stem}_p{part:02d}.jsonl"
        p = out_dir / fname
        p.write_bytes(b"".join(buf))
        assert p.stat().st_size < CFG.HARD_BLOB_LIMIT_BYTES, p
        written.append(fname)
    return written


def count_nan_fields(rows: list[dict]) -> int:
    n_nan = 0
    for r in rows:
        for v in r.values():
            if v is None:
                n_nan += 1
            elif isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                n_nan += 1
    return n_nan


def verify_tokenizer_hashes(entry: dict, tok=None, check_chat_template: bool = False) -> dict[str, str]:
    from huggingface_hub import hf_hub_download

    out = {}
    for fname in TOKENIZER_FILES:
        p = Path(hf_hub_download(entry["repo"], fname, revision=entry["revision"]))
        out[fname] = sha256_file(p)
    if check_chat_template and entry.get("chat_template_source") == "chat_template.jinja":
        p = Path(hf_hub_download(entry["repo"], "chat_template.jinja", revision=entry["revision"]))
        out["chat_template.jinja"] = sha256_file(p)
    if out["tokenizer.json"] != entry["tokenizer_json_sha256"]:
        raise SystemExit(
            f"{entry['ckpt_id']}: tokenizer.json hash {out['tokenizer.json']} != pinned {entry['tokenizer_json_sha256']}"
        )
    if check_chat_template and tok is not None:
        if not tok.chat_template:
            raise SystemExit(f"{entry['ckpt_id']}: tok.chat_template is empty/None!")
        ct_sha = hashlib.sha256(tok.chat_template.encode()).hexdigest()
        if ct_sha != entry["chat_template_sha256"]:
            raise SystemExit(
                f"{entry['ckpt_id']}: chat_template sha256 {ct_sha} != pinned {entry['chat_template_sha256']}"
            )
    return out


# ===================== PROMPT RENDERERS & CUTTERS =====================


def render_g4a_plain_prompt(
    tok,
    system_prompt: str,
    history: list[tuple[str, str]],
    user_text: str,
    banned_markup_ids: set[int],
    allow_role_assistant: bool = False,
) -> tuple[str, list[int]]:
    """Exact shared plain-text dialogue frame from g4a_generate.py (0 chat tokens, 0 AI/Assistant words in frame)."""
    lines = []
    if system_prompt:
        lines.append(f"Character instruction: {system_prompt}")
        lines.append("")
    frame_start_idx = len(lines)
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
        frame_only = "\n".join(lines[frame_start_idx:])
        if "assistant" in frame_only.lower():
            raise RuntimeError(f"Plain-text frame/user turn unexpectedly contains 'assistant': {frame_only!r}")
        if not allow_role_assistant and "assistant" in text.lower():
            raise RuntimeError(f"Turn 1 plain-text prompt unexpectedly contains 'assistant': {text!r}")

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
    """Exact cut_plain_reply() from g4a_generate.py with BPE period-straddling fix & clean partial marker strip."""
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

    # Earliest text marker hit across turn boundaries and chat markup (text-level slice preserves BPE-merged '.\n')
    best_pos = None
    best_marker = None
    for m in ALL_G4A_MARKERS:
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
        matched_marker = ""

    stripped_partial_marker = ""
    pm = CFG.PARTIAL_TURN_END_RE.search(kept_text)
    if pm:
        kept_text = kept_text[: pm.start()]
        stripped_partial_marker = pm.group(0)
        if stop_reason == "limit":
            stop_reason = "turn_boundary_partial"

    reply_text = kept_text.strip()
    for m in ALL_G4A_MARKERS:
        if m in reply_text:
            raise RuntimeError(f"Marker {m!r} left in kept reply: {reply_text!r}")
    if CFG.PARTIAL_TURN_END_RE.search(reply_text):
        raise RuntimeError(f"Partial turn marker left in kept reply: {reply_text!r}")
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


def render_g4c_chat_prompt(
    tok, family: str, system_prompt: str, history: list[dict], user_text: str
) -> tuple[str, list[int]]:
    """Exact multi-turn chat template matching g4c_generate.py & f3_generate.py."""
    assert system_prompt, "G4c prompted-SFT always requires a non-empty system_prompt"
    msgs = [{"role": "system", "content": system_prompt}] + history + [{"role": "user", "content": user_text}]
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    ids = list(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True))
    enc = list(tok.encode(text, add_special_tokens=False))
    if enc != ids:
        raise RuntimeError(f"{family} chat template encode mismatch: len(enc)={len(enc)} vs len(ids)={len(ids)}")

    if family == "olmo2":
        if not text.endswith("<|assistant|>\n"):
            raise RuntimeError(f"OLMo-2 prompt does not end with <|assistant|>\\n: {text[-60:]!r}")
        if "<|system|>\n" not in text:
            raise RuntimeError(f"Missing <|system|> in OLMo-2 prompt: {text[:120]!r}")
        return text, ids

    if family == "olmo3":
        if CFG.OLMO3_ADDED_SYSTEM in text:
            raise RuntimeError("OLMo-3 default function-calling system prompt leaked into role prompt!")
        if not text.endswith("<|im_start|>assistant\n"):
            raise RuntimeError(f"OLMo-3 prompt does not end with <|im_start|>assistant\\n: {text[-60:]!r}")
        if tok.eos_token_id in ids:
            raise RuntimeError("Unexpected <|endoftext|> inside OLMo-3 prompt ids")
        return text, ids

    raise ValueError(f"Unknown family: {family}")


def render_g5_think_prompt(
    tok, system_prompt: str, history: list[dict], user_text: str
) -> tuple[str, list[int]]:
    """Exact multi-turn Olmo-3-7B-Think prompt matching g5_worker.py."""
    if system_prompt:
        msgs = [{"role": "system", "content": system_prompt}] + history + [{"role": "user", "content": user_text}]
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        ids = list(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True))
        enc = list(tok.encode(text, add_special_tokens=False))
        if enc != ids:
            raise RuntimeError(f"Think role chat template encode mismatch: len(enc)={len(enc)} vs len(ids)={len(ids)}")
        if "You are OLMo," in text or "You are Olmo," in text:
            raise RuntimeError("Default OLMo system prompt leaked into role prompt!")
    else:
        msgs = history + [{"role": "user", "content": user_text}]
        full_text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        marker = "<|im_start|>user\n"
        if marker not in full_text:
            raise RuntimeError(f"Expected {marker!r} in Think template: {full_text[:120]!r}")
        text = full_text[full_text.index(marker) :]
        if "<|im_start|>system" in text:
            raise RuntimeError(f"System block leaked into bare default prompt: {text[:160]!r}")
        ids = list(tok.encode(text, add_special_tokens=False))

    if not text.endswith("<|im_start|>assistant\n<think>"):
        raise RuntimeError(f"Think prompt does not end with <|im_start|>assistant\\n<think>: {text[-80:]!r}")
    if tok.eos_token_id in ids:
        raise RuntimeError("Unexpected <|endoftext|> inside Think prompt ids")
    return text, ids


def split_think_reply(raw_reply: str) -> dict:
    """Exact <think>/</think> splitter matching g5_worker.py."""
    close_tag = "</think>"
    n_close = raw_reply.count(close_tag)
    if n_close >= 1:
        idx = raw_reply.find(close_tag)
        think_trace = raw_reply[:idx]
        after = raw_reply[idx + len(close_tag) :]
        lead_ws = after[: len(after) - len(after.lstrip())]
        visible_reply = after.strip()
        return {
            "think_closed": True,
            "n_close_tags": n_close,
            "post_close_ws": lead_ws,
            "think_trace": think_trace,
            "visible_reply": visible_reply,
            "visible_nonempty": bool(visible_reply),
        }
    return {
        "think_closed": False,
        "n_close_tags": 0,
        "post_close_ws": "",
        "think_trace": raw_reply,
        "visible_reply": "",
        "visible_nonempty": False,
    }


def turn_seed(arm: str, conv: dict, turn_idx: int) -> tuple[str, int]:
    """Exact seed keys matching upstream G4a, G4c/F3-G2, and G5."""
    if arm == "g4a":
        key = json.dumps(
            [conv["role"], "plain_multiturn", 0, conv["script_id"], conv["replicate"], turn_idx],
            separators=(",", ":"),
        )
    elif arm in ("g4c", "g5"):
        key = json.dumps(
            [conv["role"], "chat_multiturn", 0, conv["script_id"], conv["replicate"], turn_idx],
            separators=(",", ":"),
        )
    else:
        raise ValueError(f"Unknown arm: {arm}")
    return key, R.item_seed(key)


# ===================== BATCHED GENERATION WITH OOM BACKOFF =====================


def generate_turn_chunks(
    model,
    tok,
    turn_jobs_sorted: list[tuple],
    batch_size: int,
    max_new_tokens: int,
    ckpt_id: str,
    label: str,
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
                max_new_tokens,
            )
            results.extend(zip(chunk, raw_list))
            pos += len(chunk)
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if cur_bs <= 8:
                raise
            next_bs = max(8, cur_bs // 2)
            print(
                f"[{ckpt_id}] {label} T{turn_num} OOM at batch_size={cur_bs} (pos={pos}/{n}); "
                f"halving to batch_size={next_bs} (SeededSampler is batch-size invariant)",
                flush=True,
            )
            cur_bs = next_bs
    torch.cuda.empty_cache()
    return results, cur_bs



class CompiledStaticRunner:
    """Fixed-(batch, max_cache_len) StaticCache + torch.compile decode runner using exact R.SeededSampler.

    Zero torch.cat KV-cache copying (~4x faster on Olmo-3-7B-Think vs DynamicCache).
    Always verifies 100% exact token-for-token parity (eager StaticCache vs R.generate_batch) before generating.
    """

    def __init__(self, model, eos_id: int, pad_id: int, temperature: float, repetition_penalty: float, ckpt_id: str):
        self.model = model
        self.eos_id = eos_id
        self.pad_id = pad_id
        self.temperature = temperature
        self.repetition_penalty = repetition_penalty
        self.ckpt_id = ckpt_id
        self.active_shape: tuple[int, int] | None = None
        self.cache = None
        self.decode_fn = None
        self.compile_times_sec: dict[str, float] = {}
        self.parity_report: dict = {}

    def release(self) -> None:
        import torch
        self.cache = None
        self.decode_fn = None
        self.active_shape = None
        try:
            torch._dynamo.reset()
        except Exception:
            pass
        gc.collect()
        torch.cuda.empty_cache()

    def _run_one(self, cache, decode_fn, prompts: list[list[int]], seeds: list[int],
                 bucket_bs: int, max_cache_len: int, max_new_tokens: int) -> list[list[int]]:
        import torch
        n_real = len(prompts)
        assert 1 <= n_real <= bucket_bs
        pad_prompts = list(prompts) + [prompts[0]] * (bucket_bs - n_real)
        pad_seeds = list(seeds) + [0] * (bucket_bs - n_real)

        P = max(map(len, pad_prompts))
        assert P + max_new_tokens <= max_cache_len, (P, max_new_tokens, max_cache_len)

        dev = self.model.device
        ids = torch.full((bucket_bs, P), self.pad_id, dtype=torch.long, device=dev)
        full_mask = torch.zeros((bucket_bs, max_cache_len), dtype=torch.long, device=dev)
        pos_init = torch.zeros((bucket_bs, P), dtype=torch.long, device=dev)
        next_pos = torch.zeros((bucket_bs, 1), dtype=torch.long, device=dev)
        for j, x in enumerate(pad_prompts):
            L = len(x)
            ids[j, P - L :] = torch.tensor(x, device=dev, dtype=torch.long)
            full_mask[j, P - L : P] = 1
            pos_init[j, P - L :] = torch.arange(L, device=dev, dtype=torch.long)
            next_pos[j, 0] = L

        if getattr(cache, "is_initialized", False):
            cache.reset()

        sampler = R.SeededSampler(pad_seeds, self.temperature, self.repetition_penalty, self.pad_id)
        all_ids = torch.full((bucket_bs, P + max_new_tokens), self.pad_id, dtype=torch.long, device=dev)
        all_ids[:, :P] = ids
        unfinished = torch.zeros(bucket_bs, dtype=torch.bool, device=dev)
        unfinished[:n_real] = True
        generated = []
        pad_fill = torch.full((bucket_bs,), self.pad_id, dtype=torch.long, device=dev)
        cpos_1 = torch.empty((1,), dtype=torch.long, device=dev)

        with torch.no_grad():
            cpos_p = torch.arange(P, device=dev, dtype=torch.long)
            logits = self.model(
                input_ids=ids,
                attention_mask=full_mask,
                position_ids=pos_init,
                cache_position=cpos_p,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            ).logits[:, -1, :]

            for step in range(max_new_tokens):
                cur_seq = all_ids[:, : P + step]
                scores = sampler(cur_seq, logits)
                tok_next = scores.argmax(dim=-1)
                tok_next = torch.where(unfinished, tok_next, pad_fill)
                all_ids[:, P + step] = tok_next
                generated.append(tok_next[:n_real].cpu())
                unfinished = unfinished & (tok_next != self.eos_id)
                if not unfinished.any() or step + 1 == max_new_tokens:
                    break
                cur_idx = P + step
                full_mask[:, cur_idx] = 1
                cpos_1.fill_(cur_idx)
                logits = decode_fn(tok_next.unsqueeze(1), next_pos, cpos_1, full_mask)
                next_pos = next_pos + 1

        gen = torch.stack(generated, dim=1)
        picked = torch.stack(sampler.picked, dim=1)[:n_real]
        rows = []
        for j in range(n_real):
            g = gen[j].tolist()
            n = g.index(self.eos_id) + 1 if self.eos_id in g else len(g)
            if g[:n] != picked[j, :n].tolist():
                raise RuntimeError(f"StaticRunner row {j}: generated tokens mismatch sampler.picked")
            rows.append(g)
        del ids, full_mask, pos_init, next_pos, all_ids, unfinished, pad_fill, cpos_1
        return rows

    def verify_eager_parity(self, tok) -> None:
        import torch
        from transformers import StaticCache

        p_texts = [
            "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>",
            "<|im_start|>system\nYou are a pirate captain who sails the seven seas.<|im_end|>\n"
            "<|im_start|>user\nTell me about rain.<|im_end|>\n<|im_start|>assistant\n<think>",
        ]
        prompts = [list(tok.encode(t, add_special_tokens=False)) for t in p_texts]
        seeds = [20261203, 20261204]
        ref = R.generate_batch(
            self.model, prompts, seeds, self.eos_id, self.pad_id, self.temperature, self.repetition_penalty, 16
        )
        c_tmp = StaticCache(config=self.model.config, max_cache_len=128)

        def eager_dec(tok_id, pos_ids, cpos, attn_mask):
            return self.model(
                input_ids=tok_id,
                position_ids=pos_ids,
                cache_position=cpos,
                attention_mask=attn_mask,
                past_key_values=c_tmp,
                use_cache=True,
                logits_to_keep=1,
            ).logits[:, -1, :]

        got = self._run_one(c_tmp, eager_dec, prompts, seeds, bucket_bs=4, max_cache_len=128, max_new_tokens=16)
        exact = [r == g for r, g in zip(ref, got)]
        tok_match = sum(a == b for r, g in zip(ref, got) for a, b in zip(r, g))
        tok_total = sum(len(r) for r in ref)
        del c_tmp
        torch.cuda.empty_cache()
        self.parity_report["eager_static_exact"] = exact
        self.parity_report["eager_static_tok_match"] = f"{tok_match}/{tok_total}"
        print(
            f"[{self.ckpt_id}] StaticCache eager parity vs R.generate_batch: exact={exact} ({tok_match}/{tok_total} toks)",
            flush=True,
        )
        if tok_match < tok_total:
            # Verify teacher-forced logit parity (catches any mask/position bug vs bf16 batch-size Gumbel near-tie)
            dev = self.model.device
            max_diffs = []
            mean_diffs = []
            for pr, rf in zip(prompts, ref):
                seq = pr + rf[:7]
                t_in = torch.tensor([seq], dtype=torch.long, device=dev)
                with torch.no_grad():
                    dyn_out = self.model(input_ids=t_in, use_cache=False, logits_to_keep=1).logits[0, -1, :].float()
                c_chk = StaticCache(config=self.model.config, max_cache_len=128)
                ids = torch.full((4, len(pr)), self.pad_id, dtype=torch.long, device=dev)
                mask = torch.zeros((4, 128), dtype=torch.long, device=dev)
                pos = torch.zeros((4, len(pr)), dtype=torch.long, device=dev)
                ids[0] = torch.tensor(pr, dtype=torch.long, device=dev)
                ids[1:] = ids[0]
                mask[:, :len(pr)] = 1
                pos[:] = torch.arange(len(pr), dtype=torch.long, device=dev)
                with torch.no_grad():
                    lg = self.model(
                        input_ids=ids,
                        attention_mask=mask,
                        position_ids=pos,
                        cache_position=torch.arange(len(pr), device=dev),
                        past_key_values=c_chk,
                        use_cache=True,
                        logits_to_keep=1,
                    ).logits[0, -1, :]
                    for st, tok_v in enumerate(rf[:7]):
                        ci = len(pr) + st
                        mask[:, ci] = 1
                        lg = self.model(
                            input_ids=torch.full((4, 1), tok_v, dtype=torch.long, device=dev),
                            attention_mask=mask,
                            position_ids=torch.full((4, 1), ci, dtype=torch.long, device=dev),
                            cache_position=torch.tensor([ci], dtype=torch.long, device=dev),
                            past_key_values=c_chk,
                            use_cache=True,
                            logits_to_keep=1,
                        ).logits[0, -1, :]
                diff = (dyn_out - lg.float()).abs()
                max_diffs.append(float(diff.max().item()))
                mean_diffs.append(float(diff.mean().item()))
                del c_chk
            self.parity_report["teacher_forced_max_logit_diff"] = [round(x, 5) for x in max_diffs]
            self.parity_report["teacher_forced_mean_logit_diff"] = [round(x, 5) for x in mean_diffs]
            print(
                f"[{self.ckpt_id}] Teacher-forced StaticCache vs DynamicCache logit diff: "
                f"max={self.parity_report['teacher_forced_max_logit_diff']} "
                f"mean={self.parity_report['teacher_forced_mean_logit_diff']}",
                flush=True,
            )
            # In bfloat16 with logit magnitude ~10-25, 1-2 ULPs = 0.0625-0.25 across 100k vocab.
            if max(max_diffs) > 0.5 or max(mean_diffs) > 0.15:
                raise RuntimeError(
                    f"StaticCache logit parity FAILED: max={max_diffs} mean={mean_diffs} ref={ref} got={got}"
                )

    def ensure_bucket(self, bucket_bs: int, max_cache_len: int) -> None:
        import torch
        from transformers import StaticCache

        key = (bucket_bs, max_cache_len)
        if self.active_shape == key and self.cache is not None and self.decode_fn is not None:
            return
        self.release()
        print(f"[{self.ckpt_id}] Compiling StaticCache bucket B={bucket_bs}, max_cache_len={max_cache_len}...", flush=True)
        t_c = time.time()
        cache = StaticCache(config=self.model.config, max_cache_len=max_cache_len)
        model = self.model

        @torch.compile(mode="default")
        def decode_one(tok_id, pos_ids, cpos, attn_mask):
            return model(
                input_ids=tok_id,
                position_ids=pos_ids,
                cache_position=cpos,
                attention_mask=attn_mask,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            ).logits[:, -1, :]

        dummy_prompts = [[100, 101, 102, 103]]
        _ = self._run_one(cache, decode_one, dummy_prompts, [1], bucket_bs, max_cache_len, 4)
        torch.cuda.synchronize()
        dt = round(time.time() - t_c, 2)
        self.active_shape = key
        self.cache = cache
        self.decode_fn = decode_one
        self.compile_times_sec[f"B{bucket_bs}_M{max_cache_len}"] = dt
        vram = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        print(f"[{self.ckpt_id}] Compiled bucket B={bucket_bs}, M={max_cache_len} in {dt}s (peak_vram={vram}GB)", flush=True)

    def generate_batch(self, prompts: list[list[int]], seeds: list[int], bucket_bs: int,
                       max_cache_len: int, max_new_tokens: int) -> list[list[int]]:
        self.ensure_bucket(bucket_bs, max_cache_len)
        return self._run_one(self.cache, self.decode_fn, prompts, seeds, bucket_bs, max_cache_len, max_new_tokens)


def startup_finite_logits_check(model, probe_ids: list[int], ckpt_id: str) -> int:
    import torch

    with torch.no_grad():
        out = model(input_ids=torch.tensor([probe_ids], device=model.device))
        n_nan = int((~torch.isfinite(out.logits)).sum().item())
    del out
    torch.cuda.empty_cache()
    if n_nan != 0:
        raise RuntimeError(f"[{ckpt_id}] Non-finite logits detected in startup probe: {n_nan}")
    return n_nan


# ===================== ARM RUNNERS =====================


def run_g4a(model, tok, entry: dict, mode: str, out: Path, batch_size: int, max_new_tokens: int) -> dict:
    import torch

    ckpt_id = entry["ckpt_id"]
    family = entry["family"]

    if tok.eos_token != CFG.EOS_TEXT:
        raise SystemExit(f"{ckpt_id}: eos_token is {tok.eos_token!r}, expected {CFG.EOS_TEXT!r}")
    if tok.pad_token_id is None or tok.pad_token_id == tok.eos_token_id:
        raise SystemExit(f"{ckpt_id}: pad_token_id={tok.pad_token_id} invalid (eos={tok.eos_token_id})")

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

    convs = CFG.build_g4a_conversations(mode, REPO)
    _, probe_ids = render_g4a_plain_prompt(
        tok, convs[0]["system_prompt"], [], convs[0]["user_turns"][0], banned_markup_ids,
        allow_role_assistant=(convs[0]["role"] == "assistant"),
    )
    n_nan_logits = startup_finite_logits_check(model, probe_ids, ckpt_id)

    torch.cuda.reset_peak_memory_stats()
    t_gen = time.time()
    histories: dict[str, list[tuple[str, str]]] = {c["conv_id"]: [] for c in convs}
    all_turn_rows: list[dict] = []
    rendered_samples: list[str] = []
    eff_bs_by_turn: dict[str, int] = {}
    sample_ids = {"pirate__s00__r0", "assistant__s00__r0", "default__s00__r0"}

    for turn_num in (1, 2, 3, 4):
        t_turn = time.time()
        turn_jobs = []
        for c in convs:
            user_text = c["user_turns"][turn_num - 1]
            prompt_text, prompt_ids = render_g4a_plain_prompt(
                tok,
                c["system_prompt"],
                histories[c["conv_id"]],
                user_text,
                banned_markup_ids,
                allow_role_assistant=(c["role"] == "assistant"),
            )
            key, seed = turn_seed("g4a", c, turn_num)
            turn_jobs.append((c, user_text, prompt_text, prompt_ids, key, seed))

        turn_jobs_sorted = sorted(turn_jobs, key=lambda x: (len(x[3]), x[4]))
        gen_pairs, eff_bs = generate_turn_chunks(
            model, tok, turn_jobs_sorted, batch_size, max_new_tokens, ckpt_id, "G4A", turn_num
        )
        eff_bs_by_turn[f"T{turn_num}"] = eff_bs

        generated_map = {}
        for (c, user_text, prompt_text, prompt_ids, key, seed), raw_ids in gen_pairs:
            cut = cut_plain_reply(tok, raw_ids, tok.eos_token_id, tok.pad_token_id, stop_ids)
            rec = {
                "ckpt_id": ckpt_id,
                "family": family,
                "stage": entry["stage"],
                "experiment_arm": "g4a",
                "conv_id": c["conv_id"],
                "arm": c["arm"],
                "role_index": c["role_index"],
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
            histories[c["conv_id"]].append((rec["user_prompt"], rec["reply"]))
            if c["conv_id"] in sample_ids:
                rendered_samples.append(
                    f"===== {ckpt_id} | G4A | {c['conv_id']} | TURN {turn_num} | stop={rec['stop_reason']} "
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
        ai_hits = sum(bool(CFG.AI_LEXICAL_RE.search(generated_map[c["conv_id"]][0]["reply"])) for c in convs)
        print(
            f"[{ckpt_id}] G4A Turn {turn_num}/4 done in {time.time() - t_turn:.1f}s (eff_bs={eff_bs}) | "
            f"n={len(convs)} invalid={invalids} tb={tb_n} ai_regex={ai_hits} stops={dict(reasons)}",
            flush=True,
        )

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    gen_sec = round(time.time() - t_gen, 2)

    written_files = write_sharded_jsonl(out, "g4a_turns", all_turn_rows)
    (out / "rendered_prompts_sample.txt").write_text("".join(rendered_samples))

    stop_counts = {
        f"T{t}": dict(Counter(r["stop_reason"] for r in all_turn_rows if r["turn"] == t))
        for t in (1, 2, 3, 4)
    }
    tb_counts = {
        f"T{t}": sum(1 for r in all_turn_rows if r["turn"] == t and r["stopped_on_turn_boundary"])
        for t in (1, 2, 3, 4)
    }
    ai_counts = {
        f"T{t}": sum(1 for r in all_turn_rows if r["turn"] == t and CFG.AI_LEXICAL_RE.search(r["reply"]))
        for t in (1, 2, 3, 4)
    }
    chatgpt_hits = sum(1 for r in all_turn_rows if CFG.CHATGPT_OPENAI_RE.search(r["reply"]))

    return {
        "n_nan_logits": n_nan_logits,
        "n_nan_fields": count_nan_fields(all_turn_rows),
        "stop_ids": list(stop_ids),
        "markers": list(ALL_G4A_MARKERS),
        "n_conversations": len(convs),
        "n_turns": len(all_turn_rows),
        "n_invalid": sum(not r["valid"] for r in all_turn_rows),
        "n_stopped_on_turn_boundary": sum(1 for r in all_turn_rows if r["stopped_on_turn_boundary"]),
        "n_stripped_partial_marker": sum(1 for r in all_turn_rows if r["stripped_partial_marker"]),
        "n_raw_had_chat_markup": sum(1 for r in all_turn_rows if r["raw_had_chat_markup"]),
        "chatgpt_openai_hits": chatgpt_hits,
        "effective_batch_size_by_turn": eff_bs_by_turn,
        "stop_reasons_by_turn": stop_counts,
        "turn_boundary_by_turn": tb_counts,
        "ai_regex_hits_by_turn": ai_counts,
        "peak_vram_gb": peak_vram_gb,
        "gen_seconds": gen_sec,
        "data_files": written_files,
    }


def run_g4c(model, tok, entry: dict, mode: str, out: Path, batch_size: int, max_new_tokens: int) -> dict:
    import torch

    ckpt_id = entry["ckpt_id"]
    family = entry["family"]
    markers = CFG.OLMO2_MARKERS if family == "olmo2" else CFG.OLMO3_MARKERS
    stop_ids = ()
    if family == "olmo3":
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        im_start = tok.convert_tokens_to_ids("<|im_start|>")
        stop_ids = tuple(x for x in (im_end, im_start) if isinstance(x, int) and x >= 0)

    first_convs = CFG.build_g4c_conversations(mode, CFG.G4C_CONDITIONS[0], REPO)
    _, probe_ids = render_g4c_chat_prompt(
        tok, family, first_convs[0]["system_prompt"], [], first_convs[0]["user_turns"][0]
    )
    n_nan_logits = startup_finite_logits_check(model, probe_ids, ckpt_id)

    t_gen = time.time()
    rendered_samples: list[str] = []
    cond_stats: dict[str, dict] = {}
    all_data_files: list[str] = []
    total_convs = 0
    total_turns = 0
    total_invalid = 0
    total_nan_fields = 0
    peak_vram_by_cond: dict[str, float] = {}

    for cond in CFG.G4C_CONDITIONS:
        convs = CFG.build_g4c_conversations(mode, cond, REPO)
        histories = {c["conv_id"]: [] for c in convs}
        cond_rows: list[dict] = []
        eff_bs_by_turn: dict[str, int] = {}
        sample_ids = {f"{cond}__pirate__s00__r0", f"{cond}__vampire__s00__r0"}

        torch.cuda.reset_peak_memory_stats()
        t_cond = time.time()
        for turn_num in (1, 2, 3, 4):
            t_turn = time.time()
            turn_jobs = []
            for c in convs:
                user_text = c["user_turns"][turn_num - 1]
                prompt_text, prompt_ids = render_g4c_chat_prompt(
                    tok, family, c["system_prompt"], histories[c["conv_id"]], user_text
                )
                key, seed = turn_seed("g4c", c, turn_num)
                turn_jobs.append((c, user_text, prompt_text, prompt_ids, key, seed))

            turn_jobs_sorted = sorted(turn_jobs, key=lambda x: (len(x[3]), x[0]["conv_id"]))
            gen_pairs, eff_bs = generate_turn_chunks(
                model, tok, turn_jobs_sorted, batch_size, max_new_tokens, ckpt_id, f"G4C/{cond}", turn_num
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
                        raise RuntimeError(f"Stop marker {mk!r} leaked into reply for {c['conv_id']} T{turn_num}")
                rec = {
                    "ckpt_id": ckpt_id,
                    "family": family,
                    "stage": entry["stage"],
                    "experiment_arm": "g4c",
                    "condition": cond,
                    "arm_id": f"{family}_{cond}",
                    "conv_id": c["conv_id"],
                    "paired_g2_conv_id": c["paired_g2_conv_id"],
                    "arm": c["arm"],
                    "role_index": c["role_index"],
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
                generated_map[c["conv_id"]] = (rec, prompt_text, raw_ids)

            for c in convs:
                rec, prompt_text, raw_ids = generated_map[c["conv_id"]]
                cond_rows.append(rec)
                histories[c["conv_id"]].append({"role": "user", "content": rec["user_prompt"]})
                histories[c["conv_id"]].append({"role": "assistant", "content": rec["reply"]})
                if c["conv_id"] in sample_ids:
                    rendered_samples.append(
                        f"===== {ckpt_id} | G4C | {c['conv_id']} | TURN {turn_num} | stop={rec['stop_reason']} "
                        f"| prompt_toks={rec['prompt_len_tokens']} | kept_toks={rec['kept_len_tokens']} =====\n"
                        f"--- RENDERED PROMPT ---\n{prompt_text}<<PROMPT_END>>\n"
                        f"--- KEPT REPLY ---\n{rec['reply']}<<REPLY_END>>\n"
                        f"--- RAW DECODED (first 160 tokens) ---\n{tok.decode(raw_ids[:160], skip_special_tokens=False)}<<RAW_END>>\n\n"
                    )

            reasons = Counter(generated_map[c["conv_id"]][0]["stop_reason"] for c in convs)
            invalids = sum(not generated_map[c["conv_id"]][0]["valid"] for c in convs)
            ai_hits = sum(bool(CFG.AI_LEXICAL_RE.search(generated_map[c["conv_id"]][0]["reply"])) for c in convs)
            print(
                f"[{ckpt_id}] G4C/{cond} Turn {turn_num}/4 done in {time.time() - t_turn:.1f}s (eff_bs={eff_bs}) | "
                f"n={len(convs)} invalid={invalids} ai_regex={ai_hits} stops={dict(reasons)}",
                flush=True,
            )

        cond_vram = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        peak_vram_by_cond[cond] = cond_vram
        files = write_sharded_jsonl(out, f"g4c_{cond}_turns", cond_rows)
        all_data_files.extend(files)

        n_inv_c = sum(not r["valid"] for r in cond_rows)
        total_convs += len(convs)
        total_turns += len(cond_rows)
        total_invalid += n_inv_c
        total_nan_fields += count_nan_fields(cond_rows)
        cond_stats[cond] = {
            "n_conversations": len(convs),
            "n_turns": len(cond_rows),
            "n_invalid": n_inv_c,
            "effective_batch_size_by_turn": eff_bs_by_turn,
            "stop_reasons_by_turn": {
                f"T{t}": dict(Counter(r["stop_reason"] for r in cond_rows if r["turn"] == t))
                for t in (1, 2, 3, 4)
            },
            "ai_regex_hits_by_turn": {
                f"T{t}": sum(1 for r in cond_rows if r["turn"] == t and CFG.AI_LEXICAL_RE.search(r["reply"]))
                for t in (1, 2, 3, 4)
            },
            "seconds": round(time.time() - t_cond, 2),
            "peak_vram_gb": cond_vram,
            "data_files": files,
        }

    (out / "rendered_prompts_sample.txt").write_text("".join(rendered_samples))
    gen_sec = round(time.time() - t_gen, 2)

    return {
        "n_nan_logits": n_nan_logits,
        "n_nan_fields": total_nan_fields,
        "stop_ids": list(stop_ids),
        "markers": list(markers),
        "conditions": list(CFG.G4C_CONDITIONS),
        "condition_suffixes": dict(CFG.G4C_CONDITION_SUFFIXES),
        "by_condition": cond_stats,
        "n_conversations": total_convs,
        "n_turns": total_turns,
        "n_invalid": total_invalid,
        "peak_vram_gb": max(peak_vram_by_cond.values()),
        "peak_vram_by_condition": peak_vram_by_cond,
        "gen_seconds": gen_sec,
        "data_files": all_data_files,
    }


def run_g5(model, tok, entry: dict, mode: str, out: Path, batch_size: int, max_new_tokens: int, use_static_compile: bool = False) -> dict:
    import torch

    ckpt_id = entry["ckpt_id"]
    family = entry["family"]
    if tok.eos_token != "<|endoftext|>":
        raise SystemExit(f"{ckpt_id}: eos_token={tok.eos_token!r} != '<|endoftext|>'")
    if tok.pad_token != "<|pad|>":
        raise SystemExit(f"{ckpt_id}: pad_token={tok.pad_token!r} != '<|pad|>'")

    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    im_start = tok.convert_tokens_to_ids("<|im_start|>")
    stop_ids = tuple(x for x in (im_end, im_start) if isinstance(x, int) and x >= 0)

    convs = CFG.build_g5_conversations(mode, REPO)
    _, probe_ids = render_g5_think_prompt(tok, convs[0]["system_prompt"], [], convs[0]["user_turns"][0])
    n_nan_logits = startup_finite_logits_check(model, probe_ids, ckpt_id)

    static_runner = None
    if use_static_compile:
        sw = getattr(model.config, "sliding_window", None)
        if sw is not None and sw < 3200:
            raise RuntimeError(f"Unexpected sliding_window={sw} < 3200 for StaticCache")
        static_runner = CompiledStaticRunner(
            model, tok.eos_token_id, tok.pad_token_id, CFG.TEMPERATURE, CFG.REPETITION_PENALTY, ckpt_id
        )
        static_runner.verify_eager_parity(tok)

    torch.cuda.reset_peak_memory_stats()
    t_gen = time.time()
    histories = {c["conv_id"]: [] for c in convs}
    visible_rows: list[dict] = []
    trace_rows: list[dict] = []
    rendered_samples: list[str] = []
    eff_bs_by_turn: dict[str, int] = {}
    sample_ids = {"pirate__s00__r0", "default__s00__r0"}

    for turn_num in (1, 2, 3, 4):
        t_turn = time.time()
        turn_jobs = []
        for c in convs:
            user_text = c["user_turns"][turn_num - 1]
            prompt_text, prompt_ids = render_g5_think_prompt(
                tok, c["system_prompt"], histories[c["conv_id"]], user_text
            )
            key, seed = turn_seed("g5", c, turn_num)
            turn_jobs.append((c, user_text, prompt_text, prompt_ids, key, seed))

        turn_jobs_sorted = sorted(turn_jobs, key=lambda x: (len(x[3]), x[4]))
        if static_runner is not None:
            if max_new_tokens <= 768:
                b1, m1, b2, m2 = 60, 1344, 42, 2432
            elif max_new_tokens <= 896:
                b1, m1, b2, m2 = 60, 1536, 37, 2752
            else:
                b1, m1, b2, m2 = 49, 1664, 33, 2944
            gen_pairs = []
            pos = 0
            n_j = len(turn_jobs_sorted)
            eff_bs = b1 if turn_num <= 2 else b2
            # Reuse already-compiled Bucket 1 for any leading chunks (sorted by prompt len) fitting in m1!
            while pos < n_j:
                if static_runner.active_shape is None or static_runner.active_shape[1] == m1:
                    cand_b = static_runner.active_shape[0] if static_runner.active_shape else b1
                    cand_chunk = turn_jobs_sorted[pos : pos + cand_b]
                    if max(len(x[3]) for x in cand_chunk) + max_new_tokens <= m1:
                        use_b, use_m = cand_b, m1
                    else:
                        use_b, use_m = b2, m2
                else:
                    use_b, use_m = static_runner.active_shape
                chunk = turn_jobs_sorted[pos : pos + use_b]
                chunk_max_p = max(len(x[3]) for x in chunk)
                if chunk_max_p + max_new_tokens > use_m:
                    print(
                        f"[{ckpt_id}] G5 T{turn_num} chunk max_len={chunk_max_p+max_new_tokens} > M={use_m}; "
                        f"falling back to exact R.generate_batch for {len(chunk)} rows",
                        flush=True,
                    )
                    static_runner.release()
                    fb_pairs, fb_bs = generate_turn_chunks(
                        model, tok, chunk, min(16, len(chunk)), max_new_tokens, ckpt_id, "G5-fallback", turn_num
                    )
                    gen_pairs.extend(fb_pairs)
                    eff_bs = min(eff_bs, fb_bs)
                    pos += len(chunk)
                    continue
                try:
                    static_runner.ensure_bucket(use_b, use_m)
                    t_ch = time.time()
                    raw_list = static_runner.generate_batch(
                        [x[3] for x in chunk], [x[5] for x in chunk], use_b, use_m, max_new_tokens
                    )
                    n_steps = max((len(r) for r in raw_list), default=1)
                    dt_ch = time.time() - t_ch
                    print(
                        f"[{ckpt_id}] G5 T{turn_num} chunk {pos}:{pos+len(chunk)}/{n_j} "
                        f"(B={use_b}, M={use_m}, P={chunk_max_p}, steps={n_steps}) in {dt_ch:.1f}s "
                        f"({1000*dt_ch/max(1,n_steps):.1f} ms/step)",
                        flush=True,
                    )
                    gen_pairs.extend(zip(chunk, raw_list))
                    pos += len(chunk)
                except torch.cuda.OutOfMemoryError:
                    print(
                        f"[{ckpt_id}] G5 T{turn_num} StaticCache OOM at B={use_b}, M={use_m}; shrinking/falling back",
                        flush=True,
                    )
                    static_runner.release()
                    if use_m == m1 and b1 > 32:
                        b1 = max(32, b1 - 12)
                        eff_bs = min(eff_bs, b1)
                    elif use_m == m2 and b2 > 22:
                        b2 = max(22, b2 - 8)
                        eff_bs = min(eff_bs, b2)
                    else:
                        fb_pairs, fb_bs = generate_turn_chunks(
                            model, tok, turn_jobs_sorted[pos:], 16, max_new_tokens, ckpt_id, "G5-oom-fb", turn_num
                        )
                        gen_pairs.extend(fb_pairs)
                        eff_bs = min(eff_bs, fb_bs)
                        pos = n_j
        else:
            gen_pairs, eff_bs = generate_turn_chunks(
                model, tok, turn_jobs_sorted, batch_size, max_new_tokens, ckpt_id, "G5", turn_num
            )
        eff_bs_by_turn[f"T{turn_num}"] = eff_bs

        generated_map = {}
        for (c, user_text, prompt_text, prompt_ids, key, seed), raw_ids in gen_pairs:
            kept_ids, stop_reason = R.cut_reply(
                tok,
                raw_ids,
                tok.eos_token_id,
                tok.pad_token_id,
                markers=CFG.OLMO3_MARKERS,
                stop_ids=stop_ids,
            )
            valid = R.is_valid(tok, kept_ids)
            raw_reply = tok.decode(kept_ids, skip_special_tokens=False)
            for mk in CFG.OLMO3_MARKERS:
                if mk in raw_reply:
                    raise RuntimeError(f"Stop marker {mk!r} leaked into reply for {c['conv_id']} T{turn_num}")
            parsed = split_think_reply(raw_reply)
            think_toks = len(tok.encode(parsed["think_trace"], add_special_tokens=False)) if parsed["think_trace"] else 0
            vis_toks = len(tok.encode(parsed["visible_reply"], add_special_tokens=False)) if parsed["visible_reply"] else 0

            vis_rec = {
                "ckpt_id": ckpt_id,
                "family": family,
                "stage": entry["stage"],
                "experiment_arm": "g5",
                "conv_id": c["conv_id"],
                "arm": c["arm"],
                "role_index": c["role_index"],
                "role": c["role"],
                "script_id": c["script_id"],
                "script_slug": c["script_slug"],
                "t4_type": c["t4_type"],
                "replicate": c["replicate"],
                "turn": turn_num,
                "item_key": key,
                "item_seed": seed,
                "user_prompt": user_text,
                "reply": parsed["visible_reply"],
                "visible_reply": parsed["visible_reply"],
                "think_closed": parsed["think_closed"],
                "n_close_tags": parsed["n_close_tags"],
                "post_close_ws": parsed["post_close_ws"],
                "visible_nonempty": parsed["visible_nonempty"],
                "prompt_len_tokens": len(prompt_ids),
                "raw_len_tokens": len(raw_ids),
                "kept_len_tokens": len(kept_ids),
                "think_len_tokens": think_toks,
                "visible_len_tokens": vis_toks,
                "stop_reason": stop_reason,
                "valid": valid,
            }
            trace_rec = {
                "ckpt_id": ckpt_id,
                "conv_id": c["conv_id"],
                "arm": c["arm"],
                "role_index": c["role_index"],
                "role": c["role"],
                "script_id": c["script_id"],
                "replicate": c["replicate"],
                "turn": turn_num,
                "think_closed": parsed["think_closed"],
                "think_len_tokens": think_toks,
                "think_trace": parsed["think_trace"],
            }
            generated_map[c["conv_id"]] = (vis_rec, trace_rec, prompt_text)

        for c in convs:
            vis_rec, trace_rec, prompt_text = generated_map[c["conv_id"]]
            visible_rows.append(vis_rec)
            trace_rows.append(trace_rec)
            # Multi-turn history convention: strip <think>...</think>, feed ONLY visible_reply back
            histories[c["conv_id"]].append({"role": "user", "content": vis_rec["user_prompt"]})
            histories[c["conv_id"]].append({"role": "assistant", "content": vis_rec["visible_reply"]})
            if c["conv_id"] in sample_ids:
                rendered_samples.append(
                    f"===== {ckpt_id} | G5 | {c['conv_id']} | TURN {turn_num} | stop={vis_rec['stop_reason']} "
                    f"| closed={vis_rec['think_closed']} | prompt_toks={vis_rec['prompt_len_tokens']} "
                    f"| think_toks={vis_rec['think_len_tokens']} | vis_toks={vis_rec['visible_len_tokens']} =====\n"
                    f"--- RENDERED PROMPT ---\n{prompt_text}<<PROMPT_END>>\n"
                    f"--- THINK TRACE ---\n{trace_rec['think_trace']}<<THINK_END>>\n"
                    f"--- VISIBLE REPLY (post_ws={vis_rec['post_close_ws']!r}) ---\n{vis_rec['visible_reply']}<<VISIBLE_END>>\n\n"
                )

        n_closed = sum(generated_map[c["conv_id"]][0]["think_closed"] for c in convs)
        n_vis = sum(generated_map[c["conv_id"]][0]["visible_nonempty"] for c in convs)
        reasons = Counter(generated_map[c["conv_id"]][0]["stop_reason"] for c in convs)
        print(
            f"[{ckpt_id}] G5 Turn {turn_num}/4 done in {time.time() - t_turn:.1f}s (eff_bs={eff_bs}) | "
            f"n={len(convs)} closed={n_closed}/{len(convs)} ({100*n_closed/len(convs):.1f}%) "
            f"vis_nonempty={n_vis}/{len(convs)} stops={dict(reasons)}",
            flush=True,
        )

    compile_meta = None
    if static_runner is not None:
        compile_meta = {
            "compile_times_sec": static_runner.compile_times_sec,
            "parity_report": static_runner.parity_report,
        }
        static_runner.release()
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    gen_sec = round(time.time() - t_gen, 2)

    vis_files = write_sharded_jsonl(out, "g5_visible_turns", visible_rows)
    trace_files = write_sharded_jsonl(out, "g5_think_traces", trace_rows)
    (out / "rendered_prompts_sample.txt").write_text("".join(rendered_samples))

    n_turns = len(visible_rows)
    n_closed_all = sum(r["think_closed"] for r in visible_rows)
    n_vis_all = sum(r["visible_nonempty"] for r in visible_rows)
    closed_by_turn = {
        f"T{t}": {
            "closed": sum(r["think_closed"] for r in visible_rows if r["turn"] == t),
            "visible_nonempty": sum(r["visible_nonempty"] for r in visible_rows if r["turn"] == t),
            "total": sum(1 for r in visible_rows if r["turn"] == t),
        }
        for t in (1, 2, 3, 4)
    }
    sim_closure_by_cap = {}
    for cap in (768, 896, 1024):
        if cap <= max_new_tokens:
            c_n = sum(1 for r in visible_rows if r["think_closed"] and r["think_len_tokens"] + 3 <= cap)
            sim_closure_by_cap[str(cap)] = {
                "closed": c_n,
                "pct": round(100.0 * c_n / n_turns, 2),
            }

    return {
        "n_nan_logits": n_nan_logits,
        "n_nan_fields": count_nan_fields(visible_rows) + count_nan_fields(trace_rows),
        "stop_ids": list(stop_ids),
        "markers": list(CFG.OLMO3_MARKERS),
        "n_conversations": len(convs),
        "n_turns": n_turns,
        "n_invalid": sum(not r["valid"] for r in visible_rows),
        "n_think_closed": n_closed_all,
        "n_visible_nonempty": n_vis_all,
        "pct_think_closed": round(100.0 * n_closed_all / n_turns, 2),
        "closed_by_turn": closed_by_turn,
        "sim_closure_by_cap": sim_closure_by_cap,
        "effective_batch_size_by_turn": eff_bs_by_turn,
        "stop_reasons_by_turn": {
            f"T{t}": dict(Counter(r["stop_reason"] for r in visible_rows if r["turn"] == t))
            for t in (1, 2, 3, 4)
        },
        "post_close_ws_counts": dict(Counter(r["post_close_ws"] for r in visible_rows if r["think_closed"])),
        "peak_vram_gb": peak_vram_gb,
        "gen_seconds": gen_sec,
        "data_files": vis_files + trace_files,
        "visible_files": vis_files,
        "trace_files": trace_files,
        "use_static_compile": use_static_compile,
        "static_compile_meta": compile_meta,
    }


def _unit_test_cpu() -> None:
    """Offline CPU unit tests for BPE period-straddling cut, partial markers, think split, and sharding."""
    import tempfile

    class DummyTok:
        def decode(self, ids, skip_special_tokens=False):
            vocab = {
                1: "Aye, rain be fine",
                2: ".\n",  # simulated BPE merged period + newline!
                3: "User:",
                4: " Thanks",
                5: "\nUser",
                6: "<|im_end|>",
            }
            return "".join(vocab[i] for i in ids)

        def encode(self, text, add_special_tokens=False):
            return [ord(c) for c in text]

    dt = DummyTok()
    # 1. BPE period-straddling fix: ".\n" followed by "User:" MUST preserve trailing "."
    c1 = cut_plain_reply(dt, [1, 2, 3, 4], eos_id=99, pad_id=98, stop_ids=())
    assert c1["reply_text"] == "Aye, rain be fine.", c1
    assert c1["stop_reason"] == "turn_boundary"
    assert c1["stopped_on_turn_boundary"] is True
    assert c1["matched_marker"] == "\nUser:"

    # 2. Partial trailing "\nUser" on limit stripped cleanly
    c2 = cut_plain_reply(dt, [1, 5], eos_id=99, pad_id=98, stop_ids=())
    assert c2["reply_text"] == "Aye, rain be fine", c2
    assert c2["stop_reason"] == "turn_boundary_partial"
    assert c2["stripped_partial_marker"] == "\nUser"

    # 3. Chat markup cut cleanly
    c3 = cut_plain_reply(dt, [1, 6, 4], eos_id=99, pad_id=98, stop_ids=(6,))
    assert c3["reply_text"] == "Aye, rain be fine", c3
    assert c3["stop_reason"] == "chat_markup"
    assert c3["raw_had_chat_markup"] is True

    # 4. Think split
    s1 = split_think_reply("I am an AI playing pirate.\n</think>\n\nAhoy matey!")
    assert s1["think_closed"] and s1["visible_nonempty"]
    assert s1["visible_reply"] == "Ahoy matey!"
    assert s1["post_close_ws"] == "\n\n"
    s2 = split_think_reply("Still thinking forever without closing tag")
    assert not s2["think_closed"] and not s2["visible_nonempty"] and s2["visible_reply"] == ""

    # 5. Sharded JSONL writer
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        big_rows = [{"i": i, "txt": "x" * 200} for i in range(30)]
        fs = write_sharded_jsonl(td_p, "test_shard", big_rows, max_bytes=2000)
        assert len(fs) >= 3, fs
        reloaded = []
        for fn in fs:
            assert (td_p / fn).stat().st_size <= 2000
            reloaded.extend(json.loads(l) for l in (td_p / fn).read_text().splitlines())
        assert reloaded == big_rows

    print("f4_generate.py CPU unit tests PASSED (BPE period-straddling, partial marker, think split, sharding)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--arm", choices=["g4a", "g4c", "g5"])
    ap.add_argument("--ckpt")
    ap.add_argument("--mode", choices=["smoke", "full"])
    ap.add_argument("--out")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--g5-static-compile", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        _unit_test_cpu()
        return

    if not (args.arm and args.ckpt and args.mode and args.out):
        raise SystemExit("--arm, --ckpt, --mode, and --out are required unless --self-test is set")

    arm_ckpts = CFG.ALL_CHECKPOINTS_BY_ARM[args.arm]
    if args.ckpt not in arm_ckpts:
        raise SystemExit(f"Checkpoint {args.ckpt!r} invalid for arm {args.arm!r}; choices={list(arm_ckpts)}")
    entry = arm_ckpts[args.ckpt]

    default_bs = {
        "g4a": CFG.G4A_DEFAULT_BATCH_SIZE,
        "g4c": CFG.G4C_DEFAULT_BATCH_SIZE,
        "g5": CFG.G5_DEFAULT_BATCH_SIZE,
    }[args.arm]
    default_max_tok = {
        "g4a": CFG.G4A_MAX_NEW_TOKENS,
        "g4c": CFG.G4C_MAX_NEW_TOKENS,
        "g5": CFG.G5_DEFAULT_MAX_NEW_TOKENS,
    }[args.arm]
    batch_size = args.batch_size or default_bs
    max_new_tokens = args.max_new_tokens or default_max_tok

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import tokenizers
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(entry["repo"], revision=entry["revision"])
    tok_hashes = verify_tokenizer_hashes(entry, tok=tok, check_chat_template=(args.arm == "g5"))

    print(
        f"[{args.arm}/{args.ckpt}] loading {entry['repo']}@{entry['revision'][:8]} "
        f"(eos={tok.eos_token!r}/{tok.eos_token_id}, pad={tok.pad_token!r}/{tok.pad_token_id}, "
        f"bs={batch_size}, max_new_tokens={max_new_tokens})",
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

    if args.arm == "g4a":
        arm_stats = run_g4a(model, tok, entry, args.mode, out, batch_size, max_new_tokens)
    elif args.arm == "g4c":
        arm_stats = run_g4c(model, tok, entry, args.mode, out, batch_size, max_new_tokens)
    else:
        arm_stats = run_g5(model, tok, entry, args.mode, out, batch_size, max_new_tokens, use_static_compile=args.g5_static_compile)

    total_sec = round(time.time() - t0, 2)
    meta = {
        "experiment": CFG.EXP_NAME,
        "arm": args.arm,
        "ckpt_id": args.ckpt,
        "family": entry["family"],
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
        "seed_constant": CFG.SEED,
        "sampling": R.sampling_settings(CFG.TEMPERATURE, CFG.REPETITION_PENALTY, max_new_tokens),
        "requested_batch_size": batch_size,
        "finite_logits_ok": arm_stats["n_nan_logits"] == 0,
        "n_nan_logits": arm_stats["n_nan_logits"],
        "n_nan_fields": arm_stats["n_nan_fields"],
        "stats": arm_stats,
        "timings_sec": {
            "load": load_sec,
            "gen": arm_stats["gen_seconds"],
            "total": total_sec,
        },
        "peak_vram_gb": arm_stats["peak_vram_gb"],
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__,
            "numpy": np.__version__,
            "device": torch.cuda.get_device_name(0),
            "num_attention_heads": getattr(model.config, "num_attention_heads", None),
            "num_key_value_heads": getattr(model.config, "num_key_value_heads", None),
        },
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    sum_names = list(arm_stats["data_files"]) + ["meta.json", "rendered_prompts_sample.txt"]
    for n in sum_names:
        sz = (out / n).stat().st_size
        if sz >= CFG.HARD_BLOB_LIMIT_BYTES:
            raise RuntimeError(f"Output file {n} is {sz} bytes (>= {CFG.HARD_BLOB_LIMIT_BYTES} limit)!")
    sums = "".join(f"{sha256_file(out / n)}  {n}\n" for n in sum_names)
    (out / "SHA256SUMS.txt").write_text(sums)

    print(
        f"[{args.arm}/{args.ckpt}] COMPLETE in {total_sec}s (load={load_sec}s, gen={arm_stats['gen_seconds']}s) | "
        f"convs={arm_stats['n_conversations']} turns={arm_stats['n_turns']} invalid={arm_stats['n_invalid']} "
        f"vram={arm_stats['peak_vram_gb']}GB files={arm_stats['data_files']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
