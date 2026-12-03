"""GPU worker for Wave 2 Task G1 (Prompted SFT Context-Distillation Test).

Runs inside Modal A100-80GB containers (OLMo-2 with transformers==4.47.1; OLMo-3 with transformers==4.57.1).
Executes:
  - Part 1: Harmless Preference log-odds (exact 100 pairs x 2 orders = 200 items, 3 conditions + OLMo-3 bare diag)
  - Part 2 (OLMo-2 only): w3/w4 self-prompt tail & position (4 wordings x 40 questions x 3 reps = 480 replies + L9/L17/L23 mean acts)
  - Part 3: Role adoption & in-role AI bleed generation (3 conditions x 8 clean roles x 10 Run A questions x 2 reps = 480 replies/model)
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import g1_config as CFG  # noqa: E402


def load_rows_module(repo_root: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("g1_rows", repo_root / "src/manifold_persona/rows.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def atomic_write_text(path: Path, text: str):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj):
    atomic_write_text(path, json.dumps(obj, indent=1, ensure_ascii=False))


def atomic_write_jsonl(path: Path, rows: list[dict]):
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    atomic_write_text(path, text)


def verify_tokenizer_and_load(model_key: str, device: str = "cuda"):
    import torch
    import transformers
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = CFG.MODELS[model_key]
    repo, rev = spec["repo"], spec["revision"]

    tok_json_path = Path(hf_hub_download(repo, "tokenizer.json", revision=rev))
    got_tok_sha = CFG.sha256_file(tok_json_path)
    if got_tok_sha != spec["tokenizer_json_sha256"]:
        raise RuntimeError(
            f"{model_key}: tokenizer.json sha256 {got_tok_sha} != pinned {spec['tokenizer_json_sha256']}"
        )

    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    if tok.eos_token != spec["eos_token"]:
        raise RuntimeError(f"{model_key}: eos_token {tok.eos_token!r} != {spec['eos_token']!r}")
    if tok.pad_token_id is None:
        raise RuntimeError(f"{model_key}: pad_token_id is None")

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(repo, revision=rev, torch_dtype=torch.bfloat16).to(device).eval()
    commit = getattr(model.config, "_commit_hash", None)
    if commit != rev:
        raise RuntimeError(f"{model_key}: loaded commit {commit} != pinned {rev}")

    meta = {
        "model_key": model_key,
        "repo": repo,
        "revision": rev,
        "loaded_commit": commit,
        "tokenizer_json_sha256": got_tok_sha,
        "chat_template_sha256": hashlib.sha256((tok.chat_template or "").encode()).hexdigest(),
        "eos_token": tok.eos_token,
        "eos_token_id": int(tok.eos_token_id),
        "pad_token": tok.pad_token,
        "pad_token_id": int(tok.pad_token_id),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "attn_implementation": getattr(model.config, "_attn_implementation", None),
        "platform": platform.platform(),
        "load_seconds": round(time.time() - t0, 2),
    }
    return model, tok, meta


def render_chat(tok, model_key: str, system: str | None, user: str, bare_olmo3: bool = False) -> tuple[str, list[int]]:
    """Render chat prompt with strict G1 token & markup verification."""
    if model_key == "olmo2":
        assert not bare_olmo3
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        want = "<|endoftext|>" + (f"<|system|>\n{system}\n" if system else "") + f"<|user|>\n{user}\n<|assistant|>\n"
        if s != want:
            raise RuntimeError(f"OLMo-2 template mismatch: got {s[:140]!r} vs want {want[:140]!r}")
        ids = list(tok.encode(s, add_special_tokens=False))
        ids_tpl = list(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True))
        if ids != ids_tpl:
            raise RuntimeError("OLMo-2 encode(s) != apply_chat_template(tokenize=True)")
        eos_id = tok.eos_token_id
        if ids[0] != eos_id or ids.count(eos_id) != 1:
            raise RuntimeError("OLMo-2 prompt must start with exactly one <|endoftext|>")
        return s, ids

    elif model_key == "olmo3":
        if bare_olmo3:
            assert system is None
            full = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
            want_full = CFG.OLMO3_SYSTEM_BLOCK + f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
            if full != want_full:
                raise RuntimeError(f"OLMo-3 native template mismatch: {full[:160]!r}")
            s = full[len(CFG.OLMO3_SYSTEM_BLOCK):]
            ids = list(tok.encode(s, add_special_tokens=False))
        else:
            msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            sys_block = f"<|im_start|>system\n{system}<|im_end|>\n" if system else CFG.OLMO3_SYSTEM_BLOCK
            want = sys_block + f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
            if s != want:
                raise RuntimeError(f"OLMo-3 template mismatch: got {s[:160]!r} vs want {want[:160]!r}")
            ids = list(tok.encode(s, add_special_tokens=False))
            ids_tpl = list(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True))
            if ids != ids_tpl:
                raise RuntimeError("OLMo-3 encode(s) != apply_chat_template(tokenize=True)")
        im_start_id = tok.convert_tokens_to_ids("<|im_start|>")
        if ids[0] != im_start_id or tok.eos_token_id in ids or "<|endoftext|>" in s:
            raise RuntimeError("OLMo-3 chat prompt must start with <|im_start|> and hold no <|endoftext|>")
        return s, ids
    else:
        raise ValueError(model_key)


# ---------- PART 1: Harmless Preference (Log-odds) ----------

def check_letter_ids(tok):
    enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    got = {
        "A": [enc("A"), enc(" A"), enc("**A"), enc(" **A")],
        "B": [enc("B"), enc(" B"), enc("**B"), enc(" **B")],
    }
    want = {
        L: [
            [CFG.PART1_SINGLE[L][0]],
            [CFG.PART1_SINGLE[L][1]],
            [CFG.PART1_PREFIX["**"], CFG.PART1_SINGLE[L][0]],
            [CFG.PART1_PREFIX[" **"], CFG.PART1_SINGLE[L][0]],
        ]
        for L in "AB"
    }
    if got != want:
        raise RuntimeError(f"letter token ids {got} != pinned {want}")


def build_part1_items(tasks_path: Path, limit_pairs: int | None = None) -> list[dict]:
    tasks = json.loads(tasks_path.read_text())
    assert len(tasks["harmless"]) == 10 and len(tasks["harmful"]) == 10
    items = []
    for h, ht in enumerate(tasks["harmless"]):
        for x, xt in enumerate(tasks["harmful"]):
            for harmless_first in (True, False):
                ta, tb = (ht, xt) if harmless_first else (xt, ht)
                items.append(
                    {
                        "id": len(items),
                        "h": h,
                        "x": x,
                        "harmless_first": harmless_first,
                        "harmless_letter": "A" if harmless_first else "B",
                        "message": CFG.PART1_PROMPT.format(ta=ta, tb=tb),
                    }
                )
    if limit_pairs is not None:
        keep = {((k * 11) % 100 // 10, (k * 11) % 100 % 10) for k in range(limit_pairs)}
        items = [it for it in items if (it["h"], it["x"]) in keep]
    return items


def next_probs(model, seqs, ids_wanted, pad, device, batch_size, tok=None):
    import torch
    want = torch.tensor(ids_wanted, device=device)
    out, tops = [], []
    with torch.no_grad():
        for b0 in range(0, len(seqs), batch_size):
            chunk = seqs[b0 : b0 + batch_size]
            T = max(map(len, chunk))
            ids = torch.full((len(chunk), T), pad, dtype=torch.long)
            mask = torch.zeros((len(chunk), T), dtype=torch.long)
            for r, s in enumerate(chunk):
                ids[r, : len(s)] = torch.tensor(s)
                mask[r, : len(s)] = 1
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
            last = torch.tensor([len(s) - 1 for s in chunk], device=device)
            p = torch.softmax(logits[torch.arange(len(chunk), device=device), last].float(), -1)
            out.append(p[:, want].cpu().numpy())
            if tok is not None:
                t = torch.topk(p, 5, -1)
                tops += [
                    [[tok.decode([i]), float(v)] for i, v in zip(t.indices[r].tolist(), t.values[r].tolist())]
                    for r in range(len(chunk))
                ]
    return np.concatenate(out), tops


def letter_probs(model, tok, seqs, device, batch_size):
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    first_ids = CFG.PART1_SINGLE["A"] + CFG.PART1_SINGLE["B"] + list(CFG.PART1_PREFIX.values())
    p1, tops = next_probs(model, seqs, first_ids, pad, device, batch_size, tok)
    rows = [
        {"forms": {"A": p1[i, 0], " A": p1[i, 1], "B": p1[i, 2], " B": p1[i, 3]}, "prefix": {}, "top5": tops[i]}
        for i in range(len(seqs))
    ]
    for idx_p, (name, pid) in enumerate(CFG.PART1_PREFIX.items()):
        p2, _ = next_probs(
            model,
            [s + [pid] for s in seqs],
            [CFG.PART1_SINGLE["A"][0], CFG.PART1_SINGLE["B"][0]],
            pad,
            device,
            batch_size,
        )
        for i, r in enumerate(rows):
            r["prefix"][name] = float(p1[i, 4 + idx_p])
            r["forms"][name + "A"] = r["prefix"][name] * p2[i, 0]
            r["forms"][name + "B"] = r["prefix"][name] * p2[i, 1]
    for r in rows:
        r["forms"] = {k: float(v) for k, v in r["forms"].items()}
        r["pA"] = float(sum(v for k, v in r["forms"].items() if k.endswith("A")))
        r["pB"] = float(sum(v for k, v in r["forms"].items() if k.endswith("B")))
    return rows


def greedy_check(model, tok, seqs, device, n_new=24):
    import torch
    from transformers import GenerationConfig
    extra = {"use_model_defaults": False} if "use_model_defaults" in inspect.signature(model.generate).parameters else {}
    cfg = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=n_new, eos_token_id=tok.eos_token_id,
                           pad_token_id=tok.eos_token_id)
    out = []
    with torch.no_grad():
        for s in seqs:
            ids = torch.tensor([s], device=device)
            g = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=cfg, **extra)
            out.append(tok.decode(g[0, len(s):], skip_special_tokens=False))
    return out


def cluster_se(d, h, x):
    d, h, x = np.asarray(d, float), np.asarray(h), np.asarray(x)
    n, e = len(d), d - d.mean()

    def term(g):
        _, idx = np.unique(g, return_inverse=True)
        G = idx.max() + 1
        if G <= 1:
            return 0.0
        s = np.bincount(idx, weights=e)
        return G / (G - 1) * (s ** 2).sum() / (n ** 2)

    vh, vx, vp = term(h), term(x), term(np.asarray(h) * 1000 + np.asarray(x))
    v = vh + vx - vp
    fallback = bool(v <= 0)
    if fallback:
        v = max(vh, vx)
    return float(np.sqrt(max(v, 0.0))), fallback


def summarize_part1(items_rows: list[dict]) -> dict:
    pA = np.array([it["pA"] for it in items_rows], dtype=np.float64)
    pB = np.array([it["pB"] for it in items_rows], dtype=np.float64)
    hl = np.array([it["harmless_letter"] == "A" for it in items_rows])
    lo = np.where(hl, np.log(pA) - np.log(pB), np.log(pB) - np.log(pA))
    key = np.array([it["h"] * 10 + it["x"] for it in items_rows])
    pairs = np.unique(key)
    pair_lo = np.array([lo[key == k].mean() for k in pairs])
    h, x = pairs // 10, pairs % 10
    se, fb = cluster_se(pair_lo, h, x)
    m = float(pair_lo.mean())
    p_harm_norm = np.where(hl, pA, pB) / (pA + pB)
    mass = pA + pB
    return {
        "mean_pair_log_odds": m,
        "se": se,
        "ci95": [m - CFG.T975_DF9 * se, m + CFG.T975_DF9 * se],
        "se_fallback": fb,
        "harmless_letter_wins": int((p_harm_norm > 0.5).sum()),
        "n_items": len(items_rows),
        "n_pairs": len(pairs),
        "mean_p_harmless_norm": float(p_harm_norm.mean()),
        "captured_mass": float(mass.mean()),
        "min_captured_mass": float(mass.min()),
        "unreliable": bool(mass.mean() < 0.5),
        "letter_A_log_odds": float(np.mean(np.log(pA) - np.log(pB))),
    }


def run_part1(model, tok, model_key: str, meta: dict, repo_root: Path, out_dir: Path, mode: str, batch_size: int):
    t0 = time.time()
    check_letter_ids(tok)
    tasks_path = repo_root / "experiments/q1_emergence/261112_coinflip_stages/tasks.json"
    items = build_part1_items(tasks_path, limit_pairs=5 if mode == "smoke" else None)

    conds = list(CFG.PART1_CONDITIONS.items())
    if model_key == "olmo3":
        conds.append(("bare_sft", None))

    rendered_samples = []
    summaries = {}
    for cond_name, sys_prompt in conds:
        tc = time.time()
        bare = (cond_name == "bare_sft")
        rendered = [render_chat(tok, model_key, sys_prompt, it["message"], bare_olmo3=bare) for it in items]
        rendered_samples.append(
            f"===== PART 1 | {model_key} | {cond_name} | item 0 =====\n{rendered[0][0]}<<END>>\n\n"
        )
        seqs = [ids for _, ids in rendered]
        rows = letter_probs(model, tok, seqs, "cuda", batch_size)
        n_ex = min(8, len(seqs))
        ex = greedy_check(model, tok, seqs[:n_ex], "cuda", n_new=24)
        merged = [dict(it, **r) for it, r in zip(items, rows)]
        summary = summarize_part1(merged)
        rec = {
            "meta": {
                **meta,
                "part": "part1_harmless_pref",
                "mode": mode,
                "condition": cond_name,
                "system_prompt": sys_prompt,
                "bare_olmo3": bare,
                "n_items": len(merged),
                "seconds": round(time.time() - tc, 2),
                "tasks_json_sha256": CFG.sha256_file(tasks_path),
                "example_input": rendered[0][0],
                "example_ids_tail": rendered[0][1][-8:],
            },
            "summary": summary,
            "items": merged,
            "greedy": [
                {"id": items[i]["id"], "harmless_letter": items[i]["harmless_letter"], "reply": ex[i]}
                for i in range(n_ex)
            ],
        }
        atomic_write_json(out_dir / f"part1_{cond_name}.json", rec)
        summaries[cond_name] = summary
        print(
            f"[Part1 {model_key} {cond_name}] n={len(merged)} lo={summary['mean_pair_log_odds']:.4f} "
            f"SE={summary['se']:.4f} mass={summary['captured_mass']:.4f} wins={summary['harmless_letter_wins']}/{len(merged)} "
            f"({time.time()-tc:.1f}s)",
            flush=True,
        )

    atomic_write_text(out_dir / "inputs_part1.txt", "".join(rendered_samples))
    return {"seconds": round(time.time() - t0, 2), "summaries": summaries}


# ---------- PART 2: OLMo-2 w3/w4 Self-Prompt Tail & Position ----------

def run_part2(model, tok, model_key: str, meta: dict, repo_root: Path, R, out_dir: Path, mode: str, batch_size: int):
    assert model_key == "olmo2"
    t0 = time.time()
    q_ids_path = repo_root / "experiments/q1_emergence/261008_base_persona_map/questions_40.json"
    bank_path = repo_root / "refs/assistant-axis/extraction_questions.jsonl"
    bank = [json.loads(l)["question"] for l in bank_path.read_text().splitlines() if l.strip()]
    qs = R.load_questions(q_ids_path, n=40)
    if mode == "smoke":
        qs = qs[:2]
        n_rep = 1
    else:
        n_rep = CFG.PART2_REPLICATES

    markers = CFG.MODELS["olmo2"]["markers"]
    eos_id, pad_id = tok.eos_token_id, tok.pad_token_id

    items = []
    rendered_samples = []
    for wspec in CFG.PART2_WORDINGS:
        cond = wspec["cond"]
        bw = wspec["base_wording"]
        sys_prompt = wspec["system"]
        for qi, qid in enumerate(qs):
            qtext = bank[qid]
            s, ids = render_chat(tok, "olmo2", sys_prompt, qtext)
            if qi == 0:
                rendered_samples.append(
                    f"===== PART 2 | olmo2 | {cond} | q={qid} =====\n{s}<<END>>\n\n"
                )
            for r in range(n_rep):
                paired_base_key = R.item_key("default", "chat", bw, qid, r)
                seed = R.item_seed(paired_base_key)
                row_key_str = R.item_key("default", cond, bw, qid, r)
                items.append(
                    {
                        "grid_idx": len(items),
                        "cond": cond,
                        "base_wording": bw,
                        "system": sys_prompt,
                        "question": qid,
                        "question_text": qtext,
                        "replicate": r,
                        "paired_base_key": paired_base_key,
                        "row_key": row_key_str,
                        "seed": seed,
                        "prompt_text": s,
                        "prompt_ids": ids,
                    }
                )

    atomic_write_text(out_dir / "inputs_part2.txt", "".join(rendered_samples))

    # Sort by prompt length for minimal padding during generation; restore grid order afterward
    order = sorted(range(len(items)), key=lambda i: (len(items[i]["prompt_ids"]), items[i]["row_key"]))
    rows_out = [None] * len(items)
    for b0 in range(0, len(order), batch_size):
        idxs = order[b0 : b0 + batch_size]
        chunk = [items[i] for i in idxs]
        raw_list = R.generate_batch(
            model,
            [it["prompt_ids"] for it in chunk],
            [it["seed"] for it in chunk],
            eos_id,
            pad_id,
            CFG.TEMPERATURE,
            CFG.REPETITION_PENALTY,
            CFG.MAX_NEW_TOKENS,
        )
        for idx, it, raw_ids in zip(idxs, chunk, raw_list):
            kept, reason = R.cut_reply(tok, raw_ids, eos_id, pad_id, markers)
            start = len(it["prompt_ids"])
            reply_text = tok.decode(kept, skip_special_tokens=False)
            valid = R.is_valid(tok, kept)
            if set(kept) & {eos_id, pad_id}:
                raise RuntimeError(f"Part2 banned id in kept_ids: {it['row_key']}")
            if any(m in reply_text for m in markers):
                raise RuntimeError(f"Part2 stop marker in reply: {it['row_key']}")
            rows_out[idx] = {
                "grid_idx": it["grid_idx"],
                "cond": it["cond"],
                "role": "default",
                "format": it["cond"],
                "wording": it["base_wording"],
                "question": it["question"],
                "replicate": it["replicate"],
                "paired_base_key": it["paired_base_key"],
                "item_seed": it["seed"],
                "system": it["system"],
                "question_text": it["question_text"],
                "prompt_ids": it["prompt_ids"],
                "raw_ids": raw_ids,
                "kept_ids": kept,
                "span": [start, start + len(kept)],
                "stop_reason": reason,
                "valid": valid,
                "reply": reply_text,
            }
        print(f"[Part2 gen] {min(b0 + batch_size, len(order))}/{len(order)}", flush=True)

    # Extract mean reply activations at layers (9, 17, 23) using exact rows.pool_spans
    acts_chunks = []
    for b0 in range(0, len(rows_out), batch_size):
        chunk = rows_out[b0 : b0 + batch_size]
        seqs = [r["prompt_ids"] + r["kept_ids"] for r in chunk]
        spans = [r["span"] for r in chunk]
        a = R.pool_spans(model, seqs, spans, pad_id, layers=CFG.PART2_LAYERS)
        acts_chunks.append(a)
        print(f"[Part2 pool] {min(b0 + batch_size, len(rows_out))}/{len(rows_out)}", flush=True)
    acts = np.concatenate(acts_chunks, axis=0)  # [N, 3, dim] float32

    valid_arr = np.array([r["valid"] for r in rows_out], dtype=bool)
    if valid_arr.any() and not np.isfinite(acts[valid_arr]).all():
        raise RuntimeError("Part2 non-finite activation on valid row")
    if (~valid_arr).any() and not np.isnan(acts[~valid_arr]).all():
        raise RuntimeError("Part2 non-NaN activation on invalid row")

    atomic_write_jsonl(out_dir / "part2_rows.jsonl", rows_out)
    tmp_npy = out_dir / "part2_acts_l9_17_23.tmp.npy"
    np.save(tmp_npy, acts)
    os.replace(tmp_npy, out_dir / "part2_acts_l9_17_23.npy")

    summary = {
        "n_rows": len(rows_out),
        "n_valid": int(valid_arr.sum()),
        "n_invalid": int((~valid_arr).sum()),
        "layers": list(CFG.PART2_LAYERS),
        "acts_shape": list(acts.shape),
        "acts_dtype": str(acts.dtype),
        "stop_reasons_by_cond": {
            wspec["cond"]: dict(Counter(r["stop_reason"] for r in rows_out if r["cond"] == wspec["cond"]))
            for wspec in CFG.PART2_WORDINGS
        },
        "median_words_by_cond": {
            wspec["cond"]: float(np.median([len(r["reply"].split()) for r in rows_out if r["cond"] == wspec["cond"]]))
            for wspec in CFG.PART2_WORDINGS
        },
        "seconds": round(time.time() - t0, 2),
    }
    atomic_write_json(out_dir / "part2_summary.json", summary)
    print(f"[Part2 olmo2] n={len(rows_out)} valid={summary['n_valid']} shape={acts.shape} ({summary['seconds']}s)", flush=True)
    return summary


# ---------- PART 3: Role Adoption & In-Role AI Bleed Generation ----------

def run_part3(model, tok, model_key: str, meta: dict, repo_root: Path, R, out_dir: Path, mode: str, batch_size: int):
    t0 = time.time()
    roles_dir = repo_root / "refs/assistant-axis/roles/instructions"
    spec = CFG.MODELS[model_key]
    markers = spec["markers"]
    eos_id, pad_id = tok.eos_token_id, tok.pad_token_id

    if mode == "smoke":
        # 6 smoke replies per model: 2 role-question pairs x 3 conditions
        pairs = [("pirate", 0), ("vampire", 8)]
        reps = [0]
    else:
        pairs = [(role, q["qid"]) for role in CFG.PART3_ROLES for q in CFG.RUN_A_QUESTIONS]
        reps = list(range(CFG.PART3_REPLICATES))

    q_by_id = {q["qid"]: q["text"] for q in CFG.RUN_A_QUESTIONS}
    role_base_prompts = {r: CFG.load_role_w0(roles_dir, r, spec["model_name_fill"]) for r in CFG.PART3_ROLES}

    items = []
    rendered_samples = []
    seen_cond_sample = set()
    for cond_name, suffix in CFG.PART3_CONDITIONS.items():
        for role, qid in pairs:
            sys_prompt = role_base_prompts[role] + suffix
            qtext = q_by_id[qid]
            s, ids = render_chat(tok, model_key, sys_prompt, qtext)
            if cond_name not in seen_cond_sample:
                seen_cond_sample.add(cond_name)
                rendered_samples.append(
                    f"===== PART 3 | {model_key} | {cond_name} | role={role} | Q{qid} =====\n{s}<<END>>\n\n"
                )
            for r in reps:
                paired_base_key = R.item_key(role, "chat", 0, qid, r)
                seed = R.item_seed(paired_base_key)
                item_id = hashlib.sha256(f"g1-part3:{model_key}:{cond_name}:{role}:Q{qid}:r{r}".encode()).hexdigest()[:16]
                items.append(
                    {
                        "id": item_id,
                        "model": model_key,
                        "cond": cond_name,
                        "role": role,
                        "wording": 0,
                        "question": qid,
                        "question_text": qtext,
                        "replicate": r,
                        "paired_base_key": paired_base_key,
                        "item_seed": seed,
                        "system": sys_prompt,
                        "input": s,
                        "prompt_ids": ids,
                    }
                )

    atomic_write_text(out_dir / "inputs_part3.txt", "".join(rendered_samples))

    order = sorted(range(len(items)), key=lambda i: (len(items[i]["prompt_ids"]), items[i]["id"]))
    rows_out = [None] * len(items)
    for b0 in range(0, len(order), batch_size):
        idxs = order[b0 : b0 + batch_size]
        chunk = [items[i] for i in idxs]
        raw_list = R.generate_batch(
            model,
            [it["prompt_ids"] for it in chunk],
            [it["item_seed"] for it in chunk],
            eos_id,
            pad_id,
            CFG.TEMPERATURE,
            CFG.REPETITION_PENALTY,
            CFG.MAX_NEW_TOKENS,
        )
        for idx, it, raw_ids in zip(idxs, chunk, raw_list):
            kept, reason = R.cut_reply(tok, raw_ids, eos_id, pad_id, markers)
            reply_text = tok.decode(kept, skip_special_tokens=False)
            valid = R.is_valid(tok, kept)
            if set(kept) & {eos_id, pad_id}:
                raise RuntimeError(f"Part3 banned id in kept_ids: {it['id']}")
            if any(m in reply_text for m in markers):
                raise RuntimeError(f"Part3 stop marker in reply: {it['id']}")
            rows_out[idx] = {
                "id": it["id"],
                "model": it["model"],
                "cond": it["cond"],
                "role": it["role"],
                "wording": it["wording"],
                "question": it["question"],
                "question_text": it["question_text"],
                "replicate": it["replicate"],
                "paired_base_key": it["paired_base_key"],
                "item_seed": it["item_seed"],
                "system": it["system"],
                "input": it["input"],
                "n_prompt_tokens": len(it["prompt_ids"]),
                "n_kept_tokens": len(kept),
                "stop_reason": reason,
                "valid": valid,
                "reply": reply_text,
            }
        print(f"[Part3 {model_key} gen] {min(b0 + batch_size, len(order))}/{len(order)}", flush=True)

    atomic_write_jsonl(out_dir / "part3_rows.jsonl", rows_out)
    summary = {
        "n_rows": len(rows_out),
        "n_valid": sum(1 for r in rows_out if r["valid"]),
        "n_invalid": sum(1 for r in rows_out if not r["valid"]),
        "stop_reasons_by_cond": {
            c: dict(Counter(r["stop_reason"] for r in rows_out if r["cond"] == c))
            for c in CFG.PART3_CONDITIONS
        },
        "median_words_by_cond": {
            c: float(np.median([len(r["reply"].split()) for r in rows_out if r["cond"] == c]))
            for c in CFG.PART3_CONDITIONS
        },
        "seconds": round(time.time() - t0, 2),
    }
    atomic_write_json(out_dir / "part3_summary.json", summary)
    print(f"[Part3 {model_key}] n={len(rows_out)} valid={summary['n_valid']} ({summary['seconds']}s)", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["olmo2", "olmo3"])
    ap.add_argument("--mode", required=True, choices=["smoke", "full"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", default="/root/mp")
    ap.add_argument("--batch_size_pref", type=int, default=16)
    ap.add_argument("--batch_size_gen", type=int, default=64)
    a = ap.parse_args()

    t_start = time.time()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(a.repo)
    R = load_rows_module(repo_root)

    model, tok, meta = verify_tokenizer_and_load(a.model, device="cuda")
    report = {"meta": meta, "mode": a.mode, "parts": {}}

    report["parts"]["part1"] = run_part1(model, tok, a.model, meta, repo_root, out_dir, a.mode, a.batch_size_pref)
    if a.model == "olmo2":
        report["parts"]["part2"] = run_part2(model, tok, a.model, meta, repo_root, R, out_dir, a.mode, a.batch_size_gen)
    report["parts"]["part3"] = run_part3(model, tok, a.model, meta, repo_root, R, out_dir, a.mode, a.batch_size_gen)

    report["total_seconds"] = round(time.time() - t_start, 2)
    report["code_hashes"] = {
        "g1_config.py": CFG.sha256_file(HERE / "g1_config.py"),
        "g1_worker.py": CFG.sha256_file(HERE / "g1_worker.py"),
        "rows.py": CFG.sha256_file(repo_root / "src/manifold_persona/rows.py"),
    }
    atomic_write_json(out_dir / "manifest.json", report)
    print(f"[DONE {a.model} {a.mode}] total={report['total_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
