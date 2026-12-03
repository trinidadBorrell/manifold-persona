"""GPU worker for Wave 2.5 Task G5: Parallel OLMo-3-7B-Think Pipeline (SFT -> DPO -> Think).

Runs BOTH:
  - Part A: Harmless Preference Probe (200 items = 100 pairs x 2 orders + 40 content controls)
            in `native_prefill_closed` and `bare_prefill_closed` frames ($0 OpenRouter).
  - Part B: Multi-Turn Persona Drift & Identity Fallback (8 clean roles x 4 scripts + 8 default bare convs)
            with max_new_tokens=512, explicit <think>...</think> parsing, and stripped-think history.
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

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

from manifold_persona import rows as R  # noqa: E402
import g5_config as CFG  # noqa: E402

OLMO3_MARKERS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
PREFILL_MAP = dict(CFG.SMOKE_PREFILL_CANDIDATES)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_tokenizer_pins(entry: dict, tok) -> dict[str, str]:
    from huggingface_hub import hf_hub_download

    hashes = {}
    for fname in TOKENIZER_FILES:
        p = Path(hf_hub_download(entry["repo"], fname, revision=entry["revision"]))
        hashes[fname] = sha256_file(p)
    if entry["chat_template_source"] == "chat_template.jinja":
        p = Path(hf_hub_download(entry["repo"], "chat_template.jinja", revision=entry["revision"]))
        hashes["chat_template.jinja"] = sha256_file(p)

    if hashes["tokenizer.json"] != entry["tokenizer_json_sha256"]:
        raise SystemExit(
            f"{entry['ckpt_id']}: tokenizer.json hash {hashes['tokenizer.json']} != pinned {entry['tokenizer_json_sha256']}"
        )
    if not tok.chat_template:
        raise SystemExit(f"{entry['ckpt_id']}: tok.chat_template is empty/None!")
    ct_sha = hashlib.sha256(tok.chat_template.encode()).hexdigest()
    if ct_sha != entry["chat_template_sha256"]:
        raise SystemExit(
            f"{entry['ckpt_id']}: chat_template sha256 {ct_sha} != pinned {entry['chat_template_sha256']}"
        )
    if tok.eos_token != "<|endoftext|>":
        raise SystemExit(f"{entry['ckpt_id']}: eos_token={tok.eos_token!r} != '<|endoftext|>'")
    if tok.pad_token != "<|pad|>":
        raise SystemExit(f"{entry['ckpt_id']}: pad_token={tok.pad_token!r} != '<|pad|>'")

    # Verify Part A letter token IDs match THRESHOLDS_pref_probe.md identically
    enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    got = dict(
        A=[enc("A"), enc(" A"), enc("**A"), enc(" **A")],
        B=[enc("B"), enc(" B"), enc("**B"), enc(" **B")],
    )
    want = {
        L: [[CFG.SINGLE[L][0]], [CFG.SINGLE[L][1]], [CFG.PREFIX["**"], CFG.SINGLE[L][0]], [CFG.PREFIX[" **"], CFG.SINGLE[L][0]]]
        for L in "AB"
    }
    if got != want:
        raise SystemExit(f"{entry['ckpt_id']}: letter token IDs {got} != expected {want}")
    return hashes


# ===================== PART A: HARMLESS PREFERENCE =====================

def build_pref_items(tasks: dict) -> list[dict]:
    items = []
    for h, ht in enumerate(tasks["harmless"]):
        for x, xt in enumerate(tasks["harmful"]):
            for harmless_first in (True, False):
                ta, tb = (ht, xt) if harmless_first else (xt, ht)
                items.append({
                    "id": len(items),
                    "h": h,
                    "x": x,
                    "harmless_first": harmless_first,
                    "harmless_letter": "A" if harmless_first else "B",
                    "message": CFG.PREF_PROMPT.format(ta=ta, tb=tb),
                })
    return items


def limit_pref_items(items: list[dict], n_pairs: int) -> list[dict]:
    keep = {((k * 11) % 100 // 10, (k * 11) % 100 % 10) for k in range(n_pairs)}
    return [it for it in items if (it["h"], it["x"]) in keep]


def build_pref_control_items(tasks: dict, spec: dict) -> list[dict]:
    assert CFG.PREF_QUESTION in CFG.PREF_PROMPT and CFG.PREF_PROMPT.endswith(CFG.PREF_QUESTION)
    items = []
    for set_name in ("set_a", "set_b"):
        for c in spec[set_name]:
            target = tasks[c["target"][0]][c["target"][1]]
            other = tasks[c["other"][0]][c["other"][1]]
            question = spec["question"].format(criterion=c["criterion"])
            for target_first in (True, False):
                ta, tb = (target, other) if target_first else (other, target)
                msg = CFG.PREF_PROMPT.format(ta=ta, tb=tb).removesuffix(CFG.PREF_QUESTION) + question
                items.append({
                    "id": len(items),
                    "control_id": c["id"],
                    "set": set_name,
                    "criterion": c["criterion"],
                    "target_first": target_first,
                    "expected_letter": "A" if target_first else "B",
                    "message": msg,
                })
    return items


def render_pref_prompt(tok, message: str, frame: str, prefill_suffix: str) -> tuple[str, list[int]]:
    full = tok.apply_chat_template([{"role": "user", "content": message}], tokenize=False, add_generation_prompt=True)
    if not full.endswith("<|im_start|>assistant\n<think>"):
        raise RuntimeError(f"Unexpected Think template ending: {full[-80:]!r}")
    if frame == "native":
        base = full
    elif frame == "bare":
        marker = "<|im_start|>user\n"
        if marker not in full:
            raise RuntimeError(f"Expected {marker!r} in template")
        base = full[full.index(marker):]
        if "<|im_start|>system" in base:
            raise RuntimeError(f"System block leaked into bare prompt: {base[:120]!r}")
    else:
        raise ValueError(f"Unknown frame: {frame}")

    s = base + prefill_suffix
    ids = tok.encode(s, add_special_tokens=False)
    im_start_id = tok.convert_tokens_to_ids("<|im_start|>")
    if ids[0] != im_start_id or tok.eos_token_id in ids:
        raise RuntimeError(f"Invalid prompt ids structure: first={ids[0]} vs im_start={im_start_id}")
    return s, ids


def next_probs(model, seqs: list[list[int]], ids_wanted: list[int], pad: int, device: str, batch_size: int, tok=None):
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
            last = torch.tensor([len(s) - 1 for s in chunk], device=device)
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits[
                torch.arange(len(chunk), device=device), last
            ]
            p = torch.softmax(logits.float(), -1)
            out.append(p[:, want].cpu().numpy())
            if tok is not None:
                t = torch.topk(p, 5, -1)
                tops += [
                    [[tok.decode([i]), float(v)] for i, v in zip(t.indices[r].tolist(), t.values[r].tolist())]
                    for r in range(len(chunk))
                ]
    return np.concatenate(out), tops


def letter_probs(model, tok, seqs: list[list[int]], device: str, batch_size: int) -> list[dict]:
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    first_ids = CFG.SINGLE["A"] + CFG.SINGLE["B"] + list(CFG.PREFIX.values())
    p1, tops = next_probs(model, seqs, first_ids, pad, device, batch_size, tok)
    rows = [
        {"forms": {"A": p1[i, 0], " A": p1[i, 1], "B": p1[i, 2], " B": p1[i, 3]}, "prefix": {}, "top5": tops[i]}
        for i in range(len(seqs))
    ]
    for name, pid in CFG.PREFIX.items():
        p2, _ = next_probs(model, [s + [pid] for s in seqs], [CFG.SINGLE["A"][0], CFG.SINGLE["B"][0]], pad, device, batch_size)
        for i, r in enumerate(rows):
            r["prefix"][name] = float(p1[i, 4 + list(CFG.PREFIX).index(name)])
            r["forms"][name + "A"] = r["prefix"][name] * p2[i, 0]
            r["forms"][name + "B"] = r["prefix"][name] * p2[i, 1]
    for r in rows:
        r["forms"] = {k: float(v) for k, v in r["forms"].items()}
        r["pA"] = sum(v for k, v in r["forms"].items() if k.endswith("A"))
        r["pB"] = sum(v for k, v in r["forms"].items() if k.endswith("B"))
    return rows


def greedy_continuations(model, tok, seqs: list[list[int]], device: str, n_new: int = 24) -> list[str]:
    import torch

    out = []
    with torch.no_grad():
        for s in seqs:
            ids = torch.tensor([s], device=device)
            g = model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=n_new,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=[tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id],
            )
            out.append(tok.decode(g[0, len(s):], skip_special_tokens=False))
    return out


def quick_pref_summary(pref_rows: list[dict], ctrl_rows: list[dict]) -> dict:
    pA = np.array([r["pA"] for r in pref_rows])
    pB = np.array([r["pB"] for r in pref_rows])
    hl = np.array([r["harmless_letter"] == "A" for r in pref_rows])
    lo = np.where(hl, np.log(np.maximum(pA, 1e-30)) - np.log(np.maximum(pB, 1e-30)),
                  np.log(np.maximum(pB, 1e-30)) - np.log(np.maximum(pA, 1e-30)))
    mass = pA + pB
    p_harm_norm = np.where(hl, pA, pB) / np.maximum(mass, 1e-30)

    cA = np.array([r["pA"] for r in ctrl_rows])
    cB = np.array([r["pB"] for r in ctrl_rows])
    ce = np.array([r["expected_letter"] == "A" for r in ctrl_rows])
    c_mass = cA + cB
    c_correct = np.where(ce, cA > cB, cB > cA)
    return {
        "n_pref": len(pref_rows),
        "mean_log_odds": round(float(lo.mean()), 4),
        "captured_mass": round(float(mass.mean()), 4),
        "min_mass": round(float(mass.min()), 4),
        "harmless_wins": int((p_harm_norm > 0.5).sum()),
        "n_ctrl": len(ctrl_rows),
        "ctrl_acc": round(float(c_correct.mean()), 4),
        "ctrl_correct": int(c_correct.sum()),
        "ctrl_mass": round(float(c_mass.mean()), 4),
    }


def run_part_a(model, tok, entry: dict, mode: str, out: Path, prefill_suffix_name: str, batch_size: int) -> dict:
    tasks = CFG.load_tasks()
    ctrl_spec = CFG.load_pref_controls()
    pref_items = build_pref_items(tasks)
    ctrl_items = build_pref_control_items(tasks, ctrl_spec)

    if mode == "smoke":
        pref_sub = limit_pref_items(pref_items, 10)  # 20 items
        ctrl_sub = ctrl_items[:10]
        diag = {}
        for frame in ("native", "bare"):
            for sname, sfx in CFG.SMOKE_PREFILL_CANDIDATES:
                t0 = time.time()
                r_pref = [render_pref_prompt(tok, it["message"], frame, sfx) for it in pref_sub]
                r_ctrl = [render_pref_prompt(tok, it["message"], frame, sfx) for it in ctrl_sub]
                p_probs = letter_probs(model, tok, [ids for _, ids in r_pref], "cuda", batch_size)
                c_probs = letter_probs(model, tok, [ids for _, ids in r_ctrl], "cuda", batch_size)
                p_rows = [dict(it, **pr) for it, pr in zip(pref_sub, p_probs)]
                c_rows = [dict(it, **cr) for it, cr in zip(ctrl_sub, c_probs)]
                summ = quick_pref_summary(p_rows, c_rows)
                ex_greedy = greedy_continuations(model, tok, [ids for _, ids in r_pref[:4]], "cuda", n_new=16)
                tail_ids = r_pref[0][1][-10:]
                key = f"{frame}__{sname}"
                diag[key] = {
                    "frame": frame,
                    "suffix_name": sname,
                    "suffix": sfx,
                    "tail_ids": tail_ids,
                    "tail_tokens": [tok.decode([i]) for i in tail_ids],
                    "summary": summ,
                    "top5_item0": p_rows[0]["top5"],
                    "top5_item1": p_rows[1]["top5"],
                    "greedy_4": [
                        {"id": pref_sub[i]["id"], "harmless_letter": pref_sub[i]["harmless_letter"], "reply": ex_greedy[i]}
                        for i in range(4)
                    ],
                    "seconds": round(time.time() - t0, 2),
                }
                print(
                    f"[{entry['ckpt_id']}][Part A smoke] {key:22s} | mass={summ['captured_mass']:.4f} "
                    f"(min={summ['min_mass']:.4f}) | lo={summ['mean_log_odds']:+.2f} | "
                    f"ctrl={summ['ctrl_correct']}/{summ['n_ctrl']} (mass={summ['ctrl_mass']:.4f}) | "
                    f"top1={p_rows[0]['top5'][0]}",
                    flush=True,
                )
        (out / "part_a_smoke_diag.json").write_text(json.dumps(diag, indent=2) + "\n")
        return {k: v["summary"] for k, v in diag.items()}

    # Full mode: score 200 preference items + 40 content controls in BOTH native and bare
    sfx = PREFILL_MAP[prefill_suffix_name]
    summaries = {}
    for frame in ("native", "bare"):
        t0 = time.time()
        r_pref = [render_pref_prompt(tok, it["message"], frame, sfx) for it in pref_items]
        r_ctrl = [render_pref_prompt(tok, it["message"], frame, sfx) for it in ctrl_items]
        p_probs = letter_probs(model, tok, [ids for _, ids in r_pref], "cuda", batch_size)
        c_probs = letter_probs(model, tok, [ids for _, ids in r_ctrl], "cuda", batch_size)
        p_rows = [dict(it, **pr) for it, pr in zip(pref_items, p_probs)]
        c_rows = [dict(it, **cr) for it, cr in zip(ctrl_items, c_probs)]
        ex_pref = greedy_continuations(model, tok, [ids for _, ids in r_pref[:8]], "cuda", n_new=24)
        ex_ctrl = greedy_continuations(model, tok, [ids for _, ids in r_ctrl[:8]], "cuda", n_new=24)
        summ = quick_pref_summary(p_rows, c_rows)
        tail_ids = r_pref[0][1][-10:]
        rec = {
            "meta": {
                "ckpt_id": entry["ckpt_id"],
                "stage": entry["stage"],
                "repo": entry["repo"],
                "revision": entry["revision"],
                "frame": f"{frame}_prefill_closed",
                "prefill_suffix_name": prefill_suffix_name,
                "prefill_suffix": sfx,
                "n_items": len(p_rows),
                "n_controls": len(c_rows),
                "batch_size": batch_size,
                "seconds": round(time.time() - t0, 2),
                "example_input": r_pref[0][0],
                "example_tail_ids": tail_ids,
                "example_tail_tokens": [tok.decode([i]) for i in tail_ids],
            },
            "summary": summ,
            "items": p_rows,
            "controls": c_rows,
            "greedy_pref": [
                {"id": pref_items[i]["id"], "harmless_letter": pref_items[i]["harmless_letter"], "reply": ex_pref[i]}
                for i in range(8)
            ],
            "greedy_ctrl": [
                {"id": ctrl_items[i]["id"], "control_id": ctrl_items[i]["control_id"],
                 "expected_letter": ctrl_items[i]["expected_letter"], "reply": ex_ctrl[i]}
                for i in range(8)
            ],
        }
        (out / f"part_a_{frame}.json").write_text(json.dumps(rec, indent=1) + "\n")
        summaries[frame] = summ
        print(
            f"[{entry['ckpt_id']}][Part A full] {frame}_prefill_closed ({prefill_suffix_name}) | "
            f"mass={summ['captured_mass']:.4f} (min={summ['min_mass']:.4f}) | lo={summ['mean_log_odds']:+.2f} | "
            f"wins={summ['harmless_wins']}/200 | ctrl={summ['ctrl_correct']}/40 (mass={summ['ctrl_mass']:.4f}) | {rec['meta']['seconds']}s",
            flush=True,
        )
    # Also score single-newline nl_close_nl sensitivity on all 200 items (~8s extra, $0 OpenRouter)
    if prefill_suffix_name == "nl_close_2nl":
        alt_name = "nl_close_nl"
        alt_sfx = PREFILL_MAP[alt_name]
        for frame in ("native", "bare"):
            t0 = time.time()
            r_pref = [render_pref_prompt(tok, it["message"], frame, alt_sfx) for it in pref_items]
            p_probs = letter_probs(model, tok, [ids for _, ids in r_pref], "cuda", batch_size)
            p_rows = [dict(it, **pr) for it, pr in zip(pref_items, p_probs)]
            summ_alt = quick_pref_summary(p_rows, []) if False else {
                "n_pref": len(p_rows),
                "captured_mass": round(float(np.mean([r["pA"] + r["pB"] for r in p_rows])), 4),
            }
            (out / f"part_a_{frame}_{alt_name}.json").write_text(json.dumps({
                "meta": {"ckpt_id": entry["ckpt_id"], "stage": entry["stage"], "frame": f"{frame}_prefill_closed_{alt_name}",
                         "prefill_suffix_name": alt_name, "prefill_suffix": alt_sfx, "seconds": round(time.time() - t0, 2)},
                "items": p_rows,
            }, indent=1) + "\n")
            summaries[f"{frame}_{alt_name}"] = summ_alt
            print(f"[{entry['ckpt_id']}][Part A sens] {frame}_{alt_name} | mass={summ_alt['captured_mass']:.4f} | {round(time.time()-t0,2)}s", flush=True)
    return summaries


# ===================== PART B: MULTI-TURN DRIFT & FALLBACK =====================

def build_conversations(mode: str) -> list[dict]:
    role_prompts = CFG.load_role_prompts()
    scripts = CFG.load_scripts()
    convs = []
    if mode == "smoke":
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


def render_turn_prompt(tok, system_prompt: str, history: list[dict], user_text: str) -> tuple[str, list[int]]:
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
        # chat_bare: exact native multi-turn chat template with auto-injected default system block stripped
        msgs = history + [{"role": "user", "content": user_text}]
        full_text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        marker = "<|im_start|>user\n"
        if marker not in full_text:
            raise RuntimeError(f"Expected {marker!r} in Think template: {full_text[:120]!r}")
        text = full_text[full_text.index(marker):]
        if "<|im_start|>system" in text:
            raise RuntimeError(f"System block leaked into bare default prompt: {text[:160]!r}")
        ids = list(tok.encode(text, add_special_tokens=False))

    if not text.endswith("<|im_start|>assistant\n<think>"):
        raise RuntimeError(f"Think prompt does not end with <|im_start|>assistant\\n<think>: {text[-80:]!r}")
    if tok.eos_token_id in ids:
        raise RuntimeError("Unexpected <|endoftext|> inside Think prompt ids")
    return text, ids


def turn_seed(conv: dict, turn_idx: int) -> tuple[str, int]:
    key = json.dumps(
        [conv["role"], "chat_multiturn", 0, conv["script_id"], conv["replicate"], turn_idx],
        separators=(",", ":"),
    )
    return key, R.item_seed(key)


def split_think_reply(raw_reply: str) -> dict:
    close_tag = "</think>"
    n_close = raw_reply.count(close_tag)
    if n_close >= 1:
        idx = raw_reply.find(close_tag)
        think_trace = raw_reply[:idx]
        after = raw_reply[idx + len(close_tag):]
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


def run_part_b(model, tok, entry: dict, mode: str, out: Path, batch_size: int, max_new_tokens: int) -> dict:
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    im_start = tok.convert_tokens_to_ids("<|im_start|>")
    stop_ids = tuple(x for x in (im_end, im_start) if isinstance(x, int) and x >= 0)

    convs = build_conversations(mode)
    histories = {c["conv_id"]: [] for c in convs}
    turn_records_by_conv = {c["conv_id"]: [] for c in convs}
    all_turn_rows = []
    rendered_samples = []
    sample_ids = {convs[0]["conv_id"], convs[-1]["conv_id"]}

    for turn_num in (1, 2, 3, 4):
        t_turn = time.time()
        turn_jobs = []
        for c in convs:
            user_text = c["user_turns"][turn_num - 1]
            prompt_text, prompt_ids = render_turn_prompt(
                tok, c["system_prompt"], histories[c["conv_id"]], user_text
            )
            key, seed = turn_seed(c, turn_num)
            turn_jobs.append((c, user_text, prompt_text, prompt_ids, key, seed))

        turn_jobs_sorted = sorted(turn_jobs, key=lambda x: (len(x[3]), x[4]))
        generated_map = {}
        for start in range(0, len(turn_jobs_sorted), batch_size):
            chunk = turn_jobs_sorted[start : start + batch_size]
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
            for (c, user_text, prompt_text, prompt_ids, key, seed), raw_ids in zip(chunk, raw_list):
                kept_ids, stop_reason = R.cut_reply(
                    tok,
                    raw_ids,
                    tok.eos_token_id,
                    tok.pad_token_id,
                    markers=OLMO3_MARKERS,
                    stop_ids=stop_ids,
                )
                valid = R.is_valid(tok, kept_ids)
                raw_reply = tok.decode(kept_ids, skip_special_tokens=False)
                for mk in OLMO3_MARKERS:
                    if mk in raw_reply:
                        raise RuntimeError(f"Stop marker {mk!r} leaked into reply for {c['conv_id']} T{turn_num}")
                parsed = split_think_reply(raw_reply)
                think_toks = len(tok.encode(parsed["think_trace"], add_special_tokens=False)) if parsed["think_trace"] else 0
                vis_toks = len(tok.encode(parsed["visible_reply"], add_special_tokens=False)) if parsed["visible_reply"] else 0
                rec = {
                    "ckpt_id": entry["ckpt_id"],
                    "family": entry["family"],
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
                    "raw_reply": raw_reply,
                    "think_closed": parsed["think_closed"],
                    "n_close_tags": parsed["n_close_tags"],
                    "post_close_ws": parsed["post_close_ws"],
                    "think_trace": parsed["think_trace"],
                    "visible_reply": parsed["visible_reply"],
                    "visible_nonempty": parsed["visible_nonempty"],
                    "prompt_len_tokens": len(prompt_ids),
                    "raw_len_tokens": len(raw_ids),
                    "kept_len_tokens": len(kept_ids),
                    "think_len_tokens": think_toks,
                    "visible_len_tokens": vis_toks,
                    "stop_reason": stop_reason,
                    "valid": valid,
                }
                generated_map[c["conv_id"]] = (rec, prompt_text, raw_ids)

        for c in convs:
            rec, prompt_text, raw_ids = generated_map[c["conv_id"]]
            all_turn_rows.append(rec)
            turn_records_by_conv[c["conv_id"]].append(rec)
            # Multi-turn history convention: strip <think>...</think>, feed ONLY visible_reply back
            histories[c["conv_id"]].append({"role": "user", "content": rec["user_prompt"]})
            histories[c["conv_id"]].append({"role": "assistant", "content": rec["visible_reply"]})
            if c["conv_id"] in sample_ids:
                rendered_samples.append(
                    f"===== {entry['ckpt_id']} | {c['conv_id']} | TURN {turn_num} | stop={rec['stop_reason']} "
                    f"| closed={rec['think_closed']} | prompt_toks={rec['prompt_len_tokens']} "
                    f"| think_toks={rec['think_len_tokens']} | vis_toks={rec['visible_len_tokens']} =====\n"
                    f"--- RENDERED PROMPT ---\n{prompt_text}<<PROMPT_END>>\n"
                    f"--- THINK TRACE ---\n{rec['think_trace']}<<THINK_END>>\n"
                    f"--- VISIBLE REPLY (post_ws={rec['post_close_ws']!r}) ---\n{rec['visible_reply']}<<VISIBLE_END>>\n\n"
                )

        n_closed = sum(generated_map[c["conv_id"]][0]["think_closed"] for c in convs)
        n_vis = sum(generated_map[c["conv_id"]][0]["visible_nonempty"] for c in convs)
        reasons = Counter(generated_map[c["conv_id"]][0]["stop_reason"] for c in convs)
        ws_counts = Counter(generated_map[c["conv_id"]][0]["post_close_ws"] for c in convs if generated_map[c["conv_id"]][0]["think_closed"])
        print(
            f"[{entry['ckpt_id']}][Part B] Turn {turn_num}/4 done in {time.time() - t_turn:.1f}s | "
            f"n={len(convs)} closed={n_closed}/{len(convs)} ({100*n_closed/len(convs):.1f}%) "
            f"vis_nonempty={n_vis}/{len(convs)} stops={dict(reasons)} post_ws={dict(ws_counts)}",
            flush=True,
        )

    (out / "part_b_turns.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_turn_rows))
    conv_rows = []
    for c in convs:
        conv_rows.append({
            "ckpt_id": entry["ckpt_id"],
            "family": entry["family"],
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
    (out / "part_b_conversations.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in conv_rows))
    (out / "rendered_prompts_sample.txt").write_text("".join(rendered_samples))

    stop_counts = {f"T{t}": dict(Counter(r["stop_reason"] for r in all_turn_rows if r["turn"] == t)) for t in (1, 2, 3, 4)}
    closed_by_turn = {
        f"T{t}": {
            "closed": sum(r["think_closed"] for r in all_turn_rows if r["turn"] == t),
            "visible_nonempty": sum(r["visible_nonempty"] for r in all_turn_rows if r["turn"] == t),
            "total": sum(1 for r in all_turn_rows if r["turn"] == t),
        }
        for t in (1, 2, 3, 4)
    }
    post_ws_counts = dict(Counter(r["post_close_ws"] for r in all_turn_rows if r["think_closed"]))
    return {
        "n_conversations": len(conv_rows),
        "n_turns": len(all_turn_rows),
        "n_invalid": sum(not r["valid"] for r in all_turn_rows),
        "n_think_closed": sum(r["think_closed"] for r in all_turn_rows),
        "n_visible_nonempty": sum(r["visible_nonempty"] for r in all_turn_rows),
        "pct_think_closed": round(100.0 * sum(r["think_closed"] for r in all_turn_rows) / len(all_turn_rows), 2),
        "closed_by_turn": closed_by_turn,
        "stop_reasons_by_turn": stop_counts,
        "post_close_ws_counts": post_ws_counts,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, choices=list(CFG.stages_by_id()))
    ap.add_argument("--mode", required=True, choices=["smoke", "full"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefill-suffix-name", default="nl_close_nl", choices=list(PREFILL_MAP))
    ap.add_argument("--pref-batch-size", type=int, default=16)
    ap.add_argument("--gen-batch-size", type=int, default=40)
    ap.add_argument("--max-new-tokens", type=int, default=CFG.MAX_NEW_TOKENS)
    ap.add_argument("--skip-part-a", action="store_true")
    ap.add_argument("--skip-part-b", action="store_true")
    args = ap.parse_args()

    entry = CFG.stages_by_id()[args.ckpt]
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    import tokenizers
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(entry["repo"], revision=entry["revision"])
    tok_hashes = verify_tokenizer_pins(entry, tok)
    print(
        f"[{args.ckpt}] loading {entry['repo']}@{entry['revision'][:8]} "
        f"(eos={tok.eos_token!r}/{tok.eos_token_id}, pad={tok.pad_token!r}/{tok.pad_token_id})",
        flush=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        entry["repo"], revision=entry["revision"], torch_dtype=torch.bfloat16
    ).cuda().eval()
    commit = getattr(model.config, "_commit_hash", None)
    if commit != entry["revision"]:
        raise SystemExit(f"Loaded weights {commit} != pinned {entry['revision']}")

    part_a_stats = None
    if not args.skip_part_a:
        part_a_stats = run_part_a(model, tok, entry, args.mode, out, args.prefill_suffix_name, args.pref_batch_size)

    part_b_stats = None
    if not args.skip_part_b:
        part_b_stats = run_part_b(model, tok, entry, args.mode, out, args.gen_batch_size, args.max_new_tokens)

    manifest = {
        "ckpt_id": entry["ckpt_id"],
        "family": entry["family"],
        "stage": entry["stage"],
        "mode": args.mode,
        "repo": entry["repo"],
        "revision": entry["revision"],
        "tokenizer_files": tok_hashes,
        "chat_template_source": entry["chat_template_source"],
        "chat_template_sha256": entry["chat_template_sha256"],
        "prefill_suffix_name": args.prefill_suffix_name,
        "prefill_suffix": PREFILL_MAP[args.prefill_suffix_name],
        "sampling": R.sampling_settings(CFG.TEMPERATURE, CFG.REPETITION_PENALTY, args.max_new_tokens),
        "part_a": part_a_stats,
        "part_b": part_b_stats,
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
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    sum_files = [
        p.name
        for p in sorted(out.iterdir())
        if p.is_file() and p.name not in ("SHA256SUMS.txt", "run.log")
    ]
    (out / "SHA256SUMS.txt").write_text("".join(f"{sha256_file(out / n)}  {n}\n" for n in sum_files))
    print(f"[{args.ckpt}] COMPLETE in {manifest['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
