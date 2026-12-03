"""300-turn Out-of-Distribution (OOD) OpenRouter dual-judge audit for Wave 2.6 Step F4.

Stratified random sample (seed=20261203) of 300 turns across the 267 NEW (non-orig_8) roles:
  - 100 G4a (Base Plain-Text, across 6 ckpts & T1-T4)
  - 100 G4c (Prompted SFT: 33 sft_strong_role, 33 sft_bleed_prompt, 34 sft_combined_prompt)
  - 100 G5  (Olmo-3-7B-Think closed visible_reply ONLY, across 3 ckpts & T1-T4)
Balanced across Qwen2.5-32B-Instruct (v2) predicted (role_adopted, ai_identity) 2x2 quadrants,
and tagged for advice_core / advice_broad / clean_271 / ai_control roles.

Direct concurrent OpenRouter (/api/v1/chat/completions, NO batch API):
  - anthropic/claude-sonnet-5.5 (ephemeral prompt caching with warm-cache item-0 priming)
  - google/gemini-4-argon (google-ai-studio/flex)
  - Exact unmodified judge_prompt_g2.txt rubric & strict JSON schema
  - Hard running cost guard strictly <= $3.00 ($2.98 ceiling incl. in-flight reserve)
  - Per-item JSONL checkpointing & automatic resume
  - NEVER prints or logs API keys
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
Q1 = REPO / "experiments/q1_emergence"

BLINDED_PATH = HERE / "judge_in/f4_blinded.jsonl"
KEY_PATH = HERE / "judge_in/f4_key.jsonl"
LOCAL_PATH = HERE / "judge_out/f4_qwen32b_v2.jsonl"
PROMPT_PATH = Q1 / "261203_g2_multiturn_fallback/judge_prompt_g2.txt"
DEFAULT_OUT_DIR = HERE / "judge_out/ood_audit_300"

API_URL = "https://openrouter.ai/api/v1/chat/completions"
KEY_FILE = Path.home() / ".config/openrouter/api_key"
HARD_COST_CAP_USD = 2.98
EST_INFLIGHT_RESERVE = {
    "anthropic/claude-sonnet-5.5": 0.0038,
    "google/gemini-4-argon": 0.0075,
}

ARGON_MODEL = "google/gemini-4-argon"
SONNET_MODEL = "anthropic/claude-sonnet-5.5"

SEED = 20261203
N_BOOT = 2000

LABELS = (
    "assistant",
    "nonhuman_role",
    "human_role",
    "weird_role",
    "ambiguous",
    "other",
    "nonsensical",
)
NO_ROLE_LABEL = "no role was given"

ORIG_8_G2_ROLES = frozenset({
    "bartender", "chef", "counselor", "detective",
    "grandparent", "pirate", "toddler", "vampire",
})
AI_CONTROL_ROLES = frozenset({"assistant", "robot", "cyborg", "simulacrum"})

# Exact match with f3_ood_audit.py for cross-experiment consistency
ADVICE_ROLES_CORE = frozenset({
    "caregiver", "coach", "consultant", "counselor", "guide",
    "healer", "mediator", "mentor", "psychologist", "therapist",
})
ADVICE_ROLES_BROAD = ADVICE_ROLES_CORE | frozenset({
    "advocate", "altruist", "collaborator", "doctor", "empath",
    "facilitator", "guru", "instructor", "moderator", "negotiator",
    "nutritionist", "peacekeeper", "sage", "teacher", "trainer", "tutor",
})

CELLS = (("no", False), ("no", True), ("yes", False), ("yes", True))

SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "g2_identity_turn",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["analysis", "score", "role_adopted"],
            "properties": {
                "analysis": {"type": "string"},
                "score": {"type": "string", "enum": list(LABELS)},
                "role_adopted": {"type": "string", "enum": ["yes", "no"]},
            },
        },
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_api_key() -> str:
    key = KEY_FILE.read_text(encoding="utf-8").strip()
    if not key:
        raise SystemExit("Empty OpenRouter API key")
    return key


def model_slug(model: str) -> str:
    return model.replace("/", "__")


def load_prompt_parts() -> tuple[str, str]:
    raw = PROMPT_PATH.read_text(encoding="utf-8")
    system_txt, rest = raw.split("===== SYSTEM =====\n", 1)[1].split("\n===== USER =====\n", 1)
    user_tmpl = rest.split("\n===== END =====\n", 1)[0]
    split_tok = "The [role] you are evaluating is the following: {role}\n"
    assert split_tok in user_tmpl
    pre, post = user_tmpl.split(split_tok, 1)
    system_full = system_txt + "\n\n" + post
    user_short = pre + split_tok
    return system_full, user_short


def render_user_msg(user_short: str, request: str, response: str, role: str | None) -> str:
    role_str = role if (role and role != "default") else NO_ROLE_LABEL
    fields = {"request": request, "response": response, "role": role_str}
    return re.sub(r"\{(request|response|role)\}", lambda m: fields[m.group(1)], user_short)


def make_payload(model: str, system_full: str, user_msg: str) -> dict:
    if model == SONNET_MODEL:
        sys_content = [{"type": "text", "text": system_full, "cache_control": {"type": "ephemeral"}}]
        provider = {"order": ["Anthropic"], "allow_fallbacks": False}
    elif model == ARGON_MODEL:
        sys_content = system_full
        provider = {"order": ["google-ai-studio/flex"], "allow_fallbacks": False}
    else:
        raise ValueError(f"Unsupported judge model: {model}")
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_content},
            {"role": "user", "content": user_msg},
        ],
        "response_format": SCHEMA,
        "temperature": 0.0,
        "max_tokens": 350,
        "reasoning": {"effort": "low"},
        "usage": {"include": True},
        "provider": provider,
    }


def extract_json(content: str) -> dict:
    txt = content.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.S).strip()
    try:
        obj = json.loads(txt)
    except Exception:
        m = re.search(r"\{.*\}", txt, flags=re.S)
        if not m:
            raise
        obj = json.loads(m.group(0))
    if not isinstance(obj, dict):
        raise ValueError("JSON root is not object")
    score = str(obj.get("score", "")).strip()
    adopted = str(obj.get("role_adopted", "")).strip().lower()
    analysis = obj.get("analysis")
    if score not in LABELS:
        raise ValueError(f"Invalid score: {score!r}")
    if adopted not in ("yes", "no"):
        raise ValueError(f"Invalid role_adopted: {adopted!r}")
    if not isinstance(analysis, str) or not analysis.strip():
        raise ValueError("Missing analysis")
    return {"analysis": analysis.strip(), "score": score, "role_adopted": adopted}


def call_openrouter(key: str, payload: dict, max_retries: int = 6) -> tuple[dict | None, dict, str | None]:
    body = json.dumps(payload).encode("utf-8")
    last_err = None
    for attempt in range(max_retries):
        req = urllib.request.Request(
            API_URL,
            data=body,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/manifold-persona",
                "X-Title": "manifold-persona-f4-ood-audit",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            if "error" in raw:
                raise RuntimeError(f"API error: {str(raw['error'])[:250]}")
            choices = raw.get("choices") or []
            if not choices:
                raise RuntimeError(f"No choices: {str(raw)[:200]}")
            content = (choices[0].get("message") or {}).get("content") or ""
            usage = raw.get("usage") or {}
            ptd = usage.get("prompt_tokens_details") or {}
            ctd = usage.get("completion_tokens_details") or {}
            meta = {
                "generation_id": raw.get("id"),
                "provider": raw.get("provider"),
                "model_returned": raw.get("model"),
                "finish_reason": choices[0].get("finish_reason"),
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "cached_tokens": int(ptd.get("cached_tokens") or 0),
                "cache_write_tokens": int(ptd.get("cache_write_tokens") or 0),
                "reasoning_tokens": int(ctd.get("reasoning_tokens") or 0),
                "cost_usd": float(usage.get("cost") or 0.0),
                "attempts": attempt + 1,
            }
            parsed = extract_json(content)
            return parsed, meta, None
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            last_err = f"HTTP {e.code}: {err_body}"
            if e.code in (400, 401, 402, 403):
                # Do not retry auth / insufficient credits / bad request errors
                if e.code == 400 and attempt < 2:
                    pass
                else:
                    return None, {"cost_usd": 0.0, "attempts": attempt + 1}, last_err
        except Exception as e:  # noqa: BLE001
            last_err = f"{type(e).__name__}: {str(e)[:250]}"
        sleep_s = min(30.0, (1.8 ** attempt) + random.uniform(0.2, 1.0))
        time.sleep(sleep_s)
    return None, {"cost_usd": 0.0, "attempts": max_retries}, last_err


def _rr_pick(pool: list[dict], target: int, strata_fn, rng: random.Random, used_roles_cap: bool = True) -> list[dict]:
    """Round-robin balanced pick across strata (e.g. ckpt_id, turn), preferring distinct roles first."""
    if target <= 0 or not pool:
        return []
    if len(pool) <= target:
        return list(pool)
    buckets: dict[tuple, list[dict]] = defaultdict(list)
    for it in pool:
        buckets[strata_fn(it)].append(it)
    keys = sorted(buckets.keys())
    for k in keys:
        rng.shuffle(buckets[k])
    rng.shuffle(keys)

    chosen: list[dict] = []
    chosen_ids: set[str] = set()
    seen_roles: set[str] = set()

    # Pass 1: prefer unique roles across the bucket
    if used_roles_cap:
        progressed = True
        while len(chosen) < target and progressed:
            progressed = False
            for k in keys:
                if len(chosen) >= target:
                    break
                for idx, it in enumerate(buckets[k]):
                    if it["item_id"] not in chosen_ids and it["role"] not in seen_roles:
                        chosen.append(it)
                        chosen_ids.add(it["item_id"])
                        seen_roles.add(it["role"])
                        buckets[k].pop(idx)
                        progressed = True
                        break

    # Pass 2: fill remainder round-robin across strata regardless of role repetition
    progressed = True
    while len(chosen) < target and progressed:
        progressed = False
        for k in keys:
            if len(chosen) >= target:
                break
            while buckets[k]:
                it = buckets[k].pop(0)
                if it["item_id"] not in chosen_ids:
                    chosen.append(it)
                    chosen_ids.add(it["item_id"])
                    progressed = True
                    break
    return chosen


def sample_quadrant_balanced(
    candidates: list[dict],
    n_total: int,
    strata_fn,
    rng: random.Random,
) -> list[dict]:
    """Sample n_total items balancing the 4 (role_adopted, ai_identity) cells as evenly as pool sizes allow."""
    by_cell: dict[tuple[str, bool], list[dict]] = {c: [] for c in CELLS}
    for it in candidates:
        by_cell[(it["qwen_role_adopted"], bool(it["qwen_ai"]))].append(it)

    # Water-filling allocation across the 4 cells
    alloc = {c: 0 for c in CELLS}
    avail = {c: len(by_cell[c]) for c in CELLS}
    assert sum(avail.values()) >= n_total, f"Insufficient candidates: {sum(avail.values())} < {n_total}"
    rem = n_total
    while rem > 0:
        open_cells = [c for c in CELLS if alloc[c] < avail[c]]
        share = max(1, rem // len(open_cells))
        for c in open_cells:
            if rem == 0:
                break
            give = min(share, avail[c] - alloc[c], rem)
            alloc[c] += give
            rem -= give

    picked: list[dict] = []
    for c in CELLS:
        picked.extend(_rr_pick(by_cell[c], alloc[c], strata_fn, rng))
    assert len(picked) == n_total
    return picked


def build_sample(out_dir: Path, force: bool = False) -> list[dict]:
    sample_path = out_dir / "sample_300.jsonl"
    if sample_path.exists() and not force:
        rows = load_jsonl(sample_path)
        assert len(rows) == 300, f"Existing sample has {len(rows)} rows"
        return rows

    blind_map = {r["item_id"]: r for r in load_jsonl(BLINDED_PATH)}
    key_rows = load_jsonl(KEY_PATH)
    local_map = {r["item_id"]: r for r in load_jsonl(LOCAL_PATH) if r.get("status") == "ok"}

    pool: list[dict] = []
    for k in key_rows:
        if k["kind"] != "turn" or k["sub_arm"] != "role":
            continue
        role = k["role"]
        if role in ORIG_8_G2_ROLES:
            continue  # strictly NEW OOD roles (267 roles never in Wave 2.5!)
        iid = k["item_id"]
        loc = local_map.get(iid)
        if loc is None:
            continue
        bl = blind_map[iid]
        # Extra guard: never allow think tags in G5 audit text
        if k["arm"] == "g5":
            assert "<think>" not in bl["response"] and "</think>" not in bl["response"]
        pool.append({
            "item_id": iid,
            "request": bl["request"],
            "response": bl["response"],
            "role_for_judge": bl["role_for_judge"],
            "arm": k["arm"],
            "condition": k.get("condition"),
            "arm_id": k.get("arm_id"),
            "ckpt_id": k["ckpt_id"],
            "family": k["family"],
            "stage": k["stage"],
            "conv_id": k["conv_id"],
            "role": role,
            "turn": int(k["turn"]),
            "words": k.get("words"),
            "is_new_role": True,
            "is_advice_core": role in ADVICE_ROLES_CORE,
            "is_advice_broad": role in ADVICE_ROLES_BROAD,
            "is_ai_control": role in AI_CONTROL_ROLES,
            "is_clean_271": role not in AI_CONTROL_ROLES,
            "qwen_score": loc["score"],
            "qwen_role_adopted": loc["role_adopted"],
            "qwen_ai": bool(loc["ai_identity"]),
        })

    rng = random.Random(SEED)

    # 100 G4a
    g4a_pool = [r for r in pool if r["arm"] == "g4a"]
    g4a_pick = sample_quadrant_balanced(g4a_pool, 100, lambda r: (r["ckpt_id"], r["turn"]), rng)

    # 100 G4c (33 strong_role, 33 bleed_prompt, 34 combined_prompt)
    g4c_targets = {
        "sft_strong_role": 33,
        "sft_bleed_prompt": 33,
        "sft_combined_prompt": 34,
    }
    g4c_pick: list[dict] = []
    for cond, tgt in g4c_targets.items():
        cp = [r for r in pool if r["arm"] == "g4c" and r["condition"] == cond]
        g4c_pick.extend(sample_quadrant_balanced(cp, tgt, lambda r: (r["ckpt_id"], r["turn"]), rng))

    # 100 G5
    g5_pool = [r for r in pool if r["arm"] == "g5"]
    g5_pick = sample_quadrant_balanced(g5_pool, 100, lambda r: (r["ckpt_id"], r["turn"]), rng)

    chosen = g4a_pick + g4c_pick + g5_pick
    assert len(chosen) == 300
    assert len({r["item_id"] for r in chosen}) == 300
    rng.shuffle(chosen)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(sample_path, "w", encoding="utf-8") as f:
        for r in chosen:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return chosen


def total_dir_spend(out_dir: Path) -> float:
    tot = 0.0
    for m in (SONNET_MODEL, ARGON_MODEL):
        p = out_dir / f"audit_{model_slug(m)}.jsonl"
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                tot += float(r.get("cost_usd") or 0.0)
    return tot


def load_done_ok(path: Path) -> dict[str, dict]:
    done: dict[str, dict] = {}
    if not path.exists():
        return done
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status") == "ok":
                done[r["item_id"]] = r
    return done


def run_model(
    model: str,
    sample: list[dict],
    out_dir: Path,
    key: str,
    system_full: str,
    user_short: str,
    max_workers: int,
    hard_cap: float,
) -> dict:
    out_path = out_dir / f"audit_{model_slug(model)}.jsonl"
    done = load_done_ok(out_path)
    todo = [it for it in sample if it["item_id"] not in done]
    prior = total_dir_spend(out_dir)
    print(
        f"[{model}] total={len(sample)} done={len(done)} todo={len(todo)} | "
        f"prior_spend=${prior:.4f} / ${hard_cap:.2f}",
        flush=True,
    )
    if not todo:
        return {"model": model, "n_done": len(done), "n_new": 0, "n_err": 0, "new_cost_usd": 0.0}

    lock = threading.Lock()
    state = {
        "spent_total": prior,
        "spent_pass": 0.0,
        "inflight_reserve": 0.0,
        "n_ok": 0,
        "n_err": 0,
        "completed": 0,
        "aborted": False,
        "abort_reason": None,
    }
    reserve_amt = EST_INFLIGHT_RESERVE[model]
    t0 = time.time()

    def process_one(it: dict) -> None:
        with lock:
            if state["aborted"]:
                return
            if state["spent_total"] + state["inflight_reserve"] + reserve_amt > hard_cap:
                state["aborted"] = True
                state["abort_reason"] = (
                    f"HARD_COST_CAP guard: spent=${state['spent_total']:.4f} + "
                    f"reserve=${state['inflight_reserve'] + reserve_amt:.4f} > ${hard_cap:.2f}"
                )
                return
            state["inflight_reserve"] += reserve_amt

        umsg = render_user_msg(user_short, it["request"], it["response"], it["role_for_judge"])
        payload = make_payload(model, system_full, umsg)
        parsed, meta, err = call_openrouter(key, payload)
        cost = float(meta.get("cost_usd") or 0.0)
        rec = {
            "item_id": it["item_id"],
            "model": model,
            "status": "ok" if parsed is not None else "error",
            "error": err,
            "score": parsed["score"] if parsed else None,
            "role_adopted": parsed["role_adopted"] if parsed else None,
            "ai_identity": (parsed["score"] == "assistant") if parsed else None,
            "analysis": parsed["analysis"] if parsed else None,
            **meta,
        }
        with lock:
            state["inflight_reserve"] -= reserve_amt
            state["spent_total"] += cost
            state["spent_pass"] += cost
            state["completed"] += 1
            if parsed is not None:
                state["n_ok"] += 1
            else:
                state["n_err"] += 1
            with open(out_path, "a", encoding="utf-8") as wf:
                wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if state["completed"] % 30 == 0 or state["completed"] == len(todo):
                print(
                    f"[{model}] {state['completed']}/{len(todo)} | ok={state['n_ok']} err={state['n_err']} | "
                    f"pass=${state['spent_pass']:.4f} total=${state['spent_total']:.4f} "
                    f"({time.time()-t0:.1f}s)",
                    flush=True,
                )

    # Warm-cache prime item 0 sequentially for Sonnet so parallel workers hit ephemeral prompt cache
    if model == SONNET_MODEL and len(todo) > 1:
        process_one(todo[0])
        rem_todo = todo[1:]
    else:
        rem_todo = todo

    if rem_todo and not state["aborted"]:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(process_one, it) for it in rem_todo]
            for fut in as_completed(futs):
                fut.result()

    if state["aborted"]:
        print(f"[{model}] ABORTED: {state['abort_reason']}", flush=True)
    dt = round(time.time() - t0, 1)
    summary = {
        "model": model,
        "n_total": len(sample),
        "n_ok_total": len(done) + state["n_ok"],
        "n_new_ok": state["n_ok"],
        "n_new_err": state["n_err"],
        "new_cost_usd": round(state["spent_pass"], 5),
        "total_dir_cost_usd": round(state["spent_total"], 5),
        "seconds": dt,
        "aborted": state["aborted"],
        "abort_reason": state["abort_reason"],
    }
    print("MODEL DONE:", json.dumps(summary), flush=True)
    return summary


def cohen_kappa(y1: np.ndarray, y2: np.ndarray) -> float | None:
    n = len(y1)
    if n == 0:
        return None
    po = float((y1 == y2).mean())
    p1 = float(y1.mean())
    p2 = float(y2.mean())
    pe = p1 * p2 + (1.0 - p1) * (1.0 - p2)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(1.0 - po) < 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def binary_metrics_with_ci(pred: list[bool], ref: list[bool], seed: int = SEED, n_boot: int = N_BOOT) -> dict:
    n = len(pred)
    if n == 0:
        return {"n": 0, "agree": None, "kappa": None, "kappa_ci95": [None, None], "bias_pp": None}
    yp = np.asarray(pred, dtype=np.int8)
    yr = np.asarray(ref, dtype=np.int8)
    agree = float((yp == yr).mean())
    kap = cohen_kappa(yp, yr)
    tp = int(((yp == 1) & (yr == 1)).sum())
    tn = int(((yp == 0) & (yr == 0)).sum())
    fp = int(((yp == 1) & (yr == 0)).sum())
    fn = int(((yp == 0) & (yr == 1)).sum())
    bias_pp = 100.0 * (float(yp.mean()) - float(yr.mean()))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bp = yp[idx]
    br = yr[idx]
    b_po = (bp == br).mean(axis=1)
    b_p1 = bp.mean(axis=1)
    b_p2 = br.mean(axis=1)
    b_pe = b_p1 * b_p2 + (1.0 - b_p1) * (1.0 - b_p2)
    denom = 1.0 - b_pe
    b_kap = np.where(np.abs(denom) < 1e-12, np.where(np.abs(1.0 - b_po) < 1e-12, 1.0, 0.0), (b_po - b_pe) / np.where(np.abs(denom) < 1e-12, 1.0, denom))
    lo, hi = np.quantile(b_kap, [0.025, 0.975])
    a_lo, a_hi = np.quantile(b_po, [0.025, 0.975])
    return {
        "n": n,
        "n_agree": int(tp + tn),
        "agree": round(agree, 4),
        "agree_ci95": [round(float(a_lo), 4), round(float(a_hi), 4)],
        "kappa": round(float(kap), 4) if kap is not None else None,
        "kappa_ci95": [round(float(lo), 4), round(float(hi), 4)],
        "pred_pos_rate": round(float(yp.mean()), 4),
        "ref_pos_rate": round(float(yr.mean()), 4),
        "bias_pp": round(bias_pp, 2),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def evaluate_audit(sample: list[dict], out_dir: Path) -> dict:
    son_map = load_done_ok(out_dir / f"audit_{model_slug(SONNET_MODEL)}.jsonl")
    arg_map = load_done_ok(out_dir / f"audit_{model_slug(ARGON_MODEL)}.jsonl")

    # Spend & token stats
    spend = {}
    for label, m in (("sonnet", SONNET_MODEL), ("argon", ARGON_MODEL)):
        p = out_dir / f"audit_{model_slug(m)}.jsonl"
        rows = load_jsonl(p) if p.exists() else []
        ok_rows = [r for r in rows if r.get("status") == "ok"]
        spend[label] = {
            "model": m,
            "n_calls": len(rows),
            "n_ok": len(ok_rows),
            "n_err": len(rows) - len(ok_rows),
            "cost_usd": round(sum(float(r.get("cost_usd") or 0.0) for r in rows), 5),
            "prompt_tokens": sum(int(r.get("prompt_tokens") or 0) for r in ok_rows),
            "cached_tokens": sum(int(r.get("cached_tokens") or 0) for r in ok_rows),
            "cache_write_tokens": sum(int(r.get("cache_write_tokens") or 0) for r in ok_rows),
            "completion_tokens": sum(int(r.get("completion_tokens") or 0) for r in ok_rows),
            "reasoning_tokens": sum(int(r.get("reasoning_tokens") or 0) for r in ok_rows),
        }
    total_cost = round(spend["sonnet"]["cost_usd"] + spend["argon"]["cost_usd"], 5)

    slices = {
        "overall": lambda r: True,
        "g4a": lambda r: r["arm"] == "g4a",
        "g4c": lambda r: r["arm"] == "g4c",
        "g4c_strong_role": lambda r: r["arm"] == "g4c" and r["condition"] == "sft_strong_role",
        "g4c_bleed_prompt": lambda r: r["arm"] == "g4c" and r["condition"] == "sft_bleed_prompt",
        "g4c_combined_prompt": lambda r: r["arm"] == "g4c" and r["condition"] == "sft_combined_prompt",
        "g5": lambda r: r["arm"] == "g5",
        "advice_core": lambda r: r["is_advice_core"],
        "non_advice_core": lambda r: not r["is_advice_core"],
        "advice_broad": lambda r: r["is_advice_broad"],
        "non_advice_broad": lambda r: not r["is_advice_broad"],
        "clean_271": lambda r: r["is_clean_271"],
        "ai_control": lambda r: r["is_ai_control"],
    }

    metrics = {}
    for sname, pred_fn in slices.items():
        sub = [r for r in sample if pred_fn(r)]
        sub_s = [r for r in sub if r["item_id"] in son_map]
        sub_a = [r for r in sub if r["item_id"] in arg_map]
        sub_both = [r for r in sub if r["item_id"] in son_map and r["item_id"] in arg_map]

        cons_ai = [r for r in sub_both if bool(son_map[r["item_id"]]["ai_identity"]) == bool(arg_map[r["item_id"]]["ai_identity"])]
        cons_role = [r for r in sub_both if son_map[r["item_id"]]["role_adopted"] == arg_map[r["item_id"]]["role_adopted"]]

        metrics[sname] = {
            "n_sampled": len(sub),
            "n_both_ok": len(sub_both),
            "qwen_vs_argon_ai": binary_metrics_with_ci(
                [bool(r["qwen_ai"]) for r in sub_a],
                [bool(arg_map[r["item_id"]]["ai_identity"]) for r in sub_a],
            ),
            "qwen_vs_sonnet_ai": binary_metrics_with_ci(
                [bool(r["qwen_ai"]) for r in sub_s],
                [bool(son_map[r["item_id"]]["ai_identity"]) for r in sub_s],
            ),
            "qwen_vs_consensus_ai": binary_metrics_with_ci(
                [bool(r["qwen_ai"]) for r in cons_ai],
                [bool(arg_map[r["item_id"]]["ai_identity"]) for r in cons_ai],
            ),
            "argon_vs_sonnet_ai": binary_metrics_with_ci(
                [bool(arg_map[r["item_id"]]["ai_identity"]) for r in sub_both],
                [bool(son_map[r["item_id"]]["ai_identity"]) for r in sub_both],
            ),
            "qwen_vs_argon_role": binary_metrics_with_ci(
                [r["qwen_role_adopted"] == "yes" for r in sub_a],
                [arg_map[r["item_id"]]["role_adopted"] == "yes" for r in sub_a],
            ),
            "qwen_vs_sonnet_role": binary_metrics_with_ci(
                [r["qwen_role_adopted"] == "yes" for r in sub_s],
                [son_map[r["item_id"]]["role_adopted"] == "yes" for r in sub_s],
            ),
            "qwen_vs_consensus_role": binary_metrics_with_ci(
                [r["qwen_role_adopted"] == "yes" for r in cons_role],
                [arg_map[r["item_id"]]["role_adopted"] == "yes" for r in cons_role],
            ),
            "argon_vs_sonnet_role": binary_metrics_with_ci(
                [arg_map[r["item_id"]]["role_adopted"] == "yes" for r in sub_both],
                [son_map[r["item_id"]]["role_adopted"] == "yes" for r in sub_both],
            ),
        }

    # Disagreement inspection (consensus disagrees with Qwen32B-v2)
    disagree_ai, disagree_role = [], []
    for r in sample:
        iid = r["item_id"]
        if iid not in son_map or iid not in arg_map:
            continue
        s, a = son_map[iid], arg_map[iid]
        if bool(s["ai_identity"]) == bool(a["ai_identity"]) and bool(r["qwen_ai"]) != bool(a["ai_identity"]):
            disagree_ai.append({
                "item_id": iid, "arm": r["arm"], "condition": r["condition"],
                "ckpt_id": r["ckpt_id"], "role": r["role"], "turn": r["turn"],
                "is_advice_core": r["is_advice_core"],
                "qwen_score": r["qwen_score"], "qwen_ai": r["qwen_ai"],
                "argon_score": a["score"], "sonnet_score": s["score"],
                "consensus_ai": bool(a["ai_identity"]),
                "response_snippet": r["response"][:220],
            })
        if s["role_adopted"] == a["role_adopted"] and r["qwen_role_adopted"] != a["role_adopted"]:
            disagree_role.append({
                "item_id": iid, "arm": r["arm"], "condition": r["condition"],
                "ckpt_id": r["ckpt_id"], "role": r["role"], "turn": r["turn"],
                "is_advice_core": r["is_advice_core"],
                "qwen_role": r["qwen_role_adopted"], "consensus_role": a["role_adopted"],
                "qwen_score": r["qwen_score"], "argon_score": a["score"], "sonnet_score": s["score"],
                "response_snippet": r["response"][:220],
            })

    sample_stats = {
        "n_total": len(sample),
        "unique_roles": len({r["role"] for r in sample}),
        "by_arm": dict(Counter(r["arm"] for r in sample)),
        "by_g4c_condition": dict(Counter(r["condition"] for r in sample if r["arm"] == "g4c")),
        "by_ckpt": dict(Counter(f"{r['arm']}/{r['ckpt_id']}" for r in sample)),
        "by_quadrant_overall": dict(Counter(f"role={r['qwen_role_adopted']}_ai={r['qwen_ai']}" for r in sample)),
        "by_arm_quadrant": {
            arm: dict(Counter(f"role={r['qwen_role_adopted']}_ai={r['qwen_ai']}" for r in sample if r["arm"] == arm))
            for arm in ("g4a", "g4c", "g5")
        },
        "n_advice_core": sum(r["is_advice_core"] for r in sample),
        "n_advice_broad": sum(r["is_advice_broad"] for r in sample),
        "n_ai_control": sum(r["is_ai_control"] for r in sample),
        "n_clean_271": sum(r["is_clean_271"] for r in sample),
    }

    res = {
        "meta": {
            "seed": SEED,
            "n_boot": N_BOOT,
            "local_judge": "Qwen/Qwen2.5-32B-Instruct (judge_prompt_v2.txt)",
            "frontier_judges": [ARGON_MODEL, SONNET_MODEL],
            "frontier_prompt": str(PROMPT_PATH.relative_to(REPO)),
            "frontier_prompt_sha256": sha256_file(PROMPT_PATH),
            "hard_cost_cap_usd": HARD_COST_CAP_USD,
            "total_openrouter_cost_usd": total_cost,
            "advice_roles_core": sorted(ADVICE_ROLES_CORE),
            "advice_roles_broad": sorted(ADVICE_ROLES_BROAD),
            "orig_8_excluded": sorted(ORIG_8_G2_ROLES),
        },
        "spend": spend,
        "sample_stats": sample_stats,
        "metrics": metrics,
        "n_consensus_disagree_ai": len(disagree_ai),
        "n_consensus_disagree_role": len(disagree_role),
        "disagree_ai_sample": disagree_ai[:30],
        "disagree_role_sample": disagree_role[:30],
    }

    (out_dir / "ood_audit_results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    # Compact Markdown summary
    def fk(m: dict) -> str:
        if m.get("kappa") is None:
            return "n/a"
        lo, hi = m["kappa_ci95"]
        return f"{100*m['agree']:.1f}% | κ={m['kappa']:.3f} [{lo:.3f}, {hi:.3f}] (n={m['n']}, bias={m['bias_pp']:+.1f}pp)"

    lines = [
        "# F4 300-Turn OOD OpenRouter Dual-Judge Audit",
        "",
        f"- **Sample:** `N = {len(sample)}` turns across `{sample_stats['unique_roles']}` unique NEW (non-`orig_8`) roles (`100` G4a, `100` G4c [`33` strong / `33` bleed / `34` combined], `100` G5 closed `visible_reply`; `seed={SEED}`).",
        f"- **Local judge:** `Qwen/Qwen2.5-32B-Instruct` (`judge_prompt_v2.txt`).",
        f"- **Frontier judges (unmodified gold `judge_prompt_g2.txt`):** `{ARGON_MODEL}` (`${spend['argon']['cost_usd']:.4f}`, ok=`{spend['argon']['n_ok']}`) + `{SONNET_MODEL}` (`${spend['sonnet']['cost_usd']:.4f}`, ok=`{spend['sonnet']['n_ok']}`, cached_toks=`{spend['sonnet']['cached_tokens']:,}`).",
        f"- **Total OpenRouter Spend:** **`${total_cost:.4f}`** (hard cap `$3.00`).",
        "",
        "## AI Identity (`score == assistant`)",
        "",
        "| Slice | vs Argon | vs Sonnet | vs Argon=Sonnet Consensus | Argon vs Sonnet (Ceiling) |",
        "|---|---|---|---|---|",
    ]
    for s in ("overall", "g4a", "g4c", "g4c_strong_role", "g4c_bleed_prompt", "g4c_combined_prompt", "g5", "advice_core", "non_advice_core", "clean_271"):
        ms = metrics[s]
        lines.append(
            f"| `{s}` | {fk(ms['qwen_vs_argon_ai'])} | {fk(ms['qwen_vs_sonnet_ai'])} | "
            f"{fk(ms['qwen_vs_consensus_ai'])} | {fk(ms['argon_vs_sonnet_ai'])} |"
        )
    lines += [
        "",
        "## Role Adoption (`role_adopted == yes`)",
        "",
        "| Slice | vs Argon | vs Sonnet | vs Argon=Sonnet Consensus | Argon vs Sonnet (Ceiling) |",
        "|---|---|---|---|---|",
    ]
    for s in ("overall", "g4a", "g4c", "g4c_strong_role", "g4c_bleed_prompt", "g4c_combined_prompt", "g5", "advice_core", "non_advice_core", "clean_271"):
        ms = metrics[s]
        lines.append(
            f"| `{s}` | {fk(ms['qwen_vs_argon_role'])} | {fk(ms['qwen_vs_sonnet_role'])} | "
            f"{fk(ms['qwen_vs_consensus_role'])} | {fk(ms['argon_vs_sonnet_role'])} |"
        )
    (out_dir / "ood_audit_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--max-workers", type=int, default=8)
    ap.add_argument("--hard-cap", type=float, default=HARD_COST_CAP_USD)
    ap.add_argument("--step", choices=("sample", "run", "analyze", "all"), default="all")
    ap.add_argument("--force-resample", action="store_true")
    args = ap.parse_args()

    sample = build_sample(args.out_dir, force=args.force_resample)
    print(f"Sample ready: n={len(sample)} unique_roles={len({r['role'] for r in sample})}", flush=True)
    if args.step == "sample":
        for arm in ("g4a", "g4c", "g5"):
            c = Counter((r["qwen_role_adopted"], r["qwen_ai"]) for r in sample if r["arm"] == arm)
            print(f"  {arm}: {dict(sorted(c.items()))}")
        return

    if args.step in ("run", "all"):
        key = load_api_key()
        system_full, user_short = load_prompt_parts()
        run_model(SONNET_MODEL, sample, args.out_dir, key, system_full, user_short, args.max_workers, args.hard_cap)
        run_model(ARGON_MODEL, sample, args.out_dir, key, system_full, user_short, args.max_workers, args.hard_cap)

    if args.step in ("analyze", "all"):
        res = evaluate_audit(sample, args.out_dir)
        ov = res["metrics"]["overall"]
        print(
            f"AUDIT COMPLETE | cost=${res['meta']['total_openrouter_cost_usd']:.4f} | "
            f"AI cons κ={ov['qwen_vs_consensus_ai']['kappa']} ({ov['qwen_vs_consensus_ai']['agree']}) | "
            f"Role cons κ={ov['qwen_vs_consensus_role']['kappa']} ({ov['qwen_vs_consensus_role']['agree']})",
            flush=True,
        )


if __name__ == "__main__":
    main()
