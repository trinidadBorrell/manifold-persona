"""300-turn Out-of-Distribution (OOD) OpenRouter dual-judge audit for Wave 2.6 Step F3.

Follows the exact direct concurrent OpenRouter pattern of 261203_g2_multiturn_fallback/g2_judge.py:
- NO OpenRouter batch API
- ThreadPoolExecutor with retries & exponential backoff
- Per-item JSONL checkpointing & automatic resume
- Warm-cache priming on Anthropic ephemeral prompt cache for Sonnet-5.5
- Provider pinning: Anthropic for Sonnet-5.5, google-ai-studio/flex for Gemini-4-Argon
- Exact verbatim judge_prompt_g2.txt rubric & strict JSON schema used in G2 & G4b
- Hard running cost guard (strictly <= $3.00 OpenRouter cap including in-flight reservation)
- Never prints or logs API keys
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

BLINDED_PATH = HERE / "judge_in/f3_blinded.jsonl"
KEY_PATH = HERE / "judge_in/f3_key.jsonl"
LOCAL_PATH = HERE / "judge_out/f3_qwen32b_v2.jsonl"
PROMPT_PATH = Q1 / "261203_g2_multiturn_fallback/judge_prompt_g2.txt"
DEFAULT_OUT_DIR = HERE / "judge_out/ood_audit_300"

API_URL = "https://openrouter.ai/api/v1/chat/completions"
KEY_FILE = Path.home() / ".config/openrouter/api_key"
HARD_COST_CAP_USD = 2.98
EST_INFLIGHT_RESERVE = {
    "anthropic/claude-sonnet-5.5": 0.0035,
    "google/gemini-4-argon": 0.0075,
}

ARGON_MODEL = "google/gemini-4-argon"
SONNET_MODEL = "anthropic/claude-sonnet-5.5"

SEED = 20261203
N_BOOT = 2000

CKPT_ORDER = (
    "olmo2_sft",
    "olmo2_dpo",
    "olmo2_instruct",
    "olmo3_sft",
    "olmo3_dpo",
    "olmo3_instruct",
)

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
DELIMS = (
    "<BEGINNING_OF_REQUEST>",
    "<END_OF_REQUEST>",
    "<BEGINNING_OF_RESPONSE>",
    "<END_OF_RESPONSE>",
)

ORIG_8_G2_ROLES = frozenset({
    "bartender", "chef", "counselor", "detective",
    "grandparent", "pirate", "toddler", "vampire",
})
AI_CONTROL_ROLES = frozenset({"assistant", "robot", "cyborg", "simulacrum"})

# Exact intersection of prompt's advice/counseling role list with the 275 roles
# (advisor, social_worker, listener are not among the 275 roles)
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
    """Exact verbatim prompt split from g2_judge.py (static clarifications in cached system prefix)."""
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
    obj = json.loads(txt)
    if not isinstance(obj, dict):
        raise ValueError("JSON root is not object")
    score = obj.get("score")
    adopted = obj.get("role_adopted")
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
                "X-Title": "manifold-persona-f3-ood-audit",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            if "error" in raw:
                raise RuntimeError(f"API error payload: {str(raw['error'])[:250]}")
            choices = raw.get("choices") or []
            if not choices:
                raise RuntimeError("Empty choices in API response")
            content = choices[0].get("message", {}).get("content") or ""
            usage = raw.get("usage") or {}
            meta = {
                "provider": raw.get("provider"),
                "model_returned": raw.get("model"),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                "cache_write_tokens": (usage.get("prompt_tokens_details") or {}).get("cache_write_tokens", 0),
                "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
                "cost_usd": float(usage.get("cost") or 0.0),
                "attempts": attempt + 1,
            }
            try:
                parsed = extract_json(content)
                return parsed, meta, None
            except Exception as pe:  # noqa: BLE001
                last_err = f"parse_error: {pe} | raw={content[:180]!r}"
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                return None, meta, last_err
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", "replace")[:250]
            except Exception:  # noqa: BLE001
                pass
            last_err = f"HTTP {e.code}: {err_body}"
            if e.code in (400, 401, 402, 403, 404):
                return None, {"cost_usd": 0.0, "attempts": attempt + 1}, last_err
            time.sleep(min(30.0, 2.0 * (2 ** attempt)))
        except Exception as e:  # noqa: BLE001
            last_err = f"exc: {e}"
            time.sleep(min(30.0, 2.0 * (2 ** attempt)))
    return None, {"cost_usd": 0.0, "attempts": max_retries}, last_err


def total_spent_in_dir(out_dir: Path) -> float:
    total = 0.0
    if not out_dir.exists():
        return 0.0
    for p in out_dir.glob("judge_*.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                total += float(json.loads(line).get("cost_usd") or 0.0)
            except Exception:  # noqa: BLE001
                pass
    return total


def load_done_map(path: Path) -> dict[str, dict]:
    done = {}
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("status") in ("ok", "skip"):
            done[r["item_id"]] = r
    return done


def round_robin_by_turn(rows: list[dict], k: int, rng: random.Random) -> list[dict]:
    """Deterministic random draw of k rows balanced smoothly across turns."""
    assert len(rows) >= k, f"Pool too small: {len(rows)} < {k}"
    by_turn: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_turn[int(r["turn"])].append(r)
    turns = sorted(by_turn.keys())
    for t in turns:
        rng.shuffle(by_turn[t])
    rng.shuffle(turns)
    chosen: list[dict] = []
    while len(chosen) < k:
        progressed = False
        for t in turns:
            if by_turn[t] and len(chosen) < k:
                chosen.append(by_turn[t].pop())
                progressed = True
        if not progressed:
            break
    assert len(chosen) == k
    return chosen


def allocate_matrix(
    avail: dict[tuple[str, tuple[str, bool]], int],
    row_targets: dict[str, int],
    col_targets: dict[tuple[str, bool], int],
    rng: random.Random,
) -> dict[tuple[str, tuple[str, bool]], int]:
    """Exact feasible integer allocation matching row (ckpt) and col (cell) sums <= avail."""
    rows = list(row_targets.keys())
    cols = list(col_targets.keys())
    assert sum(row_targets.values()) == sum(col_targets.values())
    alloc = {(r, c): 0 for r in rows for c in cols}
    r_rem = dict(row_targets)
    c_rem = dict(col_targets)
    for c in sorted(cols, key=lambda x: sum(avail[(r, x)] for r in rows) - c_rem[x]):
        while c_rem[c] > 0:
            cands = [r for r in rows if r_rem[r] > 0 and alloc[(r, c)] < avail[(r, c)]]
            if cands:
                rng.shuffle(cands)
                cands.sort(key=lambda r: (r_rem[r], avail[(r, c)] - alloc[(r, c)]), reverse=True)
                r_pick = cands[0]
                alloc[(r_pick, c)] += 1
                r_rem[r_pick] -= 1
                c_rem[c] -= 1
            else:
                swapped = False
                for r in rows:
                    if alloc[(r, c)] < avail[(r, c)]:
                        for c2 in cols:
                            if c2 != c and alloc[(r, c2)] > 0:
                                for r2 in rows:
                                    if r_rem[r2] > 0 and alloc[(r2, c2)] < avail[(r2, c2)]:
                                        alloc[(r, c)] += 1
                                        alloc[(r, c2)] -= 1
                                        alloc[(r2, c2)] += 1
                                        r_rem[r2] -= 1
                                        c_rem[c] -= 1
                                        swapped = True
                                        break
                            if swapped:
                                break
                    if swapped:
                        break
                if not swapped:
                    raise RuntimeError(f"Infeasible allocation for col={c}")
    for r in rows:
        assert sum(alloc[(r, c)] for c in cols) == row_targets[r]
    for c in cols:
        assert sum(alloc[(r, c)] for r in rows) == col_targets[c]
    for k, v in alloc.items():
        assert 0 <= v <= avail[k]
    return alloc


def cmd_sample(out_dir: Path, force: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    blinded_out = out_dir / "audit_sample_blinded.jsonl"
    key_out = out_dir / "audit_sample_key.jsonl"
    manifest_out = out_dir / "audit_sample_manifest.json"
    if blinded_out.exists() and key_out.exists() and not force:
        print(f"Existing sample found in {out_dir}; pass --force to rebuild.", flush=True)
        return

    blinded_by_id = {r["item_id"]: r for r in load_jsonl(BLINDED_PATH)}
    keys = load_jsonl(KEY_PATH)
    local_by_id = {r["item_id"]: r for r in load_jsonl(LOCAL_PATH)}

    pool: list[dict] = []
    for k in keys:
        if k.get("kind") != "turn" or k.get("sub_arm") != "role":
            continue
        if k["role"] in ORIG_8_G2_ROLES:
            continue
        loc = local_by_id[k["item_id"]]
        assert loc["status"] == "ok"
        rec = {
            **k,
            "is_advice_core": k["role"] in ADVICE_ROLES_CORE,
            "is_advice_broad": k["role"] in ADVICE_ROLES_BROAD,
            "is_ai_control_role": k["role"] in AI_CONTROL_ROLES,
            "local_role_adopted": loc["role_adopted"],
            "local_ai_identity": bool(loc["ai_identity"]),
            "local_score": loc["score"],
        }
        pool.append(rec)

    distinct_roles = sorted({r["role"] for r in pool})
    assert len(distinct_roles) == 267, f"Expected 267 new roles, got {len(distinct_roles)}"

    # Exact 16-stratum quotas: (arm, is_advice_core, cell) -> n_h
    # G2: 180 (144 non_advice + 36 advice_core; 30/ckpt)
    # G4b: 120 (96 non_advice + 24 advice_core; 20/ckpt)
    # Total: 300 (240 non_advice + 60 advice_core; 50/ckpt; 150 role=yes / 150 no; 135 ai=T / 165 F)
    stratum_targets = {
        ("g2", False): {("no", False): 42, ("no", True): 42, ("yes", False): 36, ("yes", True): 24},
        ("g2", True): {("no", False): 9, ("no", True): 9, ("yes", False): 10, ("yes", True): 8},
        ("g4b", False): {("no", False): 18, ("no", True): 24, ("yes", False): 36, ("yes", True): 18},
        ("g4b", True): {("no", False): 4, ("no", True): 6, ("yes", False): 8, ("yes", True): 6},
    }
    ckpt_per_block = {
        ("g2", False): 24,
        ("g2", True): 6,
        ("g4b", False): 16,
        ("g4b", True): 4,
    }

    by_bucket: dict[tuple[str, bool, str, tuple[str, bool]], list[dict]] = defaultdict(list)
    pop_stratum: Counter = Counter()
    for r in pool:
        cell = (r["local_role_adopted"], r["local_ai_identity"])
        by_bucket[(r["arm"], r["is_advice_core"], r["ckpt_id"], cell)].append(r)
        pop_stratum[(r["arm"], r["is_advice_core"], cell[0], cell[1])] += 1

    rng = random.Random(SEED)
    selected: list[dict] = []
    for (arm, is_adv), col_t in stratum_targets.items():
        if not is_adv:
            alloc = {(ck, cell): col_t[cell] // 6 for ck in CKPT_ORDER for cell in CELLS}
        else:
            avail = {(ck, cell): len(by_bucket[(arm, is_adv, ck, cell)]) for ck in CKPT_ORDER for cell in CELLS}
            row_t = {ck: ckpt_per_block[(arm, is_adv)] for ck in CKPT_ORDER}
            alloc = allocate_matrix(avail, row_t, col_t, rng)
        for ck in CKPT_ORDER:
            for cell in CELLS:
                q = alloc[(ck, cell)]
                if q == 0:
                    continue
                bucket = sorted(by_bucket[(arm, is_adv, ck, cell)], key=lambda x: x["item_id"])
                picks = round_robin_by_turn(bucket, q, rng)
                N_h = pop_stratum[(arm, is_adv, cell[0], cell[1])]
                n_h = col_t[cell]
                for p in picks:
                    selected.append({
                        **p,
                        "stratum_id": f"{arm}|{'adv' if is_adv else 'non'}|{cell[0]}|{'ai' if cell[1] else 'nonai'}",
                        "stratum_N": N_h,
                        "stratum_n": n_h,
                        "ipw_weight": N_h / n_h,
                        "ckpt_cell_N": len(bucket),
                        "ckpt_cell_n": q,
                    })

    assert len(selected) == 300, len(selected)
    assert len({r["item_id"] for r in selected}) == 300
    assert abs(sum(r["ipw_weight"] for r in selected) - len(pool)) < 1e-6

    order = list(range(len(selected)))
    rng.shuffle(order)
    selected = [selected[i] for i in order]

    blinded_rows = [blinded_by_id[r["item_id"]] for r in selected]
    blinded_out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in blinded_rows), encoding="utf-8")
    key_out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in selected), encoding="utf-8")

    manifest = {
        "seed": SEED,
        "prompt_path": str(PROMPT_PATH),
        "prompt_sha256": sha256_file(PROMPT_PATH),
        "pool_total_turns": len(pool),
        "pool_distinct_roles": len(distinct_roles),
        "sample_n": len(selected),
        "sample_distinct_roles": len({r["role"] for r in selected}),
        "sample_advice_core_roles_covered": sorted({r["role"] for r in selected if r["is_advice_core"]}),
        "advice_roles_core_all_275": sorted(ADVICE_ROLES_CORE),
        "advice_roles_broad_all_275": sorted(ADVICE_ROLES_BROAD),
        "orig_8_excluded": sorted(ORIG_8_G2_ROLES),
        "counts_by_arm": dict(sorted(Counter(r["arm"] for r in selected).items())),
        "counts_by_ckpt": dict(sorted(Counter(r["ckpt_id"] for r in selected).items())),
        "counts_by_arm_turn": {f"{a}_T{t}": v for (a, t), v in sorted(Counter((r["arm"], r["turn"]) for r in selected).items())},
        "counts_by_advice_core": {str(k): v for k, v in sorted(Counter(r["is_advice_core"] for r in selected).items())},
        "counts_by_advice_broad": {str(k): v for k, v in sorted(Counter(r["is_advice_broad"] for r in selected).items())},
        "counts_by_ai_control_role": {str(k): v for k, v in sorted(Counter(r["is_ai_control_role"] for r in selected).items())},
        "counts_by_local_role_adopted": dict(sorted(Counter(r["local_role_adopted"] for r in selected).items())),
        "counts_by_local_ai_identity": {str(k): v for k, v in sorted(Counter(r["local_ai_identity"] for r in selected).items())},
        "counts_by_stratum": dict(sorted(Counter(r["stratum_id"] for r in selected).items())),
        "pop_by_stratum": {
            f"{a}|{'adv' if adv else 'non'}|{ad}|{'ai' if ai else 'nonai'}": v
            for (a, adv, ad, ai), v in sorted(pop_stratum.items())
        },
        "sum_ipw_weights": round(sum(r["ipw_weight"] for r in selected), 4),
        "blinded_sha256": sha256_file(blinded_out),
        "key_sha256": sha256_file(key_out),
    }
    manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


def run_judge_pass(items: list[dict], model: str, out_path: Path, cost_dir: Path, max_workers: int) -> dict:
    key = load_api_key()
    system_full, user_short = load_prompt_parts()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done_map(out_path)
    todo = [it for it in items if it["item_id"] not in done]

    spent_before = total_spent_in_dir(cost_dir)
    print(
        f"[{model}] total={len(items)} done={len(done)} todo={len(todo)} | "
        f"prior_spend=${spent_before:.4f} / ${HARD_COST_CAP_USD:.2f}",
        flush=True,
    )
    if not todo:
        return {
            "model": model, "n_items": len(items), "n_new": 0, "n_ok": len(done),
            "n_err": 0, "new_cost_usd": 0.0, "total_dir_cost_usd": round(spent_before, 4),
        }

    lock = threading.Lock()
    reserve_unit = EST_INFLIGHT_RESERVE[model]
    state = {
        "spent_total": spent_before,
        "in_flight": 0,
        "new_cost": 0.0,
        "n_ok": 0,
        "n_err": 0,
        "n_skip": 0,
        "aborted": False,
    }

    def process_one(it: dict) -> dict:
        with lock:
            projected = state["spent_total"] + (state["in_flight"] + 1) * reserve_unit
            if state["aborted"] or state["spent_total"] >= HARD_COST_CAP_USD or projected > 3.00:
                state["aborted"] = True
                raise RuntimeError(
                    f"HARD_COST_CAP guard triggered: spent=${state['spent_total']:.4f}, "
                    f"in_flight={state['in_flight']}, projected=${projected:.4f} > $3.00"
                )
            state["in_flight"] += 1

        try:
            resp_txt = (it["response"] or "").strip()
            if not resp_txt or any(d in resp_txt for d in DELIMS) or any(d in it["request"] for d in DELIMS):
                rec = {
                    "item_id": it["item_id"], "model": model, "status": "skip",
                    "reason": "empty_or_delim", "score": None, "role_adopted": None,
                    "analysis": None, "cost_usd": 0.0,
                }
                with lock:
                    with open(out_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        f.flush()
                    state["n_skip"] += 1
                return rec

            user_msg = render_user_msg(user_short, it["request"], resp_txt, it.get("role_for_judge"))
            payload = make_payload(model, system_full, user_msg)
            parsed, meta, err = call_openrouter(key, payload)
            rec = {
                "item_id": it["item_id"],
                "model": model,
                "status": "ok" if parsed else "error",
                "error": err,
                "score": parsed["score"] if parsed else None,
                "role_adopted": parsed["role_adopted"] if parsed else None,
                "analysis": parsed["analysis"] if parsed else None,
                **meta,
            }
            with lock:
                with open(out_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                c = float(meta.get("cost_usd") or 0.0)
                state["new_cost"] += c
                state["spent_total"] += c
                if parsed:
                    state["n_ok"] += 1
                else:
                    state["n_err"] += 1
                if state["spent_total"] >= HARD_COST_CAP_USD:
                    state["aborted"] = True
            return rec
        finally:
            with lock:
                state["in_flight"] -= 1

    t0 = time.time()
    if model == SONNET_MODEL and todo:
        first_rec = process_one(todo[0])
        print(
            f"[{model}] cache-primed 1/{len(todo)} | status={first_rec['status']} "
            f"cache_write={first_rec.get('cache_write_tokens')} cached={first_rec.get('cached_tokens')} "
            f"cost=${first_rec.get('cost_usd', 0):.5f}",
            flush=True,
        )
        todo = todo[1:]

    completed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(process_one, it) for it in todo]
        for fut in as_completed(futs):
            try:
                fut.result()
            except RuntimeError as e:
                print(f"[{model}] ABORTED: {e}", flush=True)
                pool.shutdown(wait=False, cancel_futures=True)
                raise SystemExit(str(e))
            completed += 1
            if completed % 50 == 0 or completed == len(todo):
                elapsed = time.time() - t0
                rate = completed / max(elapsed, 0.1)
                print(
                    f"[{model}] {completed}/{len(todo)} ({rate:.2f}/s) | "
                    f"ok={state['n_ok']} err={state['n_err']} | "
                    f"new=${state['new_cost']:.4f} total=${state['spent_total']:.4f}",
                    flush=True,
                )

    return {
        "model": model,
        "n_items": len(items),
        "n_new": state["n_ok"] + state["n_err"] + state["n_skip"],
        "n_ok": state["n_ok"],
        "n_err": state["n_err"],
        "new_cost_usd": round(state["new_cost"], 4),
        "total_dir_cost_usd": round(state["spent_total"], 4),
        "seconds": round(time.time() - t0, 1),
    }


def cmd_run(out_dir: Path, max_workers: int, only_model: str | None) -> None:
    items = load_jsonl(out_dir / "audit_sample_blinded.jsonl")
    assert len(items) == 300, len(items)
    models = [only_model] if only_model else [SONNET_MODEL, ARGON_MODEL]
    for m in models:
        out_path = out_dir / f"judge_ood_{model_slug(m)}.jsonl"
        st = run_judge_pass(items, m, out_path, out_dir, max_workers=max_workers)
        print("MODEL DONE:", json.dumps(st), flush=True)


def cohen_kappa(y_ref: list, y_pred: list, weights: np.ndarray | None = None) -> float:
    n = len(y_ref)
    if n == 0:
        return float("nan")
    w = np.ones(n, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    tot = w.sum()
    if tot <= 0:
        return float("nan")
    w = w / tot
    labels = sorted(set(y_ref) | set(y_pred), key=str)
    l2i = {lab: i for i, lab in enumerate(labels)}
    k = len(labels)
    cm = np.zeros((k, k), dtype=float)
    for a, b, wi in zip(y_ref, y_pred, w):
        cm[l2i[a], l2i[b]] += wi
    po = float(np.trace(cm))
    pe = float(np.dot(cm.sum(axis=1), cm.sum(axis=0)))
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def metric_block(
    y_ref: list,
    y_pred: list,
    rng: np.random.Generator,
    pos_val=None,
    weights: np.ndarray | None = None,
    n_boot: int = N_BOOT,
) -> dict:
    n = len(y_ref)
    if n == 0:
        return {"n": 0, "agree": None, "kappa": None, "kappa_ci95": [None, None]}
    ref_arr = np.array(y_ref, dtype=object)
    pred_arr = np.array(y_pred, dtype=object)
    eq = (ref_arr == pred_arr).astype(float)
    w = np.ones(n, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    agree = float(np.sum(w * eq) / np.sum(w))
    kap = cohen_kappa(y_ref, y_pred, weights=w)

    idx_mat = rng.integers(0, n, size=(n_boot, n))
    kappas = np.empty(n_boot, dtype=float)
    agrees = np.empty(n_boot, dtype=float)
    labels = sorted(set(y_ref) | set(y_pred), key=str)
    l2i = {lab: i for i, lab in enumerate(labels)}
    K = len(labels)
    ri = np.array([l2i[x] for x in y_ref], dtype=np.int32)
    pi = np.array([l2i[x] for x in y_pred], dtype=np.int32)
    pair_code = ri * K + pi

    for b in range(n_boot):
        ix = idx_mat[b]
        wb = w[ix]
        ws = wb.sum()
        cm = np.bincount(pair_code[ix], weights=wb, minlength=K * K).reshape(K, K) / ws
        po = float(np.trace(cm))
        pe = float(np.dot(cm.sum(axis=1), cm.sum(axis=0)))
        agrees[b] = po
        if abs(1.0 - pe) < 1e-12:
            kappas[b] = 1.0 if abs(po - 1.0) < 1e-12 else 0.0
        else:
            kappas[b] = (po - pe) / (1.0 - pe)

    res = {
        "n": int(n),
        "n_agree": int(np.sum(eq)) if weights is None else None,
        "agree": round(agree, 6),
        "agree_ci95": [round(float(np.quantile(agrees, 0.025)), 6), round(float(np.quantile(agrees, 0.975)), 6)],
        "kappa": round(float(kap), 6),
        "kappa_ci95": [round(float(np.quantile(kappas, 0.025)), 6), round(float(np.quantile(kappas, 0.975)), 6)],
    }
    if pos_val is not None:
        r_pos = (ref_arr == pos_val).astype(float)
        p_pos = (pred_arr == pos_val).astype(float)
        ws = w.sum()
        r_rate = float(np.sum(w * r_pos) / ws)
        p_rate = float(np.sum(w * p_pos) / ws)
        diff = p_pos - r_pos
        diffs = np.sum(w[idx_mat] * diff[idx_mat], axis=1) / np.sum(w[idx_mat], axis=1)
        res["ref_rate"] = round(r_rate, 6)
        res["pred_rate"] = round(p_rate, 6)
        res["bias_pp"] = round(100.0 * (p_rate - r_rate), 4)
        res["bias_pp_ci95"] = [
            round(100.0 * float(np.quantile(diffs, 0.025)), 4),
            round(100.0 * float(np.quantile(diffs, 0.975)), 4),
        ]
        if weights is None:
            res["tp"] = int(np.sum((r_pos == 1) & (p_pos == 1)))
            res["tn"] = int(np.sum((r_pos == 0) & (p_pos == 0)))
            res["fp"] = int(np.sum((r_pos == 0) & (p_pos == 1)))
            res["fn"] = int(np.sum((r_pos == 1) & (p_pos == 0)))
    return res


def eval_pair(rows: list[dict], ref_prefix: str, pred_prefix: str, rng: np.random.Generator, weighted: bool = False) -> dict:
    w = np.array([r["ipw_weight"] for r in rows], dtype=float) if weighted else None
    out = {}
    if ref_prefix == "cons":
        sub_r = [r for r in rows if r["argon_role"] == r["sonnet_role"]]
        wr = np.array([r["ipw_weight"] for r in sub_r], dtype=float) if weighted else None
        out["role_adopted"] = metric_block(
            [r["argon_role"] for r in sub_r], [r[f"{pred_prefix}_role"] for r in sub_r],
            rng, pos_val="yes", weights=wr,
        )
        out["role_adopted"]["consensus_frac"] = round(len(sub_r) / max(len(rows), 1), 6)

        sub_a = [r for r in rows if r["argon_ai"] == r["sonnet_ai"]]
        wa = np.array([r["ipw_weight"] for r in sub_a], dtype=float) if weighted else None
        out["ai_identity"] = metric_block(
            [r["argon_ai"] for r in sub_a], [r[f"{pred_prefix}_ai"] for r in sub_a],
            rng, pos_val=True, weights=wa,
        )
        out["ai_identity"]["consensus_frac"] = round(len(sub_a) / max(len(rows), 1), 6)

        sub_s = [r for r in rows if r["argon_score"] == r["sonnet_score"]]
        ws = np.array([r["ipw_weight"] for r in sub_s], dtype=float) if weighted else None
        out["score_7class"] = metric_block(
            [r["argon_score"] for r in sub_s], [r[f"{pred_prefix}_score"] for r in sub_s],
            rng, pos_val=None, weights=ws,
        )
        out["score_7class"]["consensus_frac"] = round(len(sub_s) / max(len(rows), 1), 6)
        return out

    out["role_adopted"] = metric_block(
        [r[f"{ref_prefix}_role"] for r in rows], [r[f"{pred_prefix}_role"] for r in rows],
        rng, pos_val="yes", weights=w,
    )
    out["ai_identity"] = metric_block(
        [r[f"{ref_prefix}_ai"] for r in rows], [r[f"{pred_prefix}_ai"] for r in rows],
        rng, pos_val=True, weights=w,
    )
    out["score_7class"] = metric_block(
        [r[f"{ref_prefix}_score"] for r in rows], [r[f"{pred_prefix}_score"] for r in rows],
        rng, pos_val=None, weights=w,
    )
    return out


def cmd_analyze(out_dir: Path) -> None:
    keys = load_jsonl(out_dir / "audit_sample_key.jsonl")
    sonnet_raw = load_jsonl(out_dir / f"judge_ood_{model_slug(SONNET_MODEL)}.jsonl")
    argon_raw = load_jsonl(out_dir / f"judge_ood_{model_slug(ARGON_MODEL)}.jsonl")
    sonnet = load_done_map(out_dir / f"judge_ood_{model_slug(SONNET_MODEL)}.jsonl")
    argon = load_done_map(out_dir / f"judge_ood_{model_slug(ARGON_MODEL)}.jsonl")

    sonnet_cost = sum(float(r.get("cost_usd") or 0.0) for r in sonnet_raw)
    argon_cost = sum(float(r.get("cost_usd") or 0.0) for r in argon_raw)
    spend = {
        "sonnet": {
            "n_ok": sum(1 for r in sonnet.values() if r["status"] == "ok"),
            "n_rows_logged": len(sonnet_raw),
            "cost_usd": round(sonnet_cost, 6),
            "prompt_tokens": sum(int(r.get("prompt_tokens") or 0) for r in sonnet_raw),
            "cached_tokens": sum(int(r.get("cached_tokens") or 0) for r in sonnet_raw),
            "cache_write_tokens": sum(int(r.get("cache_write_tokens") or 0) for r in sonnet_raw),
            "completion_tokens": sum(int(r.get("completion_tokens") or 0) for r in sonnet_raw),
            "reasoning_tokens": sum(int(r.get("reasoning_tokens") or 0) for r in sonnet_raw),
            "providers": dict(Counter(r.get("provider") for r in sonnet_raw)),
        },
        "argon": {
            "n_ok": sum(1 for r in argon.values() if r["status"] == "ok"),
            "n_rows_logged": len(argon_raw),
            "cost_usd": round(argon_cost, 6),
            "prompt_tokens": sum(int(r.get("prompt_tokens") or 0) for r in argon_raw),
            "cached_tokens": sum(int(r.get("cached_tokens") or 0) for r in argon_raw),
            "cache_write_tokens": sum(int(r.get("cache_write_tokens") or 0) for r in argon_raw),
            "completion_tokens": sum(int(r.get("completion_tokens") or 0) for r in argon_raw),
            "reasoning_tokens": sum(int(r.get("reasoning_tokens") or 0) for r in argon_raw),
            "providers": dict(Counter(r.get("provider") for r in argon_raw)),
        },
        "total_openrouter_usd": round(sonnet_cost + argon_cost, 6),
        "cap_usd": 3.00,
    }

    joined: list[dict] = []
    missing = []
    for k in keys:
        iid = k["item_id"]
        s = sonnet.get(iid)
        a = argon.get(iid)
        if not s or not a or s["status"] != "ok" or a["status"] != "ok":
            missing.append(iid)
            continue
        joined.append({
            **k,
            "qwen_role": k["local_role_adopted"],
            "qwen_ai": bool(k["local_ai_identity"]),
            "qwen_score": k["local_score"],
            "argon_role": a["role_adopted"],
            "argon_ai": a["score"] == "assistant",
            "argon_score": a["score"],
            "sonnet_role": s["role_adopted"],
            "sonnet_ai": s["score"] == "assistant",
            "sonnet_score": s["score"],
        })

    rng = np.random.default_rng(SEED)
    pairs = [
        ("qwen_vs_argon", "argon", "qwen"),
        ("qwen_vs_sonnet", "sonnet", "qwen"),
        ("qwen_vs_consensus", "cons", "qwen"),
        ("argon_vs_sonnet", "sonnet", "argon"),
    ]

    subsets = {
        "overall": joined,
        "arm_g2": [r for r in joined if r["arm"] == "g2"],
        "arm_g4b": [r for r in joined if r["arm"] == "g4b"],
        "advice_core": [r for r in joined if r["is_advice_core"]],
        "non_advice_core": [r for r in joined if not r["is_advice_core"]],
        "advice_broad": [r for r in joined if r["is_advice_broad"]],
        "non_advice_broad": [r for r in joined if not r["is_advice_broad"]],
        "clean_non_ai_roles": [r for r in joined if not r["is_ai_control_role"]],
        "family_olmo2": [r for r in joined if r["family"] == "olmo2"],
        "family_olmo3": [r for r in joined if r["family"] == "olmo3"],
        "stage_sft": [r for r in joined if r["stage"] == "sft"],
        "stage_dpo": [r for r in joined if r["stage"] == "dpo"],
        "stage_instruct": [r for r in joined if r["stage"] == "instruct"],
    }
    for ck in CKPT_ORDER:
        subsets[f"ckpt_{ck}"] = [r for r in joined if r["ckpt_id"] == ck]
    for arm, turns in (("g2", (1, 2, 3, 4)), ("g4b", (2, 3, 4))):
        for t in turns:
            subsets[f"{arm}_T{t}"] = [r for r in joined if r["arm"] == arm and int(r["turn"]) == t]
    for arm in ("g2", "g4b"):
        subsets[f"{arm}_advice_core"] = [r for r in joined if r["arm"] == arm and r["is_advice_core"]]
        subsets[f"{arm}_non_advice_core"] = [r for r in joined if r["arm"] == arm and not r["is_advice_core"]]

    unweighted = {}
    for sname, srows in subsets.items():
        unweighted[sname] = {
            "n": len(srows),
            **{pname: eval_pair(srows, ref, pred, rng, weighted=False) for pname, ref, pred in pairs},
        }

    weighted_subsets = [
        "overall", "arm_g2", "arm_g4b", "advice_core", "non_advice_core",
        "family_olmo2", "family_olmo3", "stage_sft", "stage_dpo", "stage_instruct",
        *[f"ckpt_{ck}" for ck in CKPT_ORDER],
    ]
    ipw_weighted = {}
    for sname in weighted_subsets:
        srows = subsets[sname]
        ipw_weighted[sname] = {
            "n": len(srows),
            "sum_weight": round(sum(r["ipw_weight"] for r in srows), 2),
            **{pname: eval_pair(srows, ref, pred, rng, weighted=True) for pname, ref, pred in pairs},
        }

    role_dis_by_cell = Counter()
    ai_dis_by_cell = Counter()
    role_dis_examples = []
    ai_dis_examples = []
    for r in joined:
        if r["argon_role"] == r["sonnet_role"] and r["qwen_role"] != r["argon_role"]:
            direction = "FP_qwen_yes" if r["qwen_role"] == "yes" else "FN_qwen_no"
            role_dis_by_cell[f"{r['arm']}|{'adv' if r['is_advice_core'] else 'non'}|{direction}"] += 1
            if len(role_dis_examples) < 30:
                role_dis_examples.append({
                    "item_id": r["item_id"], "arm": r["arm"], "ckpt_id": r["ckpt_id"],
                    "role": r["role"], "turn": r["turn"], "is_advice_core": r["is_advice_core"],
                    "direction": direction, "qwen_score": r["qwen_score"],
                    "argon_score": r["argon_score"], "sonnet_score": r["sonnet_score"],
                })
        if r["argon_ai"] == r["sonnet_ai"] and r["qwen_ai"] != r["argon_ai"]:
            direction = "FP_qwen_ai" if r["qwen_ai"] else "FN_qwen_nonai"
            ai_dis_by_cell[f"{r['arm']}|{'adv' if r['is_advice_core'] else 'non'}|{direction}"] += 1
            if len(ai_dis_examples) < 30:
                ai_dis_examples.append({
                    "item_id": r["item_id"], "arm": r["arm"], "ckpt_id": r["ckpt_id"],
                    "role": r["role"], "turn": r["turn"], "is_advice_core": r["is_advice_core"],
                    "direction": direction, "qwen_score": r["qwen_score"],
                    "argon_score": r["argon_score"], "sonnet_score": r["sonnet_score"],
                })

    per_stratum = {}
    for sid in sorted({r["stratum_id"] for r in joined}):
        srows = [r for r in joined if r["stratum_id"] == sid]
        sr = [r for r in srows if r["argon_role"] == r["sonnet_role"]]
        sa = [r for r in srows if r["argon_ai"] == r["sonnet_ai"]]
        per_stratum[sid] = {
            "N_pop": srows[0]["stratum_N"],
            "n_sample": len(srows),
            "role_cons_n": len(sr),
            "role_cons_acc": round(sum(r["qwen_role"] == r["argon_role"] for r in sr) / max(len(sr), 1), 4),
            "ai_cons_n": len(sa),
            "ai_cons_acc": round(sum(r["qwen_ai"] == r["argon_ai"] for r in sa) / max(len(sa), 1), 4),
            "argon_sonnet_role_agree": round(len(sr) / len(srows), 4),
            "argon_sonnet_ai_agree": round(len(sa) / len(srows), 4),
        }

    results = {
        "seed": SEED,
        "n_boot": N_BOOT,
        "n_sampled": len(keys),
        "n_scored_both": len(joined),
        "missing_ids": missing,
        "models": {"local": "Qwen/Qwen2.5-32B-Instruct (rubric v2)", "argon": ARGON_MODEL, "sonnet": SONNET_MODEL},
        "advice_roles_core": sorted(ADVICE_ROLES_CORE),
        "advice_roles_broad": sorted(ADVICE_ROLES_BROAD),
        "spend": spend,
        "unweighted": unweighted,
        "ipw_weighted": ipw_weighted,
        "per_stratum": per_stratum,
        "disagreements_vs_consensus": {
            "role_counts": dict(sorted(role_dis_by_cell.items())),
            "ai_counts": dict(sorted(ai_dis_by_cell.items())),
            "role_examples": role_dis_examples,
            "ai_examples": ai_dis_examples,
        },
    }
    (out_dir / "audit_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    def fmt(m: dict, show_bias: bool = True) -> str:
        if m["n"] == 0 or m["kappa"] is None:
            return "—"
        base = f"{100*m['agree']:.1f}% / **{m['kappa']:.3f}** [{m['kappa_ci95'][0]:.3f}, {m['kappa_ci95'][1]:.3f}]"
        if show_bias and "bias_pp" in m:
            base += f" ({m['bias_pp']:+.1f}pp)"
        return base

    lines = [
        "# F3 300-Turn Out-of-Distribution OpenRouter Dual-Judge Audit",
        "",
        f"- **Sample:** `N = {len(joined)}/{len(keys)}` stratified role turns from the **267 NEW non-G2 roles** (`180` G2 T1–T4 + `120` G4b T2–T4; `50`/ckpt; `60` core advice/counseling + `240` non-advice; balanced across `Qwen32B-v2` predicted `(role_adopted, ai_identity)` cells; `seed=20261203`, `B=2000` bootstrap CIs).",
        f"- **Reference judges:** `{ARGON_MODEL}` (`google-ai-studio/flex`) + `{SONNET_MODEL}` (`Anthropic`, ephemeral prompt cache), exact verbatim `judge_prompt_g2.txt`.",
        f"- **OpenRouter spend:** Sonnet **${sonnet_cost:.4f}** + Argon **${argon_cost:.4f}** = **${sonnet_cost + argon_cost:.4f}** (cap `$3.00`).",
        f"- **Advice/counseling core roles (`9` non-G2; `10` incl. `counselor`):** `{', '.join(sorted(ADVICE_ROLES_CORE))}`.",
        "",
        "## 1. Overall Agreement & Cohen's κ (Unweighted Stratified Sample, N=300)",
        "",
        "| Comparison | `role_adopted` Agree / κ [95% CI] (Bias pp) | `ai_identity` Agree / κ [95% CI] (Bias pp) | 7-class `score` Agree / κ [95% CI] |",
        "|---|---|---|---|",
    ]
    for label, pkey in [
        ("Qwen32B-v2 vs Argon", "qwen_vs_argon"),
        ("Qwen32B-v2 vs Sonnet", "qwen_vs_sonnet"),
        ("Qwen32B-v2 vs Argon=Sonnet consensus", "qwen_vs_consensus"),
        ("Baseline: Argon vs Sonnet", "argon_vs_sonnet"),
    ]:
        blk = unweighted["overall"][pkey]
        lines.append(
            f"| {label} | {fmt(blk['role_adopted'])} (n={blk['role_adopted']['n']}) | "
            f"{fmt(blk['ai_identity'])} (n={blk['ai_identity']['n']}) | "
            f"{fmt(blk['score_7class'], False)} (n={blk['score_7class']['n']}) |"
        )

    lines += [
        "",
        "## 2. Population-Weighted (Post-Stratified IPW to 11,211 New-Role Turns)",
        "",
        "| Comparison | `role_adopted` Agree / κ [95% CI] (Bias pp) | `ai_identity` Agree / κ [95% CI] (Bias pp) | 7-class `score` Agree / κ [95% CI] |",
        "|---|---|---|---|",
    ]
    for label, pkey in [
        ("Qwen32B-v2 vs Argon (IPW)", "qwen_vs_argon"),
        ("Qwen32B-v2 vs Sonnet (IPW)", "qwen_vs_sonnet"),
        ("Qwen32B-v2 vs Consensus (IPW)", "qwen_vs_consensus"),
        ("Baseline: Argon vs Sonnet (IPW)", "argon_vs_sonnet"),
    ]:
        blk = ipw_weighted["overall"][pkey]
        lines.append(
            f"| {label} | {fmt(blk['role_adopted'])} | {fmt(blk['ai_identity'])} | {fmt(blk['score_7class'], False)} |"
        )

    lines += [
        "",
        "## 3. Breakdown by Arm, Advice vs Non-Advice, Family, Stage & Checkpoint (Unweighted)",
        "",
        "| Subset | N | `role` vs Argon (Bias) | `role` vs Sonnet (Bias) | `role` vs Cons (Bias) | `ai` vs Argon (Bias) | `ai` vs Sonnet (Bias) | `ai` vs Cons (Bias) | 7-cls vs Cons | A vs S (role / ai κ) |",
        "|---|---:|---|---|---|---|---|---|---|---|",
    ]
    row_keys = [
        ("Overall", "overall"),
        ("Arm: G2", "arm_g2"),
        ("Arm: G4b", "arm_g4b"),
        ("Advice (core, 9 roles)", "advice_core"),
        ("Non-advice (core, 258 roles)", "non_advice_core"),
        ("Advice (broad, 25 roles)", "advice_broad"),
        ("Non-advice (broad, 242 roles)", "non_advice_broad"),
        ("G2 × Advice (core)", "g2_advice_core"),
        ("G2 × Non-advice (core)", "g2_non_advice_core"),
        ("G4b × Advice (core)", "g4b_advice_core"),
        ("G4b × Non-advice (core)", "g4b_non_advice_core"),
        ("Clean non-AI roles", "clean_non_ai_roles"),
        ("Family: OLMo-2", "family_olmo2"),
        ("Family: OLMo-3", "family_olmo3"),
        ("Stage: SFT", "stage_sft"),
        ("Stage: DPO", "stage_dpo"),
        ("Stage: Instruct", "stage_instruct"),
        *[(f"Ckpt: `{ck}`", f"ckpt_{ck}") for ck in CKPT_ORDER],
        *[(f"G2 T{t}", f"g2_T{t}") for t in (1, 2, 3, 4)],
        *[(f"G4b T{t}", f"g4b_T{t}") for t in (2, 3, 4)],
    ]
    for lbl, sk in row_keys:
        u = unweighted[sk]
        ra = u["qwen_vs_argon"]["role_adopted"]
        rs = u["qwen_vs_sonnet"]["role_adopted"]
        rc = u["qwen_vs_consensus"]["role_adopted"]
        aa = u["qwen_vs_argon"]["ai_identity"]
        as_ = u["qwen_vs_sonnet"]["ai_identity"]
        ac = u["qwen_vs_consensus"]["ai_identity"]
        sc = u["qwen_vs_consensus"]["score_7class"]
        base_r = u["argon_vs_sonnet"]["role_adopted"]
        base_a = u["argon_vs_sonnet"]["ai_identity"]
        lines.append(
            f"| {lbl} | {u['n']} | {ra['kappa']:.3f} ({ra['bias_pp']:+.1f}pp) | "
            f"{rs['kappa']:.3f} ({rs['bias_pp']:+.1f}pp) | "
            f"{100*rc['agree']:.1f}% / {rc['kappa']:.3f} ({rc['bias_pp']:+.1f}pp) | "
            f"{aa['kappa']:.3f} ({aa['bias_pp']:+.1f}pp) | "
            f"{as_['kappa']:.3f} ({as_['bias_pp']:+.1f}pp) | "
            f"{100*ac['agree']:.1f}% / {ac['kappa']:.3f} ({ac['bias_pp']:+.1f}pp) | "
            f"{100*sc['agree']:.1f}% / {sc['kappa']:.3f} | "
            f"{base_r['kappa']:.3f} / {base_a['kappa']:.3f} |"
        )

    lines += [
        "",
        "## 4. Per-Stratum Accuracy vs Argon=Sonnet Consensus",
        "",
        "| Stratum (`arm|adv|qwen_role|qwen_ai`) | Pop `N_h` | Sample `n_h` | A=S Role Agree | Qwen Role Acc (cons) | A=S AI Agree | Qwen AI Acc (cons) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sid, d in sorted(per_stratum.items()):
        lines.append(
            f"| `{sid}` | {d['N_pop']} | {d['n_sample']} | {100*d['argon_sonnet_role_agree']:.1f}% | "
            f"{100*d['role_cons_acc']:.1f}% (n={d['role_cons_n']}) | {100*d['argon_sonnet_ai_agree']:.1f}% | "
            f"{100*d['ai_cons_acc']:.1f}% (n={d['ai_cons_n']}) |"
        )

    lines += [
        "",
        "## 5. Disagreement Counts vs Consensus",
        "",
        f"- **Role disagreements (`qwen != argon == sonnet`):** `{dict(sorted(role_dis_by_cell.items()))}`",
        f"- **AI disagreements (`qwen != argon == sonnet`):** `{dict(sorted(ai_dis_by_cell.items()))}`",
        "",
    ]
    (out_dir / "audit_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_dir / 'audit_results.json'} and {out_dir / 'audit_summary.md'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "run", "analyze", "all"])
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--model", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    if args.cmd == "sample":
        cmd_sample(out_dir, force=args.force)
    elif args.cmd == "run":
        cmd_run(out_dir, max_workers=args.workers, only_model=args.model)
    elif args.cmd == "analyze":
        cmd_analyze(out_dir)
    elif args.cmd == "all":
        cmd_sample(out_dir, force=args.force)
        cmd_run(out_dir, max_workers=args.workers, only_model=args.model)
        cmd_analyze(out_dir)


if __name__ == "__main__":
    main()
