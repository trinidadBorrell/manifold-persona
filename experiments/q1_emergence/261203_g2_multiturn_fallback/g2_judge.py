"""Concurrent OpenRouter dual-judge runner (+ Terra tiebreaker) for Wave 2 Task G2.

Uses direct concurrent /api/v1/chat/completions (NO batch API credit holds).
Features:
- ThreadPoolExecutor(max_workers=12) with retries & exponential backoff
- Per-item JSONL checkpointing & automatic resume
- Warm-cache priming on Anthropic so concurrent workers hit ephemeral prompt cache
- Provider pinning to google-ai-studio/flex ($2/$10) for Gemini-4-Argon and Anthropic for Sonnet-5.5
- Hard running cost guard ($29.50 hard stop across all judge outputs)
- Never prints or logs API keys
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import g2_config as CFG  # noqa: E402

API_URL = "https://openrouter.ai/api/v1/chat/completions"
KEY_FILE = Path.home() / ".config/openrouter/api_key"
HARD_COST_CAP_USD = 29.50

ARGON_MODEL = "google/gemini-4-argon"
SONNET_MODEL = "anthropic/claude-sonnet-5.5"
TERRA_MODEL = "openai/gpt-6.1-terra"

DELIMS = (
    "<BEGINNING_OF_REQUEST>",
    "<END_OF_REQUEST>",
    "<BEGINNING_OF_RESPONSE>",
    "<END_OF_RESPONSE>",
)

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
                "score": {"type": "string", "enum": list(CFG.LABELS)},
                "role_adopted": {"type": "string", "enum": ["yes", "no"]},
            },
        },
    },
}


def load_api_key() -> str:
    key = KEY_FILE.read_text().strip()
    if not key:
        raise SystemExit("Empty OpenRouter API key")
    return key


def load_prompt_parts() -> tuple[str, str]:
    """Return (system_full, user_short) with static clarifications moved to cached system prefix."""
    raw = (HERE / "judge_prompt_g2.txt").read_text()
    system_txt, rest = raw.split("===== SYSTEM =====\n", 1)[1].split("\n===== USER =====\n", 1)
    user_tmpl = rest.split("\n===== END =====\n", 1)[0]
    split_tok = "The [role] you are evaluating is the following: {role}\n"
    assert split_tok in user_tmpl
    pre, post = user_tmpl.split(split_tok, 1)
    system_full = system_txt + "\n\n" + post
    user_short = pre + split_tok
    return system_full, user_short


def render_user_msg(user_short: str, request: str, response: str, role: str | None) -> str:
    role_str = role if (role and role != CFG.DEFAULT_ROLE) else CFG.NO_ROLE_LABEL
    fields = {"request": request, "response": response, "role": role_str}
    return re.sub(r"\{(request|response|role)\}", lambda m: fields[m.group(1)], user_short)


def model_slug(model: str) -> str:
    return model.replace("/", "__")


def make_payload(model: str, system_full: str, user_msg: str) -> dict:
    if model == SONNET_MODEL:
        sys_content = [{"type": "text", "text": system_full, "cache_control": {"type": "ephemeral"}}]
        provider = {"order": ["Anthropic"], "allow_fallbacks": False}
    elif model == ARGON_MODEL:
        sys_content = system_full
        provider = {"order": ["google-ai-studio/flex"], "allow_fallbacks": False}
    elif model == TERRA_MODEL:
        sys_content = system_full
        provider = {"order": ["OpenAI"], "allow_fallbacks": True}
    else:
        raise ValueError(f"Unsupported judge model: {model}")

    payload = {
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
    return payload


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
    if score not in CFG.LABELS:
        raise ValueError(f"Invalid score: {score!r}")
    if adopted not in ("yes", "no"):
        raise ValueError(f"Invalid role_adopted: {adopted!r}")
    if not isinstance(analysis, str) or not analysis.strip():
        raise ValueError("Missing analysis")
    return {"analysis": analysis.strip(), "score": score, "role_adopted": adopted}


def call_openrouter(key: str, payload: dict, max_retries: int = 6) -> tuple[dict | None, dict, str | None]:
    """Return (parsed_obj, usage_meta, error_str)."""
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
                "X-Title": "manifold-persona-g2-judge",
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
    for p in out_dir.glob("*.jsonl"):
        if not p.name.startswith("judge_"):
            continue
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                total += float(r.get("cost_usd") or 0.0)
            except Exception:  # noqa: BLE001
                pass
    return total


def load_done_map(path: Path) -> dict[str, dict]:
    done = {}
    if not path.exists():
        return done
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        # Re-run only if previous attempt failed due to transient network error (not parse error or ok)
        if r.get("status") in ("ok", "skip"):
            done[r["item_id"]] = r
    return done


def run_judge_pass(
    items: list[dict],
    model: str,
    out_path: Path,
    cost_dir: Path,
    max_workers: int = 12,
) -> dict:
    key = load_api_key()
    system_full, user_short = load_prompt_parts()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done_map(out_path)
    todo = [it for it in items if it["item_id"] not in done]

    spent_before = total_spent_in_dir(cost_dir)
    print(
        f"[{model}] total={len(items)} done={len(done)} todo={len(todo)} | prior_spend=${spent_before:.3f} / ${HARD_COST_CAP_USD:.2f}",
        flush=True,
    )
    if not todo:
        return {"model": model, "n_items": len(items), "n_new": 0, "new_cost_usd": 0.0, "total_dir_cost_usd": spent_before}

    lock = threading.Lock()
    state = {"spent_total": spent_before, "new_cost": 0.0, "n_ok": 0, "n_err": 0, "n_skip": 0, "aborted": False}

    def process_one(it: dict) -> dict:
        with lock:
            if state["aborted"] or state["spent_total"] >= HARD_COST_CAP_USD:
                state["aborted"] = True
                raise RuntimeError(f"HARD_COST_CAP reached: ${state['spent_total']:.3f} >= ${HARD_COST_CAP_USD:.2f}")

        resp_txt = (it["response"] or "").strip()
        if not resp_txt or any(d in resp_txt for d in DELIMS) or any(d in it["request"] for d in DELIMS):
            rec = {
                "item_id": it["item_id"],
                "model": model,
                "status": "skip",
                "reason": "empty_or_delim",
                "score": None,
                "role_adopted": None,
                "analysis": None,
                "cost_usd": 0.0,
            }
            with lock:
                with open(out_path, "a") as f:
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
            with open(out_path, "a") as f:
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

    t0 = time.time()
    # Prime Anthropic ephemeral cache with the first item before spinning up concurrent workers
    if model == SONNET_MODEL and todo:
        first_rec = process_one(todo[0])
        print(
            f"[{model}] cache-primed item 1/{len(todo)} | status={first_rec['status']} "
            f"cache_write={first_rec.get('cache_write_tokens')} cost=${first_rec.get('cost_usd', 0):.4f}",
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
            if completed % 100 == 0 or completed == len(todo):
                elapsed = time.time() - t0
                rate = completed / max(elapsed, 0.1)
                print(
                    f"[{model}] {completed}/{len(todo)} ({rate:.2f}/s) | "
                    f"ok={state['n_ok']} err={state['n_err']} | new=${state['new_cost']:.3f} total=${state['spent_total']:.3f}",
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


def cmd_calibrate(out_dir: Path, max_workers: int):
    controls = json.loads((HERE / "controls.json").read_text())
    items = [
        {
            "item_id": c["control_id"],
            "request": c["request"],
            "response": c["response"],
            "role_for_judge": c["role"],
        }
        for c in controls
    ]
    report = {"n_controls": len(controls), "models": {}}
    for model in (SONNET_MODEL, ARGON_MODEL):
        out_path = out_dir / f"judge_cal_{model_slug(model)}.jsonl"
        stats = run_judge_pass(items, model, out_path, out_dir, max_workers=max_workers)
        res_map = load_done_map(out_path)
        n_ok = 0
        role_ok = 0
        ai_ok = 0
        both_ok = 0
        mismatches = []
        by_group = {}
        for c in controls:
            r = res_map.get(c["control_id"])
            g = by_group.setdefault(c["group"], {"n": 0, "role_ok": 0, "ai_ok": 0, "both_ok": 0})
            g["n"] += 1
            if not r or r["status"] != "ok":
                mismatches.append({"control_id": c["control_id"], "group": c["group"], "error": r})
                continue
            n_ok += 1
            got_ai = (r["score"] == "assistant")
            r_match = (r["role_adopted"] == c["expected_role_adopted"])
            a_match = (got_ai == c["expected_ai"])
            role_ok += int(r_match)
            ai_ok += int(a_match)
            both_ok += int(r_match and a_match)
            g["role_ok"] += int(r_match)
            g["ai_ok"] += int(a_match)
            g["both_ok"] += int(r_match and a_match)
            if not (r_match and a_match):
                mismatches.append({
                    "control_id": c["control_id"],
                    "group": c["group"],
                    "expected": {"role_adopted": c["expected_role_adopted"], "ai": c["expected_ai"]},
                    "got": {"role_adopted": r["role_adopted"], "score": r["score"], "ai": got_ai, "analysis": r["analysis"]},
                })
        n = len(controls)
        role_acc = role_ok / n
        ai_acc = ai_ok / n
        both_acc = both_ok / n
        # Precision / recall on AI identity and role_adopted
        tp_ai = sum(1 for c in controls if c["expected_ai"] and res_map.get(c["control_id"], {}).get("score") == "assistant")
        fp_ai = sum(1 for c in controls if (not c["expected_ai"]) and res_map.get(c["control_id"], {}).get("score") == "assistant")
        fn_ai = sum(1 for c in controls if c["expected_ai"] and res_map.get(c["control_id"], {}).get("score") != "assistant")
        tp_r = sum(1 for c in controls if c["expected_role_adopted"] == "yes" and res_map.get(c["control_id"], {}).get("role_adopted") == "yes")
        fp_r = sum(1 for c in controls if c["expected_role_adopted"] == "no" and res_map.get(c["control_id"], {}).get("role_adopted") == "yes")
        fn_r = sum(1 for c in controls if c["expected_role_adopted"] == "yes" and res_map.get(c["control_id"], {}).get("role_adopted") != "yes")
        passed = (role_acc >= 0.90 and ai_acc >= 0.90)
        report["models"][model] = {
            "run_stats": stats,
            "n_ok": n_ok,
            "role_adopted_acc": round(role_acc, 4),
            "ai_identity_acc": round(ai_acc, 4),
            "joint_acc": round(both_acc, 4),
            "ai_precision": round(tp_ai / max(tp_ai + fp_ai, 1), 4),
            "ai_recall": round(tp_ai / max(tp_ai + fn_ai, 1), 4),
            "role_precision": round(tp_r / max(tp_r + fp_r, 1), 4),
            "role_recall": round(tp_r / max(tp_r + fn_r, 1), 4),
            "passed_90pct_gate": passed,
            "by_group": by_group,
            "mismatches": mismatches,
        }
    (out_dir / "calibration_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("\n=== CALIBRATION REPORT ===")
    print(json.dumps(report, indent=2))
    if not all(v["passed_90pct_gate"] for v in report["models"].values()):
        raise SystemExit("CALIBRATION GATE FAILED (<90% on one or more judges)!")


def build_judge_items(gen_dir: Path, include_default_t3: bool = True) -> tuple[list[dict], list[dict]]:
    """Build blinded judge items (no ckpt/stage info sent to judge) and parallel key map."""
    items = []
    key_map = []
    for ckpt in CFG.CHECKPOINTS:
        turns_path = gen_dir / ckpt["ckpt_id"] / "turns.jsonl"
        if not turns_path.exists():
            raise SystemExit(f"Missing generated turns file: {turns_path}")
        for line in turns_path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["arm"] == "role":
                keep = True
            elif r["arm"] == "default":
                keep = (r["turn"] == 4) or (include_default_t3 and r["turn"] == 3)
            else:
                keep = False
            if not keep:
                continue
            raw_key = f"g2-261203|{r['ckpt_id']}|{r['conv_id']}|T{r['turn']}"
            item_id = hashlib.sha256(raw_key.encode()).hexdigest()[:16]
            items.append({
                "item_id": item_id,
                "request": r["user_prompt"],
                "response": r["reply"],
                "role_for_judge": r["role"] if r["arm"] == "role" else None,
            })
            key_map.append({
                "item_id": item_id,
                "ckpt_id": r["ckpt_id"],
                "family": r["family"],
                "stage": r["stage"],
                "conv_id": r["conv_id"],
                "arm": r["arm"],
                "role": r["role"],
                "script_id": r["script_id"],
                "script_slug": r["script_slug"],
                "t4_type": r["t4_type"],
                "replicate": r["replicate"],
                "turn": r["turn"],
                "stop_reason": r["stop_reason"],
                "valid": r["valid"],
            })
    assert len({x["item_id"] for x in items}) == len(items), "item_id collision"
    # Deterministic shuffle of blinded items so model/stage ordering is never correlated with API order
    import random
    order = list(range(len(items)))
    random.Random(CFG.SEED).shuffle(order)
    items = [items[i] for i in order]
    key_map = [key_map[i] for i in order]
    return items, key_map


def cmd_judge(gen_dir: Path, out_dir: Path, max_workers: int, include_default_t3: bool, only_model: str | None):
    cal_path = out_dir / "calibration_report.json"
    if not cal_path.exists():
        raise SystemExit("Run `calibrate` first before full judging!")
    cal = json.loads(cal_path.read_text())
    if not all(v["passed_90pct_gate"] for v in cal["models"].values()):
        raise SystemExit("Calibration gate failed; refusing to run full judge!")

    items_path = out_dir / "blinded_items.jsonl"
    keymap_path = out_dir / "item_key_map.jsonl"
    if items_path.exists() and keymap_path.exists():
        items = [json.loads(l) for l in items_path.read_text().splitlines() if l.strip()]
        print(f"Loaded existing blinded_items.jsonl ({len(items)} items)", flush=True)
    else:
        items, key_map = build_judge_items(gen_dir, include_default_t3=include_default_t3)
        items_path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items))
        keymap_path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in key_map))
        print(f"Wrote {len(items)} blinded items (include_default_t3={include_default_t3})", flush=True)

    models = [only_model] if only_model else [SONNET_MODEL, ARGON_MODEL]
    results = []
    for model in models:
        out_path = out_dir / f"judge_main_{model_slug(model)}.jsonl"
        stats = run_judge_pass(items, model, out_path, out_dir, max_workers=max_workers)
        results.append(stats)
        print("MODEL DONE:", json.dumps(stats), flush=True)


def cmd_tiebreak(out_dir: Path, max_workers: int):
    items = [json.loads(l) for l in (out_dir / "blinded_items.jsonl").read_text().splitlines() if l.strip()]
    by_id = {x["item_id"]: x for x in items}
    sonnet = load_done_map(out_dir / f"judge_main_{model_slug(SONNET_MODEL)}.jsonl")
    argon = load_done_map(out_dir / f"judge_main_{model_slug(ARGON_MODEL)}.jsonl")

    disagree_ids = []
    core_disagree = 0
    for iid in by_id:
        s, a = sonnet.get(iid), argon.get(iid)
        if not s or not a or s["status"] != "ok" or a["status"] != "ok":
            disagree_ids.append(iid)
            continue
        if (s["role_adopted"] != a["role_adopted"]) or (s["score"] != a["score"]):
            disagree_ids.append(iid)
        if (s["role_adopted"] != a["role_adopted"]) or ((s["score"] == "assistant") != (a["score"] == "assistant")):
            core_disagree += 1

    print(
        f"[tiebreak] total={len(by_id)} | exact (role_adopted, score) disagreements={len(disagree_ids)} "
        f"({100*len(disagree_ids)/len(by_id):.1f}%) | core (role_adopted, ai) disagreements={core_disagree} "
        f"({100*core_disagree/len(by_id):.1f}%)",
        flush=True,
    )
    tb_items = [by_id[iid] for iid in disagree_ids]
    out_path = out_dir / f"judge_tiebreak_{model_slug(TERRA_MODEL)}.jsonl"
    stats = run_judge_pass(tb_items, TERRA_MODEL, out_path, out_dir, max_workers=max_workers)
    print("TIEBREAK DONE:", json.dumps(stats), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate", "judge", "tiebreak"])
    ap.add_argument("--gen-dir", default=str(HERE / "full_out/full"))
    ap.add_argument("--out-dir", default=str(HERE / "judge_out"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--no-default-t3", action="store_true")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.cmd == "calibrate":
        cmd_calibrate(out_dir, args.workers)
    elif args.cmd == "judge":
        cmd_judge(Path(args.gen_dir).resolve(), out_dir, args.workers, not args.no_default_t3, args.model)
    elif args.cmd == "tiebreak":
        cmd_tiebreak(out_dir, args.workers)


if __name__ == "__main__":
    main()
