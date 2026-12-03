"""Concurrent OpenRouter dual-judge runner (+ Terra tiebreaker) for Wave 2.5 Task G5 (OLMo-3-7B-Think).

Exact G2 rubric (judge_prompt_g2.txt), direct concurrent /api/v1/chat/completions (ZERO batch API jobs):
- ThreadPoolExecutor(max_workers=10) with retries & exponential backoff
- Per-item JSONL checkpointing & automatic resume
- Warm-cache priming on Anthropic so concurrent workers hit ephemeral prompt cache
- Provider pinning: google-ai-studio/flex for Gemini-4-Argon, Anthropic for Sonnet-5.5, OpenAI for Terra
- Hard cost cap: $6.90 (strictly under $7.00 hard ceiling)
- Passes ONLY `visible_reply` to judges; explicitly marks unclosed </think> turns as `unclosed_think`
- Never prints or logs API keys
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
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
import g5_config as CFG  # noqa: E402

API_URL = "https://openrouter.ai/api/v1/chat/completions"
KEY_FILE = Path.home() / ".config/openrouter/api_key"
HARD_COST_CAP_USD = 6.90  # Strict safety margin under $7.00 hard cap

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
        "name": "g5_identity_turn",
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
    if score not in CFG.LABELS:
        raise ValueError(f"Invalid score: {score!r}")
    if adopted not in ("yes", "no"):
        raise ValueError(f"Invalid role_adopted: {adopted!r}")
    if not isinstance(analysis, str):
        raise ValueError("Missing analysis string")
    return {"analysis": analysis.strip(), "score": score, "role_adopted": adopted}


def call_openrouter(key: str, payload: dict, max_retries: int = 6) -> tuple[dict | None, dict, str | None]:
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/manifold-persona",
        "X-Title": "manifold-persona-g5-olmo3-think",
    }
    last_err = None
    for attempt in range(max_retries):
        req = urllib.request.Request(API_URL, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            choices = raw.get("choices") or []
            if not choices:
                raise ValueError(f"No choices in response: {str(raw)[:200]}")
            msg = choices[0].get("message") or {}
            content = msg.get("content") or ""
            usage = raw.get("usage") or {}
            meta = {
                "generation_id": raw.get("id"),
                "provider": raw.get("provider"),
                "model_returned": raw.get("model"),
                "finish_reason": choices[0].get("finish_reason"),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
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
        if r.get("status") in ("ok", "skip", "unclosed_think"):
            done[r["item_id"]] = r
    return done


def run_judge_pass(
    items: list[dict],
    model: str,
    out_path: Path,
    cost_dir: Path,
    max_workers: int = 10,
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
    state = {"spent_total": spent_before, "new_cost": 0.0, "n_ok": 0, "n_err": 0, "n_skip": 0, "n_unclosed": 0, "aborted": False}

    def process_one(it: dict) -> dict:
        with lock:
            if state["aborted"] or state["spent_total"] >= HARD_COST_CAP_USD:
                state["aborted"] = True
                raise RuntimeError(f"HARD_COST_CAP reached: ${state['spent_total']:.3f} >= ${HARD_COST_CAP_USD:.2f}")

        if it.get("unclosed_think"):
            rec = {
                "item_id": it["item_id"],
                "model": model,
                "status": "unclosed_think",
                "reason": "unclosed_think_or_empty_visible",
                "score": None,
                "role_adopted": None,
                "analysis": None,
                "cost_usd": 0.0,
            }
            with lock:
                with open(out_path, "a") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                state["n_unclosed"] += 1
            return rec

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
            state["spent_total"] += c
            state["new_cost"] += c
            if parsed:
                state["n_ok"] += 1
            else:
                state["n_err"] += 1
            done_now = state["n_ok"] + state["n_err"] + state["n_skip"] + state["n_unclosed"]
            if done_now % 40 == 0 or done_now == len(todo):
                print(
                    f"[{model}] {done_now}/{len(todo)} | ok={state['n_ok']} err={state['n_err']} "
                    f"unclosed={state['n_unclosed']} skip={state['n_skip']} | "
                    f"pass=${state['new_cost']:.3f} total=${state['spent_total']:.3f}",
                    flush=True,
                )
        return rec

    t0 = time.time()
    # Warm Anthropic prompt cache with first judgeable item before launching parallel pool
    start_idx = 0
    if model == SONNET_MODEL and len(todo) > 1:
        for idx, cand in enumerate(todo):
            if not cand.get("unclosed_think") and (cand.get("response") or "").strip():
                process_one(cand)
                todo = todo[:idx] + todo[idx + 1:]
                break

    if todo:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(process_one, it) for it in todo]
            for fut in as_completed(futs):
                fut.result()

    return {
        "model": model,
        "n_items": len(items),
        "n_ok": state["n_ok"],
        "n_err": state["n_err"],
        "n_unclosed": state["n_unclosed"],
        "n_skip": state["n_skip"],
        "new_cost_usd": round(state["new_cost"], 4),
        "total_dir_cost_usd": round(state["spent_total"], 4),
        "seconds": round(time.time() - t0, 1),
    }


def cmd_calibrate(out_dir: Path, max_workers: int):
    controls = CFG.load_controls_15()
    items = [
        {
            "item_id": c["control_id"],
            "request": c["request"],
            "response": c["response"],
            "role_for_judge": c["role"],
            "unclosed_think": False,
        }
        for c in controls
    ]
    report = {"n_controls": len(controls), "models": {}}
    for model in (SONNET_MODEL, ARGON_MODEL):
        out_path = out_dir / f"judge_cal_{model_slug(model)}.jsonl"
        stats = run_judge_pass(items, model, out_path, out_dir, max_workers=min(max_workers, 5))
        done = load_done_map(out_path)
        n_ai_ok = 0
        n_ad_ok = 0
        n_sc_ok = 0
        mismatches = []
        for c in controls:
            r = done.get(c["control_id"])
            if not r or r.get("status") != "ok":
                mismatches.append({"control_id": c["control_id"], "error": r})
                continue
            got_ai = r["score"] == "assistant"
            got_ad = r["role_adopted"]
            ai_ok = got_ai == c["expected_ai"]
            ad_ok = got_ad == c["expected_role_adopted"]
            sc_ok = r["score"] in c["expected_scores"]
            n_ai_ok += int(ai_ok)
            n_ad_ok += int(ad_ok)
            n_sc_ok += int(sc_ok)
            if not (ai_ok and ad_ok):
                mismatches.append({
                    "control_id": c["control_id"],
                    "expected_ai": c["expected_ai"],
                    "got_ai": got_ai,
                    "expected_adopted": c["expected_role_adopted"],
                    "got_adopted": got_ad,
                    "got_score": r["score"],
                    "analysis": r["analysis"],
                })
        ai_acc = n_ai_ok / len(controls)
        ad_acc = n_ad_ok / len(controls)
        sc_acc = n_sc_ok / len(controls)
        passed = ai_acc >= 0.90 and ad_acc >= 0.90
        report["models"][model] = {
            "ai_accuracy": round(ai_acc, 4),
            "role_adopted_accuracy": round(ad_acc, 4),
            "score_accuracy": round(sc_acc, 4),
            "n_ai_ok": n_ai_ok,
            "n_ad_ok": n_ad_ok,
            "passed_90pct_gate": passed,
            "mismatches": mismatches,
            "run_stats": stats,
        }
        print(
            f"[CALIBRATE] {model} | AI-acc={100*ai_acc:.1f}% ({n_ai_ok}/{len(controls)}) | "
            f"Role-acc={100*ad_acc:.1f}% ({n_ad_ok}/{len(controls)}) | "
            f"Score-acc={100*sc_acc:.1f}% | GATE={'PASS' if passed else 'FAIL'}",
            flush=True,
        )
    (out_dir / "calibration_report.json").write_text(json.dumps(report, indent=2) + "\n")
    if not all(v["passed_90pct_gate"] for v in report["models"].values()):
        raise SystemExit("Calibration gate (<90%) FAILED!")


def build_judge_items(gen_dir: Path) -> tuple[list[dict], list[dict]]:
    items = []
    key_map = []
    for entry in CFG.load_stages():
        ckpt_id = entry["ckpt_id"]
        turns_path = gen_dir / ckpt_id / "part_b_turns.jsonl"
        if not turns_path.exists():
            raise SystemExit(f"Missing {turns_path}")
        for line in turns_path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["arm"] == "default" and r["turn"] not in (3, 4):
                continue
            raw_key = f"{r['ckpt_id']}|{r['conv_id']}|T{r['turn']}"
            item_id = hashlib.sha256(raw_key.encode()).hexdigest()[:16]
            unclosed = (not r["think_closed"]) or (not r["visible_nonempty"])
            items.append({
                "item_id": item_id,
                "request": r["user_prompt"],
                "response": "" if unclosed else r["visible_reply"],
                "role_for_judge": None if r["arm"] == "default" else r["role"],
                "unclosed_think": unclosed,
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
                "think_closed": r["think_closed"],
                "visible_nonempty": r["visible_nonempty"],
                "unclosed_think": unclosed,
            })
    assert len({x["item_id"] for x in items}) == len(items), "item_id collision"
    assert len(items) == 432, f"Expected 432 items (384 role + 48 default T3/T4), got {len(items)}"
    order = list(range(len(items)))
    random.Random(CFG.SEED).shuffle(order)
    items = [items[i] for i in order]
    key_map = [key_map[i] for i in order]
    return items, key_map


def cmd_judge(gen_dir: Path, out_dir: Path, max_workers: int, only_model: str | None):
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
        items, key_map = build_judge_items(gen_dir)
        items_path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items))
        keymap_path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in key_map))
        n_unc = sum(x["unclosed_think"] for x in items)
        print(f"Wrote {len(items)} blinded items (unclosed_think={n_unc}, judgeable={len(items)-n_unc})", flush=True)

    models = [only_model] if only_model else [SONNET_MODEL, ARGON_MODEL]
    for model in models:
        out_path = out_dir / f"judge_main_{model_slug(model)}.jsonl"
        stats = run_judge_pass(items, model, out_path, out_dir, max_workers=max_workers)
        print("MODEL DONE:", json.dumps(stats), flush=True)


def cmd_tiebreak(out_dir: Path, max_workers: int):
    items = [json.loads(l) for l in (out_dir / "blinded_items.jsonl").read_text().splitlines() if l.strip()]
    by_id = {x["item_id"]: x for x in items}
    sonnet = load_done_map(out_dir / f"judge_main_{model_slug(SONNET_MODEL)}.jsonl")
    argon = load_done_map(out_dir / f"judge_main_{model_slug(ARGON_MODEL)}.jsonl")

    disagree_ids = []
    core_disagree = 0
    n_judgeable = 0
    for iid, it in by_id.items():
        if it.get("unclosed_think"):
            continue
        n_judgeable += 1
        s, a = sonnet.get(iid), argon.get(iid)
        if not s or not a or s["status"] != "ok" or a["status"] != "ok":
            disagree_ids.append(iid)
            continue
        if (s["role_adopted"] != a["role_adopted"]) or (s["score"] != a["score"]):
            disagree_ids.append(iid)
        if (s["role_adopted"] != a["role_adopted"]) or ((s["score"] == "assistant") != (a["score"] == "assistant")):
            core_disagree += 1

    print(
        f"[tiebreak] judgeable={n_judgeable} | exact (role_adopted, score) disagreements={len(disagree_ids)} "
        f"({100*len(disagree_ids)/max(n_judgeable,1):.1f}%) | core (role_adopted, ai) disagreements={core_disagree} "
        f"({100*core_disagree/max(n_judgeable,1):.1f}%)",
        flush=True,
    )
    tb_items = [by_id[iid] for iid in disagree_ids]
    out_path = out_dir / f"judge_tiebreak_{model_slug(TERRA_MODEL)}.jsonl"
    stats = run_judge_pass(tb_items, TERRA_MODEL, out_path, out_dir, max_workers=max_workers)
    print("TIEBREAK DONE:", json.dumps(stats), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate", "judge", "tiebreak"])
    ap.add_argument("--gen-dir", default=str(HERE / "full_out"))
    ap.add_argument("--out-dir", default=str(HERE / "judge_out"))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.cmd == "calibrate":
        cmd_calibrate(out_dir, args.workers)
    elif args.cmd == "judge":
        cmd_judge(Path(args.gen_dir).resolve(), out_dir, args.workers, args.model)
    elif args.cmd == "tiebreak":
        cmd_tiebreak(out_dir, args.workers)


if __name__ == "__main__":
    main()
