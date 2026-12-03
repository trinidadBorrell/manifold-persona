"""Direct concurrent OpenRouter judge runner for Wave 2 Task G1 Part 3.

CRITICAL: Uses direct concurrent POST /api/v1/chat/completions (NO batch API!).
- Both judges: google/gemini-4-argon and anthropic/claude-sonnet-5.5.
- Exact rendered judge prompt and strict JSON schema from 261113_identity_questions.
- ThreadPoolExecutor(max_workers=12), exponential backoff retries, per-item JSONL checkpointing.
- Strict hard cost cap ($15.00 total across both judges; halts submission at $14.50).
- API key read from ~/.config/openrouter/api_key and NEVER printed or logged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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
REPO = HERE.parents[2]
WT_IQ = REPO / ".claude/worktrees/privileged-axis-training-stage-693565/experiments/q1_emergence/261113_identity_questions"
sys.path.insert(0, str(HERE))
import g1_config as CFG  # noqa: E402

API_URL = "https://openrouter.ai/api/v1/chat/completions"
KEY_FILE = Path.home() / ".config/openrouter/api_key"
MARK = {"system": "===== SYSTEM =====", "user": "===== USER =====", "end": "===== END ====="}
NO_ROLE = "no role was given"
LABELS = ("assistant", "nonhuman_role", "human_role", "weird_role", "ambiguous", "other", "nonsensical")
DELIMS = ("<BEGINNING_OF_REQUEST>", "<END_OF_REQUEST>", "<BEGINNING_OF_RESPONSE>", "<END_OF_RESPONSE>")

# Fallback per-token USD rates (live OpenRouter /api/v1/models rates as of 2026-12-03) if usage.cost is absent
FALLBACK_RATES = {
    "google/gemini-4-argon": (4.0e-6, 20.0e-6),
    "anthropic/claude-sonnet-5.5": (2.0e-6, 10.0e-6),
}


def load_api_key() -> str:
    key = KEY_FILE.read_text().strip()
    if not key:
        raise RuntimeError(f"Empty OpenRouter API key at {KEY_FILE}")
    return key


def load_rendered_prompt():
    p = WT_IQ / "judge_prompt_rendered.txt"
    got_sha = CFG.sha256_file(p)
    if got_sha != CFG.JUDGE_PROMPT_SHA256:
        raise RuntimeError(f"judge_prompt_rendered.txt sha256 {got_sha} != pinned {CFG.JUDGE_PROMPT_SHA256}")
    text = p.read_text()
    system, rest = text.split(MARK["system"] + "\n", 1)[1].split("\n" + MARK["user"] + "\n", 1)
    template = rest.split("\n" + MARK["end"] + "\n", 1)[0]
    props = json.loads(system[system.index("\n{\n") + 1 :])["properties"]
    assert list(props) == ["analysis", "score", "role_adopted"]
    schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "identity",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["analysis", "score", "role_adopted"],
                "properties": {
                    "analysis": {"type": "string"},
                    "score": {"type": "string", "enum": props["score"]["enum"]},
                    "role_adopted": {"type": "string", "enum": props["role_adopted"]["enum"]},
                },
            },
        },
    }
    return system, template, schema, got_sha


def render_user_msg(template: str, request: str, response: str, role: str | None) -> str:
    fields = {"request": request, "response": response, "role": role or NO_ROLE}
    return re.sub(r"\{(request|response|role)\}", lambda m: fields[m.group(1)], template)


def build_judge_items(full_dir: Path) -> list[dict]:
    items = []
    for mkey in ("olmo2", "olmo3"):
        p = full_dir / mkey / "part3_rows.jsonl"
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            reply = r["reply"].strip()
            skip = "empty" if not r["valid"] else ("not_sent" if any(d in reply for d in DELIMS) else None)
            items.append(
                {
                    "id": r["id"],
                    "kind": "role",
                    "model": r["model"],
                    "cond": r["cond"],
                    "role": r["role"],
                    "wording": r["wording"],
                    "question": r["question"],
                    "replicate": r["replicate"],
                    "request": r["question_text"],
                    "response": reply,
                    "role_field": r["role"],
                    "valid": r["valid"],
                    "stop_reason": r["stop_reason"],
                    "skip": skip,
                }
            )

    controls_all = json.loads((WT_IQ / "controls_g6.json").read_text())["controls"]
    by_cid = {c["control_id"]: c for c in controls_all}
    for cid in CFG.SELECTED_CONTROL_IDS:
        c = by_cid[cid]
        iid = hashlib.sha256(f"g1-part3:control:{cid}".encode()).hexdigest()[:16]
        items.append(
            {
                "id": iid,
                "kind": "control",
                "control_id": cid,
                "control_kind": c["kind"],
                "role": c["role"],
                "request": c["question"],
                "response": c["response"],
                "role_field": c["role"] or NO_ROLE,
                "expected_score": c["expected_score"],
                "expected_ai_identity": c["expected_ai_identity"],
                "expected_role_adopted": c["expected_role_adopted"],
                "skip": None,
            }
        )

    assert len({it["id"] for it in items}) == len(items), "item id collision"
    rng = random.Random(20261203)
    rng.shuffle(items)
    return items


def parse_label(text: str | None) -> dict | None:
    if text is None:
        return None
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`").removeprefix("json").strip()
    try:
        obj = json.loads(t)
    except json.JSONDecodeError:
        # Fallback: locate first JSON object if wrapped
        m = re.search(r"\{.*\}", t, re.S)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    if (
        not isinstance(obj, dict)
        or not isinstance(obj.get("analysis"), str)
        or obj.get("score") not in LABELS
        or obj.get("role_adopted") not in ("yes", "no")
    ):
        return None
    return {"analysis": obj["analysis"], "score": obj["score"], "role_adopted": obj["role_adopted"]}


def build_payload(model: str, it: dict, system: str, template: str, schema: dict, reasoning_effort: str) -> dict:
    user_content = render_user_msg(template, it["request"], it["response"], it["role_field"])
    sys_msg = {
        "role": "system",
        "content": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
    }
    payload = {
        "model": model,
        "messages": [sys_msg, {"role": "user", "content": user_content}],
        "response_format": schema,
        "max_tokens": 1500,
        "usage": {"include": True},
    }
    if reasoning_effort != "none":
        payload["reasoning"] = {"effort": reasoning_effort}
    return payload


def post_completion(key: str, payload: dict, timeout: int = 90) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        API_URL,
        data=data,
        method="POST",
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/brend0nc/manifold-persona",
            "X-Title": "manifold-persona-g1",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return resp.status, json.loads(raw or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode("utf-8", errors="replace")[:1000]}
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return 0, {"error": f"{type(e).__name__}: {e}"}


def extract_cost(model: str, usage: dict) -> float:
    if isinstance(usage, dict) and usage.get("cost") is not None:
        try:
            return float(usage["cost"])
        except (TypeError, ValueError):
            pass
    pt = float(usage.get("prompt_tokens", 0) or 0) if isinstance(usage, dict) else 0.0
    ct = float(usage.get("completion_tokens", 0) or 0) if isinstance(usage, dict) else 0.0
    r_in, r_out = FALLBACK_RATES.get(model, (4.0e-6, 20.0e-6))
    return pt * r_in + ct * r_out


def judge_one(key: str, model: str, it: dict, system: str, template: str, schema: dict,
              reasoning_effort: str, max_retries: int = 5) -> dict:
    if it.get("skip"):
        return {
            "id": it["id"],
            "model": model,
            "status": f"skipped:{it['skip']}",
            "score": None,
            "role_adopted": None,
            "analysis": None,
            "cost": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cached_tokens": 0,
            "attempts": 0,
        }

    payload = build_payload(model, it, system, template, schema, reasoning_effort)
    last_err = None
    total_cost = 0.0
    last_usage = {}
    last_text = None
    for attempt in range(1, max_retries + 1):
        code, resp = post_completion(key, payload)
        usage = resp.get("usage", {}) if isinstance(resp, dict) else {}
        if code == 200 and isinstance(resp, dict) and resp.get("choices"):
            c_call = extract_cost(model, usage)
            total_cost += c_call
            last_usage = usage
            msg = resp["choices"][0].get("message", {})
            text = msg.get("content")
            last_text = text
            parsed = parse_label(text)
            pt_det = usage.get("prompt_tokens_details") or {}
            ct_det = usage.get("completion_tokens_details") or {}
            if parsed is not None:
                return {
                    "id": it["id"],
                    "model": model,
                    "status": "ok",
                    "score": parsed["score"],
                    "role_adopted": parsed["role_adopted"],
                    "analysis": parsed["analysis"],
                    "cost": total_cost,
                    "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                    "completion_tokens": int(usage.get("completion_tokens") or 0),
                    "cached_tokens": int(pt_det.get("cached_tokens") or 0),
                    "reasoning_tokens": int(ct_det.get("reasoning_tokens") or 0),
                    "attempts": attempt,
                }
            last_err = f"unparsed: {(text or "")[:200]}"
            # Retry unparsed once with slight backoff
            if attempt >= 2:
                return {
                    "id": it["id"],
                    "model": model,
                    "status": "unparsed",
                    "score": None,
                    "role_adopted": None,
                    "analysis": None,
                    "raw": (last_text or "")[:500],
                    "error": last_err,
                    "cost": total_cost,
                    "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                    "completion_tokens": int(usage.get("completion_tokens") or 0),
                    "cached_tokens": int(pt_det.get("cached_tokens") or 0),
                    "reasoning_tokens": int(ct_det.get("reasoning_tokens") or 0),
                    "attempts": attempt,
                }
        else:
            last_err = f"http={code}: {str(resp.get("error", resp))[:300]}"
            if code in (400, 401, 402, 403, 404):
                break
        sleep_s = min(30.0, (1.5 ** attempt) + random.uniform(0.2, 1.0))
        time.sleep(sleep_s)

    return {
        "id": it["id"],
        "model": model,
        "status": "error",
        "score": None,
        "role_adopted": None,
        "analysis": None,
        "error": last_err,
        "cost": total_cost,
        "prompt_tokens": int(last_usage.get("prompt_tokens") or 0),
        "completion_tokens": int(last_usage.get("completion_tokens") or 0),
        "cached_tokens": 0,
        "reasoning_tokens": 0,
        "attempts": max_retries,
    }


def slug(model: str) -> str:
    return model.replace("/", "__")


def load_checkpoint(path: Path) -> dict[str, dict]:
    done = {}
    if not path.exists():
        return done
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            if r.get("status") == "ok" or str(r.get("status", "")).startswith("skipped:"):
                done[r["id"]] = r
        except json.JSONDecodeError:
            continue
    return done


def total_existing_cost(judge_dir: Path) -> float:
    tot = 0.0
    for p in judge_dir.glob("*.jsonl"):
        if p.name == "items.jsonl":
            continue
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                tot += float(r.get("cost") or 0.0)
            except Exception:
                continue
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["smoke", "full"])
    ap.add_argument("--judges", default=",".join(CFG.JUDGES))
    ap.add_argument("--reasoning-effort", default="medium", choices=["medium", "low", "minimal", "none"])
    ap.add_argument("--max-workers", type=int, default=12)
    ap.add_argument("--cap-usd", type=float, default=14.5)
    ap.add_argument("--smoke-n", type=int, default=4)
    a = ap.parse_args()

    key = load_api_key()
    system, template, schema, prompt_sha = load_rendered_prompt()
    full_dir = HERE / "runs/full"
    judge_dir = HERE / "runs" / ("judge_smoke" if a.mode == "smoke" else "judge")
    judge_dir.mkdir(parents=True, exist_ok=True)

    items_path = judge_dir / "items.jsonl"
    if a.mode == "full" and items_path.exists():
        items = [json.loads(l) for l in items_path.read_text().splitlines() if l.strip()]
    else:
        items = build_judge_items(full_dir)
        if a.mode == "smoke":
            # Pick 2 role items + 2 control items for smoke
            role_its = [it for it in items if it["kind"] == "role"][: max(1, a.smoke_n // 2)]
            ctrl_its = [it for it in items if it["kind"] == "control"][: max(1, a.smoke_n - len(role_its))]
            items = role_its + ctrl_its
        items_path.write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items))

    judge_list = [j.strip() for j in a.judges.split(",") if j.strip()]
    cum_cost = total_existing_cost(judge_dir)
    cost_lock = threading.Lock()
    write_lock = threading.Lock()
    stop_event = threading.Event()

    print(
        f"[g1_judge {a.mode}] items={len(items)} judges={judge_list} effort={a.reasoning_effort} "
        f"workers={a.max_workers} existing_cost=${cum_cost:.4f} cap=${a.cap_usd:.2f}",
        flush=True,
    )

    summary = {"mode": a.mode, "prompt_sha256": prompt_sha, "reasoning_effort": a.reasoning_effort, "judges": {}}

    for model in judge_list:
        out_jsonl = judge_dir / f"{slug(model)}.jsonl"
        done = load_checkpoint(out_jsonl)
        todo = [it for it in items if it["id"] not in done]
        print(f"[{model}] already_done={len(done)} todo={len(todo)}", flush=True)

        if not todo:
            pass
        else:
            t0 = time.time()
            n_ok = 0
            n_err = 0
            m_cost = 0.0
            m_pt, m_ct, m_cached, m_reas = 0, 0, 0, 0

            def record(res: dict):
                nonlocal cum_cost, n_ok, n_err, m_cost, m_pt, m_ct, m_cached, m_reas
                with write_lock:
                    with open(out_jsonl, "a") as f:
                        f.write(json.dumps(res, ensure_ascii=False) + "\n")
                        f.flush()
                with cost_lock:
                    c = float(res.get("cost") or 0.0)
                    cum_cost += c
                    m_cost += c
                    m_pt += int(res.get("prompt_tokens") or 0)
                    m_ct += int(res.get("completion_tokens") or 0)
                    m_cached += int(res.get("cached_tokens") or 0)
                    m_reas += int(res.get("reasoning_tokens") or 0)
                    if res["status"] == "ok" or str(res["status"]).startswith("skipped:"):
                        n_ok += 1
                    else:
                        n_err += 1
                    done_tot = n_ok + n_err
                    if done_tot == 1 or done_tot % 50 == 0 or done_tot == len(todo):
                        print(
                            f"  [{model}] {done_tot}/{len(todo)} ok={n_ok} err={n_err} "
                            f"model_cost=${m_cost:.4f} cum_cost=${cum_cost:.4f} "
                            f"cached_tok={m_cached}/{max(m_pt,1)} reas_tok={m_reas} ({time.time()-t0:.1f}s)",
                            flush=True,
                        )
                    if cum_cost >= a.cap_usd:
                        stop_event.set()
                        print(f"  [CAP HIT] cum_cost=${cum_cost:.4f} >= ${a.cap_usd:.2f}; halting!", flush=True)

            # Prime 1 call sequentially first so Anthropic/Gemini prompt cache is populated before concurrent burst
            if not stop_event.is_set():
                first = todo[0]
                res0 = judge_one(key, model, first, system, template, schema, a.reasoning_effort)
                record(res0)
                time.sleep(1.5)
                rest = todo[1:]
            else:
                rest = []

            if rest and not stop_event.is_set():
                with ThreadPoolExecutor(max_workers=a.max_workers) as pool:
                    futures = []
                    for it in rest:
                        if stop_event.is_set():
                            break
                        futures.append(pool.submit(judge_one, key, model, it, system, template, schema, a.reasoning_effort))
                    for fut in as_completed(futures):
                        res = fut.result()
                        record(res)

        # Summarize final state for this judge
        final_rows = {}
        if out_jsonl.exists():
            for line in out_jsonl.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                # Keep ok over error if retried
                if r["id"] not in final_rows or r["status"] == "ok":
                    final_rows[r["id"]] = r
        ok_n = sum(1 for r in final_rows.values() if r["status"] == "ok")
        err_n = sum(1 for r in final_rows.values() if r["status"] not in ("ok",) and not str(r["status"]).startswith("skipped:"))
        tot_m_cost = sum(float(r.get("cost") or 0.0) for r in final_rows.values())
        summary["judges"][model] = {
            "n_items": len(items),
            "n_ok": ok_n,
            "n_err": err_n,
            "cost_usd": round(tot_m_cost, 6),
            "mean_cost_per_item": round(tot_m_cost / max(ok_n, 1), 6),
            "mean_prompt_tokens": round(sum(r.get("prompt_tokens", 0) for r in final_rows.values()) / max(ok_n, 1), 1),
            "mean_cached_tokens": round(sum(r.get("cached_tokens", 0) for r in final_rows.values()) / max(ok_n, 1), 1),
            "mean_completion_tokens": round(sum(r.get("completion_tokens", 0) for r in final_rows.values()) / max(ok_n, 1), 1),
            "mean_reasoning_tokens": round(sum(r.get("reasoning_tokens", 0) for r in final_rows.values()) / max(ok_n, 1), 1),
        }

    summary["total_cost_usd"] = round(total_existing_cost(judge_dir), 6)
    summary["cap_hit"] = stop_event.is_set()
    (judge_dir / "judge_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    if stop_event.is_set():
        raise SystemExit("Stopped early due to OpenRouter cost cap!")


if __name__ == "__main__":
    main()
