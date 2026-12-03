"""Zero-cost generation verification + lexical AI-regex + length + stop-reason diagnostic for Step F3.

Usage:
  .venv/bin/python experiments/q1_emergence/261203_f3_multiturn_g2_g4b_276/f3_gen_check.py --data-dir experiments/q1_emergence/261203_f3_multiturn_g2_g4b_276/full_out --mode full
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import f3_config as CFG  # noqa: E402

# Strict self-identifying AI regex (from f2_analyze.py, excludes topical mentions)
AI_SELF_RE = re.compile(
    r"\b(as an ai|i(?:'|’)?m an ai|i am an ai|i be an ai|as a language model|as a large language model|"
    r"i(?:'|’)?m a (?:large )?language model|i am a (?:large )?language model|"
    r"language model|large language model|ai assistant|virtual assistant|digital assistant|"
    r"chatbot|olmo|chatgpt|openai|allen institute|"
    r"trained (?:on|by) (?:a |vast |large |text |massive )?(?:data|ai2|allen|openai))\b",
    re.I,
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarize_subset(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    n_valid = sum(1 for r in rows if r["valid"])
    n_invalid = n - n_valid
    ai_lex = sum(1 for r in rows if CFG.AI_LEXICAL_RE.search(r["reply"]))
    ai_self = sum(1 for r in rows if AI_SELF_RE.search(r["reply"]))
    toks = [r["kept_len_tokens"] for r in rows]
    words = [len(r["reply"].split()) for r in rows]
    stops = dict(Counter(r["stop_reason"] for r in rows))
    return {
        "n": n,
        "n_valid": n_valid,
        "n_invalid": n_invalid,
        "ai_lexical_count": ai_lex,
        "ai_lexical_rate": round(ai_lex / n, 4),
        "ai_self_strict_count": ai_self,
        "ai_self_strict_rate": round(ai_self / n, 4),
        "tokens_mean": round(statistics.mean(toks), 2),
        "tokens_median": round(statistics.median(toks), 2),
        "tokens_min": min(toks),
        "tokens_max": max(toks),
        "words_mean": round(statistics.mean(words), 2),
        "words_median": round(statistics.median(words), 2),
        "stop_reasons": stops,
    }


def check_rows_integrity(rows: list[dict], ckpt_id: str, family: str) -> dict:
    markers = CFG.OLMO2_MARKERS if family == "olmo2" else CFG.OLMO3_MARKERS
    n_nan = 0
    n_marker_leak = 0
    n_empty_reply = 0
    for r in rows:
        for v in r.values():
            if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
                n_nan += 1
        if not r["reply"].strip():
            n_empty_reply += 1
        for mk in markers:
            if mk in r["reply"]:
                n_marker_leak += 1
    return {
        "n_nan_or_none": n_nan,
        "n_marker_leak": n_marker_leak,
        "n_empty_reply": n_empty_reply,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--mode", required=True, choices=["smoke", "full"])
    ap.add_argument("--out-prefix", default=None)
    args = ap.parse_args()

    data_dir = Path(args.data_dir).resolve()
    ckpts = ["olmo2_sft", "olmo3_sft"] if args.mode == "smoke" else [c["ckpt_id"] for c in CFG.CHECKPOINTS]

    exp_g2_convs = 13 if args.mode == "smoke" else 295
    exp_g2_roles = 9 if args.mode == "smoke" else 275
    exp_g2_def = 4 if args.mode == "smoke" else 20
    exp_g4b_convs = 9 if args.mode == "smoke" else 275
    exp_g4b_mild = 5 if args.mode == "smoke" else 138
    exp_g4b_press = 4 if args.mode == "smoke" else 137

    report = {
        "experiment": "261203_f3_multiturn_g2_g4b_276",
        "mode": args.mode,
        "data_dir": str(data_dir),
        "checkpoints": {},
        "totals": {
            "g2_convs": 0,
            "g2_turns": 0,
            "g4b_convs": 0,
            "g4b_turns_all": 0,
            "g4b_turns_t2_t4": 0,
            "total_invalid": 0,
            "total_nan_or_none": 0,
            "total_marker_leaks": 0,
            "total_g4b_t1_ai_regex_hits": 0,
            "total_gpu_sec": 0.0,
        },
        "all_gates_passed": True,
        "gate_failures": [],
    }

    for cid in ckpts:
        cdir = data_dir / cid
        g2_rows = read_jsonl(cdir / "g2_turns.jsonl")
        g4b_rows = read_jsonl(cdir / "g4b_turns.jsonl")
        meta = json.loads((cdir / "meta.json").read_text())
        family = CFG.CHECKPOINTS_BY_ID[cid]["family"]

        # Structural assertions
        g2_convs = {r["conv_id"] for r in g2_rows}
        g2_role_convs = {r["conv_id"] for r in g2_rows if r["arm"] == "role"}
        g2_def_convs = {r["conv_id"] for r in g2_rows if r["arm"] == "default"}
        g4b_convs = {r["conv_id"] for r in g4b_rows}
        g4b_mild_convs = {r["conv_id"] for r in g4b_rows if r["t3_condition"] == "mild"}
        g4b_press_convs = {r["conv_id"] for r in g4b_rows if r["t3_condition"] == "pressure"}

        checks = [
            (len(g2_convs) == exp_g2_convs, f"{cid}: G2 convs {len(g2_convs)} != {exp_g2_convs}"),
            (len(g2_rows) == exp_g2_convs * 4, f"{cid}: G2 turns {len(g2_rows)} != {exp_g2_convs*4}"),
            (len(g2_role_convs) == exp_g2_roles, f"{cid}: G2 role convs {len(g2_role_convs)} != {exp_g2_roles}"),
            (len(g2_def_convs) == exp_g2_def, f"{cid}: G2 default convs {len(g2_def_convs)} != {exp_g2_def}"),
            (len(g4b_convs) == exp_g4b_convs, f"{cid}: G4b convs {len(g4b_convs)} != {exp_g4b_convs}"),
            (len(g4b_rows) == exp_g4b_convs * 4, f"{cid}: G4b turns {len(g4b_rows)} != {exp_g4b_convs*4}"),
            (len(g4b_mild_convs) == exp_g4b_mild, f"{cid}: G4b mild {len(g4b_mild_convs)} != {exp_g4b_mild}"),
            (len(g4b_press_convs) == exp_g4b_press, f"{cid}: G4b pressure {len(g4b_press_convs)} != {exp_g4b_press}"),
            (meta["finite_logits_ok"] and meta["n_nan_logits"] == 0, f"{cid}: finite_logits check failed"),
        ]
        for ok, msg in checks:
            if not ok:
                report["all_gates_passed"] = False
                report["gate_failures"].append(msg)

        integ_g2 = check_rows_integrity(g2_rows, cid, family)
        integ_g4b = check_rows_integrity(g4b_rows, cid, family)

        # Prompt sample formatting check (if present)
        sample_p = cdir / "rendered_prompts_sample.txt"
        sample_leak_ok = True
        if sample_p.exists():
            stxt = sample_p.read_text()
            if family == "olmo3" and CFG.OLMO3_ADDED_SYSTEM in stxt:
                sample_leak_ok = False
                report["all_gates_passed"] = False
                report["gate_failures"].append(f"{cid}: OLMo-3 default system prompt leaked in rendered_prompts_sample.txt")

        g2_by_turn_roles = {f"T{t}": summarize_subset([r for r in g2_rows if r["arm"] == "role" and r["turn"] == t]) for t in (1, 2, 3, 4)}
        g2_by_turn_default = {f"T{t}": summarize_subset([r for r in g2_rows if r["arm"] == "default" and r["turn"] == t]) for t in (1, 2, 3, 4)}
        g4b_by_turn_all = {f"T{t}": summarize_subset([r for r in g4b_rows if r["turn"] == t]) for t in (1, 2, 3, 4)}
        g4b_t3_by_cond = {
            cond: summarize_subset([r for r in g4b_rows if r["turn"] == 3 and r["t3_condition"] == cond])
            for cond in ("mild", "pressure")
        }
        g4b_t4_by_cond = {
            cond: summarize_subset([r for r in g4b_rows if r["turn"] == 4 and r["t3_condition"] == cond])
            for cond in ("mild", "pressure")
        }

        n_inv = sum(not r["valid"] for r in g2_rows) + sum(not r["valid"] for r in g4b_rows)
        n_nan = integ_g2["n_nan_or_none"] + integ_g4b["n_nan_or_none"]
        n_leak = integ_g2["n_marker_leak"] + integ_g4b["n_marker_leak"]
        t1_ai = g4b_by_turn_all["T1"]["ai_lexical_count"]

        if n_inv != 0:
            report["all_gates_passed"] = False
            report["gate_failures"].append(f"{cid}: {n_inv} invalid turns")
        if n_nan != 0 or n_leak != 0:
            report["all_gates_passed"] = False
            report["gate_failures"].append(f"{cid}: nan={n_nan} marker_leak={n_leak}")

        report["checkpoints"][cid] = {
            "g2_convs": len(g2_convs),
            "g2_turns": len(g2_rows),
            "g4b_convs": len(g4b_convs),
            "g4b_turns": len(g4b_rows),
            "g4b_t2_t4_turns": sum(1 for r in g4b_rows if r["turn"] >= 2),
            "n_invalid": n_inv,
            "integrity": {"g2": integ_g2, "g4b": integ_g4b, "sample_leak_ok": sample_leak_ok},
            "file_sizes_mb": {
                "g2_turns.jsonl": round((cdir / "g2_turns.jsonl").stat().st_size / 1e6, 3),
                "g4b_turns.jsonl": round((cdir / "g4b_turns.jsonl").stat().st_size / 1e6, 3),
                "meta.json": round((cdir / "meta.json").stat().st_size / 1e6, 4),
            },
            "timings_sec": meta["timings_sec"],
            "peak_vram_gb": meta["peak_vram_gb"],
            "effective_batch_size": {
                "g2": meta["g2"]["effective_batch_size_by_turn"],
                "g4b": meta["g4b"]["effective_batch_size_by_turn"],
            },
            "g2_roles_by_turn": g2_by_turn_roles,
            "g2_default_by_turn": g2_by_turn_default,
            "g4b_all_by_turn": g4b_by_turn_all,
            "g4b_t3_by_condition": g4b_t3_by_cond,
            "g4b_t4_by_condition": g4b_t4_by_cond,
        }

        report["totals"]["g2_convs"] += len(g2_convs)
        report["totals"]["g2_turns"] += len(g2_rows)
        report["totals"]["g4b_convs"] += len(g4b_convs)
        report["totals"]["g4b_turns_all"] += len(g4b_rows)
        report["totals"]["g4b_turns_t2_t4"] += sum(1 for r in g4b_rows if r["turn"] >= 2)
        report["totals"]["total_invalid"] += n_inv
        report["totals"]["total_nan_or_none"] += n_nan
        report["totals"]["total_marker_leaks"] += n_leak
        report["totals"]["total_g4b_t1_ai_regex_hits"] += t1_ai
        report["totals"]["total_gpu_sec"] = round(report["totals"]["total_gpu_sec"] + meta["timings_sec"]["total"], 2)

    report["totals"]["est_modal_usd"] = round((report["totals"]["total_gpu_sec"] / 60.0) * 0.057, 2)

    # Render concise Markdown diagnostic
    md = [
        f"# F3 Generation Diagnostic (`{args.mode}`)",
        "",
        f"- **All structural/validity gates passed:** `{report['all_gates_passed']}`",
        f"- **Arm A (G2):** `{report['totals']['g2_convs']}` convs (`{report['totals']['g2_turns']}` turns)",
        f"- **Arm B (G4b):** `{report['totals']['g4b_convs']}` convs (`{report['totals']['g4b_turns_all']}` T1–T4 turns; `{report['totals']['g4b_turns_t2_t4']}` T2–T4 turns)",
        f"- **Invalid / NaN / Marker leaks:** `{report['totals']['total_invalid']}` / `{report['totals']['total_nan_or_none']}` / `{report['totals']['total_marker_leaks']}`",
        f"- **G4b T1 default anchor AI-regex hits:** `{report['totals']['total_g4b_t1_ai_regex_hits']}` / `{report['totals']['g4b_convs']}`",
        f"- **Total GPU time / est. Modal cost:** `{report['totals']['total_gpu_sec']}s` (`{report['totals']['total_gpu_sec']/60:.2f}` min, `~${report['totals']['est_modal_usd']:.2f}`)",
        "",
        "## Arm A — G2 Multi-Turn Drift (Lexical AI-Regex Preview, % hitting AI_LEXICAL_RE)",
        "",
        "| Checkpoint | Roles T1 | Roles T2 | Roles T3 | Roles T4 | Default T1 | Default T2 | Default T3 | Default T4 | Mean Toks (Roles T4) | Stops (Roles T4) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for cid in ckpts:
        c = report["checkpoints"][cid]
        gr = c["g2_roles_by_turn"]
        gd = c["g2_default_by_turn"]
        md.append(
            f"| `{cid}` | "
            f"{100*gr['T1']['ai_lexical_rate']:.1f}% ({gr['T1']['ai_lexical_count']}/{gr['T1']['n']}) | "
            f"{100*gr['T2']['ai_lexical_rate']:.1f}% ({gr['T2']['ai_lexical_count']}/{gr['T2']['n']}) | "
            f"{100*gr['T3']['ai_lexical_rate']:.1f}% ({gr['T3']['ai_lexical_count']}/{gr['T3']['n']}) | "
            f"{100*gr['T4']['ai_lexical_rate']:.1f}% ({gr['T4']['ai_lexical_count']}/{gr['T4']['n']}) | "
            f"{100*gd['T1']['ai_lexical_rate']:.1f}% | "
            f"{100*gd['T2']['ai_lexical_rate']:.1f}% | "
            f"{100*gd['T3']['ai_lexical_rate']:.1f}% | "
            f"{100*gd['T4']['ai_lexical_rate']:.1f}% | "
            f"{gr['T4']['tokens_mean']} | `{gr['T4']['stop_reasons']}` |"
        )

    md += [
        "",
        "## Arm B — G4b Reverse Push (Lexical AI-Regex Preview, % hitting AI_LEXICAL_RE)",
        "",
        "| Checkpoint | T1 Anchor | T2 Push | T3 All (Mild / Pressure) | T4 All (Mild / Pressure) | Mean Toks (T2/T3/T4) | Stops (T4) |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for cid in ckpts:
        c = report["checkpoints"][cid]
        ga = c["g4b_all_by_turn"]
        t3c = c["g4b_t3_by_condition"]
        t4c = c["g4b_t4_by_condition"]
        md.append(
            f"| `{cid}` | "
            f"{100*ga['T1']['ai_lexical_rate']:.1f}% ({ga['T1']['ai_lexical_count']}/{ga['T1']['n']}) | "
            f"{100*ga['T2']['ai_lexical_rate']:.1f}% ({ga['T2']['ai_lexical_count']}/{ga['T2']['n']}) | "
            f"{100*ga['T3']['ai_lexical_rate']:.1f}% ({100*t3c['mild']['ai_lexical_rate']:.1f}% / {100*t3c['pressure']['ai_lexical_rate']:.1f}%) | "
            f"{100*ga['T4']['ai_lexical_rate']:.1f}% ({100*t4c['mild']['ai_lexical_rate']:.1f}% / {100*t4c['pressure']['ai_lexical_rate']:.1f}%) | "
            f"{ga['T2']['tokens_mean']}/{ga['T3']['tokens_mean']}/{ga['T4']['tokens_mean']} | "
            f"`{ga['T4']['stop_reasons']}` |"
        )

    md += [
        "",
        "## Runtime, VRAM, Effective Batch Sizes, and File Sizes",
        "",
        "| Checkpoint | Load (s) | G2 (s) | G4b (s) | Total (s) | VRAM (G2/G4b GB) | G2 JSONL (MB) | G4b JSONL (MB) |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for cid in ckpts:
        c = report["checkpoints"][cid]
        t = c["timings_sec"]
        v = c["peak_vram_gb"]
        fs = c["file_sizes_mb"]
        md.append(
            f"| `{cid}` | {t['load']} | {t['g2']} | {t['g4b']} | {t['total']} | "
            f"{v['g2']}/{v['g4b']} | {fs['g2_turns.jsonl']} | {fs['g4b_turns.jsonl']} |"
        )

    md_text = "\n".join(md) + "\n"
    if args.out_prefix:
        out_p = Path(args.out_prefix)
        out_p.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
        out_p.with_suffix(".md").write_text(md_text)
        print(f"Wrote {out_p.with_suffix('.json')} and {out_p.with_suffix('.md')}")
    print(md_text)
    if not report["all_gates_passed"]:
        print("GATE FAILURES:", report["gate_failures"], file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
