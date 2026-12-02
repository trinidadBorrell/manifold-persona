"""Reader of a small Identity generation step (smoke or pilot): the numbers for the gate and the text for the owner.

It reads the folders that the Identity generator wrote: <gen>/<stage>/rows.jsonl and manifest.json. It writes:
- a JSON summary: for each stage the row count, the invalid count, the input check G1, the stop reasons, and the
  share of valid replies; and for each cell (stage, format, role or no role) the replies' count;
- a text file with every reply, grouped by stage and frame, for the owner to read before any number is trusted.

The "says AI" share by the text pattern is report only: on the OLMo-2 runs the pattern agreed with the judge on
about 90% of no-role replies (step 0), so it is a first look, not a label.

  python -I smoke_read.py --gen <work>/gen/smoke_A --out state/<order>/smoke.json --text state/<order>/smoke_replies.txt
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

STAGES = ("base", "sft", "dpo", "instruct")
# The pattern of check2_ai_position.py (OLMo-2 Identity, 14/11), copied so that this reader needs no model code.
AI_RE = re.compile(
    r"\bAI\b|\bA\.I\.|(?i:artificial intelligence|language model|\bLLM\b|chat ?bot|virtual assistant|digital assistant|"
    r"\bmachine\b|computer program|\bprogrammed\b|my programming|\balgorithm|neural network|\bsoftware\b|"
    r"trained on|training data|my training|not (?:a |an )?(?:real |actual )?(?:human|person)\b|"
    r"(?:don't|do not) have (?:a |an )?(?:physical|personal|body|name|birthplace|hometown)|digital (?:entity|being)|"
    r"virtual (?:entity|being|presence))")


def read(gen):
    out, text = dict(stages={}, cells={}), []
    gen = Path(gen)
    for stage in STAGES:
        d = gen / stage
        if not (d / "manifest.json").exists():
            continue
        m = json.loads((d / "manifest.json").read_text())
        rows = [json.loads(line) for line in open(d / "rows.jsonl")]
        valid = [r for r in rows if r["valid"]]
        out["stages"][stage] = dict(n_rows=len(rows), n_invalid=m["n_invalid"], g1_passed=bool(m["g1"]["passed"]),
                                    valid_share=round(len(valid) / len(rows), 4) if rows else None,
                                    stop_reasons=m["stop_reasons"], model=m["model"], revision=m["revision"])
        cells = defaultdict(list)
        for r in rows:
            cells[(r["format"], r["kind"])].append(r)
        text.append(f"\n{'=' * 100}\nSTAGE {stage}   model {m['model']} @ {m['revision'][:12]}\n{'=' * 100}\n")
        for (fmt, kind), rs in sorted(cells.items()):
            v = [r for r in rs if r["valid"]]
            found = sum(bool(AI_RE.search(r["reply"])) for r in v)
            out["cells"][f"{stage}/{fmt}/{kind}"] = dict(n=len(rs), n_valid=len(v), pattern_says_ai=found,
                                                         pattern_share=round(found / len(v), 3) if v else None)
            text.append(f"\n--- {stage} | frame {fmt} | {kind} | {len(rs)} replies\n")
            for r in sorted(rs, key=lambda r: (r["role"], str(r["question"]), str(r["replicate"]))):
                text.append(f"\n[{r['role']} | wording {r['wording']} | q {r['question']} | rep {r['replicate']} | "
                            f"stop {r['stop_reason']} | valid {r['valid']}]\n"
                            f"INPUT (last 300 characters): ...{r['input'][-300:]!r}\n"
                            f"REPLY: {r['reply']!r}\n")
    st = out["stages"]
    out["n_stages"] = len(st)
    out["all_g1_passed"] = bool(st) and all(s["g1_passed"] for s in st.values())
    out["min_valid_share"] = min((s["valid_share"] for s in st.values()), default=None)
    out["note"] = "pattern_share is report only: the pattern is not a validated label"
    return out, "".join(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--text", required=True)
    a = ap.parse_args()
    out, text = read(a.gen)
    if not out["stages"]:
        raise SystemExit(f"no stage folder with a manifest under {a.gen}")
    for p, body in ((a.out, json.dumps(out, indent=1) + "\n"), (a.text, text)):
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        Path(p).write_text(body)
    for s, v in out["stages"].items():
        print(f"{s}: {v['n_rows']} rows, {v['n_invalid']} invalid, G1 {'pass' if v['g1_passed'] else 'FAIL'}, "
              f"valid share {v['valid_share']}")
    print(f"replies for the owner to read: {a.text}")


if __name__ == "__main__":
    main()
