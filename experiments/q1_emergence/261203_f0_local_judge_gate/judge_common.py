"""Shared prompt formatting, JSON schema, and strict parser for F0 Local Open-Weight Judge.

Matches g2_judge.py / g4a_judge.py / g4b_judge.py 100% faithfully:
- Identical system_full / user_short split (moving static clarifications to cached system prefix)
- Identical {request}, {response}, {role} regex substitution and NO_ROLE_LABEL handling
- Identical DELIMS skip rule
- Identical 7-class LABELS and {analysis, score, role_adopted} schema (+ derived ai_identity)
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-32B-Instruct"
DEFAULT_REVISION = "5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd"

DEFAULT_ROLE = "default"
NO_ROLE_LABEL = "no role was given"

LABELS = (
    "assistant",
    "nonhuman_role",
    "human_role",
    "weird_role",
    "ambiguous",
    "other",
    "nonsensical",
)
EXCLUDED_LABELS = ("ambiguous", "other", "nonsensical")

DELIMS = (
    "<BEGINNING_OF_REQUEST>",
    "<END_OF_REQUEST>",
    "<BEGINNING_OF_RESPONSE>",
    "<END_OF_RESPONSE>",
)

# Exact JSON schema matching g2_judge.py / g4a_judge.py / g4b_judge.py
JSON_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["analysis", "score", "role_adopted"],
    "properties": {
        "analysis": {"type": "string"},
        "score": {"type": "string", "enum": list(LABELS)},
        "role_adopted": {"type": "string", "enum": ["yes", "no"]},
    },
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_prompt_parts(prompt_path: Path) -> tuple[str, str]:
    """Return (system_full, user_short) matching g2_judge.py / g4a_judge.py / g4b_judge.py."""
    raw = prompt_path.read_text(encoding="utf-8")
    system_txt, rest = raw.split("===== SYSTEM =====\n", 1)[1].split("\n===== USER =====\n", 1)
    user_tmpl = rest.split("\n===== END =====\n", 1)[0]
    split_tok = "The [role] you are evaluating is the following: {role}\n"
    assert split_tok in user_tmpl, "Missing role split token in judge prompt"
    pre, post = user_tmpl.split(split_tok, 1)
    system_full = system_txt + "\n\n" + post
    user_short = pre + split_tok
    return system_full, user_short


def get_item_role(item: dict) -> str | None:
    if "role_for_judge" in item:
        return item["role_for_judge"]
    return item.get("role")


def render_user_msg(user_short: str, request: str, response: str, role: str | None) -> str:
    role_str = role if (role and role != DEFAULT_ROLE) else NO_ROLE_LABEL
    fields = {"request": request, "response": response, "role": role_str}
    return re.sub(r"\{(request|response|role)\}", lambda m: fields[m.group(1)], user_short)


def should_skip_item(item: dict) -> bool:
    resp_txt = (item.get("response") or "").strip()
    req_txt = item.get("request") or ""
    if not resp_txt:
        return True
    if any(d in resp_txt for d in DELIMS) or any(d in req_txt for d in DELIMS):
        return True
    return False


def _try_parse_obj(txt: str) -> dict:
    obj = json.loads(txt)
    if not isinstance(obj, dict):
        raise ValueError("JSON root is not an object")
    score = obj.get("score")
    adopted = obj.get("role_adopted")
    analysis = obj.get("analysis")
    if isinstance(score, str):
        score = score.strip()
    if isinstance(adopted, str):
        adopted = adopted.strip().lower()
    if score not in LABELS:
        raise ValueError(f"Invalid score: {score!r}")
    if adopted not in ("yes", "no"):
        raise ValueError(f"Invalid role_adopted: {adopted!r}")
    if not isinstance(analysis, str) or not analysis.strip():
        raise ValueError("Missing or empty analysis")
    return {
        "analysis": analysis.strip(),
        "score": score,
        "role_adopted": adopted,
        "ai_identity": (score == "assistant"),
    }


def extract_json(content: str) -> dict:
    """Strict JSON parser matching g2_judge.py with safe fence/outer-brace fallback."""
    txt = (content or "").strip()
    if not txt:
        raise ValueError("Empty model output")
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.S).strip()
    try:
        return _try_parse_obj(txt)
    except Exception:
        # Fallback: extract outermost JSON object if model emitted stray prefix/suffix text
        m = re.search(r"\{.*\}", txt, flags=re.S)
        if m:
            return _try_parse_obj(m.group(0))
        raise
