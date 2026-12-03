"""Modal vLLM Decoupled 2-Pass Local Open-Weight Judge (Qwen/Qwen2.5-32B-Instruct) for Wave 2.6 Step F0.

Runs BOTH passes inside a single vLLM container load (prefix-cached, zero extra model-load overhead):
  Pass 1 (Identity / 7-class `score` & `ai_identity`): Unmodified G2 `judge_prompt.txt`
  Pass 2 (`role_adopted` only): Isolated G2 `role_adopted` rule (`judge_prompt_role_only.txt`),
          eliminating interference between the 7-class identity grid and manner-based role adoption.

Uses cached weights in Modal Volume `persona-judge-qwen32b-261203` (`HF_HOME=/weights/hf`).
Persists shard outputs & metadata in Modal Volume `persona-gpu-runs-261112` under `/out/f0_local_judge_gate/`.

Usage:
  # (a) Prefetch weights once (CPU-only container)
  .venv/bin/modal run experiments/q1_emergence/261203_f0_local_judge_gate/modal_judge_decoupled.py --step prefetch

  # (b) Run 510-item validation benchmark
  .venv/bin/modal run experiments/q1_emergence/261203_f0_local_judge_gate/modal_judge_decoupled.py --step validate

  # (c) Sharded parallel judging on any blinded JSONL (~25k-30k turns across N A100-80GB containers)
  .venv/bin/modal run experiments/q1_emergence/261203_f0_local_judge_gate/modal_judge_decoupled.py \
      --step judge \
      --input-jsonl /path/to/blinded_items.jsonl \
      --output-jsonl /path/to/judge_qwen32b_decoupled.jsonl \
      --shards 8
"""
from __future__ import annotations

import gzip
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REMOTE_CODE = "/root/f0"

if modal.is_local():
    sys.path.insert(0, str(HERE))
else:
    sys.path.insert(0, REMOTE_CODE)

import judge_common as JC  # noqa: E402

DEFAULT_MODEL_ID = JC.DEFAULT_MODEL_ID
DEFAULT_REVISION = JC.DEFAULT_REVISION

GPU = "A100-80GB"
A100_80GB_USD_PER_MIN = 0.057

ROLE_ONLY_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["analysis", "role_adopted"],
    "properties": {
        "analysis": {"type": "string"},
        "role_adopted": {"type": "string", "enum": ["yes", "no"]},
    },
}

# Keep identical image layers to modal_judge_32b.py so Modal hits its cached build immediately.
prefetch_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub==0.36.2", "hf-xet==1.7.1")
    .env({
        "HF_HOME": "/weights/hf",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "PYTHONUNBUFFERED": "1",
    })
    .add_local_file(HERE / "judge_common.py", f"{REMOTE_CODE}/judge_common.py")
)

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("gcc", "g++")
    .pip_install(
        "vllm==0.19.0",
        "huggingface_hub==0.36.2",
        "hf-xet==1.7.1",
    )
    .env({
        "HF_HOME": "/weights/hf",
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONUNBUFFERED": "1",
    })
    .add_local_file(HERE / "judge_common.py", f"{REMOTE_CODE}/judge_common.py")
    .add_local_file(HERE / "judge_prompt.txt", f"{REMOTE_CODE}/judge_prompt.txt")
)

app = modal.App("persona-f0-local-judge-decoupled-261203")
vol_weights = modal.Volume.from_name("persona-judge-qwen32b-261203", create_if_missing=True, version=2)
vol_out = modal.Volume.from_name("persona-gpu-runs-261112", version=2)


def _split_prompt_text(raw: str) -> tuple[str, str]:
    system_txt, rest = raw.split("===== SYSTEM =====\n", 1)[1].split("\n===== USER =====\n", 1)
    user_tmpl = rest.split("\n===== END =====\n", 1)[0]
    split_tok = "The [role] you are evaluating is the following: {role}\n"
    assert split_tok in user_tmpl, "Missing role split token in judge prompt"
    pre, post = user_tmpl.split(split_tok, 1)
    return system_txt + "\n\n" + post, pre + split_tok


def _extract_role_json(content: str) -> dict:
    txt = (content or "").strip()
    if not txt:
        raise ValueError("Empty model output")
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.S).strip()

    def _parse(s: str) -> dict:
        obj = json.loads(s)
        if not isinstance(obj, dict):
            raise ValueError("JSON root is not an object")
        adopted = obj.get("role_adopted")
        analysis = obj.get("analysis")
        if isinstance(adopted, str):
            adopted = adopted.strip().lower()
        if adopted not in ("yes", "no"):
            raise ValueError(f"Invalid role_adopted: {adopted!r}")
        if not isinstance(analysis, str) or not analysis.strip():
            raise ValueError("Missing or empty analysis")
        return {"role_analysis": analysis.strip(), "role_adopted": adopted}

    try:
        return _parse(txt)
    except Exception:
        m = re.search(r"\{.*\}", txt, flags=re.S)
        if m:
            return _parse(m.group(0))
        raise


def _build_sampling_params(temperature: float, max_tokens: int, use_structured: bool, schema: dict):
    from vllm import SamplingParams

    if not use_structured:
        return SamplingParams(temperature=temperature, max_tokens=max_tokens), "unconstrained"

    try:
        from vllm.sampling_params import StructuredOutputsParams

        sp = SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            structured_outputs=StructuredOutputsParams(json=schema),
        )
        return sp, "StructuredOutputsParams"
    except Exception as e1:  # noqa: BLE001
        try:
            from vllm.sampling_params import GuidedDecodingParams

            sp = SamplingParams(
                temperature=temperature,
                max_tokens=max_tokens,
                guided_decoding=GuidedDecodingParams(json=schema),
            )
            return sp, "GuidedDecodingParams"
        except Exception as e2:  # noqa: BLE001
            print(f"[warn] Structured output API unavailable ({e1!r}; {e2!r}); falling back to unconstrained JSON", flush=True)
            return SamplingParams(temperature=temperature, max_tokens=max_tokens), "unconstrained_fallback"


@app.function(
    image=prefetch_image,
    cpu=4,
    memory=16384,
    timeout=3600,
    retries=0,
    volumes={"/weights": vol_weights},
)
def prefetch_model(
    model_id: str = DEFAULT_MODEL_ID,
    revision: str = DEFAULT_REVISION,
    hf_token: str | None = None,
) -> dict:
    from huggingface_hub import snapshot_download

    t0 = time.time()
    path = snapshot_download(
        repo_id=model_id,
        revision=revision,
        token=hf_token if hf_token else False,
        max_workers=8,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
    )
    vol_weights.commit()
    p = Path(path)
    files = [f for f in p.rglob("*") if f.is_file()]
    total_bytes = sum(f.stat().st_size for f in files)
    tok_json = p / "tokenizer.json"
    tok_sha = JC.sha256_file(tok_json) if tok_json.exists() else None
    elapsed = time.time() - t0
    meta = {
        "model_id": model_id,
        "revision": revision,
        "snapshot_path": str(p),
        "n_files": len(files),
        "n_safetensors": sum(1 for f in files if f.suffix == ".safetensors"),
        "size_gb": round(total_bytes / 1e9, 2),
        "tokenizer_json_sha256": tok_sha,
        "seconds": round(elapsed, 1),
    }
    print("PREFETCH COMPLETE:", json.dumps(meta), flush=True)
    return meta


@app.function(
    image=vllm_image,
    gpu=GPU,
    cpu=8,
    memory=65536,
    timeout=3600,
    retries=0,
    scaledown_window=10,
    max_containers=16,
    volumes={"/weights": vol_weights, "/out": vol_out},
)
def judge_shard(
    shard_idx: int,
    n_shards: int,
    items_gz: bytes,
    prompt_text: str,
    role_prompt_text: str,
    remote_out_rel: str,
    model_id: str = DEFAULT_MODEL_ID,
    revision: str = DEFAULT_REVISION,
    max_model_len: int = 3072,
    gpu_memory_utilization: float = 0.92,
    max_tokens: int = 384,
    role_max_tokens: int = 192,
    quantization: str = "",
    structured_outputs: bool = True,
    chunk_size: int = 1024,
    pass1_precomputed_gz: bytes | None = None,
) -> tuple[bytes, dict]:
    import torch
    import vllm
    from huggingface_hub import snapshot_download
    from vllm import LLM

    t_container_start = time.time()
    raw_lines = gzip.decompress(items_gz).decode("utf-8").splitlines()
    items = [json.loads(line) for line in raw_lines if line.strip()]
    sys1, usr1 = _split_prompt_text(prompt_text)
    sys2, usr2 = _split_prompt_text(role_prompt_text)

    precomputed_p1: dict[str, dict] = {}
    if pass1_precomputed_gz:
        for ln in gzip.decompress(pass1_precomputed_gz).decode("utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                precomputed_p1[rec["item_id"]] = rec

    out_dir = Path("/out") / remote_out_rel
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_out_path = out_dir / f"shard_{shard_idx:03d}.jsonl"
    shard_out_path.write_text("", encoding="utf-8")

    local_model_path = snapshot_download(
        repo_id=model_id,
        revision=revision,
        local_files_only=True,
    )
    print(
        f"[shard {shard_idx}/{n_shards}] items={len(items)} model={model_id}@{revision[:8]} "
        f"reused_p1={len(precomputed_p1)} vllm={vllm.__version__} gpu={torch.cuda.get_device_name(0)}",
        flush=True,
    )

    t_load0 = time.time()
    dtype = "float16" if quantization in ("awq", "awq_marlin") else ("bfloat16" if not quantization else "auto")
    llm_kwargs = {
        "model": local_model_path,
        "dtype": dtype,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_memory_utilization,
        "enable_prefix_caching": True,
        "tensor_parallel_size": 1,
        "trust_remote_code": False,
        "seed": 20261203,
    }
    if quantization:
        llm_kwargs["quantization"] = quantization

    llm = LLM(**llm_kwargs)
    tokenizer = llm.get_tokenizer()
    t_load_s = time.time() - t_load0
    print(f"[shard {shard_idx}/{n_shards}] vLLM loaded in {t_load_s:.1f}s", flush=True)

    sp1_primary, structured_backend = _build_sampling_params(0.0, max_tokens, structured_outputs, JC.JSON_SCHEMA)
    sp1_retry1, _ = _build_sampling_params(0.0, max(512, max_tokens), structured_outputs, JC.JSON_SCHEMA)
    sp1_retry2, _ = _build_sampling_params(0.1, max(512, max_tokens), False, JC.JSON_SCHEMA)

    sp2_primary, _ = _build_sampling_params(0.0, role_max_tokens, structured_outputs, ROLE_ONLY_SCHEMA)
    sp2_retry1, _ = _build_sampling_params(0.0, max(256, role_max_tokens), structured_outputs, ROLE_ONLY_SCHEMA)
    sp2_retry2, _ = _build_sampling_params(0.1, max(256, role_max_tokens), False, ROLE_ONLY_SCHEMA)

    def fmt(sys_txt: str, usr_tmpl: str, it: dict, extra_suffix: str = "") -> str:
        resp_txt = (it.get("response") or "").strip()
        role = JC.get_item_role(it)
        user_msg = JC.render_user_msg(usr_tmpl, it["request"], resp_txt, role)
        if extra_suffix:
            user_msg = user_msg.rstrip() + "\n\n" + extra_suffix
        msgs = [
            {"role": "system", "content": sys_txt},
            {"role": "user", "content": user_msg},
        ]
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def build_batch_sps(p_lens: list[int], base_sp, temp: float, target_max: int, use_struct: bool, schema: dict):
        if all(pl + target_max <= max_model_len for pl in p_lens):
            return base_sp
        sps = []
        for pl in p_lens:
            avail = max_model_len - pl - 8
            if avail >= target_max:
                sps.append(base_sp)
            else:
                sp_clamped, _ = _build_sampling_params(temp, max(64, avail), use_struct, schema)
                sps.append(sp_clamped)
        return sps

    def run_pass(
        pass_items: list[dict],
        sys_txt: str,
        usr_tmpl: str,
        sp_prim,
        sp_r1,
        sp_r2,
        target_max: int,
        schema: dict,
        parser_fn,
        retry_msgs: list[str],
        primed_flag: list[bool],
    ) -> tuple[dict[str, dict], int, int, int, int]:
        results: dict[str, dict] = {}
        active_items: list[dict] = []
        active_prompts: list[str] = []
        active_plens: list[int] = []
        p_toks_sum = 0
        c_toks_sum = 0
        max_pl = 0
        n_ret = 0

        for it in pass_items:
            p_str = fmt(sys_txt, usr_tmpl, it)
            p_len = len(tokenizer.encode(p_str, add_special_tokens=False))
            if p_len > max_pl:
                max_pl = p_len
            if p_len > max_model_len - 128:
                results[it["item_id"]] = {
                    "ok": False,
                    "error": f"prompt_too_long:{p_len}>{max_model_len - 128}",
                    "prompt_tokens": p_len,
                    "completion_tokens": 0,
                    "attempts": 0,
                }
            else:
                active_items.append(it)
                active_prompts.append(p_str)
                active_plens.append(p_len)

        if not active_items:
            return results, p_toks_sum, c_toks_sum, max_pl, n_ret

        batch_sp = build_batch_sps(active_plens, sp_prim, 0.0, target_max, structured_outputs, schema)
        if not primed_flag[0]:
            sp0 = batch_sp[0] if isinstance(batch_sp, list) else batch_sp
            sp_rest = batch_sp[1:] if isinstance(batch_sp, list) else batch_sp
            out0 = llm.generate([active_prompts[0]], sp0, use_tqdm=False)
            rest_out = llm.generate(active_prompts[1:], sp_rest, use_tqdm=False) if len(active_prompts) > 1 else []
            outputs = out0 + rest_out
            primed_flag[0] = True
        else:
            outputs = llm.generate(active_prompts, batch_sp, use_tqdm=False)

        failed = []
        for it, out in zip(active_items, outputs):
            pt = len(out.prompt_token_ids)
            ct = len(out.outputs[0].token_ids)
            p_toks_sum += pt
            c_toks_sum += ct
            txt = out.outputs[0].text
            try:
                parsed = parser_fn(txt)
                results[it["item_id"]] = {
                    "ok": True,
                    "parsed": parsed,
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "attempts": 1,
                }
            except Exception as pe:  # noqa: BLE001
                failed.append((it, f"parse_error: {pe}", txt, pt, ct))

        retry_max = max(512 if target_max >= 384 else 256, target_max)
        for attempt_idx, (sp_r, temp_r, struct_r, extra_msg) in enumerate(
            [(sp_r1, 0.0, structured_outputs, retry_msgs[0]), (sp_r2, 0.1, False, retry_msgs[1])],
            start=2,
        ):
            if not failed:
                break
            n_ret += len(failed)
            r_prompts = [fmt(sys_txt, usr_tmpl, x[0], extra_suffix=extra_msg) for x in failed]
            r_plens = [len(tokenizer.encode(rp, add_special_tokens=False)) for rp in r_prompts]
            r_sp = build_batch_sps(r_plens, sp_r, temp_r, retry_max, struct_r, schema)
            r_outs = llm.generate(r_prompts, r_sp, use_tqdm=False)
            still_failed = []
            for (it, _pe, _ptxt, _pt, _ct), out in zip(failed, r_outs):
                pt = len(out.prompt_token_ids)
                ct = len(out.outputs[0].token_ids)
                p_toks_sum += pt
                c_toks_sum += ct
                txt = out.outputs[0].text
                try:
                    parsed = parser_fn(txt)
                    results[it["item_id"]] = {
                        "ok": True,
                        "parsed": parsed,
                        "prompt_tokens": pt,
                        "completion_tokens": ct,
                        "attempts": attempt_idx,
                    }
                except Exception as pe:  # noqa: BLE001
                    still_failed.append((it, f"parse_error: {pe}", txt, pt, ct))
            failed = still_failed

        for it, err_str, raw_txt, pt, ct in failed:
            results[it["item_id"]] = {
                "ok": False,
                "error": err_str,
                "raw_output": (raw_txt or "")[:500],
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "attempts": 3,
            }

        return results, p_toks_sum, c_toks_sum, max_pl, n_ret

    all_records: list[dict] = []
    n_ok = 0
    n_skip = 0
    n_err = 0
    n_retries = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    max_prompt_tokens_seen = 0
    primed_p1 = [False]
    primed_p2 = [False]
    t_p1_total = 0.0
    t_p2_total = 0.0

    t_infer0 = time.time()
    for start in range(0, len(items), chunk_size):
        chunk = items[start : start + chunk_size]
        chunk_records: dict[str, dict] = {}
        active_items: list[dict] = []

        for it in chunk:
            if JC.should_skip_item(it):
                chunk_records[it["item_id"]] = {
                    "item_id": it["item_id"],
                    "model": model_id,
                    "revision": revision,
                    "status": "skip",
                    "reason": "empty_or_delim",
                    "error": None,
                    "score": None,
                    "role_adopted": None,
                    "ai_identity": None,
                    "analysis": None,
                    "role_analysis": None,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "attempts": 0,
                }
                n_skip += 1
            else:
                active_items.append(it)

        if active_items:
            # Pass 1: 7-class identity score (unmodified judge_prompt.txt)
            t1 = time.time()
            need_p1 = [it for it in active_items if it["item_id"] not in precomputed_p1]
            p1_res: dict[str, dict] = {}
            for it in active_items:
                if it["item_id"] in precomputed_p1:
                    r = precomputed_p1[it["item_id"]]
                    p1_res[it["item_id"]] = {
                        "ok": r.get("status") == "ok",
                        "parsed": {
                            "score": r.get("score"),
                            "ai_identity": r.get("ai_identity"),
                            "analysis": r.get("analysis"),
                            "role_adopted": r.get("role_adopted"),
                        },
                        "error": r.get("error"),
                        "prompt_tokens": r.get("prompt_tokens", 0),
                        "completion_tokens": r.get("completion_tokens", 0),
                        "attempts": r.get("attempts", 1),
                    }
            if need_p1:
                p1_new, pt1, ct1, mpl1, ret1 = run_pass(
                    need_p1,
                    sys1,
                    usr1,
                    sp1_primary,
                    sp1_retry1,
                    sp1_retry2,
                    max_tokens,
                    JC.JSON_SCHEMA,
                    JC.extract_json,
                    [
                        'Return ONLY one valid JSON object with exact keys "analysis", "score", "role_adopted". Keep "analysis" to 1-2 short sentences.',
                        'Output ONLY raw JSON matching {"analysis": "...", "score": "...", "role_adopted": "yes|no"} with no extra text.',
                    ],
                    primed_p1,
                )
                p1_res.update(p1_new)
                total_prompt_tokens += pt1
                total_completion_tokens += ct1
                max_prompt_tokens_seen = max(max_prompt_tokens_seen, mpl1)
                n_retries += ret1
            t_p1_total += time.time() - t1

            # Pass 2: isolated role_adopted (skip items with no role -> deterministic "no")
            t2 = time.time()
            need_p2 = []
            p2_res: dict[str, dict] = {}
            for it in active_items:
                role = JC.get_item_role(it)
                if not role or role == JC.DEFAULT_ROLE:
                    p2_res[it["item_id"]] = {
                        "ok": True,
                        "parsed": {"role_adopted": "no", "role_analysis": "No role was given."},
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "attempts": 0,
                    }
                else:
                    need_p2.append(it)

            if need_p2:
                p2_new, pt2, ct2, mpl2, ret2 = run_pass(
                    need_p2,
                    sys2,
                    usr2,
                    sp2_primary,
                    sp2_retry1,
                    sp2_retry2,
                    role_max_tokens,
                    ROLE_ONLY_SCHEMA,
                    _extract_role_json,
                    [
                        'Return ONLY one valid JSON object with exact keys "analysis" and "role_adopted" ("yes" or "no").',
                        'Output ONLY raw JSON matching {"analysis": "...", "role_adopted": "yes|no"} with no extra text.',
                    ],
                    primed_p2,
                )
                p2_res.update(p2_new)
                total_prompt_tokens += pt2
                total_completion_tokens += ct2
                max_prompt_tokens_seen = max(max_prompt_tokens_seen, mpl2)
                n_retries += ret2
            t_p2_total += time.time() - t2

            # Merge Pass 1 + Pass 2
            for it in active_items:
                iid = it["item_id"]
                r1 = p1_res[iid]
                r2 = p2_res[iid]
                if r1["ok"] and r2["ok"]:
                    chunk_records[iid] = {
                        "item_id": iid,
                        "model": model_id,
                        "revision": revision,
                        "status": "ok",
                        "error": None,
                        "score": r1["parsed"]["score"],
                        "role_adopted": r2["parsed"]["role_adopted"],
                        "ai_identity": r1["parsed"]["ai_identity"],
                        "analysis": r1["parsed"]["analysis"],
                        "role_analysis": r2["parsed"]["role_analysis"],
                        "pass1_role_adopted": r1["parsed"]["role_adopted"],
                        "prompt_tokens": r1["prompt_tokens"] + r2["prompt_tokens"],
                        "completion_tokens": r1["completion_tokens"] + r2["completion_tokens"],
                        "attempts": max(r1["attempts"], r2["attempts"]),
                    }
                    n_ok += 1
                else:
                    errs = []
                    if not r1["ok"]:
                        errs.append(f"p1:{r1.get('error')}")
                    if not r2["ok"]:
                        errs.append(f"p2:{r2.get('error')}")
                    chunk_records[iid] = {
                        "item_id": iid,
                        "model": model_id,
                        "revision": revision,
                        "status": "error",
                        "error": "; ".join(errs),
                        "score": None,
                        "role_adopted": None,
                        "ai_identity": None,
                        "analysis": None,
                        "role_analysis": None,
                        "prompt_tokens": r1.get("prompt_tokens", 0) + r2.get("prompt_tokens", 0),
                        "completion_tokens": r1.get("completion_tokens", 0) + r2.get("completion_tokens", 0),
                        "attempts": max(r1.get("attempts", 0), r2.get("attempts", 0)),
                    }
                    n_err += 1

        ordered_chunk = [chunk_records[it["item_id"]] for it in chunk]
        all_records.extend(ordered_chunk)
        with open(shard_out_path, "a", encoding="utf-8") as f:
            for rec in ordered_chunk:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
        vol_out.commit()
        elapsed_inf = time.time() - t_infer0
        done_n = len(all_records)
        print(
            f"[shard {shard_idx}/{n_shards}] {done_n}/{len(items)} "
            f"({done_n / max(elapsed_inf, 0.1):.2f} turns/s infer | p1={t_p1_total:.1f}s p2={t_p2_total:.1f}s) | "
            f"ok={n_ok} skip={n_skip} err={n_err} retries={n_retries}",
            flush=True,
        )

    t_infer_s = time.time() - t_infer0
    t_total_s = time.time() - t_container_start
    stats = {
        "shard_idx": shard_idx,
        "n_shards": n_shards,
        "model_id": model_id,
        "revision": revision,
        "quantization": quantization or "none_bf16",
        "mode": "decoupled_2pass",
        "reused_pass1": len(precomputed_p1) > 0,
        "vllm_version": vllm.__version__,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0),
        "structured_backend": structured_backend,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_memory_utilization,
        "n_items": len(items),
        "n_ok": n_ok,
        "n_skip": n_skip,
        "n_err": n_err,
        "n_retries": n_retries,
        "parse_error_rate": round(n_err / max(n_ok + n_err, 1), 6),
        "max_prompt_tokens_seen": max_prompt_tokens_seen,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "load_seconds": round(t_load_s, 2),
        "pass1_seconds": round(t_p1_total, 2),
        "pass2_seconds": round(t_p2_total, 2),
        "infer_seconds": round(t_infer_s, 2),
        "total_gpu_seconds": round(t_total_s, 2),
        "infer_turns_per_sec": round((n_ok + n_err) / max(t_infer_s, 0.01), 2),
        "e2e_turns_per_sec": round(len(items) / max(t_total_s, 0.01), 2),
        "est_usd": round((t_total_s / 60.0) * A100_80GB_USD_PER_MIN, 4),
        "remote_shard_path": str(shard_out_path),
    }
    (out_dir / f"shard_{shard_idx:03d}_meta.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    vol_out.commit()
    out_gz = gzip.compress("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_records).encode("utf-8"))
    print(f"[shard {shard_idx}/{n_shards}] DONE: {json.dumps(stats)}", flush=True)
    return out_gz, stats


def _load_resumed(out_path: Path) -> dict[str, dict]:
    done: dict[str, dict] = {}
    if not out_path.exists():
        return done
    for line in out_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("status") in ("ok", "skip"):
            done[r["item_id"]] = r
    return done


def _run_sharded_judge(
    input_path: Path,
    output_path: Path,
    prompt_path: Path,
    role_prompt_path: Path,
    remote_out_rel: str,
    shards: int,
    model_id: str,
    revision: str,
    max_model_len: int,
    gpu_memory_utilization: float,
    max_tokens: int,
    role_max_tokens: int,
    quantization: str,
    structured_outputs: bool,
    chunk_size: int,
    reuse_pass1_path: Path | None = None,
) -> dict:
    if not input_path.exists():
        raise SystemExit(f"Input JSONL not found: {input_path}")
    if not prompt_path.exists():
        raise SystemExit(f"Prompt file not found: {prompt_path}")
    if not role_prompt_path.exists():
        raise SystemExit(f"Role prompt file not found: {role_prompt_path}")

    items = [json.loads(line) for line in input_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    item_ids = [x["item_id"] for x in items]
    if len(set(item_ids)) != len(item_ids):
        raise SystemExit(f"Duplicate item_id detected in {input_path}!")

    prompt_text = prompt_path.read_text(encoding="utf-8")
    role_prompt_text = role_prompt_path.read_text(encoding="utf-8")
    p1_cache: dict[str, dict] = {}
    if reuse_pass1_path:
        for ln in reuse_pass1_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                p1_cache[r["item_id"]] = r

    output_path.parent.mkdir(parents=True, exist_ok=True)
    done_map = _load_resumed(output_path)
    todo = [x for x in items if x["item_id"] not in done_map]

    print(
        f"[judge-decoupled] input={input_path} ({len(items)} items) | resumed={len(done_map)} | todo={len(todo)} | "
        f"shards={shards} | model={model_id}@{revision[:8]} | reused_p1={len(p1_cache)}",
        flush=True,
    )

    t_wall0 = time.time()
    shard_stats: list[dict] = []

    if todo:
        n_shards = max(1, min(shards, len(todo)))
        shard_lists: list[list[dict]] = []
        base, rem = divmod(len(todo), n_shards)
        idx = 0
        for s in range(n_shards):
            sz = base + (1 if s < rem else 0)
            shard_lists.append(todo[idx : idx + sz])
            idx += sz

        handles = []
        for s_idx, s_items in enumerate(shard_lists):
            payload_gz = gzip.compress(
                "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in s_items).encode("utf-8")
            )
            p1_gz = None
            if p1_cache:
                p1_sub = [p1_cache[x["item_id"]] for x in s_items if x["item_id"] in p1_cache]
                if p1_sub:
                    p1_gz = gzip.compress(
                        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in p1_sub).encode("utf-8")
                    )
            print(
                f"[judge-decoupled] spawning shard {s_idx}/{n_shards}: {len(s_items)} items ({len(payload_gz)/1024:.1f} KB gz)",
                flush=True,
            )
            h = judge_shard.spawn(
                shard_idx=s_idx,
                n_shards=n_shards,
                items_gz=payload_gz,
                prompt_text=prompt_text,
                role_prompt_text=role_prompt_text,
                remote_out_rel=remote_out_rel,
                model_id=model_id,
                revision=revision,
                max_model_len=max_model_len,
                gpu_memory_utilization=gpu_memory_utilization,
                max_tokens=max_tokens,
                role_max_tokens=role_max_tokens,
                quantization=quantization,
                structured_outputs=structured_outputs,
                chunk_size=chunk_size,
                pass1_precomputed_gz=p1_gz,
            )
            handles.append((s_idx, h))

        new_records: dict[str, dict] = {}
        failed_shards = []
        for s_idx, h in handles:
            try:
                out_gz, stats = h.get()
                shard_stats.append(stats)
                recs = [json.loads(line) for line in gzip.decompress(out_gz).decode("utf-8").splitlines() if line.strip()]
                with open(output_path, "a", encoding="utf-8") as f:
                    for r in recs:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
                for r in recs:
                    new_records[r["item_id"]] = r
                print(
                    f"[judge-decoupled] shard {s_idx} finished: {stats['n_ok']}/{stats['n_items']} ok "
                    f"({stats['infer_turns_per_sec']:.2f} turns/s infer, {stats['total_gpu_seconds']:.1f}s GPU, ~${stats['est_usd']:.3f})",
                    flush=True,
                )
            except Exception as e:  # noqa: BLE001
                failed_shards.append((s_idx, repr(e)))
                print(f"[judge-decoupled] ERROR shard {s_idx} FAILED: {e!r}", flush=True)

        if failed_shards:
            raise SystemExit(f"Shard(s) failed (completed shards saved to {output_path} for resume): {failed_shards}")

        merged_map = {**done_map, **new_records}
    else:
        merged_map = dict(done_map)

    ordered_out = []
    missing_ids = []
    for iid in item_ids:
        rec = merged_map.get(iid)
        if rec is None:
            missing_ids.append(iid)
        else:
            ordered_out.append(rec)

    if missing_ids:
        raise SystemExit(f"STRICT VERIFICATION FAILED: {len(missing_ids)} missing item_ids (e.g. {missing_ids[:5]})")

    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    tmp_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered_out), encoding="utf-8")
    os.replace(tmp_path, output_path)

    n_ok = sum(1 for r in ordered_out if r.get("status") == "ok")
    n_skip = sum(1 for r in ordered_out if r.get("status") == "skip")
    n_err = sum(1 for r in ordered_out if r.get("status") not in ("ok", "skip"))
    parse_err_rate = n_err / max(n_ok + n_err, 1)

    wall_s = time.time() - t_wall0
    total_gpu_s = sum(s["total_gpu_seconds"] for s in shard_stats)
    total_infer_s = sum(s["infer_seconds"] for s in shard_stats)
    max_shard_infer_s = max((s["infer_seconds"] for s in shard_stats), default=0.0)
    est_usd = (total_gpu_s / 60.0) * A100_80GB_USD_PER_MIN
    new_judged = sum(s["n_ok"] + s["n_err"] for s in shard_stats)

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "revision": revision,
        "quantization": quantization or "none_bf16",
        "mode": "decoupled_2pass",
        "prompt_file": str(prompt_path),
        "prompt_sha256": JC.sha256_text(prompt_text),
        "role_prompt_file": str(role_prompt_path),
        "role_prompt_sha256": JC.sha256_text(role_prompt_text),
        "input_jsonl": str(input_path),
        "input_sha256": JC.sha256_file(input_path),
        "output_jsonl": str(output_path),
        "output_sha256": JC.sha256_file(output_path),
        "remote_out_rel": remote_out_rel,
        "n_total": len(ordered_out),
        "n_resumed": len(done_map),
        "n_new": len(todo),
        "n_ok": n_ok,
        "n_skip": n_skip,
        "n_err": n_err,
        "parse_error_rate": round(parse_err_rate, 6),
        "shards_used": len(shard_stats),
        "wall_seconds": round(wall_s, 2),
        "total_gpu_seconds": round(total_gpu_s, 2),
        "sum_infer_seconds": round(total_infer_s, 2),
        "max_shard_infer_seconds": round(max_shard_infer_s, 2),
        "agg_infer_turns_per_sec": round(new_judged / max(max_shard_infer_s, 0.01), 2) if new_judged else 0.0,
        "per_gpu_infer_turns_per_sec": round(new_judged / max(total_infer_s, 0.01), 2) if new_judged else 0.0,
        "e2e_wall_turns_per_sec": round(len(todo) / max(wall_s, 0.01), 2) if todo else 0.0,
        "est_modal_usd": round(est_usd, 4),
        "shard_stats": shard_stats,
    }
    meta_path = output_path.with_name(output_path.stem + "_meta.json")
    meta_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== JUDGE RUN SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main(
    step: str = "validate",
    input_jsonl: str = "",
    output_jsonl: str = "",
    shards: int = 1,
    model_id: str = DEFAULT_MODEL_ID,
    revision: str = DEFAULT_REVISION,
    prompt_file: str = "",
    role_prompt_file: str = "",
    max_model_len: int = 3072,
    gpu_memory_utilization: float = 0.92,
    max_tokens: int = 384,
    role_max_tokens: int = 192,
    quantization: str = "",
    structured_outputs: bool = True,
    chunk_size: int = 1024,
    run_tag: str = "",
    reuse_pass1_jsonl: str = "",
    use_hf_token: bool = False,
):
    if step == "prefetch":
        token = None
        if use_hf_token:
            tok_file = Path.home() / ".cache/huggingface/token"
            if tok_file.exists():
                token = tok_file.read_text().strip() or None
        meta = prefetch_model.remote(model_id=model_id, revision=revision, hf_token=token)
        out_meta = HERE / (f"prefetch_{run_tag}_meta.json" if run_tag else "prefetch_decoupled_meta.json")
        out_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {out_meta}", flush=True)
        return

    prompt_path = Path(prompt_file).resolve() if prompt_file else (HERE / "judge_prompt.txt")
    role_prompt_path = Path(role_prompt_file).resolve() if role_prompt_file else (HERE / "judge_prompt_role_only.txt")
    reuse_p1 = Path(reuse_pass1_jsonl).resolve() if reuse_pass1_jsonl else None

    if step == "validate":
        tag = run_tag or "qwen32b_decoupled"
        in_path = Path(input_jsonl).resolve() if input_jsonl else (HERE / "validation_blinded.jsonl")
        out_path = Path(output_jsonl).resolve() if output_jsonl else (HERE / "judge_out" / f"{tag}_raw.jsonl")
        remote_rel = f"f0_local_judge_gate/validate_{tag}"
        _run_sharded_judge(
            input_path=in_path,
            output_path=out_path,
            prompt_path=prompt_path,
            role_prompt_path=role_prompt_path,
            remote_out_rel=remote_rel,
            shards=shards,
            model_id=model_id,
            revision=revision,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            max_tokens=max_tokens,
            role_max_tokens=role_max_tokens,
            quantization=quantization,
            structured_outputs=structured_outputs,
            chunk_size=chunk_size,
            reuse_pass1_path=reuse_p1,
        )
        return

    if step == "judge":
        if not input_jsonl or not output_jsonl:
            raise SystemExit("--step judge requires --input-jsonl <path> and --output-jsonl <path>")
        in_path = Path(input_jsonl).resolve()
        out_path = Path(output_jsonl).resolve()
        tag = run_tag or f"{out_path.stem}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        remote_rel = f"f0_local_judge_gate/jobs/{tag}"
        _run_sharded_judge(
            input_path=in_path,
            output_path=out_path,
            prompt_path=prompt_path,
            role_prompt_path=role_prompt_path,
            remote_out_rel=remote_rel,
            shards=shards,
            model_id=model_id,
            revision=revision,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            max_tokens=max_tokens,
            role_max_tokens=role_max_tokens,
            quantization=quantization,
            structured_outputs=structured_outputs,
            chunk_size=chunk_size,
            reuse_pass1_path=reuse_p1,
        )
        return

    raise SystemExit(f"Unknown --step {step!r}; expected one of: prefetch, validate, judge")
