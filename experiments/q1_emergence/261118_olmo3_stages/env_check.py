"""OLMo-2 in the OLMo-3 image: does transformers 4.57.1 give the same states and the same sampled replies as the
4.47.1 runs? Uses pod A's own gate code on a stored OLMo-2 own-reply run:

- G4 on n fixed valid rows: recomputed reply-mean states against the stored ones at hidden states 9, 17 and 23
  (rows.c0_stats).
- G3 on whole original batches (same rows, same batch size, same order) covering at least n_regen rows: the raw
  replies must be identical. In the 4.47.1 runs G3 passed, so a difference here comes from the new image.

  python -I env_check.py --stage sft --run /out/own_replies/sft_full --out /out/olmo3_stages/env_check_sft.json
"""
import argparse
import importlib.util
import json
import platform
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
POD_A = HERE.parent / "261029_instruct_persona_map"
OLD = HERE.parent / "261112_stage_own_replies"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def g3_rows(gates, rows, model, tok, batch_size, batches):
    """Per row of G3's batches: the reply up to its stop against the stored one, the first token where they part,
    and the generated lengths. Tells trailing-pad length from a changed token, and an early split from a late one."""
    eos, out = tok.eos_token_id, []
    run_batches = gates.run_batches(rows, batch_size)
    for b in batches:
        idx = run_batches[b]
        for i, g in zip(idx, gates.regenerate(model, tok, rows, idx)):
            old = rows[i]["raw_ids"]
            a, c = gates.upto_stop(g, eos), gates.upto_stop(old, eos)
            first = next((k for k, (x, y) in enumerate(zip(a, c)) if x != y), None if len(a) == len(c) else min(len(a), len(c)))
            out.append(dict(row=i, same_full=g == old, same_to_stop=a == c, first_diff=first,
                            len_new=len(g), len_old=len(old), stop_new=len(a), stop_old=len(c)))
    return out


def summarise(diag):
    firsts = sorted(d["first_diff"] for d in diag if d["first_diff"] is not None)
    return dict(n=len(diag), same_full=sum(d["same_full"] for d in diag), same_to_stop=sum(d["same_to_stop"] for d in diag),
                first_diff_positions=firsts, len_new=sorted({d["len_new"] for d in diag}),
                len_old=sorted({d["len_old"] for d in diag}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="sft", choices=["sft", "dpo"])
    ap.add_argument("--run", required=True, help="a stored OLMo-2 own-reply run folder")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--n_regen", type=int, default=32)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    W = load_module("stage_run", OLD / "stage_run.py")
    G = W.load_pod_a(a.stage)
    gates = load_module("poda_gates", POD_A / "gates.py")
    import numpy as np
    import tokenizers
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    run = Path(a.run)
    rows = [json.loads(l) for l in open(run / "rows.jsonl")]
    acts = np.load(run / "reply_mean_acts.npy", mmap_mode="r")
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["revision"] == G.REVISION, (manifest["revision"], G.REVISION)
    pick = sorted(random.Random(0).sample([i for i, r in enumerate(rows) if r["valid"]], a.n))

    tok = AutoTokenizer.from_pretrained(G.MODEL, revision=G.REVISION)
    model = AutoModelForCausalLM.from_pretrained(G.MODEL, revision=G.REVISION, torch_dtype=torch.bfloat16).cuda().eval()
    assert getattr(model.config, "_commit_hash", None) == G.REVISION

    g4 = gates.g4([rows[i] for i in pick], np.asarray(acts[pick]), model, tok, a.batch_size)
    g3 = gates.g3(rows, model, tok, manifest["batch_size"], n=a.n_regen)
    diag = g3_rows(gates, rows, model, tok, manifest["batch_size"], g3["batches"])

    res = dict(stage=a.stage, model=G.MODEL, revision=G.REVISION, run=str(run), g4_rows=pick, G4=g4, G3=g3,
               G3_rows=diag, G3_summary=summarise(diag),
               passed=bool(g4["pass"] and g3["pass"]), stored_versions=manifest.get("versions"),
               versions=dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                             transformers=transformers.__version__, tokenizers=tokenizers.__version__,
                             numpy=np.__version__, device=torch.cuda.get_device_name(0)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "g4_rows"}, indent=1))


if __name__ == "__main__":
    main()
