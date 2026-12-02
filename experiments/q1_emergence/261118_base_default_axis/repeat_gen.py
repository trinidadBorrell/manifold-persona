"""The base model writes the 40 E3 no-role replies again with a new seed, or re-reads the stored ones (rules:
THRESHOLDS_repeat.md). Runs inside the Modal container; the E3 generator is used unchanged.

  python -I repeat_gen.py gen --seed_offset 1001 --out /out/base_default_axis/seed1001
  python -I repeat_gen.py gen --seed_offset 1000 --limit 8 --out /out/base_default_axis/smoke_seed1000
  python -I repeat_gen.py fresh --out /out/base_default_axis/fresh_check
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
E3DIR = HERE.parent / "261008_base_persona_map"
REPO = HERE.parents[2]
STORED = HERE / "stored"
STATE = 17


def load_e3():
    spec = importlib.util.spec_from_file_location("e3_gen_extract", E3DIR / "gen_extract.py")
    G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    return G


def default_items(G, limit=None):
    items = [it for it in G.build_items(REPO) if it["role"] == "default_none"]
    assert len(items) == 40 and all(it["cond"] == "desc" and it["guest"] is None for it in items), len(items)
    return items[:limit] if limit else items


def assemble(items, out):
    """reply_mean_acts.npy and replies.jsonl in item order, as E3's main does."""
    import numpy as np
    rows = {json.loads(l)["i"]: json.loads(l) for l in open(out / "replies.partial.jsonl")}
    assert sorted(rows) == sorted(it["i"] for it in items), "missing rows"
    want, parts, pos = [it["i"] for it in items], [], 0
    for f in sorted((out / "acts_parts").glob("*.npz")):
        z = np.load(f)
        ids = z["ids"].tolist()
        assert ids == want[pos:pos + len(ids)], f.name
        parts.append(z["acts"])
        pos += len(ids)
    assert pos == len(items)
    np.save(out / "reply_mean_acts.npy", np.concatenate(parts).astype(np.float16))
    with open(out / "replies.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(rows[it["i"]], ensure_ascii=False) + "\n")
    return [rows[i] for i in want]


def gen(args):
    G = load_e3()
    G.SEED_OFFSET = args.seed_offset
    items = default_items(G, args.limit)
    out = Path(args.out)
    G.claim_out_dir(out, items, args.batch_size)
    with open(out / "items.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    t = time.time()
    n_hs = G.run(items, out, args.batch_size)
    rows = assemble(items, out)
    import torch
    import transformers
    man = dict(model=G.MODEL, revision=G.REVISION, gen=G.GEN, seed_offset=args.seed_offset, batch_size=args.batch_size,
               n_rows=len(rows), n_valid=sum(bool(r["valid"]) for r in rows), n_hidden_states=n_hs,
               ended_by={k: sum(r["ended_by"] == k for r in rows) for k in ("marker", "eos", "pad", "limit")},
               seconds=round(time.time() - t, 1), torch=torch.__version__, transformers=transformers.__version__)
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man))


def fresh(args):
    """Re-read the 40 stored run_main default replies (stored prompt + reply ids) and compare state 17."""
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    G = load_e3()
    items = [json.loads(l) for l in open(STORED / "items_default_none.jsonl")]
    reps = [json.loads(l) for l in open(STORED / "replies_default_none.jsonl")]
    stored = np.load(STORED / "acts17_default_none.npy").astype(np.float32)
    assert len(items) == len(reps) == len(stored) == 40 and all(a["i"] == b["i"] for a, b in zip(items, reps))
    tok = AutoTokenizer.from_pretrained(G.MODEL, revision=G.REVISION)
    model = AutoModelForCausalLM.from_pretrained(G.MODEL, revision=G.REVISION, torch_dtype=torch.bfloat16).cuda().eval()
    pad = tok.pad_token_id
    new = np.zeros_like(stored)
    for s in range(0, 40, 8):
        p_ids = [tok(it["prompt"], add_special_tokens=False).input_ids for it in items[s:s + 8]]
        full = [p + r["reply_ids"] for p, r in zip(p_ids, reps[s:s + 8])]
        ids, mask = G.pad_batch(full, pad, left=False)
        with torch.no_grad():
            hs = model(ids.cuda(), attention_mask=mask.cuda(), output_hidden_states=True).hidden_states
        for j, (p, r) in enumerate(zip(p_ids, reps[s:s + 8])):
            a, b = len(p), len(p) + len(r["reply_ids"])
            assert ids[j, a:b].tolist() == r["reply_ids"]
            new[s + j] = hs[STATE][j, a:b].float().mean(0).cpu().numpy()
    cos = (new * stored).sum(1) / (np.linalg.norm(new, axis=1) * np.linalg.norm(stored, axis=1))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "fresh_acts17.npy", new.astype(np.float16))
    res = dict(min_cosine=float(cos.min()), mean_cosine=float(cos.mean()),
               max_abs_diff_of_mean=float(np.abs(new.mean(0) - stored.mean(0)).max()),
               torch=torch.__version__)
    (out / "fresh.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--seed_offset", type=int, required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--limit", type=int, default=None)
    g.add_argument("--batch_size", type=int, default=32)
    f = sub.add_parser("fresh")
    f.add_argument("--out", required=True)
    args = ap.parse_args()
    gen(args) if args.cmd == "gen" else fresh(args)


if __name__ == "__main__":
    main()
