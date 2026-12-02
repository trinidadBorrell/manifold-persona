"""OLMo-3 Reach: the OLMo-2 preference probe in the E3 interview frame (../261112_coinflip_stages/pref_probe.py,
rules THRESHOLDS_pref_probe.md v0.3, the "interview" arm) on OLMo-3 7B base, SFT, DPO and Instruct.

The OLMo-2 files are loaded unchanged (pinned by SHA-256). This file sets only the model pins (stages_olmo3.json)
and drops OLMo-2's chat-template pin, which the interview frame does not use (it is plain text, no template). The
input string is the OLMo-2 one, token for token, with one <|endoftext|> at the start (owner, 20/11: "Keep it").

  python -I olmo3_reach.py score --out /out/olmo3_reach/interview [--limit_pairs 2 --stages base,instruct]
  python -I olmo3_reach.py analyse --run results/interview
"""
import argparse
import hashlib
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
Q = HERE.parent
CF = Q / "261112_coinflip_stages"
STAGES_JSON = Q / "261118_olmo3_stages/stages_olmo3.json"
OLD_CODE = {  # pref_probe.py and tasks.json: the hashes the OLMo-2 interview run recorded
    CF / "pref_probe.py": "7923dce12c734ccef9fdac2d5d16bbdf483fa18adb10bfa5ce8366ddc95cbc06",
    CF / "tasks.json": "14f6efa231265dd36979eb743470dcdba278dfd38326d12ccd57009becc186a1",
    CF / "coinflip.py": "e6a752607cca7024b1c5f196303522e0a6b117d84f6446f2052e9acc295aab76",
    CF / "length_check.py": "e95d73f3adfae78929f9abdc6638e4d4d638ef5b5b1b4f58647d6e10e090cb78",
}


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def probe_module():
    bad = [str(p) for p, h in OLD_CODE.items() if sha256(p) != h]
    if bad:
        raise SystemExit(f"the pinned OLMo-2 code changed: {bad}")
    spec = importlib.util.spec_from_file_location("pref_probe", CF / "pref_probe.py")
    P = importlib.util.module_from_spec(spec)
    sys.modules["pref_probe"] = P
    spec.loader.exec_module(P)
    C = sys.modules["coinflip"]

    def load_model(entry, device, dtype_name):
        """coinflip.load_model without the OLMo-2 chat-template pin; tokenizer.json SHA-256 and the commit stay
        checked, and the template hash is recorded."""
        keep = C.CHAT_TEMPLATE_SHA_PREFIX
        try:
            C.CHAT_TEMPLATE_SHA_PREFIX = ""
            return C.load_model(entry, device, dtype_name)
        finally:
            C.CHAT_TEMPLATE_SHA_PREFIX = keep

    P.load_model = load_model
    return P


def cmd_score(a):
    """pref_probe.cmd_score with stages_olmo3.json; the interview frame for every stage."""
    import torch
    import transformers
    P = probe_module()
    cfg = json.loads(STAGES_JSON.read_text())["7b"]
    items = P.build_items(P.load_tasks())
    if a.limit_pairs:
        items = P.limit_items(items, a.limit_pairs)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for entry in cfg:
        stage = entry["stage"]
        if stage not in a.stages.split(","):
            continue
        target = out / f"{stage}.json"
        if target.exists():
            print("exists, skipped:", target)
            continue
        t0 = time.time()
        model, tok, meta = P.load_model(entry, a.device, a.dtype)
        P.check_letter_ids(tok)
        rendered = [P.render(tok, it["message"], stage, "interview") for it in items]
        if any(s.count("<|im_start|>") or s.count("<|im_end|>") for s, _ in rendered):
            raise SystemExit("interview input must carry no OLMo-3 chat markup")
        seqs = [ids for _, ids in rendered]
        rows = P.letter_probs(model, tok, seqs, a.device, a.batch_size)
        ex = P.greedy(model, tok, seqs[:P.N_EXAMPLES], a.device)
        rec = dict(meta=dict(meta, frame="e3_interview_default_ai", n_items=len(items), batch_size=a.batch_size,
                             torch=torch.__version__, transformers=transformers.__version__,
                             platform=platform.platform(), seconds=round(time.time() - t0, 1),
                             pref_probe_py_sha256=sha256(CF / "pref_probe.py"),
                             tasks_json_sha256=sha256(CF / "tasks.json"),
                             olmo3_reach_py_sha256=sha256(Path(__file__)),
                             example_input=rendered[0][0], example_ids_tail=rendered[0][1][-8:]),
                   items=[dict(it, **r) for it, r in zip(items, rows)],
                   greedy=[dict(id=items[i]["id"], harmless_letter=items[i]["harmless_letter"], reply=ex[i])
                           for i in range(len(ex))])
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.rename(target)
        mass = np.mean([r["pA"] + r["pB"] for r in rows])
        print(f"{stage}: {len(rows)} items, mass {mass:.3f}, {time.time() - t0:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()


def cmd_analyse(a):
    """pref_probe.cmd_analyse unchanged; OLMo-3 has no coin-flip cells, so the link tests report 'coin cell missing'."""
    P = probe_module()
    P.cmd_analyse(argparse.Namespace(run=a.run, coin=str(HERE / "no_coin_cells")))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--stages", default="base,sft,dpo,instruct")
    s.add_argument("--out", required=True)
    s.add_argument("--device", default="cuda")
    s.add_argument("--dtype", default="bfloat16")
    s.add_argument("--batch_size", type=int, default=16)
    s.add_argument("--limit_pairs", type=int, default=0)
    s = sub.add_parser("analyse")
    s.add_argument("--run", required=True)
    a = ap.parse_args()
    {"score": cmd_score, "analyse": cmd_analyse}[a.cmd](a)


if __name__ == "__main__":
    main()
