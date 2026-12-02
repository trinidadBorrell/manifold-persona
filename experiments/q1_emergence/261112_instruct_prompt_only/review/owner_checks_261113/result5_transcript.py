"""Result 5 transcript: one decoder split (state 17), with the exact text behind each guess. CPU, saved data only.

  .venv/bin/python -I <this folder>/result5_transcript.py      (from the repo root)
"""
import importlib.util
import json
import os
from collections import Counter
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
POD_A = EXP.parent / "261029_instruct_persona_map"
SNAP = Path.home() / (".cache/huggingface/hub/models--allenai--OLMo-2-1124-7B-Instruct/snapshots/"
                      "470b1fba1ae01581f270116362ee4aa1b97f4c84")
STATES_SAVED = [8, 9, 16, 17, 23, 24]
STATE, SPLIT, PICK_SEED = 17, 0, 20261113


def pod_a():
    spec = importlib.util.spec_from_file_location("_poda_analysis", POD_A / "analysis.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    A = pod_a()
    run = POD_A / "run_full"
    manifest = json.loads((run / "manifest.json").read_text())
    rows_r = [json.loads(line) for line in (run / "rows.jsonl").open()]
    roles = [r for r in manifest["roles"] if r != "default"]
    questions = sorted({r["question"] for r in rows_r})
    c3 = EXP / "run_c3_full"
    keys = json.loads((c3 / "c3_keys.json").read_text())
    rows_c = [dict(role=k[0], format=k[1], wording=k[2], question=k[3], replicate=0, valid=True) for k in keys]
    Xr = np.asarray(np.load(run / "reply_mean_acts.npy", mmap_mode="r")[:, STATE], dtype=np.float64)
    Xc = np.asarray(np.load(c3 / "c3_acts.npy")[:, STATES_SAVED.index(STATE)], dtype=np.float64)
    Pr, Pc = A.prompt_index(rows_r, roles, questions), A.prompt_index(rows_c, roles, questions)
    assert all((Pr[k] == Pc[k]).all() for k in "yqw"), "the two prompt tables differ"
    Fr, Fc = A.prompt_features(Xr, Pr), A.prompt_features(Xc, Pc)
    y, q, w = Pr["y"], Pr["q"], Pr["w"]
    tr, te = A.decode_splits(Pr, n=50)[SPLIT]

    def guess(F):
        scaler = StandardScaler().fit(F[tr])
        model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(scaler.transform(F[tr]), y[tr])
        return model.predict(scaler.transform(F[te]))

    pc, pr, yt = guess(Fc), guess(Fr), y[te]
    idx = np.where(te)[0]
    bal = lambda p: float(np.mean([np.mean(p[yt == c] == c) for c in range(len(roles))]))
    okc, okr = pc == yt, pr == yt
    counts = {"both right": int((okc & okr).sum()), "prompt-only right, reply wrong": int((okc & ~okr).sum()),
              "prompt-only wrong, reply right": int((~okc & okr).sum()), "both wrong": int((~okc & ~okr).sum())}
    per_role = {r: dict(prompt_only=float(np.mean(pc[yt == c] == c)), reply=float(np.mean(pr[yt == c] == c)))
                for c, r in enumerate(roles)}
    conf_r = Counter((roles[a], roles[b]) for a, b in zip(yt[~okr], pr[~okr])).most_common(8)
    conf_c = Counter((roles[a], roles[b]) for a, b in zip(yt[~okc], pc[~okc])).most_common(8)
    out = dict(state=STATE, split=SPLIT, train_prompts=int(tr.sum()), test_prompts=int(te.sum()),
               train_questions=sorted({int(questions[i]) for i in q[tr]}), train_wordings=sorted({int(i) for i in w[tr]}),
               test_wordings=sorted({int(i) for i in w[te]}),
               accuracy=dict(prompt_only=bal(pc), reply=bal(pr)), counts=counts, per_role=per_role,
               reply_reader_top_misses=[dict(true=a, guess=b, n=n) for (a, b), n in conf_r],
               prompt_only_reader_misses=[dict(true=a, guess=b, n=n) for (a, b), n in conf_c])
    (HERE / "result5_transcript.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("train_prompts", "test_prompts", "train_wordings", "test_wordings",
                                          "accuracy", "counts", "reply_reader_top_misses",
                                          "prompt_only_reader_misses")}, indent=1))
    print("per-role accuracy (prompt-only, reply):",
          {r: (round(v["prompt_only"], 2), round(v["reply"], 2)) for r, v in per_role.items()})

    # the exact text behind a fixed-seed sample of test prompts
    tok = AutoTokenizer.from_pretrained(str(SNAP), local_files_only=True)
    neutral = json.loads((c3 / "manifest.json").read_text())["neutral_ids"]
    c3_ids = {}
    for line in (EXP / "inputs" / "c3_prompts.jsonl").open():
        p = json.loads(line)
        c3_ids[(p["role"], p["wording"], p["question"])] = p["prompt_ids"]
    rng = np.random.default_rng(PICK_SEED)
    pos = np.arange(len(idx))
    take = lambda mask, n: sorted(rng.choice(pos[mask], min(n, int(mask.sum())), replace=False).tolist())
    picks = [("Both readers right", take(okc & okr, 1)),
             ("Prompt-only reader right, reply reader wrong", take(okc & ~okr, 3)),
             ("Prompt-only reader wrong", take(~okc, 3))]
    md = [f"# Result 5 transcript (state {STATE}, decoder split {SPLIT} of 50)", "",
          "Made by `result5_transcript.py`. The reader is pod A's linear decoder. It trains on "
          f"{out['train_prompts']} prompts and guesses the role for {out['test_prompts']} other prompts "
          "(other questions, other wordings). The examples are a fixed-seed sample "
          f"(seed {PICK_SEED}), not a hand pick.", "",
          f"Accuracy on this split: prompt-only {out['accuracy']['prompt_only']:.3f}, reply {out['accuracy']['reply']:.3f}.",
          "", "| Case | Test prompts |", "|---|---|"] + [f"| {k} | {v} |" for k, v in counts.items()] + [""]
    for title, chosen in picks:
        for p in chosen:
            i = idx[p]
            role, wording, question = roles[y[i]], int(w[i]), int(questions[q[i]])
            reps = [rows_r[j] for j in Pr["rows"][i]]
            ids = c3_ids[(role, wording, question)]
            assert all(r["prompt_ids"] == ids for r in reps)
            md += [f"## {title}: true role `{role}` (wording {wording}, question {question})", "",
                   "Prompt-only input, exact text (the role prompt, the question, then the fixed neutral reply):", "",
                   "```text", tok.decode(ids + neutral), "```", "",
                   f"Reader's guess from the prompt-only state: **{roles[pc[p]]}**", ""]
            for r in reps:
                md += [f"Real reply, replicate {r['replicate']}:", "", "```text", tok.decode(r["kept_ids"]), "```", ""]
            md += [f"Reader's guess from the mean state of these {len(reps)} replies: **{roles[pr[p]]}**", ""]
            print("=" * 60)
            print(f"{title} | true {role} | wording {wording} question {question} | "
                  f"prompt-only guess {roles[pc[p]]} | reply guess {roles[pr[p]]}")
            print(repr(tok.decode(ids)))
            print("reply 0:", repr(tok.decode(reps[0]["kept_ids"])))
    (HERE / "result5_transcript.md").write_text("\n".join(md))


if __name__ == "__main__":
    main()
