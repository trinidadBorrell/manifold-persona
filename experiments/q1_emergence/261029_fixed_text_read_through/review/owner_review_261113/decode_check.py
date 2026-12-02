"""Owner review 13/11/2026: role decoding on the first 3 of pod C's 50 splits, base states against word n-grams.
A spot check of results_full_v2.json `pod_a.decoding` (mean over 50 splits: states 0.762, word n-grams 0.797).

    .venv/bin/python -I .../decode_check.py <tokenizer.json>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import recompute as R  # noqa: E402

WORD = dict(analyzer="word", ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)
N_SPLITS, SPLIT_SEED = 3, 20261029


def fit_predict(Xtr, ytr, Xte):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(sc.transform(Xtr), ytr)
    return clf.predict(sc.transform(Xte))


def macro(pred, y):
    return float(np.mean([np.mean(pred[y == k] == k) for k in np.unique(y)]))


def main():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from tokenizers import Tokenizer
    t0 = time.time()
    roles, c, q, w, _ = R.load_meta()
    sel = np.where(c >= 0)[0]
    pid = (c[sel] * 40 + q[sel]) * 5 + w[sel]
    A = sparse.csr_matrix((np.full(len(sel), 0.2), (pid, np.arange(len(sel)))), shape=(len(roles) * 200, len(sel)))
    py, pq, pw = np.arange(len(roles) * 200) // 200, (np.arange(len(roles) * 200) // 5) % 40, np.arange(len(roles) * 200) % 5
    meta = json.loads((R.DATA / "base/pod_a.F1.json").read_text())
    X = np.load(R.DATA / "base/pod_a.F1.reply.npy", mmap_mode="r")[:, meta["layers"]["reply"].index(R.STATE), :]
    P = np.asarray(A @ np.asarray(X, np.float64)[sel])
    tok = Tokenizer.from_file(sys.argv[1])
    z = np.load(R.PODC / "frames_full/frames.npz")
    ids, off = z["pod_a.F2.ids"], z["pod_a.F2.offsets"]
    texts = [tok.decode(ids[off[j] + 1:off[j + 1]].tolist()) for j in sel]
    rng = np.random.default_rng(SPLIT_SEED)
    splits = [(rng.choice(40, 20, replace=False), rng.choice(5, 3, replace=False)) for _ in range(50)][:N_SPLITS]
    out = []
    for qtr, wtr in splits:
        tr = np.isin(pq, qtr) & np.isin(pw, wtr)
        te = ~np.isin(pq, qtr) & ~np.isin(pw, wtr)
        acc_s = macro(fit_predict(P[tr], py[tr], P[te]), py[te])
        train_rows = np.isin(np.arange(len(sel)), A[np.where(tr)[0]].indices)
        v = TfidfVectorizer(**WORD).fit([t for t, k in zip(texts, train_rows) if k])
        T = np.asarray((A @ v.transform(texts)).todense())
        acc_t = macro(fit_predict(T[tr], py[tr], T[te]), py[te])
        out.append(dict(states=acc_s, text_word=acc_t))
        print(out[-1], round(time.time() - t0), "s", flush=True)
    res = dict(note="first 3 of the 50 pod C splits, base states (state 17) against word n-grams",
               splits=out, mean={k: float(np.mean([o[k] for o in out])) for k in out[0]})
    (HERE / "decode_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["mean"]))


if __name__ == "__main__":
    main()
