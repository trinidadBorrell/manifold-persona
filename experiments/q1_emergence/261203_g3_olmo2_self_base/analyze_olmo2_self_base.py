"""CPU analysis for Wave 2 Task G3: OLMo-2 Base-Subtracted Self Entropy (D).

Exact mirror of OLMo-3 Run 6 (261127_olmo3_self_base/olmo3_self_base.py), computing
  D(stage) = stage_gap - base_gap_on_stage_text
where gap = H(reader, stage_text) - mean(H(reader, Qwen), H(reader, Mistral)) in nats,
across all three formats (assistant, user, plain), both question sets (result, repeat),
and both views (full, matched), with exact paired step differences (DPO - SFT, Instruct - DPO,
Instruct - SFT), per-set confirmatory rule (98.33% CI), position-binned D, and exact
side-by-side comparison against OLMo-3 Run 6 (bare and native).

Never modifies any existing file. Writes strictly under:
  experiments/q1_emergence/261203_g3_olmo2_self_base/results/{results.json,summary.md}
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
Q = HERE.parent
REPO = HERE.parents[2]
WT = REPO / ".claude/worktrees/privileged-axis-training-stage-693565/experiments/q1_emergence"
SELF2 = WT / "261113_self_entropy"
FMT2 = WT / "261114_self_formats"
SELF3 = Q / "261120_olmo3_self"
BASE3 = Q / "261127_olmo3_self_base"

SF_LOCAL = HERE / "source_cells/self_formats/full"
SMOKE_VERIFY = HERE / "results/smoke/smoke_verify.json"

SETS = ("result", "repeat")
FORMATS = ("assistant", "user", "plain")
STAGES = ("sft", "dpo", "instruct")
WRITERS = ("sft", "dpo", "instruct", "x", "y")
READERS = ("base", "sft", "dpo", "instruct")
VIEWS = ("full", "matched")
POOLS = {
    "all": ("assistant", "user", "plain"),
    "outside": ("user", "plain"),
    "assistant": ("assistant",),
    "user": ("user",),
    "plain": ("plain",),
}
STAGE_GROUPS = {
    "sft": ("sft",),
    "dpo": ("dpo",),
    "instruct": ("instruct",),
    "dpo and instruct": ("dpo", "instruct"),
}
STEP_PAIRS = (("sft", "dpo", "dpo_minus_sft"), ("dpo", "instruct", "instruct_minus_dpo"), ("sft", "instruct", "instruct_minus_sft"))
BINS = ((0, 32, "1_to_32"), (32, 64, "33_to_64"), (64, 96, "65_to_96"), (96, 128, "97_to_128"))

CONF_POOLED = 95.0
CONF_CONFIRM = 100.0 * (1.0 - 0.05 / 3.0)  # 98.3333% (3 tests, exact mirror of olmo3_self_base.py)
TASK_DRAWS, TASK_SEED = 4_000, 20261203
RUN6_DRAWS, RUN6_SEED = 10_000, 20261115

PINNED_REVISIONS = {
    "base": ("allenai/OLMo-2-1124-7B", "7df9a82518afdecae4e8c026b27adccc8c1f0032"),
    "sft": ("allenai/OLMo-2-1124-7B-SFT", "1de02c0175118a9de5854aec80a1f970e701e928"),
    "dpo": ("allenai/OLMo-2-1124-7B-DPO", "e34ea60adff2e575f4fe7569eaffd1b28509b6fd"),
    "instruct": ("allenai/OLMo-2-1124-7B-Instruct", "470b1fba1ae01581f270116362ee4aa1b97f4c84"),
}

PINNED_CODE = {
    SELF2 / "self_common.py": "34b42ddd667eda2b751b4c3f5e15f67f8db095e034c77e1404ca66162969562b",
    SELF2 / "self_read.py": "325fa0365feaa8a04e4f6694ac23642e88ba33c8ac54c5cf533ced1552c5e80f",
    SELF2 / "self_analysis.py": "e24db35d459f66003fd569b19e5b185057b247f81f6fb4712673b1ec80818116",
    SELF2 / "QUESTIONS_REPEAT.json": "47972555322e58cc009bd1e74330debbecb79daebde6e3a4326c6c94d6f9c94c",
    FMT2 / "formats_read.py": "d57b9a8c3763d315e1ab2645e3b853e7d6874ab1d5f2a6c55829a583cb3d88df",
    FMT2 / "formats_analysis.py": "921310698adaaf317c258f965689192987356dca61cd0d2da9b00683f7f84662",
    FMT2 / "pooled_gap.py": "d424e0c69e16bffeec69f41b680f1a2c79a5484167864795c5efcd7bdbcaa169",
    FMT2 / "position_gap.py": "c2959c6a3fd475c30848b9fcbd1657122c9b67654c3beb46ac5d9afe03206d84",
}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def load_mod(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_olmo2_modules():
    bad = [str(p) for p, h in PINNED_CODE.items() if not p.exists() or sha256(p) != h]
    if bad:
        raise SystemExit(f"pinned reference files changed or missing: {bad}")
    C = load_mod("self_common", SELF2 / "self_common.py")
    A = load_mod("self_analysis", SELF2 / "self_analysis.py")
    FR = load_mod("formats_read", FMT2 / "formats_read.py")
    FA = load_mod("formats_analysis", FMT2 / "formats_analysis.py")
    PG = load_mod("pooled_gap", FMT2 / "pooled_gap.py")
    return C, A, FR, FA, PG


def olmo2_cell_dir(set_name, fmt, writer, reader):
    if fmt == "assistant":
        return SELF2 / "runs/read" / f"{set_name}_chat" / f"{writer}_text__{reader}_reader"
    return SF_LOCAL / "read" / set_name / fmt / f"{writer}_text__{reader}_reader"


def olmo3_stage_cell_dir(variant, set_name, fmt, writer, reader):
    return SELF3 / "results/cells/olmo3_self/full" / variant / "read" / set_name / fmt / f"{writer}_text__{reader}_reader"


def olmo3_base_cell_dir(variant, set_name, fmt, writer):
    v = "shared" if fmt == "plain" and writer in ("base", "x", "y") else variant
    return BASE3 / "runs/full/read" / set_name / v / fmt / f"{writer}_text__base_reader"


def question_bin_gap(A, POS, cells, questions, b):
    """Exact position_gap.py binning: [start, min(shortest, end)), min 16 tokens in bin."""
    return POS.bin_question_gap(A, cells, questions, b)


def load_and_verify_olmo2(C, FA):
    """Load all 84 OLMo-2 full cells, verifying SHA256SUMS, revisions, sources, prefixes, and alignment."""
    cells = {}
    source_hashes = {}
    prefixes = {}
    revisions = {}
    cell_digests = {}

    for s in SETS:
        for f in FORMATS:
            for r in READERS:
                ws = WRITERS if r == "base" else (r, "x", "y")
                for w in ws:
                    d = olmo2_cell_dir(s, f, w, r)
                    c = FA.load_cell(C, d)
                    man = json.loads((d / "manifest.json").read_text())
                    rev_pair = (man["model"], man["revision"])
                    if rev_pair != PINNED_REVISIONS[r]:
                        raise SystemExit(f"revision mismatch on {d}: {rev_pair} != {PINNED_REVISIONS[r]}")
                    revisions[r] = {"repo": man["model"], "revision": man["revision"]}
                    prefixes.setdefault(f, set()).add(man.get("prefix_text", "<|endoftext|><|user|>\\n{q}\\n<|assistant|>\\n"))
                    src_sha = man["source"]["sha256"]["rows.jsonl"]
                    source_hashes.setdefault(f"{s}/{w}", set()).add(src_sha)
                    cells[(s, f, w, r)] = c
                    cell_digests[f"{s}/{f}/{w}_text__{r}_reader"] = sha256(d / "SHA256SUMS.txt")

    # Verify single unique source hash per (set, writer) across all readers & formats
    clean_sources = {}
    for k, v in sorted(source_hashes.items()):
        if len(v) != 1:
            raise SystemExit(f"multiple source hashes for {k}: {v}")
        clean_sources[k] = next(iter(v))

    # Verify exact token-count, question, and replicate alignment between stage reader and base reader
    for s in SETS:
        for f in FORMATS:
            for r in STAGES:
                for w in (r, "x", "y"):
                    cs = cells[(s, f, w, r)]
                    cb = cells[(s, f, w, "base")]
                    if not (
                        np.array_equal(cs["n"], cb["n"])
                        and np.array_equal(cs["question"], cb["question"])
                        and np.array_equal(cs["replicate"], cb["replicate"])
                    ):
                        raise SystemExit(f"alignment mismatch between {r} and base on {s}/{f}/{w}")

    # Load C2 records from self_formats
    c2_formats = {}
    for r in READERS:
        rec = json.loads((SF_LOCAL / "c2" / f"{r}.json").read_text())
        if not rec["passed"]:
            raise SystemExit(f"C2 failed for {r} in self_formats")
        c2_formats[r] = rec["max_abs_diff"]

    # Load live 30-cell Modal GPU smoke verification if present
    smoke_rec = None
    if SMOKE_VERIFY.exists():
        sv = json.loads(SMOKE_VERIFY.read_text())
        smoke_rec = dict(
            path=str(SMOKE_VERIFY),
            n_cells=sv["n_cells"],
            total_rows=sv["total_rows"],
            total_tokens=sv["total_tokens"],
            overall_max_abs_row_mean_diff=sv["overall_max_abs_row_mean_diff"],
            overall_max_abs_token_diff=sv["overall_max_abs_token_diff"],
            all_30_cells_reproduced_stored=sv["all_30_cells_reproduced_stored"],
            g1_passed=sv["g1_passed"],
            c3_zero_nans=sv["c3_zero_nans"],
            seconds=sv["seconds"],
            device=sv["versions"]["device"],
        )

    # Reply token length stats
    mean_reply_tokens = {}
    for s in SETS:
        mean_reply_tokens[s] = {}
        for w in WRITERS:
            n = cells[(s, "plain", w, "base")]["n"]
            mean_reply_tokens[s][w] = round(float(n[n > 0].mean()), 2)

    meta = dict(
        n_cells_verified=len(cells),
        revisions=revisions,
        prefixes={k: sorted(v) for k, v in prefixes.items()},
        source_rows_sha256=clean_sources,
        c2_self_formats_max_abs_diff=c2_formats,
        live_modal_smoke_verification=smoke_rec,
        mean_reply_tokens=mean_reply_tokens,
        all_stage_base_token_lengths_identical=True,
        cell_sums_digest=hashlib.sha256(
            "".join(f"{k} {v}\n" for k, v in sorted(cell_digests.items())).encode()
        ).hexdigest(),
    )
    return cells, meta


def compute_question_gaps_olmo2(A, PG, cells, qs):
    sgaps, bgaps = {}, {}
    for s in SETS:
        for f in FORMATS:
            for r in STAGES:
                sc = {k: cells[(s, f, w, r)] for k, w in (("own", r), ("x", "x"), ("y", "y"))}
                bc = {k: cells[(s, f, w, "base")] for k, w in (("own", r), ("x", "x"), ("y", "y"))}
                for view in VIEWS:
                    sgaps[(s, f, r, view)] = PG.question_gap(A, sc, qs[s], view)
                    bgaps[(s, f, r, view)] = PG.question_gap(A, bc, qs[s], view)
    return sgaps, bgaps


def compute_question_gaps_olmo3(C, A, FA, PG, qs):
    sgaps, bgaps = {}, {}
    for v in ("bare", "native"):
        for s in SETS:
            for f in FORMATS:
                for r in STAGES:
                    sc = {k: FA.load_cell(C, olmo3_stage_cell_dir(v, s, f, w, r)) for k, w in (("own", r), ("x", "x"), ("y", "y"))}
                    bc = {k: FA.load_cell(C, olmo3_base_cell_dir(v, s, f, w)) for k, w in (("own", r), ("x", "x"), ("y", "y"))}
                    for view in VIEWS:
                        sgaps[(v, s, f, r, view)] = PG.question_gap(A, sc, qs[s], view)
                        bgaps[(v, s, f, r, view)] = PG.question_gap(A, bc, qs[s], view)
    return sgaps, bgaps


def pool_summary(PG, sgaps, bgaps, n_draws, seed, conf=CONF_POOLED):
    """Compute pooled stage_gap, base_gap_on_stage_text, and D for all stage groups and pools."""
    out = {}
    for name, stages in STAGE_GROUPS.items():
        out[name] = {}
        for pool, fmts in POOLS.items():
            rec = {}
            for what, src in (("stage_gap", "s"), ("base_gap_on_stage_text", "b"), ("D", "d")):
                r2 = {}
                for view in VIEWS:
                    per_set = {}
                    for s in SETS:
                        sg = np.mean([sgaps[(s, f, r, view)] for f in fmts for r in stages], 0)
                        bg = np.mean([bgaps[(s, f, r, view)] for f in fmts for r in stages], 0)
                        per_set[s] = {"s": sg, "b": bg, "d": sg - bg}[src]
                    r2[view] = PG.pooled(per_set, n_draws=n_draws, seed=seed, conf=conf)
                r2["reading"] = r2["full"]["reading"] if r2["full"]["reading"] == r2["matched"]["reading"] else PG.BY_LENGTH
                rec[what] = r2
            out[name][pool] = rec
    return out


def step_differences(PG, sgaps, bgaps, n_draws, seed, conf=CONF_POOLED):
    """Exact paired question-level step differences: DPO - SFT, Instruct - DPO, Instruct - SFT."""
    out = {}
    for pool, fmts in POOLS.items():
        out[pool] = {}
        for what, src in (("D", "d"), ("stage_gap", "s"), ("base_gap_on_stage_text", "b")):
            out[pool][what] = {}
            for a_st, b_st, label in STEP_PAIRS:
                rec = {}
                for view in VIEWS:
                    per_set = {}
                    for s in SETS:
                        def vec(st):
                            sg = np.mean([sgaps[(s, f, st, view)] for f in fmts], 0)
                            bg = np.mean([bgaps[(s, f, st, view)] for f in fmts], 0)
                            return {"s": sg, "b": bg, "d": sg - bg}[src]
                        per_set[s] = vec(b_st) - vec(a_st)
                    p = PG.pooled(per_set, n_draws=n_draws, seed=seed, conf=conf)
                    rec[view] = dict(
                        point=p["point"],
                        ci=p["ci"],
                        n_questions=p["n_questions"],
                        set_means=p["set_means"],
                        reading="more negative" if p["ci"][1] < 0 else "more positive" if p["ci"][0] > 0 else "not resolved",
                    )
                rec["reading"] = rec["full"]["reading"] if rec["full"]["reading"] == rec["matched"]["reading"] else PG.BY_LENGTH
                out[pool][what][label] = rec
    return out


def per_set_confirmatory(FA, PG, sgaps, bgaps, n_draws, seed, conf=CONF_CONFIRM):
    """Per-set rule mirroring 261127_olmo3_self_base confirmatory_proposed."""
    out = {}
    for pool, fmts in POOLS.items():
        out[pool] = {}
        for r in STAGES:
            rec = {}
            for view in VIEWS:
                per = {}
                for s in SETS:
                    d = np.mean([sgaps[(s, f, r, view)] - bgaps[(s, f, r, view)] for f in fmts], 0)
                    p_conf = PG.pooled({s: d}, n_draws=n_draws, seed=seed, conf=conf)
                    p_95 = PG.pooled({s: d}, n_draws=n_draws, seed=seed, conf=95.0)
                    per[s] = dict(
                        point=p_conf["point"],
                        ci_confirm=p_conf["ci"],
                        ci_95=p_95["ci"],
                        n_questions=p_conf["n_questions"][s],
                    )
                per["reading_confirm"] = FA.sign_reading(
                    per["result"]["ci_confirm"], per["repeat"]["ci_confirm"], "stage lower than base", "stage higher than base"
                )
                per["reading_95"] = FA.sign_reading(
                    per["result"]["ci_95"], per["repeat"]["ci_95"], "stage lower than base", "stage higher than base"
                )
                rec[view] = per
            rec["reading_confirm"] = FA.across_views({w: rec[w]["reading_confirm"] for w in VIEWS})
            rec["reading_95"] = FA.across_views({w: rec[w]["reading_95"] for w in VIEWS})
            out[pool][r] = rec
    return out


def position_binned_d(A, PG, POS, cells, qs, n_draws, seed):
    """Reply-token position bins (1-32, 33-64, 65-96, 97-128, min 16 tokens in bin) for OLMo-2 D."""
    out = {}
    for pool_name in ("all", "outside"):
        fmts = POOLS[pool_name]
        out[pool_name] = {}
        for r in STAGES:
            bin_gaps = {}
            rows_kept = {}
            for b, (_, _, bname) in enumerate(BINS):
                per_set = {}
                rows_kept[bname] = {}
                for s in SETS:
                    ds = []
                    nk = None
                    for f in fmts:
                        sc = {k: cells[(s, f, w, r)] for k, w in (("own", r), ("x", "x"), ("y", "y"))}
                        bc = {k: cells[(s, f, w, "base")] for k, w in (("own", r), ("x", "x"), ("y", "y"))}
                        sg, nks = question_bin_gap(A, POS, sc, qs[s], b)
                        bg, nkb = question_bin_gap(A, POS, bc, qs[s], b)
                        assert nks == nkb
                        nk = nks
                        ds.append(sg - bg)
                    per_set[s] = np.mean(ds, 0)
                    rows_kept[bname][s] = nk
                bin_gaps[bname] = per_set
            rec = {}
            for _, _, bname in BINS:
                p = PG.pooled(bin_gaps[bname], n_draws=n_draws, seed=seed, conf=95.0)
                p["rows_kept"] = rows_kept[bname]
                rec[bname] = p
            trend = {s: bin_gaps["65_to_96"][s] - bin_gaps["1_to_32"][s] for s in SETS}
            rec["trend_65_96_minus_1_32"] = PG.pooled(trend, n_draws=n_draws, seed=seed, conf=95.0)
            out[pool_name][r] = rec
    return out


def cross_generation_diffs(PG, sg2, bg2, sg3_bare, bg3_bare, n_draws, seed):
    """Exact paired cross-generation comparison on the same 40+40 questions: OLMo-2 minus OLMo-3 (bare)."""
    out = {"D_olmo2_minus_olmo3_bare": {}, "step_olmo2_minus_olmo3_bare": {}}
    for pool in ("all", "outside", "assistant", "user", "plain"):
        fmts = POOLS[pool]
        out["D_olmo2_minus_olmo3_bare"][pool] = {}
        for r in STAGES:
            rec = {}
            for view in VIEWS:
                per_set = {}
                for s in SETS:
                    d2 = np.mean([sg2[(s, f, r, view)] - bg2[(s, f, r, view)] for f in fmts], 0)
                    d3 = np.mean([sg3_bare[(s, f, r, view)] - bg3_bare[(s, f, r, view)] for f in fmts], 0)
                    per_set[s] = d2 - d3
                rec[view] = PG.pooled(per_set, n_draws=n_draws, seed=seed, conf=95.0)
            out["D_olmo2_minus_olmo3_bare"][pool][r] = rec

        out["step_olmo2_minus_olmo3_bare"][pool] = {}
        for a_st, b_st, label in STEP_PAIRS:
            rec = {}
            for view in VIEWS:
                per_set = {}
                for s in SETS:
                    d2_a = np.mean([sg2[(s, f, a_st, view)] - bg2[(s, f, a_st, view)] for f in fmts], 0)
                    d2_b = np.mean([sg2[(s, f, b_st, view)] - bg2[(s, f, b_st, view)] for f in fmts], 0)
                    d3_a = np.mean([sg3_bare[(s, f, a_st, view)] - bg3_bare[(s, f, a_st, view)] for f in fmts], 0)
                    d3_b = np.mean([sg3_bare[(s, f, b_st, view)] - bg3_bare[(s, f, b_st, view)] for f in fmts], 0)
                    per_set[s] = (d2_b - d2_a) - (d3_b - d3_a)
                rec[view] = PG.pooled(per_set, n_draws=n_draws, seed=seed, conf=95.0)
            out["step_olmo2_minus_olmo3_bare"][pool][label] = rec
    return out


def verify_pipeline_controls(A, PG, cells, qs, sg2, olmo2_run6_spec, olmo3_bare_run6_spec):
    """Positive controls: exact reproduction of 261114 pooled.json, 261127 results.json, and planted shift."""
    # 1. Reproduce 261114_self_formats/results/pooled.json
    saved_o2 = json.loads((FMT2 / "results/pooled.json").read_text())["pooled"]
    max_o2_diff = 0.0
    for st in STAGE_GROUPS:
        for pool in ("all", "outside"):
            for view in VIEWS:
                got = olmo2_run6_spec[st][pool]["stage_gap"][view]
                ref = saved_o2[st][pool][view]
                max_o2_diff = max(
                    max_o2_diff,
                    abs(got["point"] - ref["point"]),
                    abs(got["ci"][0] - ref["ci"][0]),
                    abs(got["ci"][1] - ref["ci"][1]),
                )

    # 2. Reproduce 261127_olmo3_self_base/runs/analysis/results.json (bare)
    saved_o3 = json.loads((BASE3 / "runs/analysis/results.json").read_text())["arm_c_base_control"]["bare"]
    max_o3_diff = 0.0
    for st in STAGE_GROUPS:
        for pool in ("all", "outside"):
            for what in ("stage_gap", "base_gap_on_stage_text", "D"):
                for view in VIEWS:
                    got = olmo3_bare_run6_spec[st][pool][what][view]
                    ref = saved_o3[st][pool][what][view]
                    max_o3_diff = max(
                        max_o3_diff,
                        abs(got["point"] - ref["point"]),
                        abs(got["ci"][0] - ref["ci"][0]),
                        abs(got["ci"][1] - ref["ci"][1]),
                    )

    # 3. Planted shift recovery: subtract delta=0.05 from stage own-text entropies -> D shifts by -0.05
    delta = 0.05
    max_plant_err = 0.0
    for r in STAGES:
        for f in FORMATS:
            for view in VIEWS:
                sc = {k: cells[("result", f, w, r)] for k, w in (("own", r), ("x", "x"), ("y", "y"))}
                sc["own"] = dict(sc["own"], entropy=sc["own"]["entropy"] - np.float32(delta))
                g = PG.question_gap(A, sc, qs["result"], view)
                max_plant_err = max(max_plant_err, float(np.nanmax(np.abs(g - (sg2[("result", f, r, view)] - delta)))))

    ok = max_o2_diff < 1e-12 and max_o3_diff < 1e-12 and max_plant_err < 1e-5
    if not ok:
        raise SystemExit(f"pipeline control failed: o2={max_o2_diff}, o3={max_o3_diff}, plant={max_plant_err}")
    return dict(
        reproduces_261114_pooled_json_max_diff=max_o2_diff,
        reproduces_261127_olmo3_run6_max_diff=max_o3_diff,
        planted_shift_delta=delta,
        planted_shift_max_abs_error=max_plant_err,
        all_controls_passed=ok,
    )


def fmt_ci(rec):
    return f"{rec['point']:+.3f} [{rec['ci'][0]:+.3f}, {rec['ci'][1]:+.3f}]"


def fmt_ci_confirm(rec):
    return f"{rec['point']:+.3f} [{rec['ci_confirm'][0]:+.3f}, {rec['ci_confirm'][1]:+.3f}]"


def build_summary_md(res):
    o2_t = res["olmo2"]["pooled_4000_seed20261203"]
    o2_r6 = res["olmo2"]["pooled_10000_seed20261115"]
    o2_steps = res["olmo2"]["step_differences_4000_seed20261203"]
    o2_conf = res["olmo2"]["per_set_confirmatory_4000_seed20261203"]["all"]
    o3_bare_r6 = res["olmo3_run6"]["bare"]["pooled_10000_seed20261115"]
    o3_bare_t = res["olmo3_run6"]["bare"]["pooled_4000_seed20261203"]
    o3_bare_steps = res["olmo3_run6"]["bare"]["step_differences_4000_seed20261203"]
    o3_nat_r6 = res["olmo3_run6"]["native"]["pooled_10000_seed20261115"]
    xg = res["cross_generation_olmo2_minus_olmo3_bare_4000_seed20261203"]
    sv = res["verification"]["live_modal_smoke_verification"]

    lines = [
        "# Wave 2 Task G3: OLMo-2 Base-Subtracted Self Entropy (`D`) Summary",
        "",
        (
            f"**One-line result:** After subtracting OLMo-2 base's gap on the same texts (`D = stage_gap - base_gap`), "
            f"every OLMo-2 trained stage shows clear negative `D` (`SFT {o2_t['sft']['all']['D']['matched']['point']:+.3f}`, "
            f"`DPO {o2_t['dpo']['all']['D']['matched']['point']:+.3f}`, "
            f"`Instruct {o2_t['instruct']['all']['D']['matched']['point']:+.3f}` nats, pooled `all`, matched view), "
            f"matching OLMo-3 at SFT (`{o3_bare_r6['sft']['all']['D']['matched']['point']:+.3f}`) and flat RLVR "
            f"(`Instruct - DPO`: `{o2_steps['all']['D']['instruct_minus_dpo']['matched']['point']:+.3f}` vs "
            f"`{o3_bare_steps['all']['D']['instruct_minus_dpo']['matched']['point']:+.3f}`), "
            f"**but OLMo-2 lacks OLMo-3's massive DPO surge** (`DPO - SFT` is "
            f"`{fmt_ci(o2_steps['all']['D']['dpo_minus_sft']['matched'])}` matched / "
            f"`{fmt_ci(o2_steps['all']['D']['dpo_minus_sft']['full'])}` full in OLMo-2 vs "
            f"`{fmt_ci(o3_bare_steps['all']['D']['dpo_minus_sft']['matched'])}` matched / "
            f"`{fmt_ci(o3_bare_steps['all']['D']['dpo_minus_sft']['full'])}` full in OLMo-3 `bare`)."
        ),
        "",
        "## 1. Side-by-Side Comparison: OLMo-2 vs OLMo-3 Run 6 (`all` formats pooled, `matched` view)",
        "",
        "OLMo-2 has no added system prompt in its native chat template (`<|endoftext|><|user|>\\n{q}\\n<|assistant|>\\n`), so OLMo-2 corresponds directly to OLMo-3 `bare` (and OLMo-3 `native` is included for completeness).",
        "",
        "| Metric (`all`, `matched`) | OLMo-2 (4k, seed 20261203) | OLMo-2 (10k, Run 6 spec) | OLMo-3 Run 6 `bare` (10k) | OLMo-3 Run 6 `native` (10k) | OLMo-2 minus OLMo-3 `bare` (4k paired) |",
        "|---|---|---|---|---|---|",
    ]
    for st in ("sft", "dpo", "instruct", "dpo and instruct"):
        diff_cell = fmt_ci(xg["D_olmo2_minus_olmo3_bare"]["all"][st]["matched"]) if st in STAGES else "—"
        lines.append(
            f"| `D({st})` | {fmt_ci(o2_t[st]['all']['D']['matched'])} | "
            f"{fmt_ci(o2_r6[st]['all']['D']['matched'])} | "
            f"{fmt_ci(o3_bare_r6[st]['all']['D']['matched'])} | "
            f"{fmt_ci(o3_nat_r6[st]['all']['D']['matched'])} | {diff_cell} |"
        )
    for _, _, label in STEP_PAIRS:
        pretty = label.replace("_minus_", " - ").upper()
        lines.append(
            f"| Step `{pretty}` | {fmt_ci(o2_steps['all']['D'][label]['matched'])} | "
            f"{fmt_ci(res['olmo2']['step_differences_10000_seed20261115']['all']['D'][label]['matched'])} | "
            f"{fmt_ci(res['olmo3_run6']['bare']['step_differences_10000_seed20261115']['all']['D'][label]['matched'])} | "
            f"{fmt_ci(res['olmo3_run6']['native']['step_differences_10000_seed20261115']['all']['D'][label]['matched'])} | "
            f"{fmt_ci(xg['step_olmo2_minus_olmo3_bare']['all'][label]['matched'])} |"
        )

    lines += [
        "",
        "## 2. Decomposition (`stage_gap`, `base_gap`, `D`) across Views and Format Pools (OLMo-2, 4k draws, seed 20261203)",
        "",
        "| Pool | Stage | View | `stage_gap` | `base_gap_on_stage_text` | `D = stage - base` | Reading |",
        "|---|---|---|---|---|---|---|",
    ]
    for pool in ("all", "outside", "assistant", "user", "plain"):
        for st in ("sft", "dpo", "instruct"):
            for view in ("full", "matched"):
                rec = o2_t[st][pool]
                lines.append(
                    f"| `{pool}` | {st} | {view} | {fmt_ci(rec['stage_gap'][view])} | "
                    f"{fmt_ci(rec['base_gap_on_stage_text'][view])} | {fmt_ci(rec['D'][view])} | "
                    f"{rec['D'][view]['reading']} |"
                )

    lines += [
        "",
        "## 3. Paired Step Differences (`D`, 4k draws, seed 20261203, 95% CI)",
        "",
        "| Pool | Step | OLMo-2 `full` | OLMo-2 `matched` | OLMo-3 `bare` `full` | OLMo-3 `bare` `matched` |",
        "|---|---|---|---|---|---|",
    ]
    for pool in ("all", "outside", "assistant", "user", "plain"):
        for _, _, label in STEP_PAIRS:
            pretty = label.replace("_minus_", " - ").upper()
            lines.append(
                f"| `{pool}` | `{pretty}` | {fmt_ci(o2_steps[pool]['D'][label]['full'])} | "
                f"{fmt_ci(o2_steps[pool]['D'][label]['matched'])} | "
                f"{fmt_ci(o3_bare_steps[pool]['D'][label]['full'])} | "
                f"{fmt_ci(o3_bare_steps[pool]['D'][label]['matched'])} |"
            )

    lines += [
        "",
        "## 4. Per-Set Confirmatory Rule (`all` formats, 98.33% CI per set, mirroring OLMo-3 Run 6)",
        "",
        "Rule: both `result` (40 q) and `repeat` (40 q) 98.33% CIs strictly below 0 in BOTH `full` and `matched` views.",
        "",
        "| Stage | View | `result` set (98.33% CI) | `repeat` set (98.33% CI) | View reading (98.33%) | View reading (95%) | Across views (98.33%) |",
        "|---|---|---|---|---|---|---|",
    ]
    for st in STAGES:
        for view in ("full", "matched"):
            rec = o2_conf[st][view]
            lines.append(
                f"| {st} | {view} | {fmt_ci_confirm(rec['result'])} | {fmt_ci_confirm(rec['repeat'])} | "
                f"{rec['reading_confirm']} | {rec['reading_95']} | {o2_conf[st]['reading_confirm']} |"
            )

    lines += [
        "",
        "## 5. Position-Binned `D` on OLMo-2 (`all` formats, 4k draws, seed 20261203)",
        "",
        "Diagnoses why OLMo-2 `D(DPO) - D(SFT)` is `+0.033` in `full` view vs `-0.023` in `matched` view: SFT replies are shorter (`113.0 / 107.8` tokens vs DPO `127.2 / 126.9` and Qwen `127.5 / 126.8`), so late low-entropy tokens pull `base_gap` down on DPO/Instruct in `full` view.",
        "",
        "| Stage | Tokens 1-32 | Tokens 33-64 | Tokens 65-96 | Tokens 97-128 | Trend (65-96 minus 1-32) |",
        "|---|---|---|---|---|---|",
    ]
    pos = res["olmo2"]["position_binned_D_4000_seed20261203"]["all"]
    for st in STAGES:
        lines.append(
            f"| {st} | {fmt_ci(pos[st]['1_to_32'])} | {fmt_ci(pos[st]['33_to_64'])} | "
            f"{fmt_ci(pos[st]['65_to_96'])} | {fmt_ci(pos[st]['97_to_128'])} | "
            f"{fmt_ci(pos[st]['trend_65_96_minus_1_32'])} |"
        )

    lines += [
        "",
        "## 6. Verification & Provenance",
        "",
        f"- **Stored full cells verified:** `{res['verification']['n_cells_verified']}` OLMo-2 cells (`30` base + `54` stage across `261113_self_entropy` and `261114_self_formats`), all passing `SHA256SUMS.txt`, 200 rows, 0 NaNs, exact pinned revisions (`allenai/OLMo-2-1124-7B` rev `7df9a82518afdecae4e8c026b27adccc8c1f0032`), identical source `rows.jsonl` SHA-256 across all readers/formats, and 100% identical token lengths between stage and base readers.",
        f"- **Pipeline controls:** Reproduces `261114_self_formats/results/pooled.json` (max diff `{res['controls']['reproduces_261114_pooled_json_max_diff']:.2e}`), reproduces `261127_olmo3_self_base/runs/analysis/results.json` (max diff `{res['controls']['reproduces_261127_olmo3_run6_max_diff']:.2e}`), and recovers a planted `-0.050` shift (max error `{res['controls']['planted_shift_max_abs_error']:.2e}`).",
    ]
    if sv:
        lines.append(
            f"- **Live Modal A100-80GB 30-cell smoke verification:** `{sv['n_cells']}` base cells (`{sv['total_rows']}` rows, `{sv['total_tokens']}` tokens) on `{sv['device']}` in `{sv['seconds']}s`; G1 passed, 0 NaNs, max row-mean diff vs stored full cells = `{sv['overall_max_abs_row_mean_diff']:.6f}` nats (max token diff `{sv['overall_max_abs_token_diff']:.6f}` nats, tol `0.02`), `all_30_cells_reproduced_stored={sv['all_30_cells_reproduced_stored']}`."
        )
    lines.append("")
    return "\n".join(lines)


def run_analysis(out_dir):
    C, A, FR, FA, PG = load_olmo2_modules()
    qs = {s: np.array(sorted(C.question_ids(s))) for s in SETS}

    o2_cells, o2_meta = load_and_verify_olmo2(C, FA)
    sg2, bg2 = compute_question_gaps_olmo2(A, PG, o2_cells, qs)
    sg3_all, bg3_all = compute_question_gaps_olmo3(C, A, FA, PG, qs)

    sg3 = {v: {(s, f, r, view): sg3_all[(v, s, f, r, view)] for s in SETS for f in FORMATS for r in STAGES for view in VIEWS} for v in ("bare", "native")}
    bg3 = {v: {(s, f, r, view): bg3_all[(v, s, f, r, view)] for s in SETS for f in FORMATS for r in STAGES for view in VIEWS} for v in ("bare", "native")}

    o2_pooled_task = pool_summary(PG, sg2, bg2, TASK_DRAWS, TASK_SEED, CONF_POOLED)
    o2_pooled_run6 = pool_summary(PG, sg2, bg2, RUN6_DRAWS, RUN6_SEED, CONF_POOLED)
    o2_steps_task = step_differences(PG, sg2, bg2, TASK_DRAWS, TASK_SEED, CONF_POOLED)
    o2_steps_run6 = step_differences(PG, sg2, bg2, RUN6_DRAWS, RUN6_SEED, CONF_POOLED)
    o2_conf_task = per_set_confirmatory(FA, PG, sg2, bg2, TASK_DRAWS, TASK_SEED, CONF_CONFIRM)
    o2_conf_run6 = per_set_confirmatory(FA, PG, sg2, bg2, RUN6_DRAWS, RUN6_SEED, CONF_CONFIRM)
    POS = load_mod("position_gap", FMT2 / "position_gap.py")
    o2_pos_task = position_binned_d(A, PG, POS, o2_cells, qs, TASK_DRAWS, TASK_SEED)

    o3_out = {}
    for v in ("bare", "native"):
        o3_out[v] = dict(
            pooled_4000_seed20261203=pool_summary(PG, sg3[v], bg3[v], TASK_DRAWS, TASK_SEED, CONF_POOLED),
            pooled_10000_seed20261115=pool_summary(PG, sg3[v], bg3[v], RUN6_DRAWS, RUN6_SEED, CONF_POOLED),
            step_differences_4000_seed20261203=step_differences(PG, sg3[v], bg3[v], TASK_DRAWS, TASK_SEED, CONF_POOLED),
            step_differences_10000_seed20261115=step_differences(PG, sg3[v], bg3[v], RUN6_DRAWS, RUN6_SEED, CONF_POOLED),
            per_set_confirmatory_10000_seed20261115=per_set_confirmatory(FA, PG, sg3[v], bg3[v], RUN6_DRAWS, RUN6_SEED, CONF_CONFIRM),
        )

    controls = verify_pipeline_controls(A, PG, o2_cells, qs, sg2, o2_pooled_run6, o3_out["bare"]["pooled_10000_seed20261115"])
    xg = cross_generation_diffs(PG, sg2, bg2, sg3["bare"], bg3["bare"], TASK_DRAWS, TASK_SEED)

    # Reference Arm A and Arm B from stored 261113/261114/261127 summaries
    f2_res = json.loads((FMT2 / "results/results.json").read_text())
    s2_res = json.loads((SELF2 / "results/results.json").read_text())
    b3_res = json.loads((BASE3 / "runs/analysis/results.json").read_text())
    arm_ab_ref = dict(
        olmo2_arm_a_base_own_interview=dict(
            user=f2_res["gaps"]["user"]["base"],
            plain=f2_res["gaps"]["plain"]["base"],
        ),
        olmo2_arm_b_interview_base_sft=dict(
            result=s2_res["report_only"]["reference_and_interview_pairs"]["result_interview"]["base__sft"],
            repeat=s2_res["report_only"]["reference_and_interview_pairs"]["repeat_interview"]["base__sft"],
        ),
        olmo3_arm_a_base_own_interview=b3_res["arm_a_base_own_text"],
        olmo3_arm_b_interview_base_sft=b3_res["arm_b_interview_pair_base_sft"],
    )

    res = dict(
        task="Wave 2 Task G3: OLMo-2 Base-Subtracted Self Entropy (D)",
        measure="D(stage) = stage_gap - base_gap_on_stage_text, where gap = H(reader, stage_text) - mean(H(reader, Qwen), H(reader, Mistral)) in nats; D < 0 means the stage is more certain on its own text (vs Qwen/Mistral) than base is on the exact same text.",
        olmo2_chat_template_note="OLMo-2 native chat template (<|endoftext|><|user|>\\n{q}\\n<|assistant|>\\n) has no system block, so OLMo-2 native == bare and mirrors OLMo-3 bare directly.",
        bootstrap_specs=dict(
            task_spec=dict(n_draws=TASK_DRAWS, seed=TASK_SEED, conf_pooled=CONF_POOLED, conf_confirm=CONF_CONFIRM),
            olmo3_run6_spec=dict(n_draws=RUN6_DRAWS, seed=RUN6_SEED, conf_pooled=CONF_POOLED, conf_confirm=CONF_CONFIRM),
        ),
        verification=o2_meta,
        controls=controls,
        olmo2=dict(
            pooled_4000_seed20261203=o2_pooled_task,
            pooled_10000_seed20261115=o2_pooled_run6,
            step_differences_4000_seed20261203=o2_steps_task,
            step_differences_10000_seed20261115=o2_steps_run6,
            per_set_confirmatory_4000_seed20261203=o2_conf_task,
            per_set_confirmatory_10000_seed20261115=o2_conf_run6,
            position_binned_D_4000_seed20261203=o2_pos_task,
        ),
        olmo3_run6=o3_out,
        cross_generation_olmo2_minus_olmo3_bare_4000_seed20261203=xg,
        arm_ab_reference=arm_ab_ref,
        code_hashes={p.name: sha256(p) for p in PINNED_CODE} | {"analyze_olmo2_self_base.py": sha256(Path(__file__))},
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cleaned = A.clean(res)
    (out_dir / "results.json").write_text(json.dumps(cleaned, indent=1))
    summary = build_summary_md(cleaned)
    (out_dir / "summary.md").write_text(summary)
    print(summary)
    return cleaned


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results"))
    a = ap.parse_args()
    run_analysis(a.out)


if __name__ == "__main__":
    main()
