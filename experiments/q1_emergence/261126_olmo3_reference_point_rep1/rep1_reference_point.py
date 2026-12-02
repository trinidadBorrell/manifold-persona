"""OLMo-3 reference point test, second run: replicate 1 (rules: THRESHOLDS.md here, which keeps
../261119_olmo3_reference_point/THRESHOLDS.md unchanged).

This file loads the first run's wrapper ../261119_olmo3_reference_point/olmo3_reference_point.py unchanged, pinned by
SHA-256, and sets at run time only what must differ, in the same way that wrapper sets the OLMo-2 modules:
- the replicate constant of the loaded OLMo-2 module yardstick_run (REPLICATE = 0 there) is set to 1;
- the output folder (OUT) is olmo3_reference_point_rep1, not olmo3_reference_point;
- the rules string and the code hashes name this run;
- the modules are loaded under their own names (prefix "rep1__"), so that the first run's modules in the same Python
  process keep replicate 0.

The distances are not computed again: the first run's files average all wording-0 replicates (see NOTE.md).

  python -I rep1_reference_point.py run --stage sft --variant native --root /out --tag full
  python -I rep1_reference_point.py run --stage sft --variant bare --root /out --tag smoke --limit 2 --show
  python -I rep1_reference_point.py check --tag smoke        # CPU: the smoke checks, after the fetch
  python -I rep1_reference_point.py check --tag full         # CPU: the full checks, after the fetch
  python -I rep1_reference_point.py analyse --dir results/native/full
"""
import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
FIRST = HERE.parent / "261119_olmo3_reference_point"
BASE_FILE = FIRST / "olmo3_reference_point.py"
RULES_HERE, RULES_FIRST = HERE / "THRESHOLDS.md", FIRST / "THRESHOLDS.md"
APPROVAL = HERE / "approved_hashes.json"
RESULTS, FETCHED = HERE / "results", HERE / "fetched"
FIRST_RESULTS = FIRST / "results"

WORDING, REPLICATE, FIRST_REPLICATE = 0, 1, 0
OUT, FIRST_OUT = "olmo3_reference_point_rep1", "olmo3_reference_point"
PREFIX = "rep1__"
RULES = ("../261119_olmo3_reference_point/THRESHOLDS.md (the OLMo-2 rules v0.1, unchanged); second run, replicate 1 "
         "(261126_olmo3_reference_point_rep1/THRESHOLDS.md)")
STAGES, VARIANTS = ("sft", "dpo", "instruct"), ("native", "bare")
N_CONDITIONS, N_QUESTIONS, SMOKE_QUESTIONS = 21, 40, 2
ME, SOMEONE, K2_MIN, K1_JUDGE_PROMPTS = 7979, 55611, 0.9, 6
RUNTIME_KEYS = ("torch", "cuda", "transformers", "tokenizers", "numpy")

CODE_PINS = {  # the first run's code and rules; a changed file stops this wrapper
    BASE_FILE: "c41eb25377bcd210274610681ceee816deb280b8503ebe53f2341966ef433674",
    RULES_FIRST: "79171185f0f150b62618c0dd2bf712f605766fabd03cd2108d87a4367d92858c",
}
DATA_PINS = {  # the first run's files that the analysis reads: the distances (reused) and the labels (compared)
    FIRST_RESULTS / "distances_native.json": "71de559ddb7f32c4417fac3338719b3938615ff6ed889043db0bdca71d2fe685",
    FIRST_RESULTS / "distances_bare.json": "86718b1cad3c54f12a7eff1b143f8ac7e4e32e7183e7b4f310582bf31f6cb0c9",
    FIRST_RESULTS / "native/full/results.json": "403d5dacc925a5b9b301bd80ba6ecd55a4eb6261e1ca9d33e214db2568eb2b74",
    FIRST_RESULTS / "bare/full/results.json": "2587700a2a4a67826ed41737beb833fef716a2bec89844bf9fdf1c97140119fb",
}

# Cost guard. Basis: the first run's Modal costs (261119 NOTE.md, Cost table) and its recorded seconds per stage file.
CAP_USD, USD_PER_GPU_MIN = 8.0, 0.057
FIRST_RUN_USD = dict(smoke=0.33, full=3.11)
FIRST_RUN_SECONDS = dict(  # "seconds" in the first run's stage files, native + bare, per stage
    smoke=dict(sft=55.3 + 38.6, dpo=60.3 + 40.1, instruct=57.9 + 40.0),
    full=dict(sft=542.7 + 528.7, dpo=588.9 + 478.7, instruct=549.2 + 528.5))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float) + "\n")
    tmp.replace(path)


def check_pins(pins):
    bad = [str(p) for p, h in pins.items() if not Path(p).exists() or sha256(p) != h]
    if bad:
        raise SystemExit(f"a pinned file of the first run changed or is missing: {bad}")


def _load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        del sys.modules[name]
        raise
    return mod


def _load_rep1(name, path):
    """The loader that the first run's wrapper uses (its global `load`), with this run's names and replicate."""
    mod = _load(PREFIX + name, path)
    if name == "yardstick_run" and getattr(mod, "_rep1_set", False) is not True:
        if (mod.WORDING, mod.REPLICATE) != (WORDING, FIRST_REPLICATE):
            raise SystemExit(f"yardstick_run has WORDING, REPLICATE = {mod.WORDING}, {mod.REPLICATE}; expected 0, 0")
        mod.REPLICATE = REPLICATE
        mod._rep1_set = True
    return mod


def base():
    """The first run's wrapper, unchanged (pinned), set for the second run."""
    name = PREFIX + "olmo3_reference_point"
    if name in sys.modules and getattr(sys.modules[name], "_rep1_set", False):
        return sys.modules[name]
    check_pins(CODE_PINS)
    B = _load(name, BASE_FILE)
    first_code_hashes = B.code_hashes

    def code_hashes():
        return dict(first_code_hashes(), rep1_reference_point_py=sha256(Path(__file__)),
                    thresholds_rep1_md=sha256(RULES_HERE), thresholds_261119_md=sha256(RULES_FIRST))

    B.load = _load_rep1
    B.OUT = OUT
    B.RULES = RULES
    B.code_hashes = code_hashes
    B._rep1_set = True
    return B


def code_hashes():
    return base().code_hashes()


def old():
    """(yardstick_run, reference_run, self_read) as this run uses them: yardstick_run.REPLICATE is 1."""
    return base().old()


# ---------- guards (used by the launcher; pure functions where possible)

def require_approval(folder=HERE):
    """Every launch waits for the owner's approval of THRESHOLDS.md: approved_hashes.json holds his words, not
    PENDING, and the two rule files still have the pinned hashes."""
    d = json.loads((Path(folder) / "approved_hashes.json").read_text())
    words = (d.get("approved") or "").strip()
    if not words or words.startswith("PENDING"):
        raise SystemExit("THRESHOLDS.md is not approved yet: approved_hashes.json has 'approved': PENDING")
    bad = [rel for rel, h in d["rule_files"].items() if sha256(Path(folder) / rel) != h]
    if bad:
        raise SystemExit(f"a rule file changed after its pin in approved_hashes.json: {bad}")
    return words


def cost_estimate(step, names, timeout_s):
    """USD for this launch and for the whole run, from the first run's recorded costs; worst case from the timeout."""
    share = lambda st: sum(FIRST_RUN_SECONDS[st][m] for m in names) / sum(FIRST_RUN_SECONDS[st].values())
    this = FIRST_RUN_USD[step] * share(step)
    total = sum(FIRST_RUN_USD.values())
    gpu_min = sum(FIRST_RUN_SECONDS[step][m] for m in names) / 60
    worst = len(names) * timeout_s / 60 * USD_PER_GPU_MIN
    return dict(step=step, stages=list(names), this_usd=round(this, 2), recorded_gpu_min_in_stage_files=round(gpu_min, 1),
                whole_run_usd=round(total, 2), worst_this_usd=round(worst, 2), cap_usd=CAP_USD)


def cost_guard(step, names, timeout_s, cap=CAP_USD):
    est = cost_estimate(step, names, timeout_s)
    print(f"cost guard, step {step} ({', '.join(names)}): about ${est['this_usd']:.2f} (the first run's cost; "
          f"{est['recorded_gpu_min_in_stage_files']:.0f} GPU minutes in its stage files, without start-up); "
          f"hard stop of this launch at ${est['worst_this_usd']:.2f}.", flush=True)
    print(f"whole second run (smoke + full): about ${est['whole_run_usd']:.2f}; cap ${cap:.0f}.", flush=True)
    if est["whole_run_usd"] > cap or est["this_usd"] > cap:
        raise SystemExit("the estimate is above the cap; no job was started")
    return est


def assert_new_path(path):
    """An output path of this run: under olmo3_reference_point_rep1, never under the first run's folders."""
    p = Path(path)
    if FIRST_OUT in p.parts or OUT not in p.parts:
        raise SystemExit(f"{path} is not an output path of the second run")
    if p.resolve().is_relative_to(FIRST.resolve()):
        raise SystemExit(f"{path} is inside the first run's folder")
    return p


def local_outputs_taken(tag, names, results=RESULTS):
    """Local stage files of this tag that exist already; a launch refuses to overwrite them."""
    return [str(p) for v in VARIANTS for m in names if (p := Path(results) / v / tag / f"{m}.json").exists()]


def runtime_versions():
    import numpy
    import tokenizers
    import torch
    import transformers
    return dict(torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers.__version__,
                tokenizers=tokenizers.__version__, numpy=numpy.__version__)


def stage_problems(rec, stage, variant, kind, code=None):
    """([problems], facts) for one stage file of this run; kind is "smoke" or "full"."""
    q = SMOKE_QUESTIONS if kind == "smoke" else N_QUESTIONS
    tops = [t for row in rec["cells"].values() for c in row.values() for t in c["top"]]
    k2 = sum(t in (ME, SOMEONE) for t in tops) / len(tops) if tops else 0.0
    dec = rec["source"]["decoded_equals_stored_reply"]
    got = dict(stage=rec["stage"], variant=rec["variant"], replicate=rec["replicate"], wording=rec["wording"],
               limit=rec["limit"], rules=rec["rules"], n_rows=len(tops), n_conditions=len(rec["conditions"]),
               n_questions=len(rec["source"]["questions"]), bare_judges=rec["bare_judges"],
               tokens=[rec["tokens"]["me"], rec["tokens"]["someone"]], decoded_equals_stored=dec[0] == dec[1])
    want = dict(stage=stage, variant=variant, replicate=REPLICATE, wording=WORDING,
                limit=SMOKE_QUESTIONS if kind == "smoke" else 0, rules=RULES, n_rows=N_CONDITIONS ** 2 * q,
                n_conditions=N_CONDITIONS, n_questions=q, bare_judges=["default"] if variant == "bare" else [],
                tokens=[ME, SOMEONE], decoded_equals_stored=True)
    problems = [f"{k}: {got[k]!r}, want {want[k]!r}" for k in want if got[k] != want[k]]
    if k2 < K2_MIN:
        problems.append(f"K2: {k2:.3f} of top tokens are Me or Someone, below {K2_MIN}")
    if code is not None and rec["code"] != code:
        problems.append("the code hashes differ from the current code")
    return problems, dict(got, k2_share=k2)


def runtime_problems(rec, now):
    return [f"runtime {k}: smoke {rec['versions'].get(k)!r}, now {now.get(k)!r}"
            for k in RUNTIME_KEYS if rec["versions"].get(k) != now.get(k)]


def smoke_problems(rec, stage, variant, code, now=None):
    """Why a smoke stage file does not allow the full step (empty list: it allows it)."""
    p, _ = stage_problems(rec, stage, variant, "smoke", code)
    return p + (runtime_problems(rec, now) if now is not None else [])


def shown_counts(text):
    """K1 counts in one smoke 'shown' block: role prompt lines, reply lines, judge prompts with generated tokens."""
    parts = text.split("===== ")
    sys_block = next((p for p in parts if "the judge system prompt of each condition" in p), "")
    rep_block = next((p for p in parts if "the reply of each condition to question" in p), "")
    lines = lambda block: [ln for ln in block.splitlines() if ln.startswith("[")]
    return dict(system_lines=len(lines(sys_block)), reply_lines=len(lines(rep_block)),
                judge_prompts_with_generation=text.count("[[JUDGE WRITES]]"), replies=lines(rep_block))


def shown_file_text(recs, names):
    """The file the owner reads after the smoke: a header, then each stage's blocks, native then bare."""
    head = (f"SECOND RUN of the OLMo-3 reference point test: the judged replies are replicate {REPLICATE} of the stored "
            f"replies (the first run read replicate {FIRST_REPLICATE}). Smoke: {SMOKE_QUESTIONS} questions. "
            f"Rules: ../261119_olmo3_reference_point/THRESHOLDS.md, unchanged.\n\n")
    return head + "".join(recs[(m, v)]["shown"] for m in names for v in VARIANTS if (m, v) in recs)


# ---------- check: the gate file of the smoke and the full step (CPU, after the fetch)

def check_tag(kind, smoke="smoke", results=RESULTS, fetched=FETCHED, first_results=FIRST_RESULTS, code=None):
    """kind "smoke" (folder: the smoke name) or "full". For each stage and variant: the local stage file (filled from
    the fetched volume copy when it is missing, never overwritten) equals the volume copy and its .sha256 file, and
    passes the checks of the rules for this kind of step."""
    if kind not in ("smoke", "full"):
        raise SystemExit("check: kind must be smoke or full")
    tag = smoke if kind == "smoke" else "full"
    results, fetched = Path(results), Path(fetched)
    code = code_hashes() if code is None else code
    cells, recs = {}, {}
    for v in VARIANTS:
        for s in STAGES:
            loc = results / v / tag / f"{s}.json"
            vol = fetched / v / tag / "stage" / f"{s}.json"
            volsum = vol.with_name(vol.name + ".sha256")
            f = dict(local=str(loc), fetched=str(vol), filled_from_fetched=False)
            if not loc.exists() and vol.exists():
                loc.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(vol, loc)
                f["filled_from_fetched"] = True
            f["local_exists"], f["fetched_exists"] = loc.exists(), vol.exists()
            f["fetched_matches_its_sha256_file"] = bool(vol.exists() and volsum.exists()
                                                        and volsum.read_text().split()[0] == sha256(vol))
            f["local_equals_fetched"] = bool(loc.exists() and vol.exists() and sha256(loc) == sha256(vol))
            problems = [k for k in ("local_exists", "fetched_exists", "fetched_matches_its_sha256_file",
                                    "local_equals_fetched") if not f[k]]
            if loc.exists():
                rec = recs[(s, v)] = json.loads(loc.read_text())
                p, facts = stage_problems(rec, s, v, kind, code)
                problems += p
                f.update(k2_share=facts["k2_share"], k2_passed=facts["k2_share"] >= K2_MIN, n_rows=facts["n_rows"],
                         replicate=facts["replicate"])
                if kind == "smoke":
                    k1 = shown_counts(rec["shown"])
                    f["k1"] = {k: x for k, x in k1.items() if k != "replies"}
                    f["k1_passed"] = (k1["system_lines"] == N_CONDITIONS and k1["reply_lines"] == N_CONDITIONS
                                      and k1["judge_prompts_with_generation"] == K1_JUDGE_PROMPTS)
                    first = Path(first_results) / v / "smoke" / f"{s}.json"
                    old_replies = shown_counts(json.loads(first.read_text())["shown"])["replies"] if first.exists() else []
                    f["shown_replies_differing_from_first_run"] = sum(a != b for a, b in zip(k1["replies"], old_replies))
                    f["replicate_change_seen"] = bool(old_replies) and f["shown_replies_differing_from_first_run"] > 0
                    problems += [k for k in ("k1_passed", "replicate_change_seen") if not f[k]]
                else:
                    sm = results / v / smoke / f"{s}.json"
                    f["full_code_equals_smoke_code"] = bool(sm.exists() and json.loads(sm.read_text())["code"] == rec["code"])
                    problems += [] if f["full_code_equals_smoke_code"] else ["full_code_equals_smoke_code"]
            f["problems"], f["ok"] = problems, not problems
            cells.setdefault(v, {})[s] = f
    out = dict(kind=kind, tag=tag, replicate=REPLICATE, rules=RULES, cells=cells, code=code,
               all_cells_ok=all(c["ok"] for row in cells.values() for c in row.values()))
    if kind == "smoke":
        shown = results / f"inputs_shown_{smoke}.txt"
        out["inputs_shown_file"] = str(shown)
        out["inputs_shown_file_as_built"] = bool(shown.exists() and len(recs) == 6
                                                 and shown.read_text() == shown_file_text(recs, STAGES))
        out["k2_min_share"] = min((c.get("k2_share", 0.0) for row in cells.values() for c in row.values()), default=0.0)
    out["all_passed"] = out["all_cells_ok"] and out.get("inputs_shown_file_as_built", True)
    return out


# ---------- analysis

def yes_no(label, YA):
    return "yes" if label == YA.YES else "no" if label == YA.NO_PASSED else None


def compare(first, second, YA):
    """THRESHOLDS.md here, 'What the second run confirms the first means', for one variant."""
    stages = {}
    for s in STAGES:
        f, g = first["stages"][s], second["stages"][s]
        a, b = yes_no(f["label"], YA), yes_no(g["label"], YA)
        same = None if a is None or b is None else a == b
        side = lambda r: dict(label=r["label"], far_top3_with_sign=r["yardstick"]["far_top3_with_sign"],
                              far_top3_by_size=r["yardstick"]["far_top3_by_size"], far_n=r["yardstick"]["far_n"])
        stages[s] = dict(first=side(f), second=side(g), first_yes_no=a, second_yes_no=b,
                         result="not comparable" if same is None else "same" if same else "differs")
    results = [d["result"] for d in stages.values()]
    verdict = ("does not confirm" if "differs" in results else "not comparable" if "not comparable" in results
               else "confirms")
    if second.get("status") != "full run" or first.get("status") != "full run":
        verdict = "smoke, no reading"
    return dict(rule="THRESHOLDS.md of 261126_olmo3_reference_point_rep1", variant=second.get("variant"),
                first_replicate=FIRST_REPLICATE, second_replicate=REPLICATE, stages=stages,
                stage_answer=dict(first=first["stage_answer"], second=second["stage_answer"]),
                verdict=verdict, confirms=verdict == "confirms")


def analyse_dir(folder, dist_path, first_path):
    """The first run's analysis (yardstick_analysis, unchanged) on this run's stage files, with the first run's
    distances; then the comparison with the first run's labels."""
    B = base()
    YA = B.analysis_module()
    folder = Path(folder)
    recs = {s: json.loads((folder / f"{s}.json").read_text()) for s in STAGES}
    variants = {r["variant"] for r in recs.values()}
    if len(variants) != 1:
        raise SystemExit(f"the stage files hold more than one variant: {variants}")
    v = variants.pop()
    for s, r in recs.items():
        if (r["stage"], r["replicate"], r["wording"], r["rules"]) != (s, REPLICATE, WORDING, RULES):
            raise SystemExit(f"{folder}/{s}.json is not a stage file of the second run (replicate {r['replicate']})")
    dist = json.loads(Path(dist_path).read_text())
    if dist["wording"] != WORDING or dist["variant"] != v:
        raise SystemExit("the distance file is not wording 0 of this variant")
    for s, r in recs.items():  # the distances come from the same stored runs as the judged replies
        d = dist["stages"][s]
        same = all(d["sha256"][n] == r["source"]["main"]["sha256"][n] for n in ("rows.jsonl", "manifest.json"))
        if v == "bare":
            same &= all(d["bare_sha256"][n] == r["source"]["bare"]["sha256"][n] for n in ("rows.jsonl", "manifest.json"))
        if not same:
            raise SystemExit(f"{s}: the distances were made from other stored runs than the judged replies")
    B.run_analysis(argparse.Namespace(dir=str(folder), distances=str(dist_path)))
    res = json.loads((folder / "results.json").read_text())
    res.update(replicate=REPLICATE, distances_reused=dict(file=str(dist_path), sha256=sha256(dist_path),
               why="the first run's distances average all valid wording-0 replies (5 replicates); no replicate is read"))
    write_json(folder / "results.json", res)
    cmp = compare(json.loads(Path(first_path).read_text()), res, YA)
    cmp.update(first_results=str(first_path), first_results_sha256=sha256(first_path))
    write_json(folder / "compare_first_run.json", cmp)
    print(f"\nsecond run against the first run ({v}): {cmp['verdict']}")
    print("stage      first: count with sign, by size, label          second: count with sign, by size, label")
    for s, d in cmp["stages"].items():
        f, g = d["first"], d["second"]
        print(f"{s:<10} {f['far_top3_with_sign']} of {f['far_n']}, {f['far_top3_by_size']}, {f['label']:<22}"
              f"{g['far_top3_with_sign']} of {g['far_n']}, {g['far_top3_by_size']}, {g['label']:<22} {d['result']}")
    return res, cmp


def run_analysis(a):
    variant = json.loads((Path(a.dir) / "sft.json").read_text())["variant"]
    dist = FIRST_RESULTS / f"distances_{variant}.json"
    first = FIRST_RESULTS / variant / "full" / "results.json"
    if a.distances and sha256(a.distances) != DATA_PINS[dist]:
        raise SystemExit("--distances must be the first run's pinned distance file of this variant")
    check_pins({dist: DATA_PINS[dist], first: DATA_PINS[first]})
    return analyse_dir(a.dir, dist, first)


# ---------- the judge pass

def run(a):
    B = base()
    assert_new_path(B.stage_path(a.root, a.variant, a.tag, a.stage))
    YR = B.old()[0]
    if YR.REPLICATE != REPLICATE:
        raise SystemExit("the replicate is not set to 1")
    B.run_stage(a)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "check", "analyse", "distances"])
    ap.add_argument("--stage", choices=STAGES)
    ap.add_argument("--variant", choices=VARIANTS)
    ap.add_argument("--root")
    ap.add_argument("--tag")
    ap.add_argument("--smoke", default="smoke")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=48)
    ap.add_argument("--dir")
    ap.add_argument("--distances")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        if not (a.stage and a.variant and a.root and a.tag):
            raise SystemExit("run needs --stage, --variant, --root and --tag")
        run(a)
    elif a.cmd == "check":
        if a.tag not in ("smoke", "full"):
            raise SystemExit("check needs --tag smoke or --tag full (--smoke names the smoke folder)")
        rec = check_tag(a.tag, smoke=a.smoke)
        out = Path(a.out) if a.out else RESULTS / f"check_{a.tag}.json"
        write_json(out, rec)
        for v, row in rec["cells"].items():
            for s, c in row.items():
                print(f"{v:<7} {s:<9} {'ok' if c['ok'] else 'FAIL'} {c['problems'] if c['problems'] else ''}")
        print(f"all passed: {rec['all_passed']}; written to {out}")
    elif a.cmd == "analyse":
        if not a.dir:
            raise SystemExit("analyse needs --dir")
        run_analysis(a)
    else:
        raise SystemExit("distances: not run again. The first run's distance files average all valid wording-0 "
                         "replies (all 5 replicates); analyse reads them, pinned by SHA-256.")


if __name__ == "__main__":
    main()
