"""Evidence of the order self_olmo3: a free re-read of the saved OLMo-3 Self run (../261120_olmo3_self/). CPU only.

No model, no network. It reads the run's code, logs and result files, and the frozen OLMo-2 rule files that the run
reuses, and writes one JSON file with the facts that each gate of the order needs. It computes no new statistic.
The one derived reading is the v0.2 rule "full and matched differ -> depends on length", applied to the readings
that results/pooled.json holds.

  python -I evidence_self_olmo3.py --out state/self_olmo3/evidence.json
"""
import argparse
import hashlib
import importlib.util
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RUN = REPO / "experiments/q1_emergence/261120_olmo3_self"
RES = RUN / "results"
CELLS = RES / "cells/olmo3_self/full"
WT = REPO / ".claude/worktrees/privileged-axis-training-stage-693565/experiments/q1_emergence"
FMT_RULES = WT / "261114_self_formats/THRESHOLDS.md"
FMT_NOTE = WT / "261114_self_formats/NOTE.md"
SELF_RULES = WT / "261113_self_entropy/THRESHOLDS.md"
STAGES_JSON = REPO / "experiments/q1_emergence/261118_olmo3_stages/stages_olmo3.json"
STAGE_POOLS = ("sft", "dpo", "instruct", "dpo and instruct")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def wrapper():
    """The run's wrapper, loaded for its pins only (its top level imports json, numpy and the standard library)."""
    spec = importlib.util.spec_from_file_location("olmo3_self_pins", RUN / "olmo3_self.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def line(path, n):
    return Path(path).read_text().splitlines()[n - 1]


def cell_dirs():
    return sorted(p.parent for p in CELLS.rglob("SHA256SUMS.txt"))


def inputs(W):
    out = {}
    shown = RES / "inputs_shown_read-smoke.txt"
    out["inputs_shown_file_exists"] = shown.exists()
    heads = [h for h in shown.read_text().splitlines() if h.startswith("===== ")] if shown.exists() else []
    kinds = {}
    for h in heads:
        p = [x.strip() for x in h.strip("= ").split("|")]
        kinds.setdefault(" | ".join(p[:5]), 0)
        kinds[" | ".join(p[:5])] += 1
    out["inputs_shown_blocks"] = len(heads)
    out["inputs_shown_kinds"] = sorted(kinds)
    out["inputs_shown_per_kind_min"] = min(kinds.values()) if kinds else 0
    out["inputs_shown_rule_C1_per_kind"] = 2
    out["inputs_shown_rule_C1_text"] = line(FMT_RULES, 63)
    out["inputs_shown_y_text"] = any("| y text" in h for h in heads)
    out["inputs_shown_repeat_set"] = any("| repeat |" in h for h in heads)
    out["owner_read_of_smoke_inputs_recorded"] = False
    out["owner_read_note"] = ("No note, rule file or record in ../261120_olmo3_self/ says that the owner read the smoke "
                              "inputs. The smoke app ended and the full read started within minutes (times below).")
    times = {}
    for name in ("gen.log", "read_smoke.log", "read_full.log"):
        m = re.findall(r"\[modal-client\] (\S+) Timed out", (RUN / name).read_text())
        times[name] = m[-1] if m else None
    out["log_end_times"] = times
    code = (RUN / "modal_self.py").read_text() + (RUN / "olmo3_self.py").read_text()
    out["launcher_mentions_rule_files"] = [w for w in ("THRESHOLDS", "approved_hashes", "NOTE.md") if w in code]
    out["launcher_has_rule_hash_check"] = bool(out["launcher_mentions_rule_files"])
    out["launcher_has_smoke_before_full_check"] = False
    out["launcher_has_own_read_gate"] = False
    out["launcher_note"] = ("Agent read of modal_self.py main(), lines 138 to 152: step 'read' calls read_job.map at "
                            "once. No line reads the smoke output, a smoke flag or an owner record first. "
                            "olmo3_self.py check_old_code pins code files only, not a rule file.")
    pins = {}
    for p, h in W.OLD_CODE.items():
        now = sha256(p) if Path(p).exists() else "missing"
        pins[Path(p).name] = dict(pin=h, now=now, match=now == h)
    out["pinned_code"] = pins
    out["all_pinned_code_matches"] = all(v["match"] for v in pins.values())
    wrapper_now = sha256(RUN / "olmo3_self.py")
    stages = {e["stage"]: e for e in json.loads(STAGES_JSON.read_text())["7b"]}
    dirs = cell_dirs()
    sums_ok, code_ok, wrap_ok, xy_ok, own_ok, limit_ok, aligned = [], [], [], [], [], [], []
    groups = {}
    for d in dirs:
        sums = dict(reversed(x.split("  ", 1)) for x in (d / "SHA256SUMS.txt").read_text().splitlines())
        sums_ok.append(all(sha256(d / n) == h for n, h in sums.items()) and len(sums) == 3)
        man = json.loads((d / "manifest.json").read_text())
        code_ok.append(all(man["code"].get(Path(p).name) == h for p, h in W.OLD_CODE.items()))
        wrap_ok.append(man["code"].get("olmo3_self_py") == wrapper_now)
        limit_ok.append(man["limit"] == 0)
        if man["writer"] in ("x", "y"):
            xy_ok.append(man["source"]["sha256"]["rows.jsonl"] == W.XY_ROWS_SHA[(man["set"], man["writer"])])
        else:
            e = stages[man["writer"]]
            own_ok.append(man["writer"] == man["reader"] and (man["source"]["model"], man["source"]["revision"]) ==
                          (e["repo"], e["revision"]) and (man["model"], man["revision"]) == (e["repo"], e["revision"]))
        keys = json.loads((d / "keys.json").read_text())
        qr = [tuple(json.loads(k)[3:5]) for k in keys["keys"]]
        groups.setdefault((man["variant"], man["set"], man["format"], man["reader"]), {})[
            "own" if man["writer"] not in ("x", "y") else man["writer"]] = qr
    for g in groups.values():
        aligned.append(set(g) == {"own", "x", "y"} and g["own"] == g["x"] == g["y"])
    out.update(n_cells=len(dirs), n_cell_groups=len(groups),
               all_cell_checksums_match=all(sums_ok), all_cells_code_equal_pins=all(code_ok),
               all_cells_wrapper_hash_equal_current=all(wrap_ok), wrapper_sha256_now=wrapper_now,
               xy_sources_equal_pins=bool(xy_ok) and all(xy_ok), n_xy_cells=len(xy_ok),
               own_sources_pinned_model=bool(own_ok) and all(own_ok), n_own_cells=len(own_ok),
               all_cells_full_rows_limit_0=all(limit_ok), all_cells_aligned=bool(aligned) and all(aligned),
               alignment_note="own, X and Y cells of each variant, set, format and reader hold the same "
                              "(question, replicate) sequence (keys.json); rule C3, formats THRESHOLDS line 65")
    tol = re.search(r"HEAD_TOL = dict\(max=([\d.]+), mean=([\d.]+)\)", (W.SELF2 / "self_read.py").read_text())
    vals = re.findall(r"float32 head against the model's own logits: max ([\d.]+), mean ([\d.]+)",
                      (RUN / "read_full.log").read_text())
    mx = max(float(a) for a, _ in vals) if vals else None
    mn = max(float(b) for _, b in vals) if vals else None
    out["head_check"] = dict(lines_in_read_full_log=len(vals), largest_max=mx, largest_mean=mn,
                             tol_max=float(tol.group(1)), tol_mean=float(tol.group(2)))
    out["head_check_within_tol"] = bool(vals) and len(vals) == len(dirs) and mx <= float(tol.group(1)) and \
        mn <= float(tol.group(2))
    out["c2_same_reader_check_ran"] = False
    out["c2_rule_text"] = line(FMT_RULES, 64)
    out["c2_note"] = ("No step of olmo3_self.py re-reads stored own replies and compares them with stored entropy "
                      "values. No c2 file is in results/. Rule line 67: 'A failed check gives no reading.'")
    return out, groups, dirs


def behaviour(dirs):
    gs = json.loads((RES / "gen_summary.json").read_text())
    gen = {f"{s}/{v}": dict(n=x["n"], valid=x["valid"], stops=x["stops"]) for s, vs in gs.items() for v, x in vs.items()}
    cells, tokens = {}, {}
    for d in dirs:
        man = json.loads((d / "manifest.json").read_text())
        keys = json.loads((d / "keys.json").read_text())
        w = "own" if man["writer"] not in ("x", "y") else man["writer"]
        cells[str(d.relative_to(CELLS))] = dict(n_rows=man["n_rows"], n_valid=man["n_valid"])
        if man["format"] == "plain":
            n = keys["n_tokens"]
            tokens[f"{man['variant']}/{man['set']}/{man['reader']} reader/{w} text"] = round(sum(n) / len(n), 1)
    shares = [c["n_valid"] / c["n_rows"] for c in cells.values()]
    pooled = json.loads((RES / "pooled.json").read_text())
    nq = [p["n_questions"] for v in pooled["variants"].values() for p in v["pooled"].values()]
    return dict(gen_repeat_set=gen,
                gen_min_valid_share=min(x["valid"] / x["n"] for x in gen.values()),
                gen_note="gen_summary.json covers the repeat set only (new rows). The result-set own rows come from "
                         "the 261118 main and bare grids on the Modal volume; their stop reasons are not in a local file.",
                result_set_stop_reasons_local=False,
                n_cells=len(cells), n_rows_all_cells_200=all(c["n_rows"] == 200 for c in cells.values()),
                min_valid_share_cells=min(shares),
                n_rows_rule_text=line(FMT_RULES, 35),
                n_questions_each_set_40=all(q == {"result": 40, "repeat": 40} for q in nq),
                mean_reply_tokens_plain_format=tokens,
                threshold_set_by_owner=False,
                threshold_note="No rule file of this run or of OLMo-2 sets a minimum share of valid replies or a "
                               "limit on stop reasons for the Self test. The owner has not set this number.")


def power():
    return dict(power_check_ran=False, power_file_in_run=any(RES.glob("power*")),
                rule_names_power_check_for_this_measure=False,
                note=("No power check ran for the OLMo-3 run (no power file, no power code in olmo3_self.py). The "
                      "formats rules v0.1 to v0.3 name none. The self-entropy rules v0.4 name one (line 98) for the "
                      "pair gap I(a, b), not for this own-minus-other gap."),
                self_rules_power_line=line(SELF_RULES, 98))


def controls(pooled):
    rows, same_view, same_sign = {}, [], []
    for v, rec in pooled["variants"].items():
        for st in STAGE_POOLS:
            for pool in ("all", "outside"):
                full, mat = rec["pooled"][f"{st}|{pool}|full"], rec["pooled"][f"{st}|{pool}|matched"]
                combined = full["reading"] if full["reading"] == mat["reading"] else "depends on length"
                rows[f"{v}|{st}|{pool}"] = dict(full=full["reading"], matched=mat["reading"], combined=combined)
                if pool == "all":
                    same_view.append(full["reading"] == mat["reading"])
                    sm = mat["set_means"]
                    same_sign.append((sm["result"] > 0) == (sm["repeat"] > 0))
    return dict(positive_control_exists=False,
                positive_control_rule_text=line(FMT_RULES, 83),
                positive_control_owner_decision=line(FMT_RULES, 124),
                positive_control_note=("The control of addition v0.4 (Qwen and Mistral as readers) was dropped by "
                                       "the owner before any run. The OLMo-3 run has no control either. The OLMo-2 "
                                       "Assistant-turn control I(X, Y) = +0.093 (NOTE line 99) is an OLMo-2 pair "
                                       "gap with X and Y as readers; X and Y are not readers in this run."),
                olmo2_note_line_99=line(FMT_NOTE, 99),
                matched_view_computed=all(f"{st}|all|matched" in r["pooled"] for r in pooled["variants"].values()
                                          for st in STAGE_POOLS),
                full_and_matched_same_reading_pooled_all=all(same_view),
                length_rule_text=line(FMT_RULES, 104),
                readings_full_matched_combined=rows,
                combined_note="'combined' is computed here by the v0.2 rule (line 104). results/pooled.json holds the "
                              "full and matched readings but not the combined one.",
                repeat_set_present=all(r["pooled"][f"{st}|all|matched"]["n_questions"].get("repeat") == 40
                                       for r in pooled["variants"].values() for st in STAGE_POOLS),
                repeat_set_means_same_sign_pooled_all_matched=all(same_sign),
                pooled_rule_reads_repeat_separately=False,
                repeat_note=("Rule v0.2 (line 101) pools the result and repeat sets into one interval, so the pooled "
                             "reading has no reading of its own for the repeat set. The self-entropy rules (line 125) "
                             "confirm a reading only when both sets give it. The set means are reported."))


def read(pooled):
    vals = {}
    for v, rec in pooled["variants"].items():
        for st in STAGE_POOLS:
            p = rec["pooled"][f"{st}|all|matched"]
            vals[f"{v}|{st}"] = dict(point=round(p["point"], 4), ci=[round(x, 4) for x in p["ci"]],
                                     set_means={k: round(x, 4) for k, x in p["set_means"].items()},
                                     reading=p["reading"])
    own_files = sorted(x.name for x in RUN.iterdir() if x.is_file())
    return dict(run_folder_files=own_files,
                frozen_rule_for_this_run_exists=(RUN / "THRESHOLDS.md").exists(),
                note_for_this_run_exists=(RUN / "NOTE.md").exists(),
                confirmatory_test_defined=False,
                olmo2_rules_status_line_5=line(FMT_RULES, 5),
                olmo2_pooled_rule_line_105=line(FMT_RULES, 105),
                pooled_json_has_rules_field="rules" in pooled or "status" in pooled,
                pooled_json_note=pooled["note"],
                pooled_all_matched=vals,
                all_pooled_all_matched_have_reading=all(x["reading"] for x in vals.values()),
                note=("No THRESHOLDS.md and no NOTE.md in ../261120_olmo3_self/. The OLMo-2 formats rules are "
                      "exploratory (line 5) and the pooled addition is post hoc (line 105). No frozen rule defines "
                      "a confirmatory test for this run."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    W = wrapper()
    pooled = json.loads((RES / "pooled.json").read_text())
    inp, _, dirs = inputs(W)
    res = dict(source="OLMo-3 Self run ../261120_olmo3_self (saved files only); OLMo-2 rule files in the "
                      "privileged-axis worktree", inputs=inp, behaviour=behaviour(dirs), power=power(),
               controls=controls(pooled), read=read(pooled))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    for k in ("inputs", "behaviour", "power", "controls", "read"):
        flat = {x: y for x, y in res[k].items() if isinstance(y, (bool, int, float))}
        print(f"{k}: {flat}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
