"""Free evidence step of the order position_olmo3: read the saved OLMo-3 Position files, CPU only, no model.

It reruns nothing. It reads the result files of ../261120_olmo3_position/results/, the run logs, the HF receipt of
the OLMo-3 stage runs and the role-play read in ../261118_olmo3_stages/NOTE.md, and writes one JSON file with the
facts that the gates inputs, behaviour, power, controls and read need.

Rules: ../261112_stage_own_replies/THRESHOLDS.md v1.2 (the OLMo-3 run uses them unchanged) and the C0 rule of
../261113_reply_length_control/THRESHOLDS.md. This file sets no threshold. Where no rule sets a number that a gate
needs, it writes the measured number and a field threshold_set_by_owner = false.

  python -I evidence_position_olmo3.py --out state/position_olmo3/evidence.json
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
Q = REPO / "experiments/q1_emergence"
POS = Q / "261120_olmo3_position"
RES = POS / "results"
STAGES = ("sft", "dpo", "instruct")
VIEWS = ("full", "first16")
STATE = "s17"  # hidden state 17, the primary state (THRESHOLDS v1.2 line 61)
# the code names that the result files record, and the files on this VM they stand for
CODE_PATHS = {
    "analysis_v12.py": Q / "261112_stage_own_replies/analysis_v12.py",
    "check_role_count.py": Q / "261112_free_checks/check_role_count.py",
    "check3_lu_scale.py": Q / "261112_free_checks/check3_lu_scale.py",
    "poda_analysis.py": Q / "261029_instruct_persona_map/analysis.py",
    "maps.py": Q / "261029_fixed_text_read_through/maps.py",
    "persona_axes.py": Q / "261112_han_reanalysis/data/han_repo/src/persona_shift/persona_axes.py",
    "olmo3_position_py": POS / "olmo3_position.py",
    "stages_olmo3_json": Q / "261118_olmo3_stages/stages_olmo3.json",
    "hf_receipt_261119_json": Q / "261118_olmo3_stages/hf_receipt_261119.json",
}
LENGTH_CODE = {"length_control_py": Q / "261113_reply_length_control/length_control.py",
               "rows_py": REPO / "src/manifold_persona/rows.py"}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rj(p):
    return json.loads(Path(p).read_text())


def inputs(length, prep, power, results, bare, sources):
    out = {}
    # C0 state reconstruction, each stage and variant (length-control THRESHOLDS line 24)
    c0 = {}
    for s in STAGES:
        for v in ("main", "bare"):
            x = length[s][v]
            c0[f"{s}_{v}"] = dict(passed=bool(x["check"]["passed"]), manifest_check_passed=bool(x["manifest"]["check_passed"]),
                                  n_rows=x["manifest"]["n_rows"], limit=x["manifest"]["limit"],
                                  cells={k: dict(min_cos=c["min_cos"], median_cos=c["median_cos"],
                                                 median_rel_norm=c["median_rel_norm"]) for k, c in x["check"]["cells"].items()})
    log = (POS / "length_full.log").read_text()
    out["c0"] = dict(by_run=c0, rule=length["sft"]["main"]["check"]["rule"], n_runs=len(c0),
                     all_passed=all(x["passed"] and x["manifest_check_passed"] and x["limit"] == 0 for x in c0.values()),
                     main_rows_21000=all(c0[f"{s}_main"]["n_rows"] == 21000 for s in STAGES),
                     bare_rows_200=all(c0[f"{s}_bare"]["n_rows"] == 200 for s in STAGES),
                     log_c0_pass_lines=len(re.findall(r"^\w+ (main|bare): \d+ rows, C0 PASS", log, re.M)),
                     log_c0_fail_lines=len(re.findall(r"C0 FAIL", log)))
    # first16 support on the common mask (rules line 69) and NaN counts against support.json (line 68)
    sup = prep["first16"]["support"]
    nan_eq = {s: prep["first16"]["n_finite"][s] == length[s]["main"]["support"]["first16"]["n_finite_rows"] for s in STAGES}
    out["first16"] = dict(support_passed=bool(sup["passed"]), n_failures=sup["n_failures"],
                          min_rows_per_cloud_wording=sup["min_rows_per_cloud_wording"], n_common=prep["first16"]["n_common"],
                          n_finite=prep["first16"]["n_finite"], finite_count_equals_support_json=nan_eq,
                          finite_counts_all_equal=all(nan_eq.values()))
    # row keys (rules line 67): the three stages' keys.json have one hash; prep checks rows.jsonl against them
    kh = {s: prep["inputs_sha256"][f"/out/olmo3_position/length/main/{s}/keys.json"] for s in STAGES}
    out["keys"] = dict(keys_json_sha256=kh, keys_json_identical=len(set(kh.values())) == 1,
                       note="analysis_v12.prep runs check_keys and check_first16 before it writes prep.json "
                            "(analysis_v12.py lines 463-474). That prep.json exists is the record of those checks (inferred).")
    # SHA-256 of every input against its HF receipt (rules line 66)
    rec = {f["source"]: f for f in rj(CODE_PATHS["hf_receipt_261119_json"])["files"]}
    stage_in = {k: v for k, v in prep["inputs_sha256"].items() if k.startswith("/out/olmo3_stages/")}
    length_in = {k: v for k, v in prep["inputs_sha256"].items() if k.startswith("/out/olmo3_position/")}
    st_match = {k: bool(k in rec and rec[k]["match"] and rec[k]["sha256"] == v) for k, v in stage_in.items()}
    receipts_here = sorted(p.name for p in POS.rglob("hf_receipt*"))
    out["hf_receipt"] = dict(
        n_inputs=len(prep["inputs_sha256"]), n_stage_run_inputs=len(stage_in), n_stage_run_inputs_match=sum(st_match.values()),
        stage_run_inputs_match=all(st_match.values()) and len(stage_in) == 9,
        n_length_inputs=len(length_in), n_length_inputs_in_a_receipt=sum(k in rec for k in length_in),
        length_inputs_in_hf_receipt=bool(length_in) and all(k in rec for k in length_in),
        receipt_files_in_position_folder=receipts_here,
        note="The 9 stage-run inputs are in hf_receipt_261119.json. The 12 length-control outputs (first16_acts.npy, "
             "keys.json, support.json, manifest.json) have no HF receipt; the wrapper checks them against their own "
             "SHA256SUMS.txt only (olmo3_position.py line 160).")
    # one run: the same fingerprint and code hashes in every result file
    fps = dict(prep=prep["fingerprint"], power=power["fingerprint"], results=results["fingerprint"],
               bare=bare["native_fingerprint"])
    src_fp = {n: s["fingerprint"] for n, s in sources.items()}
    out["fingerprint"] = dict(by_file=fps, value=prep["fingerprint"], n_sources=len(sources),
                              n_sources_same=sum(v == prep["fingerprint"] for v in src_fp.values()),
                              all_equal=len(set(fps.values()) | set(src_fp.values())) == 1 and len(sources) == 30)
    codes = [prep["code"], power["code"], results["code"], bare["code"]] + [s["code"] for s in sources.values()]
    disk = {k: sha256(p) for k, p in CODE_PATHS.items()}
    bad = sorted(k for k in CODE_PATHS if prep["code"].get(k) != disk[k])
    lbad = sorted(f"{s}_{v}:{k}" for s in STAGES for v in ("main", "bare") for k, p in LENGTH_CODE.items()
                  if length[s][v]["manifest"]["code"].get(k) != sha256(p))
    out["code"] = dict(same_in_every_result_file=all(c == prep["code"] for c in codes),
                       recorded_equals_files_on_disk=not bad and set(prep["code"]) == set(CODE_PATHS), mismatches=bad,
                       length_code_equals_files_on_disk=not lbad, length_mismatches=lbad,
                       modal_position_py_sha256=sha256(POS / "modal_position.py"),
                       note="No result file records the hash of modal_position.py; it is pinned by the order only.")
    out["runs_finished"] = dict(
        measure_log_app_completed="App completed" in (POS / "measure.log").read_text(),
        bare_log_app_completed="App completed" in (POS / "bare.log").read_text(),
        power_log_app_completed="App completed" in (POS / "power.log").read_text(),
        power_log_sources_30="sources to run: 30 of 30" in (POS / "power.log").read_text())
    out["n_valid"] = prep["n_valid"]
    out["rules"] = prep["rules"]
    return out


def behaviour(results):
    note = (Q / "261118_olmo3_stages/NOTE.md").read_text().splitlines()
    head = [i + 1 for i, l in enumerate(note) if l.startswith("| Stage | Plays the role (of 19 non-default)")]
    plays, lines = {}, {}
    for i, l in enumerate(note):
        m = re.match(r"^\| (SFT|DPO|Instruct) \| about (\d+) \|", l)
        if m:
            plays[m.group(1).lower()] = int(m.group(2))
            lines[m.group(1).lower()] = i + 1
    read = dict(found=bool(head) and set(plays) == set(STAGES), source="261118_olmo3_stages/NOTE.md",
                header_line=head[0] if head else None, lines=lines, plays_of_19_non_default=plays,
                quote_before_table="My read of the 20 raw_read.md transcripts per main run. ... This is my read, not a judge",
                reader_note="The NOTE is written in the owner's first person and says 'my read, not a judge'. "
                            "The files do not say more about who read the transcripts. Not verified.",
                approximate=True)
    d2 = {}
    for s in STAGES:
        for v in VIEWS:
            g = results["report_only"]["sources"][f"{s}_{v}_{STATE}"]["map_gate"]
            d2[f"{s}_{v}"] = dict(raw_r=g["raw_r"], lo=g["lo"], hi=g["hi"], passed=bool(g["passed"]))
    return dict(role_play_read=read, threshold_set_by_owner=False,
                threshold_note="No rule file sets how many roles must play their role before Position is read. "
                               "261118_olmo3_stages/THRESHOLDS.md says no pass rule was set before that run.",
                d2=d2, d2_floor_from_rules=0.5, d2_n_pass=sum(x["passed"] for x in d2.values()), d2_n=len(d2),
                d2_all_pass=all(x["passed"] for x in d2.values()))


def power_ev(power):
    gated = power["gated_sources"]
    p1 = {k: {d: dict(moved_signed=x["moved_signed"], within_10pct=x["within_10pct"],
                      spread_unchanged=x["spread_unchanged"]) for d, x in power["P1"][k].items()} for k in gated}
    p2 = {k: {d: dict(spread_moved=x["spread_moved"], target=x["target"], within_001=x["within_001"])
              for d, x in power["P2"][k].items()} for k in gated}
    p3 = {k: dict(smallest_with_80pct=v["smallest_with_80pct"],
                  rate_at_largest_planted=v["rates"][max(v["rates"], key=float)]["rate"],
                  largest_planted=max(map(float, v["rates"]))) for k, v in power["P3"].items()}
    confirm_pairs = ("sft_to_dpo_position", "dpo_to_instruct_position", "sft_to_dpo_spread", "dpo_to_instruct_spread")
    return dict(passed=bool(power["passed"]), gated_sources=gated,
                p1_all_gated_pass=all(x["within_10pct"] and x["spread_unchanged"] for k in p1 for x in p1[k].values()),
                p2_all_gated_pass=all(x["within_001"] for k in p2 for x in p2[k].values()), p1=p1, p2=p2, p3=p3,
                p3_confirmatory_pairs_with_a_size=sum(p3[k]["smallest_with_80pct"] is not None for k in confirm_pairs),
                p3_all_confirmatory_pairs_found_a_size=all(p3[k]["smallest_with_80pct"] is not None for k in confirm_pairs),
                threshold_set_by_owner=False,
                threshold_note="No rule file sets the change size that P3 must find at 80%. Rules line 95 says only "
                               "to output the smallest size per stage pair.")


def controls(results):
    src = results["report_only"]["sources"]
    gated = [f"{s}_{v}_{STATE}" for s in STAGES for v in VIEWS]
    pc = {k: src[k]["profile_corr"] for k in gated}
    dr = {k: dict(dropped_share=src[k]["dropped_share"], dropped_draws=src[k]["dropped_draws"],
                  nonfinite_draws=src[k]["nonfinite_draws"], n_draws=src[k]["n_draws"]) for k in gated}
    return dict(orientation=dict(profile_corr=pc, min=min(pc.values()), floor_from_rules=0.5,
                                 all_at_or_above_floor=all(v >= 0.5 for v in pc.values())),
                dropped=dict(by_source=dr, max_dropped_share=max(x["dropped_share"] for x in dr.values()),
                             nonfinite_total=sum(x["nonfinite_draws"] for x in dr.values()), ceiling_from_rules=0.01,
                             all_within=all(x["dropped_share"] <= 0.01 for x in dr.values())),
                text_baseline=dict(state_minus_text_keys=sorted(results["report_only"]["state_minus_text"]),
                                   present=len(results["report_only"]["state_minus_text"]) == 6,
                                   note="report only (rules line 83); not a gate"),
                positive_control_exists=False,
                positive_control_note="THRESHOLDS v1.2 names no positive control. P1 and P2 plant shifts in the "
                                      "default rows; they test the measure, not the model. They are under power.")


def read(results):
    c = results["confirmatory"]
    readings = {k: dict(reading=v["reading"], views=v.get("readings") or v.get("views")) for k, v in c.items()}
    for k, v in readings.items():  # tests 1-6 keep the view readings under "views" (strings)
        v["views"] = {w: (x if isinstance(x, str) else None) for w, x in v["views"].items()}
    n_read = sum(v["reading"] not in ("not read", "length-dependent") for v in readings.values())
    return dict(n_tests=len(c), n_confirmatory_field=results["n_confirmatory"], readings=readings, n_read=n_read,
                n_not_read=sum(v["reading"] == "not read" for v in readings.values()),
                interval=results["interval"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    length, prep, power = rj(RES / "length.json"), rj(RES / "prep.json"), rj(RES / "power.json")
    results, bare = rj(RES / "results_v12.json"), rj(RES / "bare_report.json")
    sources = {p.stem: rj(p) for p in sorted((RES / "sources").glob("*.json"))}
    smoke = rj(RES / "length-smoke.json")
    ev = dict(source="OLMo-3 7B Position run of 20/11/2026 (../261120_olmo3_position/results); saved files only, "
                     "nothing rerun",
              inputs=inputs(length, prep, power, results, bare, sources),
              length_smoke=dict(all_passed=all(smoke[s][v]["check"]["passed"] for s in STAGES for v in ("main", "bare")),
                                n_rows={f"{s}_{v}": smoke[s][v]["manifest"]["n_rows"] for s in STAGES for v in ("main", "bare")}),
              behaviour=behaviour(results), power=power_ev(power), controls=controls(results), read=read(results))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ev, indent=1) + "\n")
    i, b, p, c, r = ev["inputs"], ev["behaviour"], ev["power"], ev["controls"], ev["read"]
    print(f"inputs: C0 all passed {i['c0']['all_passed']}; first16 support {i['first16']['support_passed']}; "
          f"fingerprint equal {i['fingerprint']['all_equal']}; stage inputs match HF {i['hf_receipt']['stage_run_inputs_match']}; "
          f"length inputs in HF receipt {i['hf_receipt']['length_inputs_in_hf_receipt']}")
    print(f"behaviour: roles that play (of 19) {b['role_play_read']['plays_of_19_non_default']}; "
          f"D2 pass {b['d2_n_pass']} of {b['d2_n']}")
    print(f"power: passed {p['passed']}; P3 smallest at 80% { {k: v['smallest_with_80pct'] for k, v in p['p3'].items()} }")
    print(f"controls: orientation min {c['orientation']['min']:.3f}; max dropped {c['dropped']['max_dropped_share']}; "
          f"positive control {c['positive_control_exists']}")
    print(f"read: {r['n_read']} of {r['n_tests']} tests read; wrote {out}")


if __name__ == "__main__":
    main()
