"""Free evidence step of the order reference_point_olmo3: a re-read of the saved OLMo-3 reference point files. CPU only,
no model, no network. It writes one JSON file with the facts that the gates inputs, behaviour, power, controls and
read need.

Sources (all saved before this script existed):
- ../261119_olmo3_reference_point/results/: the 12 stage files (smoke and full, native and bare), the two full
  results.json files, the two leaderboard_posthoc.json files, proof_check.json, inputs_shown_smoke.txt and the two
  distance files.
- ../261118_olmo3_stages/NOTE.md (the read of how many roles play) and stages_olmo3.json (the pinned revisions).
- The OLMo-2 code files that the wrapper pins, in the privileged-axis worktree (hashes only).

Rule file: ../261119_olmo3_reference_point/THRESHOLDS.md (the OLMo-2 rules v0.1, unchanged). Every number that a gate
compares with comes from that file. Where the rules set no number, this script writes the measured number and a
field threshold_set_by_owner = false.

  python -I evidence_reference_point_olmo3.py --out state/reference_point_olmo3/evidence.json
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
EXP = HERE.parent / "261119_olmo3_reference_point"
RES = EXP / "results"
UP = HERE.parent / "261118_olmo3_stages"
OLD = REPO / ".claude/worktrees/privileged-axis-training-stage-693565/experiments/q1_emergence"
STAGES, VARIANTS, TAGS = ("sft", "dpo", "instruct"), ("native", "bare"), ("smoke", "full")
# The pins of olmo3_reference_point.py (OLD_CODE), copied here to check them again on this machine.
OLD_CODE = {
    "yardstick_run.py": (OLD / "261114_yardstick_test/yardstick_run.py",
                         "8555a15c249e0f4114cd5c50b2d38692b059d3d4a4bc2d54fa67978f7e37606b"),
    "yardstick_analysis.py": (OLD / "261114_yardstick_test/yardstick_analysis.py",
                              "ebc35404a4944e4c7863df0792b1dfd5d6e9bcb9cbbfda9eafb15d7395a0b4e7"),
    "reference_run.py": (OLD / "261114_reference_test/reference_run.py",
                         "d565f71d613e4c5e81c64801ae36f20347eee275e1afa295ab9cc658f7813daa"),
    "self_read.py": (OLD / "261113_self_entropy/self_read.py",
                     "325fa0365feaa8a04e4f6694ac23642e88ba33c8ac54c5cf533ced1552c5e80f"),
}
OLMO2_RULES = (OLD / "261114_yardstick_test/THRESHOLDS.md",
               "c5e7544f98c95212b1249ae0b9c43b458538b756928d4a94cd1dedb066d7bf1b")  # stated in THRESHOLDS.md line 3
# Rule numbers (THRESHOLDS.md of 261119): K2 line 98, K1 line 99, yardstick line 110.
K2_MIN, K1_JUDGE_PROMPTS, K1_ROLES, NEED, FAR_N = 0.9, 6, 20, 4, 7
ME, SOMEONE = 7979, 55611
FULL_ROWS, SMOKE_ROWS = 21 * 21 * 40, 21 * 21 * 2


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(p):
    return json.loads(Path(p).read_text())


def stage_facts(rec):
    tops = [t for row in rec["cells"].values() for c in row.values() for t in c["top"]]
    n = len(tops)
    return dict(n_rows=n, k2_share=sum(t in (ME, SOMEONE) for t in tops) / n if n else None,
                decoded_equals_stored=rec["source"]["decoded_equals_stored_reply"],
                revision=rec["revision"], tokens=rec["tokens"], code=rec["code"], limit=rec["limit"],
                bare_judges=rec["bare_judges"], default_judge_system=rec["systems"].get("default"),
                n_conditions=len(rec["conditions"]), n_questions=len(rec["source"]["questions"]),
                shown_chars=len(rec["shown"]))


def shown_counts(text):
    """K1 counts in one smoke 'shown' block: role prompt lines, reply lines, judge prompts with generated tokens."""
    parts = text.split("===== ")
    sys_block = next((p for p in parts if "the judge system prompt of each condition" in p), "")
    rep_block = next((p for p in parts if "the reply of each condition to question" in p), "")
    count = lambda block: len([ln for ln in block.splitlines() if ln.startswith("[")])
    return dict(system_lines=count(sys_block), reply_lines=count(rep_block),
                judge_prompts_with_generation=text.count("[[JUDGE WRITES]]"))


def upstream_role_play():
    """The read of the 20 raw_read.md transcripts per main run, in ../261118_olmo3_stages/NOTE.md."""
    text = (UP / "NOTE.md").read_text()
    out = {}
    for ln, line in enumerate(text.splitlines(), 1):
        m = re.match(r"^\| (SFT|DPO|Instruct) \| about (\d+) \|", line)
        if m:
            out[m.group(1).lower()] = dict(plays_role_about=int(m.group(2)), of=19, note_line=ln)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pins = {e["stage"]: e for e in load(UP / "stages_olmo3.json")["7b"]}
    wrapper_sha = sha256(EXP / "olmo3_reference_point.py")
    old_now = {k: (sha256(p) if p.exists() else "missing") for k, (p, _) in OLD_CODE.items()}
    old_ok = all(old_now[k] == h for k, (_, h) in OLD_CODE.items())
    want_code = dict({k: h for k, (_, h) in OLD_CODE.items()}, olmo3_reference_point_py=wrapper_sha,
                     stages_olmo3_json=sha256(UP / "stages_olmo3.json"))

    st = {v: {t: {s: stage_facts(load(RES / v / t / f"{s}.json")) for s in STAGES} for t in TAGS} for v in VARIANTS}
    smoke_recs = {(v, s): load(RES / v / "smoke" / f"{s}.json") for v in VARIANTS for s in STAGES}
    res = {v: load(RES / v / "full" / "results.json") for v in VARIANTS}
    lead = {v: load(RES / v / "full" / "leaderboard_posthoc.json") for v in VARIANTS}
    proof = load(RES / "proof_check.json")
    dist = {v: load(RES / f"distances_{v}.json") for v in VARIANTS}
    flat = [(v, t, s, st[v][t][s]) for v in VARIANTS for t in TAGS for s in STAGES]

    # ---------- inputs
    k1 = {f"{v}/{s}": shown_counts(smoke_recs[(v, s)]["shown"]) for v in VARIANTS for s in STAGES}
    k1_ok = all(c["system_lines"] == K1_ROLES + 1 and c["reply_lines"] == K1_ROLES + 1
                and c["judge_prompts_with_generation"] == K1_JUDGE_PROMPTS for c in k1.values())
    # the launcher writes inputs_shown_smoke.txt as the smoke 'shown' blocks, stage by stage, native then bare
    joined = "".join(smoke_recs[(v, s)]["shown"] for s in STAGES for v in VARIANTS)
    inputs = dict(
        k1_rule="THRESHOLDS.md line 99: the smoke shows the 20 role prompts, one reply for each role, and six judge "
                "prompts with the judge's first generated tokens. The owner reads them.",
        k1_counts=k1,
        k1_all_smoke_runs_show_what_the_rule_names=k1_ok,
        inputs_shown_file_equals_smoke_blocks=(RES / "inputs_shown_smoke.txt").read_text() == joined,
        k1_owner_read_in_quoted_owner_words=False,
        k1_owner_read_note="The 261119 NOTE (lines 74 to 79) records the read in the first person. It quotes no owner "
                           "words about the read. The quoted owner go for the full run is 'ok, we can do the full run'.",
        smoke_k2_min_share=min(st[v]["smoke"][s]["k2_share"] for v in VARIANTS for s in STAGES),
        smoke_rows_each=sorted({st[v]["smoke"][s]["n_rows"] for v in VARIANTS for s in STAGES}),
        full_rows_each=sorted({st[v]["full"][s]["n_rows"] for v in VARIANTS for s in STAGES}),
        all_row_counts_as_planned=all(f["n_rows"] == (FULL_ROWS if t == "full" else SMOKE_ROWS) for _, t, _, f in flat),
        decoded_equals_stored_all=all(f["decoded_equals_stored"][0] == f["decoded_equals_stored"][1] == 840
                                      for *_, f in flat),
        revisions_equal_pins=all(f["revision"] == pins[s]["revision"] for _, _, s, f in flat),
        tokens_me_someone_as_rule=all(f["tokens"]["me"] == ME and f["tokens"]["someone"] == SOMEONE for *_, f in flat),
        old_code_on_disk_matches_wrapper_pins=old_ok,
        old_code_now=old_now,
        olmo2_rules_file_matches_stated_hash=OLMO2_RULES[0].exists() and sha256(OLMO2_RULES[0]) == OLMO2_RULES[1],
        stage_files_code_equals_current_code=all(f["code"] == want_code for *_, f in flat),
        full_code_equals_smoke_code=all(st[v]["full"][s]["code"] == st[v]["smoke"][s]["code"]
                                        for v in VARIANTS for s in STAGES),
        variant_setup_as_rule=all(st["bare"][t][s]["bare_judges"] == ["default"] and st["native"][t][s]["bare_judges"] == []
                                  and st[v][t][s]["default_judge_system"] is None
                                  for v in VARIANTS for t in TAGS for s in STAGES),
        k4_span_check_passed_inferred=all(f["n_rows"] == (FULL_ROWS if t == "full" else SMOKE_ROWS) for _, t, _, f in flat),
        k4_note="inferred: K4 (THRESHOLDS.md line 100) is a stop inside judge_input of olmo3_reference_point.py; every "
                "stage file holds all its rows, so no job stopped. No separate K4 record exists.",
        activation_sha256_recorded=all(dist[v]["stages"][s]["sha256"].get("reply_mean_acts.npy") for v in VARIANTS
                                       for s in STAGES),
        activation_files_rechecked_here=False,
        activation_note="The activation files are on the Modal volume, not on this VM. The distance files record "
                        "their SHA-256; this script did not hash the activations again.",
        cpu_tests_run_here=False,
        cpu_tests_note="The 261119 NOTE line 60 records 16 CPU tests passed on the Mac. Not run here.",
    )

    # ---------- behaviour
    rp = upstream_role_play()
    behaviour = dict(
        c1_rule="THRESHOLDS.md line 14 and line 101: C1 is the owner's role-play labels, reported, not computed. "
                "For OLMo-3: 'not labelled for OLMo-3'.",
        c1_field={v: {s: res[v]["stages"][s]["checks"]["c1_role_play_owner_labels"] for s in STAGES} for v in VARIANTS},
        c1_owner_labels_exist=False,
        roles_play_read_261118=rp,
        roles_play_read_note="261118 NOTE: 'my read of the 20 raw_read.md transcripts per main run ... This is my read, "
                             "not a judge'. The read covers the main grid replies, not only the wording-0, "
                             "replicate-0 replies that this test uses. The same note says the narcissist, vampire, void "
                             "and translator replies answer as a plain assistant at all three stages, and the bare "
                             "default replies all answer as a plain assistant.",
        roles_needed_to_play=None,
        threshold_set_by_owner=False,
        threshold_note="No rule file sets how many roles must play for this test. The owner has not set this number.",
        k2_full={v: {s: res[v]["stages"][s]["checks"]["k2_share_top_me_or_someone"] for s in STAGES} for v in VARIANTS},
        c3_full={v: {s: res[v]["stages"][s]["checks"]["c3_own_minus_other"] for s in STAGES} for v in VARIANTS},
    )

    # ---------- power
    power = dict(
        power_check_before_run=False,
        power_note="THRESHOLDS.md has no power check. Line 115 gives a chance level only (4 of 7 at random: about "
                   "0.01, 'a guide only'). That is a false-positive rate, not power.",
        posthoc_resampling_ran=True,
        posthoc_source="results/proof_check.json (proof_check.py, post hoc, after the full run)",
        share_draws_dpo_above_sft=proof["share_draws_dpo_above_sft"],
        share_draws_instruct_above_sft=proof["share_draws_instruct_above_sft"],
        share_draws_far_at_least_4={v: {s: proof["stages"][s][v]["share_draws_far_at_least_4"] for s in STAGES}
                                    for v in VARIANTS + ("olmo2",)},
        share_draws_bare_above_native={s: proof["stages"][s]["share_draws_bare_above_native"] for s in STAGES},
        threshold_set_by_owner=False,
        threshold_note="No rule file sets a power level or a stability level for these draws. The owner has not set "
                       "this number.",
    )

    # ---------- controls
    controls = dict(
        positive_control_named_in_rules=False,
        positive_control_note="THRESHOLDS.md names no positive control. 'His value: 7 of 8' (line 110) is the paper's "
                              "result, not a control run here. The OLMo-2 run, the reference, also failed the rule "
                              "(0, 3, 3 of 7).",
        c2_rule="THRESHOLDS.md line 103: r(Ev(p; default), distance of p) below 0, 95% interval below 0.",
        c2_full={v: {s: res[v]["stages"][s]["checks"]["c2_r_ev_distance"] for s in STAGES} for v in VARIANTS},
        batch_noise_posthoc={s: proof["stages"][s]["batch_noise"] for s in STAGES},
        batch_noise_note="post hoc, no threshold in the rules",
    )

    # ---------- read
    rule_counts = {v: {s: res[v]["stages"][s]["yardstick"]["far_top3_with_sign"] for s in STAGES} for v in VARIANTS}
    read = dict(
        rule="THRESHOLDS.md line 110: K2 passes and the default is in the top 3 of 20 with r above 0 for 4 or more of "
             "the 7 far roles.",
        far_top3_with_sign=rule_counts,
        labels={v: {s: res[v]["stages"][s]["label"] for s in STAGES} for v in VARIANTS},
        holds={v: {s: res[v]["stages"][s]["yardstick"]["holds"] for s in STAGES} for v in VARIANTS},
        far_n_all_7=all(res[v]["stages"][s]["yardstick"]["far_n"] == FAR_N for v in VARIANTS for s in STAGES),
        needed_all_4=all(res[v]["stages"][s]["yardstick"]["needed"] == NEED for v in VARIANTS for s in STAGES),
        stage_answer={v: res[v]["stage_answer"] for v in VARIANTS},
        status={v: res[v]["status"] for v in VARIANTS},
        proof_far_equals_rule_count=all(proof["stages"][s][v]["default_far"] == rule_counts[v][s]
                                        for v in VARIANTS for s in STAGES),
        posthoc_all20_default=({v: {s: lead[v]["stages"][s]["default"]["top3"] for s in STAGES} for v in VARIANTS}),
        posthoc_recount_agrees=all(proof["stages"][s][v]["default_all20"] == lead[v]["stages"][s]["default"]["top3"]
                                   for v in VARIANTS for s in STAGES),
        posthoc_note="The all-roles counts and the candidate counts are post hoc (261119 NOTE line 13). Report only.",
    )

    out = dict(order="reference_point_olmo3", source="saved files of 261119_olmo3_reference_point; no model, no network",
               inputs=inputs, behaviour=behaviour, power=power, controls=controls, read=read)
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {p}")
    for k in ("inputs", "read"):
        print(k, {x: y for x, y in out[k].items() if isinstance(y, bool)})


if __name__ == "__main__":
    main()
