# Research plan — draft for owner review

## Judge on the SFT and DPO own replies — 13 Nov 2026

Owner request (13/11): "Ok we can run the judge", then "Full, both stages". Mode: **extended** (judge calls cost about $34; the judge code and the own-reply analysis code are reused). Rules: v1.0, approved by the owner on 13/11 ("Approve rules"). The item builder, the checker and 5 CPU tests are written. Steps 0 and 1 ran on the owner's go ("Yes, run it"), for $0.18. The full run is not approved.

| Item | Current design |
|---|---|
| Question | Does DPO play its roles more often than SFT? Does the SFT-to-DPO move of the default stay on the replies that play their role? |
| Cheapest useful test | First, Terra labels the 38 SFT and DPO role replies that the owner labelled on 13/11 (about $0.05), with a wrong-role control. Then the full run. |
| Expected result | A higher role-play rate at DPO. No firm guess for the position on in-role replies. |
| Result (steps 0 and 1) | The judge's yes is right on 6 of 7 SFT replies (0.857) and 11 of 13 DPO replies (0.846). Rule J1 needs 0.85 for the filter, so DPO misses it by one reply. The judge keeps 6 of the owner's 12 SFT yes replies and 11 of his 15 DPO yes replies, so it is stricter at SFT. Wrong-role items passed: 1 of 100 (SFT), 2 of 100 (DPO). No invalid answer. |
| Next milestone | The owner's decision on rule J1 at DPO, and his read of 10 judge answers per stage (step 2). |
| Owner decisions | J1 at DPO: more labels first, the rate only, or stop. Then the go for the full run (about $34, cap $40). |

Rules: `experiments/q1_emergence/261113_own_reply_judge/THRESHOLDS.md`.

## Cross-read with no role prompt — 13 Nov 2026

Owner request (13/11): "lets run the read with no role prompt". Mode: **de-risk**. The owner approved the rules, the chat frame with no system message and a $4 cap ("Yes, run it"). The run and the analysis are done.

| Item | Current design |
|---|---|
| Question | The cross-read gave a reader effect of 0.019 [0.016, 0.023] with a role prompt in every input. Does it stay when no input holds a role prompt? |
| Cheapest useful test | The same four cells, with one change: no system message. The input is the question in the chat frame, then the stored reply tokens. |
| Expected result | The reader effect is smaller. |
| Result | "Part of the reader effect needs the role prompt" (hidden state 17, full replies, exploratory). With no role prompt the reader effect is 0.007 [0.004, 0.009]; with it, 0.019 [0.016, 0.023]; the difference is 0.012 [0.010, 0.017]. The writer effect does not change (0.058 [0.037, 0.084]). At state 23 the reader effect does not shrink. All checks passed. Cost $2.44. |
| Next milestone | The owner's decision on how the two cross-read results go into the draft. A test with more roles is the main missing check for the position claim. |
| Owner decisions | How the two cross-read results go into the draft. No human or Codex review has happened. The HF copy is done (revision `638841a58e3dbd06415f0bcb07a4c2e9a30e1f9d`, 85 files verified). |

Run note: `experiments/q1_emergence/261113_cross_read_no_role_prompt/NOTE.md`.

## Cross-read checkpoint — 13 Nov 2026

Owner request (13/11): "lets run this cross-read test". Mode: **de-risk**. The owner approved the rules and a $3 cap ("Yes, run it"). The run and the analysis are done.

| Item | Current state |
|---|---|
| Question | On own replies the default is 0.110 from the Assistant end at SFT and 0.041 at DPO. Does that difference follow the writer (the text) or the reader (the model)? |
| Test | SFT read DPO's 21,000 replies and DPO read SFT's. Forward passes only, on the stored token ids. Two new cells; the other two are stored. |
| Expected result | "Follows the writer", because all four pod C readers agree on Instruct's text. |
| Result | "Both" (hidden state 17, full replies, exploratory). Writer effect 0.051 [0.030, 0.073], about 72%. Reader effect 0.019 [0.016, 0.023], about 28%. All four checks passed. Cost $1.33 with the HF upload. |
| Next milestone | Done in the section above: the read with no role prompt. |
| Owner decisions | Whether the reader effect goes into the draft. No human or Codex review has happened. The HF copy is done (revision `25d1c211552f5df5c7c76c458433179e813101ff`, 71 files verified). |

Run note: `experiments/q1_emergence/261113_cross_read/NOTE.md`.

## B completed full analysis — 5 Nov 2026, 12:00 SAST

B's full Modal analysis completed at 12:00:32 SAST with exit code 0. Remote full verification passed. An independent local copy passed 60 file hashes, 23 artifact seals and 54 dependency checks. All four 9,999-draw null files and 200 observed CPU/batched prediction comparisons are checked.

| Item | Current handoff |
|---|---|
| Execution | All six expected phases, sensitivity reports and decisions are saved. The full process took about 3 hours 20 minutes and finished within the original four-hour budget. Modal returned the result and lists no running container. |
| Input and controls | 24,000 rows, one invalid reply, 8,000 prompt cells and all 40 questions. Frozen settings and original statistical source match. C2/C3 and all requested sensitivity entries are saved. |
| Limitations | Quote-supported variance is not estimable. Wording exclusions retain four wordings and cannot form the original five-wording variance grid. Holm family decisions await the owner's significance level. |
| Next action | Approve the exact 60-file, 8,154,637-byte numeric backup to the existing private HF dataset. The payload is verified and preserved in the vault and Modal Volume. |

Exact payload and analysis handoff are in vault `Reference/2026-11-04 B Modal recovery/HANDOFF.md`, `full_results/HF_backup_proposal.json` and `full_results/local_verification.json`. Full-results HF upload remains pending. Actual experiment billing is missing. The execution records below are historical.

## B active full analysis — 5 Nov 2026, 08:40 SAST

B's corrected full analysis is running on a Modal H100. All 21 input files are restored and hash-verified. Both GPU candidates passed 216 tests and all 96 paired CPU/GPU predictions and iteration counts; H100 met the timing check, while A100's forecast exceeded the cap. No new scientific outcome is available.

| Item | Current execution |
|---|---|
| Active job | Call `fc-01M6N701WBFHN2B6E9D4AR6TGQ`, app `ap-7dggfA1PpwuAZk5txe4lEV`; full process started 08:40:38 SAST. |
| Budget | The original first-GPU deadline stays 12:22:12 SAST. The driver stops the process about two minutes earlier. Pilots and the setup correction did not reset the clock. |
| Test and data | Frozen counts and unfiltered valid replies; original statistical source unchanged. CUDA sentence embeddings match the checked pilot's execution setting. |
| Storage | Persistent Volume `persona-podb-analysis-261104`; corrected output `/data/podb-261104-01a188ac/analysis_full_batch_v3_cuda_261105`. |
| Next milestone | Read current phase and checked prefixes; verify all full outputs before interpretation. New HF upload still needs approval of its concrete payload. |

The initial setup was intentionally cancelled to restore the missing GPU embedding flag; its partial files remain. The active watch is `watch-b-modal-analysis`, every five minutes, with attention-only notifications. Read B NOTE.md and vault `Reference/2026-11-04 B Modal recovery/status.json` for exact receipts and limitations. Do not restart the job, renew the budget, change test counts, duplicate A/C work or run paid judges. The older checkpoint below records the now-resolved account gate.

## B Modal checkpoint — 5 Nov 2026

All 21 archived input files are restored and hash-verified in persistent Modal storage. The raw cases were read again. The pinned runtime is built and 15 local wrapper tests pass. GPU checks and the full rerun have not started.

Modal still reports "Please add a payment method to use A100-80GB GPU functions" in workspace `bchikavanga25` after the owner reported that setup complete. Clarify whether the card is saved and verified in that workspace before further GPU attempts. The four-hour GPU budget has not started; no budget, pilot or full-run status file exists remotely.

Next: once account access works, run the 216-test apparatus check and 96 paired CPU/GPU comparisons, then inspect timing before the frozen full analysis. Keep the same test counts and persistent deadline. Proof: vault `Reference/2026-11-04 B Modal recovery/status.json` and B `NOTE.md`.

## B Modal recovery — 4 Nov 2026

The owner selected Modal credits for B recovery and completed its login and private HF access. Preparation is building the pinned runtime; no full GPU job has started. Restore the 21 archived input files and exact checked statistical sources, then run the compatibility and timing check before the full analysis.

| Item | Current limit or next check |
|---|---|
| Scope | B analysis only, with the frozen full test counts and unfiltered valid replies. No new generation or judge calls. |
| Budget | One A100 80 GB; maximum four hours from the first GPU check. Persist the deadline across retries. |
| Engineering evidence | Fifteen local budget/checkpoint tests pass. The remote 216-test suite and 96 paired real CPU/GPU checks remain pending. |
| Storage | Modal Volume `persona-podb-analysis-261104`; commit checked progress prefixes during the run. Full-results HF upload is a separate action. |
| Next milestone | Verify restored input hashes, read the archived raw cases and check Modal timing before a full launch. |

Run note: `261029_base_role_vs_format/NOTE.md`; vault proof: `Reference/2026-11-04 B Modal recovery/`. The earlier pod's completion remains unverified.

## A/B/C status check — 3 Nov 2026

| Work | Current evidence | Next dependency |
|---|---|---|
| A | Full statistics and axis diagnostic complete; the frozen axis precision gate fails. The exact full result JSON is preserved in the vault, but the complete phase archive is not on HF. | D1 naming judge-pair choice; preserve and archive complete outputs when recovered. |
| B | Completion unverified. Old SSH refuses connections. HF contains the generation files and pilot, with no full-analysis directory. | Recover the current pod address and final checkpoint. The old four-hour deadline is not exit evidence. |
| C | Owner reports complete analysis and 15/15 verified files at HF `b343c96`. | Independent human review remains separate. |
| Fidelity judges | Saved local outputs confirm Terra labelled 7,800 E3 replies and 20,000 A replies; per-reply labels remain on the Mac. | Keep fidelity judging distinct from A D1 naming. |

Read-only check only; no run, rental, upload or deletion. Proof: vault `Reference/2026-10-30 A-B pilot results/status_261103.json`. The historical checkpoint below records what was known on 30 Oct.

## Persona Geology checkpoint — 31/10/2026

Owner request: follow `experiments/q1_emergence/261031_persona_geology_stages/BRIEF.md`
through its explicit stop gates. Mode: **de-risk**. This is separate from pods A/B/C.

| Item | Current design |
|---|---|
| Question | Does a trait-adapter factor map appear across OLMo-2 training stages beyond the preference text's prediction? |
| Cheapest useful test | One stage first: pinned OLMo-2-1124-7B-Instruct, twenty balanced Goldberg markers, matched scrambled and permuted controls, second initialization and text prediction. |
| Expected result | Coherent data may give structure absent from scrambling; text may account for most of the map. No result is assumed. |
| Next milestone | Original pairs fetched: 134 files / 59,630 pairs at HF `80b7bd1c42c09248ce44b26d993e92f25e854941`; all publisher hashes and shared prompt lists match. Apparatus passes 51 CPU tests. Exact inputs for five traits per stage were read. Stop before GPU use; obtain a fresh pod address and approval of the proposed four-hour cap and declared 416-row schedule. |
| Owner decisions | Missing data, any paid API call, any GPU use and the later stage sweep are separate gates. No pod or paid-call approval is supplied. |
| Design record | `261031_persona_geology_stages/NOTE.md` and `THRESHOLDS.md` v0.1. The existing 7B checkpoint pins are retained. |

The previous trait deferral is superseded for this bounded preparation by the owner's
31/10 request. It does not authorize use of another session's pod or a four-stage run.

The sections after the current checkpoint retain the historical draft from 2026-10-05. Their status lines are not the current run status.

## Current execution checkpoint — 2026-10-29–30

Owner request in Codex session `01a188ac`: supervise pods A, B and C so collection can finish and analysis can follow. This checkpoint records execution, not a new design or a scientific result. The accepted design and pass rules remain in [`261029_stage_persona_plan/DESIGN.md`](../experiments/q1_emergence/261029_stage_persona_plan/DESIGN.md) and each pod's `THRESHOLDS.md`.

**Mode: extended.** The experiments share code and inputs, use paid GPU time, and have different session owners.

| Pod | Question and cheapest current test | Baseline, controls and measurement | Execution evidence and next milestone |
|---|---|---|---|
| A, `instruct_persona_map` | Does Instruct give a repeatable role map without example turns? Use the saved full run; no new generation. | Default-vs-role contrast; fixed question and wording halves; text baselines; primary hidden state 17. Map, axis and naming rules stay in A's thresholds. | `run_full/gates.json` has G1–G5 passes. Its HF receipt is verified at `60a81b9b2e337a46a0a2c41862357164273da5ff`. Analysis code is written and reviewed offline (30 Oct); new `analysis.py`, `analysis_naming.py` and tests are owned by Codex for this step. Fresh HF receipt check: 11/11. Full A statistical calculations finished at 15:25 SAST on 30 Oct, exit 0; eight phases and 400 decoder checkpoints verified. Paid naming and full-output HF backup remain. |
| B, `base_role_vs_format` | Does role information survive changes in document format? Use the saved full run from the reviewed v1.6 code. | Same base model, roles, questions and sampling across four formats; C2/C3 and quoted-speech checks. Variance, held-out-format decoding and map rules stay in B's thresholds. | Session `44785325` completed collection: 24,000 rows, one invalid; G1–G5 and C2/C3 checked. Full run is archived at `969f11a14a61cc1888d9532d5dd1a5c8cd8eba1f`; all 21 receipt files match fresh HF hashes/sizes and the existing full restore log says 21/21. All four canaries are also archived and restore-checked. Proof: vault `Reference/2026-10-30 Pod B archive verification.json`; source receipts: `261029_base_role_vs_format/hf_receipts/`. The overnight brief authorizes idle-pod termination after verification, but the CLI lacks authentication and Firefox control failed. B SSH refused a connection at 09:31 SAST; its final stop state is unconfirmed. Partial Mac data remains; no removal approval. A/B analysis implementations are written and reviewed offline; Codex owns only the new analysis modules and tests. Fresh full-run HF receipt checks match A 11/11 and B 21/21. The timing pilot is complete. Full B started at 15:45 SAST. After verified equivalent speed changes, the original job stopped and the sole GPU version started at 16:55 SAST. All 120 pod tests and bounded real-data comparisons passed. That job was then stopped at 17:18 SAST for true batching. The new device-resident independent L-BFGS backend passed 201 pod tests and matched 96 real prediction sets and iteration counts. Width 256 projects about three hours for the full null. Brendon approved "Run with a four-hour cap". The full batch run started at 18:07 SAST with a 22:07 SAST deadline; G6 passed and the input-integrity report is saved. The same full test counts remain. |
| C, `fixed_text_read_through` | Does base hold the final Instruct map on identical text? Finish the approved base/Instruct canary before expanding the checkpoint set. | Fixed ids, masks and positions; Instruct recomputed in the same plain frames; E3 second source; role-free and length controls; text anchors. D1 is the only pass decision; stage comparisons remain descriptive. | Full run done 30 Oct (`261029_fixed_text_read_through/NOTE.md`, section "Full run"): 10 checkpoints on HF under `run_full/`, analysis `c6755d6`. D1 passes on pod A text (r 0.896 [0.767, 0.932], p 0.0001); r_norm to Instruct 0.996 to 1.000 across stages; decoding does not beat word n-grams. Exploratory until `/challenge-result` and a human review. |

**A axis diagnostic, 30 Oct 19:16 SAST.** The owner requested a diagnostic on existing A data. It completed in 49.56 seconds on two CPU threads, with ten pod tests passing and original input/result hashes preserved. Conditional interval widths are 0.081997 for role resampling and 0.070606 for question resampling, versus 0.121217 jointly; these are not additive variance shares. An independent bootstrap seed gives width 0.123004. Question draws shift the nonlinear cosine downward, and holding the same default wording across halves raises the descriptive point to 0.922528–0.943601. These changed comparisons are exploratory, not replacements for the frozen result. Review the resampling shift and default comparison before budgeting more data. No new generation, judge call or HF upload occurred. See A `NOTE.md` and vault `Reference/2026-10-30 A axis diagnostic/`.

Expected engineering outcome: complete rows, correct token spans, reproducible stored states, and verified checkpoint copies. No role-map or role-play result is assumed. A running process or a passing engineering canary does not establish a scientific pass.

**Budget and stop conditions.** Supervision checks run every five minutes and add no GPU or judge job. Continue the already approved work; do not infer approval for a changed design, a new full-run cost, or deletion. Stop interpretation on failed inputs, reconstruction, control, support or hash checks. Diagnose a stalled run before scaling; never run B beside C on the current GPU. No threshold is relaxed to finish a run.

**Recorded owner decisions.** Stay on OLMo-2; base and post-training first; traits wait for review of Trinidad's work. The existing MARS token on the pod was explicitly accepted on 29 Oct; its location is now handled by the driver. Do not reopen these decisions. The second pod and colon rule are approved; B's fourth canary passed after the review fixes; Brendon approved its full run at 22:47 SAST and the owner started it. At 00:09 SAST on 30 Oct Brendon requested HF storage for the current full run. Preserve that request; do not ask again for the same archive destination. Paid judging is a separate approval. A's paid judge panel and C's full-analysis interval choice remain separate decisions; C's full extraction is reported complete.

**Judge validation decision (23:29 SAST).** Brendon approved `261029_judge_validation/THRESHOLDS.md` v2.0 (“Approve it”): about 260 yes/no labels, with corrected headline rates. The judge owner tested the updated yes/no page and cleared its test label; the same Sheet is updated, as recorded by its owner. No judge output exists; practice and later paid calls each need their own go. The redesign-approval ping is resolved. Do not repeat the earlier practice-label request without a new action.

### Analysis handoff

1. Each run owner records raw cases, failures, code hashes, commands, exact HF revision and verified receipt in its existing note and the vault.
2. C must deliver both canary checkpoints, reconstruction/input checks and archive receipts before its analysis starts. Check disk space before fetching arrays. The existing scripts support the bounded canary commands below; they have not been run by this supervision session. At 22:04 SAST the A/C owner explicitly said it will fetch the slim copy and run C's canary analysis after base finishes. Do not start a duplicate analysis from this supervision session.
3. A/B analysis code is written and manually reviewed (owner request, 30 Oct). See `261029_instruct_persona_map/review/analysis_review_261030.md`. Both entry points verify restored full inputs and require a pod. The bounded timing pilot is complete; B's frozen D2 null needs 1,999,800 classifier fits. Full A analysis started at 15:02 SAST on 30 Oct with 2,000 bootstrap draws, 9,999 permutations, 50 halves/splits and a two-hour cap. A exited 0 at 15:25 SAST. B's latest speed changes passed 120 pod tests. All 2,000 D1 bootstrap statistics matched the original calculation within 5.52e-16, with identical signs, p-value and decision. The eight-process float64 GPU backend matched the serial observed score and 32 null draws on three fixed folds. The 16:55 run was intentionally stopped at 17:18 for the owner-requested true-batch fix. All 201 production tests pass. True independent GPU batches matched all 96 paired predictions and iteration counts, and all 32 original null statistics. The production smoke passed CPU prediction guards and checkpoint integrity. Width 256 measured 185.85 fits/s, about three hours for the full null alone. Brendon approved the four-hour cap. The guarded full batch run started at 18:07 SAST on the existing pod, PID 7172, tmux B-full-analysis-batch-v3; deadline 22:07 SAST. G6 passed and the input-integrity report is saved. See B NOTE.md and vault B_true_batch proofs; the earlier 36-hour proposal is superseded, not approved. No paid judge call started here. The missing Holm family alpha leaves the default family verdict pending.

```bash
PYTHONPATH=src .venv/bin/python experiments/q1_emergence/261029_fixed_text_read_through/fetch_slim.py --records records_canary --out slim_canary
PYTHONPATH=src .venv/bin/python experiments/q1_emergence/261029_fixed_text_read_through/analysis.py --frames frames_full --out slim_canary --checkpoints base,instruct --results results_canary.json
```

**A/B timing pilot, 30 Oct:** Both bounded pilots completed on `213.173.102.6:40182` (A 183 s, B 328 s). Restored input checks and engineering gates pass; no full-resampling verdict is available. The owner replied "Approve upload"; the exact numeric payload is archived at HF revision `f6fc89b82409b0f8239a3366c0a43efd9f265326` (79/79 hashes and sizes match; fresh full restore 79/79). The earlier automatic approval block is resolved. See vault `Reference/2026-10-30 A-B pilot upload proposal.md`. B's full null requires 1,999,800 fits; the provisional serial forecast from three fits is about 299 hours, so improve execution before a sustained run. A full statistical analysis started at 15:02 SAST with eight CPU threads and a two-hour cap; new primary and sensitivity phase files establish progress. A finished at 15:25 SAST with saved-output checks passed. B full analysis started at 15:45 SAST. That job and its successor stopped for the verified true-batch upgrade. The owner then approved a four-hour run cap; the new full batch run started at 18:07 SAST and ends by 22:07 SAST. No new generation or paid judge call started here.

**Next milestone:** A/B timing pilots and their approved numeric HF backup are complete. Verify B full-batch checkpoints and completed output under its approved 18:07–22:07 SAST run cap. Keep all frozen test counts. A's calculations and saved-output checks are complete; paid naming and full-output HF backup remain. Fresh HF metadata/hash checks matched A 11/11 and B 21/21 files at the pinned full-run revisions; activation arrays were not downloaded. This checks archive integrity, not a scientific pass. C's three-source canary analysis is archived, including E3 revision `be2432ccf3b04f31200c94e7b4cfd4eae94dfd6a` after the accepted F3 amendment. The C owner reports the ten-stage full analysis archived at `c6755d666e0bcc207eecd8af37da0e18c305c577`. Its challenge found five fixes, now made in code and notes. The additional anchor and G5 outputs are absent from that saved result. The actual human go arrived at 16:08 SAST; C's owner started the follow-up on the same pod in its separate /root/mp workspace. At 17:04 SAST the owner reported the follow-up complete, archived at b343c96, and 15/15 files checked. Codex has not independently audited that new receipt. This means C's analysis of Pod A replies, not the separate A analysis owned by Codex. C retains its owner and must not be stopped when B remains active. This is the owner session's report, not a new independent audit by Codex. Do not duplicate its review, edit its shared files or infer a new rental decision. Keep partial Mac data until an explicit removal decision. The overnight drafts remain proposals. Codex owns the new A/B analysis files only; generation, shared rows and C retain their existing owners.

## Historical draft — from 2026-10-05

## Status of earlier Q1 results

On 2026-10-05 the owner decided: treat every earlier Q1 result as wrong. Do not use them as evidence or as assumptions.

- The base models got the wrong prompt. They received the chat template as plain text.
- The data was wrong. Trained-stage runs used the `--fewshot` example turns, which suppress role-play.
- Evidence: `output/results_2026-09/audit_2026-10-01/`, `output/results_2026-09/audit_2026-10-02/`, `output/independent_review_2026-10-02/review.txt`.
- Each Q1 draft in `output/` now starts with an "INVALID FOR Q1" banner. The `.docx` copies have no banner.

Facts we do not know now:

- Can base models or pretraining checkpoints play a role with a correct base prompt? Our only test used the wrong prompt.
- Does an assistant axis or role map exist at base, SFT, DPO or RL?

## Research questions

1. **Emergence:** at which training stage (pretraining, SFT, DPO, RL) does the Assistant persona's geometry take shape?
2. **Robustness:** how stable is that geometry under steering, adversarial prompting and further fine-tuning?
3. **Reward:** how does reward optimization, including reward hacking, reshape it?

Q2 and Q3 need the Q1 measurement first. They use it as the reference frame.

## Q1: two separate measures

| Measure | Question | Method |
|---|---|---|
| Geometry | Does the assistant axis and role map exist in the model at this stage? | Pass the same judged role replies through every checkpoint. |
| Occupancy | Where does the model's own default sit on that axis at this stage? | Project each stage's own default replies onto the fixed axis. |

"Takes shape" needs a number: for example, cosine to the final axis and role-map correlation to the final map. Both need a split-half reliability correction with the Spearman-Brown step-up.

## Q1 candidate experiments — proposals only

| # | Question | Cheapest test | Why this order | Status |
|---|---|---|---|---|
| E0 | Can a base model play a role with a base-native prompt? | One base model, a small role and question set, 2–3 prompt formats (for example story or interview frames). A blind judge scores each reply. Controls: an instruct model (positive) and wrong-character replies (negative). | The design of E1 and E2 at base and pretraining stages depends on this answer. | Proposed; not run |
| E1 | Does the axis and role map exist when each checkpoint reads fixed text? | Generate replies once without `--fewshot`. Keep the replies that the judge marks as played. Pass the same replies through every stage. | Holds the text constant across stages. | Proposed; not run |
| E2 | When does the model's own default move to the assistant end? | Each stage's own default replies, projected onto the E1 axis. | Separates "axis exists" from "model sits on it". | Proposed; not run |
| E3 | Does OLMo-2-7B base already contain the persona map, and can it express the roles? | Base writes its own role replies in two plain-text conditions (description; description + 2 same-role examples). A judge checks role-play; the persona map comes from base activations on those replies. 20-role pilot first. See "Next milestone". | Owner choice 08/10 (Step A dropped the same day). It runs before E1 and E2. | Pilot examples chosen; no base run |

Rules for every new run:

- Read raw transcripts and use a judge with a positive control before any number.
- Never pass `--fewshot` to trained stages.
- Fit all preprocessing on training data only.
- Compare text and activation decoders on the same questions and splits.

## Review concerns for Q2 and Q3 — proposals only

| Review concern | Cheapest proposed check | Status |
|---|---|---|
| Default contraction and role specificity (F5) | Compare role shifts with the default-contraction baseline on independent question halves; include benign-advice controls. | Proposed; not run |
| Steering interpretation and answered-only masks (F6, S2) | Compare directions at matched doses; inspect per-prompt role behavior, failures, and a common item set. | Proposed; not run |
| Option-score interpretation (F7) | Swap answer order and user opinion within each question; inspect full answer mass and free replies. | Proposed; not run |
| Changed Q3 tests (F4) | Show original and amended tests together; define the test family before any new run. | Proposed; not run |

## Next milestone

E0 ran on 05/10 (OLMo-2-1B). Base plays characters far above chance, but does not pass the fixed rule (fails example set 2). The Assistant Axis role rubric failed as a judge for this task.

On 08/10 the owner chose the next experiment, **E3: does OLMo-2-7B base already contain the persona map?** It replaces the E0 follow-up and the order E1 then E2.

- **Revised 08/10 by the owner:** base model only. Step A (Instruct text read by Base, a replication of Lu et al. B.3) is dropped. The base model writes its own role replies; we test (1) whether it plays the role and (2) the persona map from its activations on those replies.
- **Two prompt conditions:** Description (Moskvoretskii et al. 2026 main format) and Description + 2 examples of the same role. Plain text only.
- **Pilot:** 20 roles, examples chosen by a fixed rule from existing Instruct replies. See `experiments/q1_emergence/261008_base_persona_map/NOTE.md`.
- **Judge:** calibrate on about 200 human-labelled replies, including difficult negatives. Use a held-out validation set and report the uncertainty.
- **Stop rule:** if Step B still fails on 14/10/2026, report the negative result and move to the trained stages. Step A stands without Step B.
- Instruct default replies read by Base do not show Base's own default behaviour.
- Thresholds and null tests are fixed before the run. Status: design; not run.

## Owner decisions — open

- E3: success thresholds, the shared text format, the layer set, and GPU access for 7B.
- Which judge, and what cost limit? 23/10: Trini's J8 and Gio's ranking judge (J10) also fail the broken-reply gate on E3 (`experiments/q1_emergence/261023_judge_designs/NOTE.md`). Open: keep owner labels as the final broken label, change the definition, or label more replies.
  - 29/10: a new role fidelity rubric is agreed (`experiments/q1_emergence/261029_judge_validation/RUBRIC.md`). Its validation design (`THRESHOLDS.md` v0.1: 480 owner labels; gates for base and Instruct apart) awaits owner approval. Next milestone for the judge: approval, then sampling and the 40 development labels.
- Do Exp 2 and Exp 3 results also need the banner? They use the same `--fewshot` clouds.
- Who will review shared code or give feedback if the work becomes extended?

## Feedback

No owner or collaborator feedback is recorded in this plan yet.
