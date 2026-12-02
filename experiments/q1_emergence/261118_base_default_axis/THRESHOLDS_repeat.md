# Rules for the 5 repeats with new default replies (v1.0, 18/11/2026, fixed before any new reply)

Owner choice (18/11/2026): "let's run it again 5 different times in parallel", then "New default replies" (option 2 of three: the base model writes the 40 no-role replies again, 5 times with 5 sampling seeds; the role axis stays the stored one; GPU on Modal).

## Generation (Modal, one A100-80GB per run, 5 runs in parallel)

- Model: `allenai/OLMo-2-1124-7B` at the E3 revision `7df9a82518afdecae4e8c026b27adccc8c1f0032`.
- Code: the E3 generator `../261008_base_persona_map/gen_extract.py`, unchanged: the same prompt (interview header, no guest line), sampling (temperature 0.5, repetition penalty 1.1, top_k 0, top_p 1, 128 new tokens), batch size 32, reply cut and state extraction (mean over the reply tokens at every hidden state).
- Items: the 40 `default_none` items of E3 (all 40 questions, `desc`, no guest).
- Seeds: E3 seed offsets 1001, 1002, 1003, 1004 and 1005, one per run. E3 `run_main` used 0.

## Gates

- F (fresh pass, in the smoke): the Modal setup reads the 40 stored E3 `run_main` default replies (stored prompt and reply ids) and recomputes state 17. Pass: the cosine of each fresh row with its stored row is at least 0.999, and the distance from the Assistant end computed with the fresh rows is within 0.01 of the stored value (0.101). If F fails, the new runs are still reported, and the note says that the numerics differ.
- V (each run): at least 38 of 40 replies are valid.
- Before any number, I read the raw replies of each run (10 per run).

## Analysis (CPU, `repeat_analysis.py`)

- Role axis: the stored E3 `run_main` `desc` role means at state 17 (the same axis as `results/results.json`).
- For each run: the same measures and the same call as `THRESHOLDS.md` v1.0: distance from the Assistant end, the 3 closest roles, 1,000 question resamples, "yes, a helpful person" when the distance is 0.15 or less and all 3 closest roles are in {assistant, translator, counselor, consultant}.
- Report: the call of each of the 5 runs, how many say yes, and the 5 distances and top-3 lists. No pooled claim beyond this count; the reading is the owner's.
