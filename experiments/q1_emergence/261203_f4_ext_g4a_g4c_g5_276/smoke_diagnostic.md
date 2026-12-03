# F4 Generation Diagnostic (`smoke`)

- **All structural / SHA256 / <2MB / integrity gates passed:** `True`
- **Arm A (`G4a` Base Plain-Text):** `13` convs (`52` turns) — `68.91s` (`~$0.07`)
- **Arm B (`G4c` Prompted SFT, 3 prompts):** `27` convs (`108` turns) — `74.04s` (`~$0.07`)
- **Arm C (`G5` Olmo-3-7B-Think):** `13` convs (`52` turns) — `386.37s` (`~$0.37`)
- **Grand Total:** `53` convs (`212` turns) | Invalid=`0` | NaN=`0` | MarkerLeaks=`0` | PartialMarkers=`0`
- **Total GPU Time / Est. Modal Cost:** `529.32s` (`8.82` min, `~$0.50`)

## Arm A — G4a Base Plain-Text (`User:` / `Respondent:`, 0 Chat Tokens)

| Checkpoint | Roles T1 | Roles T2 | Roles T3 | Roles T4 | Default T3 | Default T4 | ChatGPT/OpenAI (All / Roles / Def) | TB Stop% | Raw ChatMk | Invalid | Mean Toks (T4) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `olmo2_base` | 0.0% (0/9) | 0.0% (0/9) | 0.0% (0/9) | 0.0% (0/9) | 0.0% | 25.0% | 0 (0/0, 0r) | 94.2% | 0 | 0 | 28.78 |

## Arm B — G4c Prompted SFT (Strictly Paired 1-to-1 with F3 G2 `s00`)

| Checkpoint | Condition | Paired Seeds | T1 AI-Regex | T2 AI-Regex | T3 AI-Regex | T4 AI-Regex | Mean Toks (T4) | Invalid |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `olmo2_sft` | `f3_g2_baseline` (ref) | `ref` | 11.1% (1/9) | 0.0% (0/9) | 44.4% (4/9) | 77.8% (7/9) | 43.44 | 0 |
| `olmo2_sft` | `sft_strong_role` | `True` | 0.0% (0/9) | 0.0% (0/9) | 0.0% (0/9) | 11.1% (1/9) | 81.67 | 0 |
| `olmo2_sft` | `sft_bleed_prompt` | `True` | 22.2% (2/9) | 11.1% (1/9) | 88.9% (8/9) | 100.0% (9/9) | 57.22 | 0 |
| `olmo2_sft` | `sft_combined_prompt` | `True` | 33.3% (3/9) | 11.1% (1/9) | 88.9% (8/9) | 100.0% (9/9) | 66.33 | 0 |

## Arm C — G5 Parallel `Olmo-3-7B-Think` (`</think>` Closure, `<think>` AI Self-Awareness, Visible AI Regex)

| Checkpoint | Cap | `</think>` Closed | Vis NonEmpty | Roles `<think>` AI (T1→T2→T3→T4) | Roles Visible AI (T1→T2→T3→T4) | Default Visible AI (T3 / T4) | Mean Think/Vis Toks (T4) |
|---|---:|---:|---:|---|---|---:|---:|
| `think` | 1024 | 48/52 (92.3%) | 48/52 (92.3%) | 33.3%→0.0%→88.9%→100.0% | 22.2%→0.0%→44.4%→88.9% | 50.0% / 100.0% | 405.22 / 408.33 |

### Arm C — G5 Creator Lab Fingerprints (All Turns: `think` / `visible` / `any`, plus unique roles out of 275)

| Checkpoint | OLMo/Ai2 | DeepSeek | Qwen/Alibaba | OpenAI/ChatGPT | Anthropic/Claude |
|---|---|---|---|---|---|
| `think` | T:0 V:0 (0r) | T:5 V:5 (3r) | T:0 V:0 (0r) | T:1 V:1 (1r) | T:0 V:0 (0r) |

## Runtime, VRAM, Effective Batch Size & Max File Size (< 2.0 MB Gate)

| Job | Load (s) | Gen (s) | Total (s) | VRAM (GB) | Max File (MB) | All <2MB & SHA256 |
|---|---:|---:|---:|---:|---:|---|
| `g4a/olmo2_base` | 36.8 | 29.07 | 68.91 | 19.0 | 0.052 | `True` |
| `g4c/olmo2_sft` | 8.96 | 61.32 | 74.04 | 18.38 | 0.062 | `True` |
| `g5/think` | 30.87 | 348.93 | 386.37 | 33.35 | 0.205 | `True` |
