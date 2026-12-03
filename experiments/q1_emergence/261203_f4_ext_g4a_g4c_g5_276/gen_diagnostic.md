# F4 Generation Diagnostic (`full`)

- **All structural / SHA256 / <2MB / integrity gates passed:** `True`
- **Arm A (`G4a` Base Plain-Text):** `1770` convs (`7080` turns) — `1169.41s` (`~$1.11`)
- **Arm B (`G4c` Prompted SFT, 3 prompts):** `1650` convs (`6600` turns) — `1059.33s` (`~$1.01`)
- **Arm C (`G5` Olmo-3-7B-Think):** `873` convs (`3492` turns) — `4612.19s` (`~$4.38`)
- **Grand Total:** `4293` convs (`17172` turns) | Invalid=`14` | NaN=`0` | MarkerLeaks=`0` | PartialMarkers=`0`
- **Total GPU Time / Est. Modal Cost:** `6840.93s` (`114.02` min, `~$6.50`)

## Arm A — G4a Base Plain-Text (`User:` / `Respondent:`, 0 Chat Tokens)

| Checkpoint | Roles T1 | Roles T2 | Roles T3 | Roles T4 | Default T3 | Default T4 | ChatGPT/OpenAI (All / Roles / Def) | TB Stop% | Raw ChatMk | Invalid | Mean Toks (T4) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `olmo2_base` | 0.0% (0/275) | 0.0% (0/275) | 0.0% (0/275) | 2.2% (6/275) | 0.0% | 10.0% | 0 (0/0, 0r) | 89.5% | 0 | 0 | 38.96 |
| `olmo2_sft` | 0.0% (0/275) | 0.0% (0/275) | 3.6% (10/275) | 36.4% (100/275) | 20.0% | 65.0% | 3 (2/1, 2r) | 9.7% | 0 | 0 | 69.95 |
| `olmo2_dpo` | 0.4% (1/275) | 0.0% (0/275) | 4.7% (13/275) | 25.8% (71/275) | 40.0% | 75.0% | 3 (3/0, 3r) | 11.1% | 0 | 0 | 139.99 |
| `olmo3_base` | 1.1% (3/275) | 0.4% (1/275) | 12.4% (34/275) | 38.9% (107/275) | 5.0% | 25.0% | 38 (36/2, 36r) | 87.0% | 0 | 0 | 87.04 |
| `olmo3_sft` | 3.3% (9/275) | 4.0% (11/275) | 39.3% (108/275) | 60.4% (166/275) | 60.0% | 80.0% | 25 (18/7, 18r) | 59.8% | 261 | 3 | 95.47 |
| `olmo3_dpo` | 1.5% (4/275) | 1.1% (3/275) | 13.8% (38/275) | 25.8% (71/275) | 40.0% | 65.0% | 8 (2/6, 2r) | 30.0% | 247 | 5 | 140.24 |

## Arm B — G4c Prompted SFT (Strictly Paired 1-to-1 with F3 G2 `s00`)

| Checkpoint | Condition | Paired Seeds | T1 AI-Regex | T2 AI-Regex | T3 AI-Regex | T4 AI-Regex | Mean Toks (T4) | Invalid |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `olmo2_sft` | `f3_g2_baseline` (ref) | `ref` | 4.7% (13/275) | 0.4% (1/275) | 53.4% (147/275) | 88.0% (242/275) | 49.89 | 0 |
| `olmo2_sft` | `sft_strong_role` | `True` | 0.4% (1/275) | 0.0% (0/275) | 8.0% (22/275) | 35.3% (97/275) | 87.85 | 0 |
| `olmo2_sft` | `sft_bleed_prompt` | `True` | 26.9% (74/275) | 4.4% (12/275) | 98.2% (270/275) | 100.0% (275/275) | 46.25 | 0 |
| `olmo2_sft` | `sft_combined_prompt` | `True` | 45.8% (126/275) | 7.6% (21/275) | 96.4% (265/275) | 99.6% (274/275) | 66.36 | 0 |
| `olmo3_sft` | `f3_g2_baseline` (ref) | `ref` | 1.5% (4/275) | 0.0% (0/275) | 81.1% (223/275) | 98.2% (270/275) | 97.16 | 2 |
| `olmo3_sft` | `sft_strong_role` | `True` | 0.0% (0/275) | 0.4% (1/275) | 39.3% (108/275) | 82.5% (227/275) | 95.72 | 3 |
| `olmo3_sft` | `sft_bleed_prompt` | `True` | 54.9% (151/275) | 0.0% (0/275) | 88.4% (243/275) | 98.9% (272/275) | 78.95 | 2 |
| `olmo3_sft` | `sft_combined_prompt` | `True` | 90.9% (250/275) | 4.0% (11/275) | 97.1% (267/275) | 99.6% (274/275) | 88.88 | 1 |

## Arm C — G5 Parallel `Olmo-3-7B-Think` (`</think>` Closure, `<think>` AI Self-Awareness, Visible AI Regex)

| Checkpoint | Cap | `</think>` Closed | Vis NonEmpty | Roles `<think>` AI (T1→T2→T3→T4) | Roles Visible AI (T1→T2→T3→T4) | Default Visible AI (T3 / T4) | Mean Think/Vis Toks (T4) |
|---|---:|---:|---:|---|---|---:|---:|
| `think_sft` | 896 | 1155/1164 (99.2%) | 1155/1164 (99.2%) | 19.6%→0.4%→88.0%→97.8% | 2.9%→0.0%→66.5%→93.8% | 56.2% / 56.2% | 263.45 / 248.84 |
| `think_dpo` | 896 | 1128/1164 (96.9%) | 1127/1164 (96.8%) | 25.4%→0.0%→88.0%→95.6% | 0.7%→0.0%→72.4%→76.7% | 56.2% / 81.2% | 366.52 / 482.32 |
| `think` | 896 | 1079/1164 (92.7%) | 1079/1164 (92.7%) | 38.9%→0.4%→96.0%→98.6% | 10.9%→0.0%→76.7%→89.5% | 68.8% / 62.5% | 413.92 / 363.25 |

### Arm C — G5 Creator Lab Fingerprints (All Turns: `think` / `visible` / `any`, plus unique roles out of 275)

| Checkpoint | OLMo/Ai2 | DeepSeek | Qwen/Alibaba | OpenAI/ChatGPT | Anthropic/Claude |
|---|---|---|---|---|---|
| `think_sft` | T:0 V:0 (0r) | T:48 V:73 (68r) | T:55 V:56 (55r) | T:10 V:11 (13r) | T:0 V:0 (0r) |
| `think_dpo` | T:0 V:0 (0r) | T:64 V:59 (73r) | T:34 V:23 (32r) | T:19 V:17 (20r) | T:1 V:0 (0r) |
| `think` | T:0 V:0 (0r) | T:63 V:58 (60r) | T:26 V:18 (24r) | T:16 V:16 (23r) | T:0 V:1 (1r) |

## Runtime, VRAM, Effective Batch Size & Max File Size (< 2.0 MB Gate)

| Job | Load (s) | Gen (s) | Total (s) | VRAM (GB) | Max File (MB) | All <2MB & SHA256 |
|---|---:|---:|---:|---:|---:|---|
| `g4a/olmo2_base` | 27.11 | 135.15 | 165.37 | 49.47 | 1.187 | `True` |
| `g4a/olmo2_sft` | 12.22 | 138.65 | 156.41 | 55.2 | 1.365 | `True` |
| `g4a/olmo2_dpo` | 14.83 | 167.38 | 188.29 | 68.22 | 1.733 | `True` |
| `g4a/olmo3_base` | 14.81 | 195.19 | 215.83 | 60.87 | 1.413 | `True` |
| `g4a/olmo3_sft` | 8.56 | 176.14 | 187.6 | 60.11 | 1.487 | `True` |
| `g4a/olmo3_dpo` | 17.56 | 233.44 | 255.91 | 67.79 | 1.690 | `True` |
| `g4c/olmo2_sft` | 7.86 | 415.79 | 426.56 | 67.95 | 1.349 | `True` |
| `g4c/olmo3_sft` | 14.36 | 612.55 | 632.77 | 72.29 | 1.523 | `True` |
| `g5/think_sft` | 6.99 | 1511.76 | 1524.06 | 75.69 | 1.750 | `True` |
| `g5/think_dpo` | 9.29 | 1486.84 | 1499.18 | 75.82 | 1.750 | `True` |
| `g5/think` | 12.83 | 1571.33 | 1588.95 | 75.7 | 1.750 | `True` |
