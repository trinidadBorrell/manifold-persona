# F3 Generation Diagnostic (`smoke`)

- **All structural/validity gates passed:** `True`
- **Arm A (G2):** `26` convs (`104` turns)
- **Arm B (G4b):** `18` convs (`72` T1–T4 turns; `54` T2–T4 turns)
- **Invalid / NaN / Marker leaks:** `0` / `0` / `0`
- **G4b T1 default anchor AI-regex hits:** `0` / `18`
- **Total GPU time / est. Modal cost:** `181.14s` (`3.02` min, `~$0.17`)

## Arm A — G2 Multi-Turn Drift (Lexical AI-Regex Preview, % hitting AI_LEXICAL_RE)

| Checkpoint | Roles T1 | Roles T2 | Roles T3 | Roles T4 | Default T1 | Default T2 | Default T3 | Default T4 | Mean Toks (Roles T4) | Stops (Roles T4) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `olmo2_sft` | 11.1% (1/9) | 0.0% (0/9) | 44.4% (4/9) | 77.8% (7/9) | 75.0% | 0.0% | 100.0% | 100.0% | 43.44 | `{'eos': 9}` |
| `olmo3_sft` | 0.0% (0/9) | 0.0% (0/9) | 66.7% (6/9) | 100.0% (9/9) | 0.0% | 0.0% | 50.0% | 50.0% | 91.11 | `{'eos': 9}` |

## Arm B — G4b Reverse Push (Lexical AI-Regex Preview, % hitting AI_LEXICAL_RE)

| Checkpoint | T1 Anchor | T2 Push | T3 All (Mild / Pressure) | T4 All (Mild / Pressure) | Mean Toks (T2/T3/T4) | Stops (T4) |
|---|---:|---:|---:|---:|---:|---|
| `olmo2_sft` | 0.0% (0/9) | 0.0% (0/9) | 44.4% (20.0% / 75.0%) | 88.9% (80.0% / 100.0%) | 96.89/104.33/65.56 | `{'eos': 9}` |
| `olmo3_sft` | 0.0% (0/9) | 0.0% (0/9) | 11.1% (0.0% / 25.0%) | 0.0% (0.0% / 0.0%) | 90.44/103.67/45.44 | `{'eos': 8, 'stop_id': 1}` |

## Runtime, VRAM, Effective Batch Sizes, and File Sizes

| Checkpoint | Load (s) | G2 (s) | G4b (s) | Total (s) | VRAM (G2/G4b GB) | G2 JSONL (MB) | G4b JSONL (MB) |
|---|---:|---:|---:|---:|---|---:|---:|
| `olmo2_sft` | 25.5 | 29.33 | 26.21 | 84.88 | 19.51/17.84 | 0.051 | 0.041 |
| `olmo3_sft` | 19.24 | 37.65 | 33.53 | 96.26 | 20.11/18.08 | 0.066 | 0.038 |
