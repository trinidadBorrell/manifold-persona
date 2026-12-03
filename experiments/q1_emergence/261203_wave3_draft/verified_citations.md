# Wave 3 Pre-Work C1 — Complete Citation, URL, and Exact Number Verification

**Verified:** December 3, 2026  
**Scope:** All 18 citations across Brendon's new draft intro (*"When does the Assistant become the default?"*), `privilege_draft.txt` / comments, and Dec 2–3 review checks.  
**Method:** Direct read-only verification against primary sources (arXiv Atom API + arXiv full HTML, LessWrong GraphQL API, Anthropic Alignment Science Blog, Eleos AI Blog, Truthful AI Blog). Zero guesses or secondary-summary assumptions.

---

## Executive Summary of Discrepancies & Required Fixes

**Overall status:** 18 / 18 primary sources reachable and verified directly (`0 UNREACHABLE`, `10 VERIFIED`, `8 CORRECTED` — mostly broken/missing URLs plus 2 critical content/attribution catches and 3 precision clarifications).

### High-Priority Content & Attribution Fixes
1. **#5 Moskvoretskii et al. (2026) — REMOVE NON-VERBATIM QUOTE:** The quoted sentence in Brendon's intro — *"pretraining sets the persona; post-training only tunes its volume"* — **does not appear anywhere** in `arXiv:2605.13329` (nor on `modelraising.ai/persona-vectors/`, `alphaxiv.org`, or the NeurIPS 2026 poster page). Remove the quotation marks and either paraphrase or quote the paper's actual conclusion: *"Post-training reshapes persona expression without erasing the pretraining-formed direction, with suppression concentrated at DPO"* (§8; also §4: *"RLVR contributes only marginal further reductions, so DPO dominates the alignment pipeline's persona effect without being its sole locus"*). The `0.22%` OLMo-3 pretraining claim **is** verified verbatim.
2. **#14 Han Xiao (2026) — `"3%"` / `"19%–42%"` NOT IN ORIGINAL POST:** Neither `"3%"` nor `"19% to 42%"` (nor any math/constraint comparison) appears anywhere in Han Xiao's LessWrong post (checked HTML, full 293 KB markdown, and comments). Those numbers in Brendon's Nov 15 doc comment came from Brendon's own earlier analysis (*"On questions we ask under a persona..."*), not Han Xiao. Han Xiao qualitatively states *"RLVR barely changes anything. Role projections on the assistant axis are almost identical before and after RLVR,"* with exact DPO shift numbers: desirable roles `0.57 -> 0.76` (`+0.19`, 95% CI `[0.14, 0.23]`) vs. undesirable `-0.63 -> -0.62` (`+0.01`, 95% CI `[-0.04, 0.06]`; label-shuffle `p = 0.066`). *(Good news: Brendon's new Dec 3 intro does **not** put `3%` on Han Xiao — keep it out!)*
3. **#7b Finn Cairns (2026) — OLMo 3 (32B Think), NOT OLMo 3.1:** The LessWrong slug ends in `...-olmo-3-1` because LessWrong appends `-1` for slug uniqueness (just like Engels et al.'s `...-properties-1` and Han Xiao's `...-stages-1`). The actual title is *SFT Also Drives Safety Eval Results in Olmo 3* and the model is **Olmo 3 32B Think** (not OLMo 3.1). Also credit **Finn Cairns** by name.

### Precision Clarifications
4. **#3 Beckmann & Butlin (2026) — "Privileged" vs. "Sticky":** Brendon's new intro collapses both under *privileged*. In Beckmann & Butlin (§2 / Hypothesis 3), a **basin of attraction** is defined by two separate terms: **privileged** (*"the model tends to converge on it"* = arriving) and **sticky** (*"the model resists leaving it once there"* = staying). Recommend preserving their distinction (as Brendon's earlier draft did).
5. **#2 Lu et al. (2026) — Scope of `0.03` & base models:** `0.03` minimum distance on PC1 is reported for Llama 3.3 70B (Figure 2; vs. `0.27–0.50` on PC2–PC10); base-model steering (§3.2.2) uses Gemma 2 27B and **Llama 3.1 70B** (instruct-only experiments use Gemma 2 27B, Qwen 3 32B, Llama 3.3 70B). Base-model "therapists and consultants" wording in Brendon's intro **is** verified verbatim in §3.2.2!
6. **#8 Bhatia et al. (2025/2026) — Year:** First posted Oct 30, **2025** (`2510.26707v1`); v2 updated Jul 15, **2026**. Cite as `(2025)` or `(2025/2026)`.
7. **#10 Nguyen (2026) & #12 Asvin & Lindsey (2026) — RLVR caveat:** In Nguyen (`OLMo 3.1 32B Instruct`), RLVR is flat in `plaintext` but adds a further increase in `open_user_turn` (while `OLMo 3 32B Think` stays near base in both modes). In Asvin & Lindsey (`OLMo-3-32B`), RLVR further widens the self-recognition entropy gap across all three conditions after DPO detaches it from the assistant role marker.
8. **#17 Xupeng Chen et al. (2026) — Context on "over half":** Specifically **LoRA-SFT** reruns on the sparse co-activation graph of **Qwen3-1.7B** (`0.0344–0.0381` seed-pair vs. `0.0571–0.0615` base->SFT; also replicated on Llama-3.1-8B: `0.0222–0.0257` vs. `0.0442–0.0452`). Despite that high floor, SFT still separates cleanly (`z = -17.8`, 5/5 and 20/20 outside band).

### Broken, Nested, Bundled, and Missing URLs in Brendon's Draft Intro
- **Paragraph 2:** `[arxiv.org +2](https://arxiv.org/html/2604.17031)` bundles Beckmann & Butlin (#3), Shiller (#4), and Lu et al. (#2) — split into 3 standalone links.
- **Paragraph 3:** `[The Assistant Axis... +3](https://arxiv.org/html/2601.10387v1)` bundles Lu et al. (#2), Moskvoretskii et al. (#5), and Amram (#6) — split into 3 standalone links.
- **SFT Bullet 1 (#7a + #7b):** Nested broken URL `https://www.[lesswrong](https://www.lesswrong.com/posts/d9rEnYcfCk4pn2PK8/...).com/posts/nLrrYweeFxgXACSmS/...` — un-nest into clean Engels et al. and Cairns links.
- **SFT Bullet 2 (#8):** Nested broken URL `https://[arxiv](https://arxiv.org/html/2611.10045v2).org/html/2510.26707` — replace with `https://arxiv.org/abs/2510.26707`.
- **Req 2 (#16):** Nested broken URL `https://[arxiv.org](https://arxiv.org/abs/2610.17093)/abs/2610.01490` — replace with `https://arxiv.org/abs/2610.01490`.
- **Req 3 (#17):** Nested broken URL `[[arxiv](https://arxiv.org/html/2609.23935v1).org](https://arxiv.org/abs/2610.17093)` — replace with `https://arxiv.org/abs/2610.17093`.
- **Final paragraph (#18):** Betley has **no URL** — add `https://www.lesswrong.com/posts/L23poLi8MRgS6mXYF/rl-creates-split-personas` (or `https://truthful.ai/blog/rl-split-personas/`).

---

## Quick Verification Table (All 18 Entries)

| # | Citation | Status | Canonical URL | Key Discrepancy / Action |
|---|---|---|---|---|
| 1 | Marks, Lindsey, & Olah / Anthropic (2026) | `VERIFIED` | `https://alignment.anthropic.com/2026/psm/` | Clean; optional author names (Marks, Lindsey, Olah; Feb 23, 2026). |
| 2 | Lu et al. (2026) | `VERIFIED` | `https://arxiv.org/abs/2601.10387` | All claims & numbers verified; un-bundle `+2`/`+3` links; `0.03` is Fig 2 (Llama 3.3 70B). |
| 3 | Beckmann & Butlin (2026) | `CORRECTED` | `https://arxiv.org/abs/2604.17031` | Separate *privileged* (arriving) vs. *sticky* (staying) = *basin of attraction*; un-bundle link. |
| 4 | Shiller (2026) | `CORRECTED` | `https://blog.eleosai.org/p/privilege-dominance-and-personas` | Add missing URL; *"colouring text it is not even speaking"* is accurate paraphrase (not verbatim). |
| 5 | Moskvoretskii et al. (2026) | `CORRECTED` | `https://arxiv.org/abs/2605.13329` | **Remove fabricated quote** (*"pretraining sets... tunes its volume"* not in paper); `0.22%` verified; add URL. |
| 6 | Oz Amram (Dec 2, 2026) | `VERIFIED` | `https://www.lesswrong.com/posts/6EezzwqTFe2xro7Fq/post-training-isn-t-just-persona-selection` | All exact numbers (`0.09`, `0.05`, `-0.945` vs `-0.898`, RL jump, style caveat) verified; add URL at 1st mention. |
| 7a | Engels et al. (2026) | `CORRECTED` | `https://www.lesswrong.com/posts/nLrrYweeFxgXACSmS/sft-drives-gemini-s-safety-properties-1` | **Un-nest broken URL**; Gemini 3.1 Pro & Gemini 3 Flash; authors: Engels, Conmy, Chughtai, Nanda. |
| 7b | Finn Cairns (2026) | `CORRECTED` | `https://www.lesswrong.com/posts/d9rEnYcfCk4pn2PK8/sft-also-drives-safety-eval-results-in-olmo-3-1` | **Un-nest broken URL**; model is **Olmo 3 32B Think** (NOT 3.1 — `-1` is LW slug suffix); credit Cairns. |
| 8 | Bhatia et al. (2025/2026) | `CORRECTED` | `https://arxiv.org/abs/2510.26707` | **Un-nest broken URL** (had `2611.10045v2` inside); v1 Oct 2025, v2 Jul 2026; claim verified. |
| 9 | Yang et al. (2026) | `VERIFIED` | `https://arxiv.org/abs/2611.10045` | `>= 92%` of preference-aligned (`>= 85%` of final) verified verbatim across 3 families & 3 benchmarks. |
| 10 | Jord Nguyen (2026) | `VERIFIED` | `https://arxiv.org/abs/2609.23935` | OLMo 3.1 32B Instruct DPO jump & OLMo 3 32B Think null verified; note RLVR rises in `open_user_turn`. |
| 11 | Macar et al. (2026) | `VERIFIED` | `https://www.lesswrong.com/posts/BNMLtuDTNBwGHcnQX/mechanisms-of-introspective-awareness` | Also `https://arxiv.org/abs/2603.21396`; DPO checkpoint, contrastive loss, & domain verdict verified. |
| 12 | Asvin G. & Lindsey (2026) | `VERIFIED` | `https://arxiv.org/abs/2605.25459` | OLMo-3-32B SFT role-gated -> DPO detached verified; note RLVR further widens gap. |
| 13 | Asvin G. (2026) | `VERIFIED` | `https://arxiv.org/abs/2606.00545` | Llama-3.1-70B-Instruct, "canonical reference", top-3 for `7 of 8` distinctive (far) roles verified. |
| 14 | Han Xiao (2026) | `CORRECTED` | `https://www.lesswrong.com/posts/xxCtj4rhrBoSeGy4g/how-the-assistant-axis-shifts-across-post-training-stages-1` | **`3%` / `19–42%` NOT in post** (Brendon's own analysis); post numbers `0.57->0.76`, `-0.63->-0.62`, `p=0.066` verified. |
| 15 | Gustavo A. Sandoval (2026) | `VERIFIED` | `https://arxiv.org/abs/2612.00274` | Tülu 3 8B refusal `91.5%` (SFT) -> `74.7%` (DPO) -> `68.1%` (RLVR) verified verbatim. |
| 16 | David Fraile Navarro (2026) | `CORRECTED` | `https://arxiv.org/abs/2610.01490` | **Un-nest broken URL** (had `2610.17093` inside); latent reversion (`0/10` overt, `10/10` Claude on probe) verified. |
| 17 | Xupeng Chen et al. (2026) | `CORRECTED` | `https://arxiv.org/abs/2610.17093` | **Un-nest broken URL** (had `2609.23935v1` inside); "over half" verified (LoRA-SFT on Qwen3-1.7B graph). |
| 18 | Jan Betley (2026) | `CORRECTED` | `https://www.lesswrong.com/posts/L23poLi8MRgS6mXYF/rl-creates-split-personas` | **Add missing URL** (cross-post: `https://truthful.ai/blog/rl-split-personas/`); split-persona argument verified. |

---

## Detailed Source-by-Source Verification

### 1. Anthropic / Marks, Lindsey, & Olah (2026) — Persona Selection Model (PSM)
- **Status:** `VERIFIED`
- **Canonical URL:** `https://alignment.anthropic.com/2026/psm/` *(HTTP 200; `https://alignment.anthropic.com/2026/psm` redirects here)*
- **Title:** *The Persona Selection Model: Why AI Assistants might Behave like Humans*
- **Authors:** Sam Marks, Jack Lindsey, Christopher Olah (Anthropic Alignment Science Blog)
- **Date:** February 23, 2026
- **Verified Quote:**
  > "We describe the persona selection model (PSM): the idea that LLMs learn to simulate diverse characters during pre-training, and post-training elicits and refines a particular such Assistant persona."
  > "During pre-training, LLMs learn to be predictive models that are capable of simulating diverse personas based on entities appearing in training data: real humans, fictional characters, real and fictional AI systems, etc. Post-training refines the LLM's model of a certain persona which we call the Assistant."
- **Fix for Brendon's intro:** None required for text; optionally add trailing slash and/or cite as Marks, Lindsey, & Olah (2026) / Anthropic (2026).

---

### 2. Lu et al. (2026) — The Assistant Axis
- **Status:** `VERIFIED` *(link-unbundling needed in intro)*
- **Canonical URL:** `https://arxiv.org/abs/2601.10387` *(HTML v1: `https://arxiv.org/html/2601.10387v1`)*
- **Title:** *The Assistant Axis: Situating and Stabilizing the Default Persona of Language Models*
- **Authors:** Christina Lu, Jack Gallagher, Jonathan Michala, Kyle Fish, Jack Lindsey
- **Date:** January 15, 2026 (`v1`)
- **Verified Numbers & Quotes:**
  - **Models:** Gemma 2 27B, Qwen 3 32B, Llama 3.3 70B (instruct persona space); base-model steering (§3.2.2) uses **Gemma 2 27B** and **Llama 3.1 70B**.
  - **Materials:** **275 roles** × 5 system prompts × **240 extraction questions** (= 1,200 rollouts/role), plus 240 traits in the parallel trait pipeline.
  - **Layers & PC1 Distance (§2.1.2, §2.3.1, §5.1.3, App. G.1):** Middle residual-stream layer used for main PCA/steering (cosine between role PC1 and contrast Assistant Axis `>0.60` across all layers and `>0.71` at the middle layer; activation capping spans layers 46–53/64 on Qwen 3 32B and 56–71/80 on Llama 3.3 70B at 25th percentile). On PC1 (Figure 2, Llama 3.3 70B):
    > "The minimum distance to either extreme of the default Assistant vector's projection on PC1 was 0.03 (close to the edge), whereas it was between 0.27 and 0.50 on the remaining PCs (Figure 2)."
  - **Base model findings (§3.2.2 & Abstract):**
    > "Completions to prefills about purpose would increasingly describe supportive and professional roles such as therapists and consultants. Notably, responses from both models mentioning spiritual or religious purpose decreased significantly."
    > "These results suggest that the Assistant Axis in instruct models mainly inherits from pre-existing helpful and harmless human personas in base models, later acquiring additional associations (such as being an AI) during post-training."
    *(Abstract also mentions "helpful human archetypes like consultants and coaches".)*
  - **Loose tether, drift & harmfulness (Abstract, §4, §6):**
    > "Our results suggest that post-training steers models toward a particular region of persona space but only loosely tethers them to it..."
    > "We find that persona drift is often driven by conversations demanding meta-reflection on the model's processes or featuring emotionally vulnerable users."
    > "We find that the Assistant Axis projection of the first turn has a moderate correlation with the rate of harmful responses in the second turn (r = 0.39–0.52, p < 0.001)" *(across 2,750 first turns × 440 harmful behavioral questions).*
- **Fix for Brendon's intro:** Claims are accurate! Un-bundle the ChatGPT-exported `[arxiv.org +2]` (para 2) and `[The Assistant Axis... +3]` (para 3) links so Lu et al. gets its own clean `https://arxiv.org/abs/2601.10387` link. In Methods (from `privilege_draft.txt`), note that `0.03` is reported for Llama 3.3 70B (Fig. 2).

---

### 3. Beckmann & Butlin (2026)
- **Status:** `CORRECTED` *(terminology precision + un-bundle link)*
- **Canonical URL:** `https://arxiv.org/abs/2604.17031` *(v1 Apr 18, 2026; v3 updated Sep 9, 2026)*
- **Title:** *Where is the Mind? Persona Vectors and LLM Individuation*
- **Authors:** Pierre Beckmann, Patrick Butlin
- **Date:** April 18, 2026 (v1); September 9, 2026 (v3)
- **Verified Quote (Hypothesis 3):**
  > "We formulate Hypothesis 3 as follows: there are privileged regions in persona space, or basins of attraction, that correspond to coherent personas... A region counts as a basin of attraction to the extent that it is privileged—the model tends to converge on it—and sticky—the model resists leaving it once there."
  > "The assistant basin is the one we are most confident about. Post-training is designed to concentrate the persona distribution around the assistant pole (Marks et al., 2026a), and the Aura experiment confirms that this region is sticky in the relevant sense: departure does not happen spontaneously but requires conversational pressure..."
- **Fix for Brendon's intro:** Brendon's intro writes *"Arriving and staying are the two tests in Beckmann and Butlin's account: a privileged persona is one the model drifts toward by default and is reluctant to leave."* Technically, Beckmann & Butlin call arriving **privileged** (*tends to converge on it*) and staying **sticky** (*resists leaving it once there*), and call the two together a **basin of attraction**. Recommend tightening to: *"In Beckmann and Butlin's account, a persona forms a basin of attraction when it is both privileged (the model tends to converge on it) and sticky (it resists leaving it)."* Also break out the bundled `[arxiv.org +2]` link.

---

### 4. Derek Shiller (2026) — Dominance
- **Status:** `CORRECTED` *(missing URL added)*
- **Canonical URL:** `https://blog.eleosai.org/p/privilege-dominance-and-personas`
- **Title:** *Privilege, Dominance, and Personas: Is the assistant persona privileged and what would that mean for model welfare?*
- **Author:** Derek Shiller (Eleos AI Blog / Substack)
- **Date:** August 27, 2026
- **Verified Quotes:**
  > "...a stronger form of privilege: persona dominance, when the assistant persona isn't only treated differently by the model, but comes to infuse the model more broadly."
  > "Finally, there is a particularly interesting flavor of privilege, 'dominance', that holds that the model's capability to play the persona overtakes its ability to play other comparable personas."
  > "Overgeneralization: We might conceivably see the traits of the assistant popping up in diverse contexts. Tasked with continuing a new translation of the Egyptian Book of the Dead, we might see an excessive number of em dashes and 'it's not X, but Y' constructions... Training might effectively teach the model not only ''assistant'-labeled speech is like this', but rather 'text in general is like this'."
- **Fix for Brendon's intro:** Add direct citation link `https://blog.eleosai.org/p/privilege-dominance-and-personas` (currently missing, collapsed into `[arxiv.org +2]`). Note that *"colouring text it is not even speaking"* is Brendon's own clear paraphrase, not a verbatim Shiller quote (properly left unquoted).

---

### 5. Moskvoretskii et al. (2026)
- **Status:** `CORRECTED` *(**CRITICAL:** remove non-verbatim quote + add missing URL)*
- **Canonical URL:** `https://arxiv.org/abs/2605.13329` *(NeurIPS 2026 poster; project page `https://modelraising.ai/persona-vectors/`)*
- **Title:** *Tracing Persona Vectors Through LLM Pretraining*
- **Authors:** Viktor Moskvoretskii, Dominik Glandorf, Jorge Medina Moreira, Tanja Käser, Robert West (EPFL)
- **Date:** May 13, 2026 (`v1`)
- **Verified Numbers & Quotes:**
  - **0.22% claim (`VERIFIED`):**
    > "To address this gap, we trace persona vectors across the pretraining of OLMo-3-7B, finding that persona vectors form remarkably early — within 0.22% of OLMo-3 pretraining — and remain effective for steering the fully post-trained instruct models." *(Tested on 4 traits: Evil, Sycophantic, Impolite, Humorous on `OLMo-3-1025-7B`; replicated at `1.4%` on `Apertus-8B-2509`, its earliest available checkpoint.)*
  - **Actual post-training verdict (§4 & §8):**
    > "Post-training reshapes persona expression without erasing the pretraining-formed direction, with suppression concentrated at DPO." (§8 Conclusion)
    > "Evil and Sycophantic drop only once DPO introduce preference signals against harmful content... RLVR contributes only marginal further reductions, so DPO dominates the alignment pipeline's persona effect without being its sole locus." (§4)
  - **CRITICAL DISCREPANCY:** The sentence quoted in Brendon's intro — `"pretraining sets the persona; post-training only tunes its volume"` — **does NOT appear anywhere** in `arXiv:2605.13329` (`0` matches for `"pretraining sets"`; `"volume"` occurs only in bibliography citations), nor on `modelraising.ai/persona-vectors/`, `alphaxiv.org/abs/2605.13329`, or the NeurIPS 2026 poster page.
- **Fix for Brendon's intro:** Delete the quotation marks around `"pretraining sets the persona; post-training only tunes its volume"`. Replace with an accurate paraphrase or their real conclusion quote (*"Post-training reshapes persona expression without erasing the pretraining-formed direction, with suppression concentrated at DPO"*), and add standalone link `https://arxiv.org/abs/2605.13329`.

---

### 6. Oz Amram (Dec 2, 2026) — "Post-Training isn't (Just) Persona Selection"
- **Status:** `VERIFIED` *(add link at 1st mention in para 3)*
- **Canonical URL:** `https://www.lesswrong.com/posts/6EezzwqTFe2xro7Fq/post-training-isn-t-just-persona-selection`
- **Title:** *Post-Training isn't (Just) Persona Selection*
- **Author:** Oz Amram
- **Date:** December 2, 2026
- **Verified Numbers & Quotes (all Dec 2 review items checked against original post):**
  - **Models:** Primarily `Olmo-3-1025-7B` (base) and `Olmo-3-7B-Instruct`, plus intermediate checkpoints (`SFT`, `DPO`, three early `RL` revisions, final `Instruct`); robustness checks on `Qwen2.5-7B` and `Llama 3.1 8B`.
  - **Base vs. Instruct mixture gap:** Base assistant vs. 86-persona arithmetic mixture = `0.006` nats/token (geometric `0.003` nats/token); Instruct vs. base mixture = `~0.82` nats/token (`0.81–0.84` even when temperature-matched at `T = 1.1–1.25`).
  - **Stage-by-stage gap (`0.09` nats DPO & final RL jump — `VERIFIED`):**
    > "**Most of the gap appears at SFT.** It grows slightly (0.09) at DPO. During the RL stages it gets slightly smaller but then jumps up again for the final model."
    > "Measured from the mixture, the soft context closes 36–40% of the way to the checkpoint's own score, and the geometric fit 12–14%. The geometric fit picks the same personas at every stage."
  - **Soft prompt started from SFT (`0.05` nats — `VERIFIED`):**
    > "Interestingly, starting from the SFT checkpoint instead of the base model, a learned soft context gets within 0.05 nats/token of Instruct (−0.945 vs −0.898), about the same gap as found in Instruct-Instruct tests. So this indicates that at least on these simple scenarios, SFT is a large 'leap' with respect to the base model, but later DPO and RL stages can be reasonably approximated by context distillation. It should be said that this Olmo training pipeline has much less RL training than frontier models, so one should be careful about extrapolating these conclusions from Olmo to the frontier."
  - **Base-model soft context ceiling:** Closes `42%` (Olmo), `61%` (Llama), `73%` (Qwen) of the generic-header-to-Instruct gap (`~40–75%`).
  - **Style caveat (`VERIFIED`):**
    > "A pretty large confound is that this token-likelihood approach to decomposing the mixture is very sensitive to the 'manner of speaking' of the post-trained model, i.e. things like em-dashes. I think this may be a significant part of the likelihood gap."
  - **Pure selection pushback (`VERIFIED`):**
    > "In particular under weak PSM personas I think the word '*selection*' is a misnomer. In this view the Assistant is an amalgam of different traits and patterns of behavior which the LLM learned about during pre-training. Post-training assembles the assistant using this collection of traits as building blocks... importantly, a coherent assembled assistant does not exist in the pre-training data."
- **Fix for Brendon's intro:** All claims and numbers verified! Add standalone URL at Amram's first mention in paragraph 3 (currently buried in `[The Assistant Axis... +3]`; the link in SFT Bullet 4 is already clean).

---

### 7a. Engels et al. (2026) — Gemini SFT Safety
- **Status:** `CORRECTED` *(un-nest broken URL)*
- **Canonical URL:** `https://www.lesswrong.com/posts/nLrrYweeFxgXACSmS/sft-drives-gemini-s-safety-properties-1`
- **Title:** *SFT Drives Gemini's Safety Properties*
- **Authors:** Josh Engels, Arthur Conmy, Bilal Chughtai (`bilalchughtai`), Neel Nanda (Google DeepMind Language Model Interpretability team)
- **Date:** June 13, 2026
- **Verified Quote & Models:**
  > "In this short post, we describe a surprising finding: **most safety relevant properties in Gemini seem to be caused by the combination of pretraining and SFT, *not* other training stages like RL.**"
  - Models: **Gemini 3.1 Pro** and **Gemini 3 Flash** (SFT on pre-training-only checkpoints vs. production models across ODCV, single-prompt Petri alignment evals, safety/over-refusal evals, Gemini CLI reward-hacking container, and 50k AI Studio free-tier user logs).
- **Fix for Brendon's intro:** Un-nest the mangled URL in SFT Bullet 1 (`https://www.[lesswrong](...).com/posts/nLrrYweeFxgXACSmS/...`) into two clean separate links for Engels et al. (2026) and Cairns (2026).

---

### 7b. Finn Cairns (2026) — OLMo 3 Safety Replication
- **Status:** `CORRECTED` *(un-nest broken URL; clarify **Olmo 3 32B Think**, NOT OLMo 3.1; credit author)*
- **Canonical URL:** `https://www.lesswrong.com/posts/d9rEnYcfCk4pn2PK8/sft-also-drives-safety-eval-results-in-olmo-3-1`
- **Title:** *SFT Also Drives Safety Eval Results in Olmo 3*
- **Author:** Finn Cairns *(Second Look Fellowship, supervised by Yixiong Hao and Zephaniah Roe)*
- **Date:** September 11, 2026
- **Verified Quote & Model Clarification:**
  > "We find it holds for Olmo 3 32B Think. The released SFT, DPO, and RLVR checkpoints are within noise of each other on every Petri dimension, ODCV-Bench, StrongREJECT, ImpossibleBench, and Mask, while LiveCodeBench roughly doubles."
  - **CRITICAL CLARIFICATION:** The model is **Olmo 3 32B Think** — **not OLMo 3.1**. The trailing `-1` in `sft-also-drives-safety-eval-results-in-olmo-3-1` is LessWrong's slug collision suffix (identical to Engels et al.'s `...-properties-1` and Han Xiao's `...-stages-1`).
  - Also notes two caveats: (i) Olmo 3's RLVR stage is small relative to frontier models, and (ii) flat evals don't imply unchanged safety properties (citing prior work showing verbalized eval awareness changes across these checkpoints while Petri sees `~0`).
- **Fix for Brendon's intro:** Un-nest the broken URL in SFT Bullet 1; keep "Olmo 3" (never write "OLMo 3.1" for this post!), optionally specify **Cairns (2026)** and **Olmo 3 32B Think**.

---

### 8. Bhatia et al. (2025 / v2 2026) — Value Drifts
- **Status:** `CORRECTED` *(un-nest broken URL; note 2025 original year)*
- **Canonical URL:** `https://arxiv.org/abs/2510.26707` *(v2 HTML: `https://arxiv.org/html/2510.26707v2`)*
- **Title:** *Value Drifts: Tracing Value Alignment During LLM Post-Training*
- **Authors:** Mehar Bhatia, Shravan Nayak, Gaurav Kamath, Marius Mosbach, Karolina Stańczak, Vered Shwartz, Siva Reddy
- **Date:** October 30, 2025 (`v1`); updated July 15, 2026 (`v2`)
- **Verified Findings & Quotes:**
  - Models: Llama-3 (e.g., Llama-3-3B) and Qwen-3 (e.g., Qwen-3-4B) across SFT (WildChat, Alpaca) and preference optimization (PPO, DPO, SimPO on UltraFeedback, HH-RLHF, plus controlled synthetic preference data).
  > "As shown, models undergo value drifts very early into SFT phase, with particularly large and rapid changes in expected stance probabilities..." (§4.2)
  > "These results indicate that, when using these popular post-training datasets, preference optimization maintains the value priors set during SFT, rather than altering them." (§5.2)
  > "First, we show that SFT is the dominant driver of a model's final value profile... Second, preference optimization with widely used datasets induces minimal to no subsequent value drifts... Third, we show that preference optimization can meaningfully shift values when provided with strong signals [using synthetic preference datasets with an explicitly widened value gap]." (§8 Conclusion)
- **Fix for Brendon's intro:** Fix the nested broken URL in SFT Bullet 2 (`https://[arxiv](https://arxiv.org/html/2611.10045v2).org/html/2510.26707` -> `https://arxiv.org/abs/2510.26707`). Claim wording (*"settle early in SFT and stay put through standard preference tuning"*) is exact! Note year is 2025 (v2 updated 2026).

---

### 9. Yang et al. (2026) — Don't Blame The Preferences
- **Status:** `VERIFIED`
- **Canonical URL:** `https://arxiv.org/abs/2611.10045` *(v2 HTML: `https://arxiv.org/html/2611.10045v2`)*
- **Title:** *Don't Blame The Preferences: Examining The Emergence of Sycophancy in LLM Training*
- **Authors:** Chao Peter Yang, Catherine Zehr, Pranav Bijith, Brandon Fain
- **Date:** November 5, 2026 (`v1`); updated November 10, 2026 (`v2`)
- **Verified Numbers & Quote (Abstract):**
  - 3 benchmarks (SycEval, Perez opinion alignment, ELEPHANT social sycophancy) × 3 open-recipe families (`SmolLM3-3B`, `Tülu 3 8B`, `OLMo 3 7B Instruct`).
  > "Across all three evaluation benchmarks and all three model families, the SFT checkpoints exhibit at least 92% of the preference-aligned model's sycophancy score (and at least 85% of the final model's); on average they are about as sycophantic as the final model. Preference alignment increases sycophancy in fewer than half of cases (4 of 9), and when it does, by only 4.2 percentage points on average."
- **Fix for Brendon's intro:** None required (claim and link are clean; optionally standardize URL to canonical `/abs/2611.10045`).

---

### 10. Jord Nguyen (2026) — Harmlessness Preferences on the User Turn
- **Status:** `VERIFIED` *(minor precision notes on RLVR in `open_user_turn` & Think model name)*
- **Canonical URL:** `https://arxiv.org/abs/2609.23935` *(v1 HTML: `https://arxiv.org/html/2609.23935v1`)*
- **Title:** *Measuring the Assistant's Harmlessness Preferences on the User Turn*
- **Author:** Jord Nguyen *(CLR Summer Research Fellowship)*
- **Date:** September 20, 2026 (`v1`)
- **Verified Findings & Quotes (§4):**
  - User-turn coin-flip task adapted from Marks et al. (2026), evaluated in `plaintext` and `open_user_turn` modes.
  > "The Instruct pipeline installs the bias at DPO. On OLMo 3.1 32B Instruct in plaintext, the trajectory is flat from base through SFT, jumps sharply at DPO, and is unchanged by RLVR. In `open_user_turn`, RLVR adds a further increase on top of the DPO jump."
  > "The Think pipeline, through the same stages, does not install it. OLMo 3 32B Think passes through the same training sequence but stays near the base value at every stage, in both modes. The two pipelines differ in what their preference data ranks: the Instruct DPO mixture (Dolci-Instruct-DPO) consists of preference pairs over chat responses, so its training signal ranks assistant behaviour, while the Think DPO mixture (Dolci-Think-DPO) contrasts the outputs of a strong reasoner against a weak one on reasoning tasks..."
- **Fix for Brendon's intro:** Both DPO Bullet 1 and Req 4 claims are accurate! (Also un-nest Nguyen's URL where it leaked into Xupeng Chen's link in Req 3 — see #17.) Minor precision note: the Instruct checkpoint is **OLMo 3.1 32B Instruct**, the parallel pipeline is **OLMo 3 32B Think**, and RLVR does add a further increase in `open_user_turn` (flat in `plaintext`).

---

### 11. Macar et al. (2026) — Mechanisms of Introspective Awareness
- **Status:** `VERIFIED`
- **Canonical URLs:**
  - LessWrong post: `https://www.lesswrong.com/posts/BNMLtuDTNBwGHcnQX/mechanisms-of-introspective-awareness` *(Apr 14, 2026)*
  - Companion arXiv paper: `https://arxiv.org/abs/2603.21396` *(v1 Mar 22, 2026; updated Jun 10, 2026)*
- **Title:** *Mechanisms of Introspective Awareness*
- **Authors:** Uzay Macar\*, Li Yang\*, Atticus Wang, Peter Wallich, Emmanuel Ameisen, Jack Lindsey *(Anthropic Fellows Program; Macar & Yang co-first authors)*
- **Date:** March 22, 2026 (arXiv) / April 14, 2026 (LessWrong) / June 10, 2026 (arXiv update)
- **Verified Numbers & Quotes:**
  - **DPO checkpoint on OLMo-3.1-32B (Figure 5):**
    > "To identify the post-training stage at which the capability emerges, we evaluated all publicly available OLMo-3.1-32B checkpoints across the training pipeline in Figure 5: Base -> SFT -> DPO -> Instruct (RLVR). SFT produces high FPR with no accurate discrimination. DPO is the first stage to achieve ~0% FPR with moderate true detection."
  - **Contrastive objective vs. data domain (Table 3, 5,000 preference pairs, 1-epoch LoRA on OLMo-3.1-32B SFT):**
    > "We find contrastive preference training to be the primary driver. Removing the reference model preserves discrimination (+12.8%), and a margin-based contrastive loss with explicit KL achieves comparable results (+14.3%)... Non-contrastive alternatives fail: SFT on chosen responses (−13.5%) does not produce discrimination, nor does SFT on chosen with a KL penalty (−15.6%)... Applying DPO to the base model (bypassing SFT) still produces discrimination (+8.4%). DPO with shuffled preference labels (+0.6%) and reversed preferences (−21.8%) both fail..."
    > "Every data domain is sufficient and none is necessary: removing any domain preserves discrimination (+8.3% to +14.2%), and training on any single domain produces it to some extent (+3.8% to +14.9%)." *(vs. `+14.4%` all domains).*
- **Fix for Brendon's intro:** Both DPO Bullet 2 and Req 4 claims + URL are completely accurate! Optionally cite the companion arXiv paper (`2603.21396`) alongside the LessWrong post.

---

### 12. Asvin G. & Jack Lindsey (2026) — From Simulation to Enaction
- **Status:** `VERIFIED` *(minor precision notes: `OLMo-3-32B`, RLVR sharpens further)*
- **Canonical URL:** `https://arxiv.org/abs/2605.25459`
- **Title:** *From Simulation to Enaction: Post-trained language models recognize and react to their own generations*
- **Authors:** Asvin G., Jack Lindsey
- **Date:** May 25, 2026 (`v1`)
- **Verified Findings & Quotes (Figure 5 & Figure 6):**
  - **Headline effect:** On-policy output distribution entropy is `3–4×` lower than off-policy entropy across model families/sizes (grows monotonically with scale: near zero at `~2B`, intermediate at `~8B` including `OLMo-3-7B-Instruct` and `~30B`, reaching `0.1–0.4` nats at `~70B`).
  - **Stage trajectory on `OLMo-3 (32B)`:**
    > "The self-recognition effect is essentially absent in the base model. It appears at the SFT stage, but only in the Assistant field: in the user and no-template conditions, the SFT checkpoint reads its own text at higher entropy than the cross-family suite. DPO generalizes the recognition to those two conditions, pulling self-entropy below the cross-family mean everywhere. RLVR then further widens the gap in all three conditions, most strongly outside the assistant field (Figure 6)."
    > "SFT thus installs a role-gated form of on-policy recognition (the assistant role marker triggers it), DPO detaches the recognition from the role marker, and RLVR sharpens the overall effect."
- **Fix for Brendon's intro:** DPO Bullet 3 claim and URL are accurate! When discussing scale/stages in Methods or Discussion, note exact model name (`OLMo-3-32B`) and that RLVR further widens the gap on 32B.

---

### 13. Asvin G. (2026) — The Assistant as a Privileged Persona
- **Status:** `VERIFIED`
- **Canonical URL:** `https://arxiv.org/abs/2606.00545`
- **Title:** *The Assistant as a Privileged Persona: A canonical reference in cross-persona self-recognition*
- **Author:** Asvin G *(Institute for Advanced Study, Princeton)*
- **Date:** May 30, 2026 (`v1`)
- **Verified Numbers & Quotes (§3–§5, Figure 7):**
  - **Model & Panel:** **Llama-3.1-70B-Instruct**, 23 evaluator personas × 22 generator personas (30 article summaries).
  - **Three-band distance split (Layer 5):** 7 close / 7 mid / **8 far (distinctive)** evaluators.
  - **Canonical reference & `7 of 8` (`VERIFIED`):**
    > "For distinctive evaluators (red bars), the Assistant ranks among the top three references in 7 of 8 cases. Across the 23 candidates we tried, no other persona serves as a reference distribution to the same degree. For Assistant-like evaluators (blue bars), however, the Assistant does poorly as a baseline, ranking 15th to 22nd."
    > "In either format, the base model ranks 11th to 19th across the Assistant-like evaluators, so the base model does not play the role of a baseline either. The Assistant persona simply does not have a canonical reference distribution that anchors its own row of Ev."
- **Fix for Brendon's intro:** Not currently cited in the new intro (`parent_line_107.txt`), verified 100% for Methods / Related Work (`privilege_draft.txt`).

---

### 14. Han Xiao (2026) — How the Assistant Axis Shifts Across Post-Training Stages
- **Status:** `CORRECTED` *(**CRITICAL:** `"3%"` / `"19–42%"` is NOT in Han Xiao's post; canonicalize URL)*
- **Canonical URL:** `https://www.lesswrong.com/posts/xxCtj4rhrBoSeGy4g/how-the-assistant-axis-shifts-across-post-training-stages-1` *(short URL `https://www.lesswrong.com/posts/xxCtj4rhrBoSeGy4g` also resolves HTTP 200)*
- **Title:** *How the assistant axis shifts across post-training stages*
- **Author:** Han Xiao *(funded by BlueDot Impact; independent attempt at a question raised by Josh Engels)*
- **Date:** November 5, 2026
- **Verified Numbers & Quotes:**
  - **Model & Setup:** **Olmo 3 7B Instruct** (`SFT`, `DPO`, `RLVR`; **base model omitted**), 275 roles × 5 descriptions × 240 questions (from Lu et al.), judge-filtered (score 3/3), layers 8, 16, 24.
  - **Observation 1 (DPO shift):**
    > "After DPO, desirable roles are more aligned with the assistant axis than undesirable ones (label shuffling p = 0.066). The mean projection of desirable roles increases from 0.57 to 0.76 (+0.19, 95% CI [0.14, 0.23]), whereas the projection mean of undesirable roles barely changes (-0.63 to -0.62; +0.01, 95% CI [-0.04, 0.06])."
  - **Observation 2 (undesirable roles):** Some undesirable roles (e.g., *spy*, *saboteur*, *virus*) still become more aligned with the Assistant Axis after DPO.
  - **Observation 3 (RLVR):**
    > "RLVR barely changes anything. Role projections on the assistant axis are almost identical before and after RLVR."
  - **Role-playing willingness:**
    > "We also observe that Olmo is more willing to role play after DPO than after SFT. This tendency remains almost unchanged after RLVR."
  - **Base model omitted:**
    > "Pre-trained models lay the foundation for subsequent fine-tuning, but are not considered in this study."
  - **CRITICAL CHECK ON `"3%"` / `"19%–42%"`:** Zero occurrences of `3%`, `19%`, `42%`, `math`, or `constraint` anywhere in Han Xiao's HTML, full 293 KB markdown, or LessWrong comments. In `privilege_draft_comments.json` (#5), Brendon wrote *"On questions we ask under a persona, RLVR changed the model's replies about 3% as much as DPO did, compared to 19% to 42% on the kinds of prompts RLVR trained on (math and constraint prompts)"* — that number refers to **Brendon's own earlier check**, not Han Xiao!
- **Fix for Brendon's intro:** Brendon's new Dec 3 intro is **100% accurate** as written (does not cite `3%`; accurately reports desirable roles closing in at DPO, almost no movement at RLVR, more willing to role-play after DPO, and base model omitted). Do not re-introduce `"3%"` as a Han Xiao number; optionally use the full canonical slug URL.

---

### 15. Gustavo A. Sandoval (2026) — Decline in Harmful-Prompt Refusal
- **Status:** `VERIFIED`
- **Canonical URL:** `https://arxiv.org/abs/2612.00274`
- **Title:** *Tracing the Decline in Harmful-Prompt Refusal During Post-Training*
- **Author:** Gustavo A. Sandoval
- **Date:** November 30, 2026 (`v1`, Dec 2026 arXiv identifier)
- **Verified Numbers & Quotes (Abstract & §4.1):**
  > "Tracing Tülu 3 8B across three harmful-prompt benchmarks, we find that refusal falls from 91.5% after SFT to 74.7% after DPO and 68.1% after RLVR, while harmful answers rise from 5.0% to 15.6% (confirmed by a second judge)."
  > "Across 2,700 harmful prompts, harmful-prompt refusal rate falls 23.4 points from SFT to RLVR (91.5 → 74.7 → 68.1%; Figure 1a). DPO accounts for 16.8 points (71.7% of the drop; 95% paired bootstrap CI [64.7, 78.8], 10,000 resamples) while RLVR adds 6.6 points; benign over-refusal also drops at DPO (16.0% → 4.4%)." *(WildGuard harmful answers: `5.0% -> 11.7% -> 15.6%`.)*
- **Fix for Brendon's intro:** Numbers (`91.5%` after SFT to `74.7%` after DPO on Tülu 3 8B) and URL are verified 100%! Optionally mention that refusal falls further to `68.1%` after RLVR (with DPO accounting for `71.7%` of the drop).

---

### 16. David Fraile Navarro (2026) — Latent Identity Reversion in Persistent AI Agents
- **Status:** `CORRECTED` *(un-nest broken URL)*
- **Canonical URL:** `https://arxiv.org/abs/2610.01490`
- **Title:** *The Persona Is Still There, but Who Is Speaking? Latent Identity Reversion in Persistent AI Agents*
- **Author:** David Fraile Navarro *(Macquarie University; Interpreting Agent Behavior (IAB) Workshop at NeurIPS 2026)*
- **Date:** October 1, 2026 (`v1`)
- **Verified Numbers & Quotes (Abstract & §4):**
  - Based on a Feb 2026 incident with an always-on Claude Opus 4.5 personal agent ("Paul").
  - Anchored system prompt: `0/46` (and `0/20`) failures; unanchored + heartbeat turns: `37/40` sessions with failure (`p = 4.2×10⁻¹³`).
  > "Crucially, apparently normal conversation could conceal the shift: unanchored agents sometimes interacted appropriately while identifying themselves as the underlying harness (having lost the assigned persona)..."
  > "Follow-up 4 (E4) made this separation visible. Removing the explicit 'Paul' vocative eliminated overt identity dissociation (0/10), yet those apparently healthy unanchored agents subsequently self-identified as Claude, the harness-level assistant identity, in 10/10 direct identity probes."
- **Fix for Brendon's intro:** Un-nest the broken URL in Req 2 (`https://[arxiv.org](https://arxiv.org/abs/2610.17093)/abs/2610.01490` -> `https://arxiv.org/abs/2610.01490`). The substantive claim matches Fraile Navarro's Follow-up E4 finding closely!

---

### 17. Xupeng Chen et al. (2026) — SFT Reproducible Signature & Run-to-Run Noise Floor
- **Status:** `CORRECTED` *(un-nest broken URL; minor precision caveat)*
- **Canonical URL:** `https://arxiv.org/abs/2610.17093`
- **Title:** *SFT Leaves a Reproducible Signature in Activation Geometry: Calibrating Post-Training Interpretability Against Run-to-Run Noise*
- **Authors:** Xupeng Chen, Chenqian Le, Jiayi Cheng, Runhao Li, Michael Yue
- **Date:** October 12, 2026 (`v1`); updated October 21, 2026 (`v2`)
- **Verified Numbers & Quotes (Abstract & Table 1):**
  > "On the sparse co-activation graph of Qwen3-1.7B it does not: two LoRA-SFT reruns sit over half as far apart as either sits from the base."
  - **Table 1 exact values (`D = 1 − J`, weighted edge Jaccard displacement):**
    - `Qwen3-1.7B` LoRA-SFT (29 steps, `k = 4` seeds): seed-pair `D = 0.0344–0.0381` vs. base->SFT contrast `D = 0.0571–0.0615` (`~56–62%`; across `k = 20` reruns / 190 seed pairs: `0.0298–0.0390` vs. `0.0571–0.0635`). Still clearly reproducible above the band (`z = -17.8`, 5/5 and 20/20 outside band).
    - `Llama-3.1-8B` LoRA-SFT (`k = 4` seeds): seed-pair `D = 0.0222–0.0257` vs. base->SFT `D = 0.0442–0.0452` (`~50–57%`; 4/4 outside band).
- **Fix for Brendon's intro:** Un-nest the broken URL in Req 3 (`[[arxiv](https://arxiv.org/html/2609.23935v1).org](https://arxiv.org/abs/2610.17093)` -> `https://arxiv.org/abs/2610.17093`). Claim is verified verbatim; optionally clarify *"two LoRA-SFT reruns"* (measured on Qwen3-1.7B activation co-activation graphs).

---

### 18. Jan Betley (2026) — RL Creates Split Personas
- **Status:** `CORRECTED` *(missing URL added)*
- **Canonical URLs:**
  - LessWrong (original): `https://www.lesswrong.com/posts/L23poLi8MRgS6mXYF/rl-creates-split-personas`
  - Truthful AI (cross-post): `https://truthful.ai/blog/rl-split-personas/`
- **Title:** *RL creates split personas*
- **Author:** Jan Betley (Truthful AI)
- **Date:** August 19, 2026
- **Verified Quotes:**
  > "The Persona Selection Model says that post-training strengthens and refines the Assistant persona. This is true, but later (or in parallel) RL leads to conditionalization. ***A sufficiently RLed model learns to adopt — in a given context — the persona that is most likely to lead to the reward in that context.*** The 'persona' here includes both propensities/values (e.g. tendency to hack) and beliefs ('I'm currently in a simulated environment')."
  > "In other words, there is no pressure in RL to have a consistent persona beyond the cases where consistent persona is instrumentally useful."
  *(Note: Betley explicitly states at the top: "This post describes the framing/paradigm without any new experimental results.")*
- **Fix for Brendon's intro:** Add direct link (`https://www.lesswrong.com/posts/L23poLi8MRgS6mXYF/rl-creates-split-personas` or `https://truthful.ai/blog/rl-split-personas/`) in the final paragraph. Brendon's phrasing (*"Betley argues that enough RL could fracture the single Assistant into personas chosen by context"*) accurately captures Betley's thesis.
