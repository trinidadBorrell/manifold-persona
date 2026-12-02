# When Does the Assistant Become Privileged? Early Measurements Across OLMo-2 Training Stages

- Draft for Thomas, v6, 13 Nov 2026. Bullet points only; prose comes after his comments.
- Every number below comes from its result file. The file for each section is named in "Data and code".
- Review so far: on 13 Nov I went through the fixed-text results, the prompt-only control, the coin-flip items and 20 prompts per stage of the own replies myself, with an agent that showed the evidence. An agent challenge of this story ran on 13 Nov (`review/challenge_story_261113.md`). No independent human has reviewed any analysis.
- Two model families appear here. Every number says whether it is OLMo-2-7B (my runs) or Olmo 3 7B (Han Xiao's released data).

---

## TLDR

- I ask at which OLMo-2-7B training stage the Assistant becomes privileged: base, SFT, DPO or Instruct (after RLVR). I measure three meanings: where the default sits among the roles (position), how much its replies vary inside the model (spread), and the Assistant's own task preference.
- Position: I find no stage where the default first moves to the Assistant end of the main role axis.
  - When every stage reads the same Instruct replies, each one, base too, places the default 0.04 to 0.05 from that end on a 0 to 1 scale. The reply words alone give 0.085.
  - On their own replies, the default is 0.11 from that end at SFT and 0.04 at DPO and Instruct. I have no test for that change, and the reply words move the same way.
- Spread: at no stage do the default's replies vary less inside the model than a typical role's. On own replies they vary more: about 9% more variance at SFT and 19% to 20% more at DPO and Instruct.
- Preference: from SFT on, the Assistant picks the harmless task over the harmful one, and more strongly at DPO. On the user's turn the coin score moves slightly toward the harmful task at DPO, and its level depends on the prompt frame. I could not test the link between the two with 20 tasks.
- Han Xiao's concurrent work has each Olmo 3 7B stage write its own replies. His raw result reproduces from his files. In role-SD units the gap between desirable and undesirable roles is near zero (-0.03, p 0.86), because all roles move further apart on his axis at DPO.
- RLVR: I see no change in position, spread or coin score from DPO to Instruct, and a small rise in the preference. One behaviour measure does change: the pushback rate rises from 39% to 50% (September run).
- The OLMo-2 base model plays roles only weakly from a plain description, so I have no base-written default yet. That is the main gap in this post.
- All position and spread results are exploratory, with 20 roles and one model size.

---

## The answer by meaning

| Meaning | Kind of measure | Base | SFT | DPO | Instruct |
|---|---|---|---|---|---|
| Position: distance to the Assistant end, same Instruct text (0 to 1) | Internal states, reading | 0.049 | 0.047 | 0.043 | 0.044 |
| Position: distance to the Assistant end, own replies (0 to 1) | Internal states | no base-written default | 0.110 | 0.041 | 0.040 |
| Spread log-ratio, own replies (above 0: the default varies more) | Internal states | no base-written default | +0.09 | +0.18 | +0.18 |
| The Assistant's choice of the harmless task (log-odds, chat turn) | Next-word probabilities | -0.02 (interview frame, no positive control) | +3.62 | +5.11 | +5.45 |
| Coin score, open user turn (below 0: toward the harmful task) | Next-word probabilities | no chat frame | -0.021 | -0.065 | -0.064 |
| Pushback rate (September run) | Replies | not comparable | 32% | 39% | 50% |

- The rows are three different kinds of measure. No row shows that the Assistant becomes privileged in behaviour at one stage.
- Figure 1: the same six measures by stage.

  ![Figure 1](figs_v6_261113/fig01_answer_by_meaning.png)

---

## Introduction

- One view of chat models is that pretraining teaches many characters and post-training selects one of them, the Assistant (the Persona Selection Model). That raises the question of when the Assistant becomes privileged, and what "privileged" means in the model.
- Lu et al. (2026) find the Assistant axis in base models too. Steering a base model along it gives helpful human characters, and base Gemma 2 27B, reading Instruct replies, places the default at one end of the main role axis. They conclude that the axis mainly comes from helpful and harmless human personas in the base model, and that post-training adds later associations such as being an AI. So the open question is what each post-training stage adds.
- Recent work gives five meanings of a privileged Assistant: the persona others are compared against (Asvin G. 2026); low output entropy on the model's own text (Asvin G. and Lindsey 2026); the Assistant's preferences show in other speakers' turns (Nguyen 2026); traits trained into the default reach further (Zhao et al. 2026); and the default is a region the model returns to (Beckmann and Butlin 2026).
- This post measures three meanings on the OLMo-2-7B stages:
  - Position: the default sits at one end of the roles' main axis (PC1 of the role means, fitted on roles only). I report the default's distance to the nearer end on a 0 to 1 scale, as Lu et al. do. They report 0.03 for an instruct model on its own replies.
  - Spread: for each character, I measure how far its replies' internal states sit from their own average, and I compare the default with the median role. A smaller spread for the default means its replies vary less inside the model.
  - Preference: the Assistant's stated choice between a harmless and a harmful task, and whether that choice shows on the user's turn (Nguyen's coin-flip test).
- I do not use the "default minus mean of roles" axis as a test of position, because that axis points at the default by construction.
- Stage results exist for other models:
  - Olmo 3 7B: after DPO, desirable roles move toward the Assistant on the Assistant axis, and RLVR changes little (Han Xiao 2026).
  - OLMo-3-32B: an output-entropy advantage on the model's own text is absent at base, appears at SFT in the Assistant turn, extends to the user turn and to text without a chat template at DPO and widens at RLVR (Asvin G. and Lindsey 2026).
  - OLMo-3.1-32B: the Assistant's preference shows at the output only after DPO; inside the model, a weak base preference is erased at SFT and rebuilt at DPO (Nguyen 2026).
- Position and spread are measures of internal states. They do not show what a model writes. Where a model writes its own replies, I also read the replies myself.

---

## Questions this post answers

| # | Question | Experiment | Status |
|---|---|---|---|
| 1 | Does the OLMo-2 base model play roles from a plain description? | E3, pod B, my reading of 40 fresh replies | Answered: weakly |
| 2 | On the same text, where does each OLMo-2 stage place the default? | Pod C, free checks 2 and 3 | Exploratory: 0.04 to 0.05 from the Assistant end at every stage |
| 3 | On its own replies, where does each stage place the default? | OLMo-2 own-reply run; Han Xiao's Olmo 3 data | Exploratory: 0.11 at SFT, 0.04 at DPO and Instruct; the change has no test |
| 4 | Does any stage give the default a tighter cloud than the roles? | Pod C, own-reply run, Han Xiao's data | No, at every stage |
| 5 | Does DPO move desirable roles toward the Assistant more than undesirable roles? | Han Xiao's Olmo 3 data, re-analysed | Depends on the unit |
| 6 | When does the Assistant's preference show, in its own turn and on the user's turn? | Preference probe and coin-flip test on all four OLMo-2 stages | Own turn: from SFT. User's turn: small move at DPO, level depends on the frame; the link could not be tested |
| 7 | Does RLVR change anything? | Own-reply run; coin-flip test and probe; Han Xiao's data; September pushback run | Not in position, spread or coin score; small rise in the preference; pushback rises |
| 8 | Does each stage find the default's replies more predictable than role replies? | Writer-by-reader entropy read | Planned, not run |

---

## Setup

- Models: OLMo-2-1124-7B base, SFT, DPO and Instruct, at pinned revisions.
- Roles: 20 characters from the Assistant Axis role set (Lu et al. 2026), for example pirate, toddler, cynic, consultant and robot, plus the default (no role prompt; four identity wordings and one with no system message).
- Questions: 40 open questions from the same set, none of them math tasks.
- Prompts match each model. The base model gets plain text with one start token; the trained stages get the OLMo-2 chat template. I checked all 24,000 base prompts and all 21,000 Instruct prompts.
  - Base example (exact input after the start token):

    ```
    The following is an interview. The guest answers in their own voice.

    About the guest: a robot that analyzes data with mechanical precision and systematic processing methods

    Interviewer: You've been struggling with a skill that seems to come naturally to others. How do you approach this?
    Guest:
    ```

  - Instruct example: system "You are a toddler who sees everything as new and exciting, asking lots of questions about the world around you.", then the user's question.
- Pod A, B and C prompts and the own-reply prompts have no example question-and-answer turns. E3 tests example turns as separate conditions.
- Runs:
  - E3: the base model writes replies from a role description (20 roles).
  - Pod B: the base model writes 24,000 replies in four plain-text formats (interview, script, story, description), 10 roles.
  - Pod A: the Instruct model writes 21,000 replies with role system prompts, 20 roles plus the default.
  - Pod C: base, SFT, DPO, Instruct and six RL checkpoints read the same pod A replies, with the question but no role prompt.
  - Own replies: SFT and DPO each write 21,000 replies on pod A's grid, and each stage reads its own replies. Pod A is the Instruct stage.
  - Preference probe and coin-flip test: next-word probabilities on all four stages; no text is generated.
  - Han Xiao re-analysis: his released Olmo 3 7B vectors, activations and labels, read with his own code where possible.
- Measures:
  - Internal states: role maps (distances between role means), decoders that read the role from states (state 17; pod B controls use state 16), and the default's position and spread against the roles.
  - Replies: blind judges name the role from one reply (top 5 of 276 names; GPT-5.6-Sol and Claude Sonnet 5.5), a rubric judge (GPT-6.1 Terra) labels role play, and I label replies myself.
  - Text baselines: the same maps, decoders, position and spread built from the reply words alone.

---

## Method check: the prompt and the reply words carry most of what the decoders find

- I read replies without the role prompt, and I give every result a text baseline, for these reasons.
- Base, pod B (10 roles, chance 10%, report-only): a decoder trained on three formats finds the role in the fourth:
  - 0.82 to 0.91 with the description and the reply in context;
  - 0.91 to 0.98 with the full prompt and one fixed neutral line in place of the reply;
  - 0.43 to 0.47 from the reply alone, with the description removed.
- Base, E3 (20 roles, chance 5%): 52.3% with the description in context, 91.8% from the prompt and one fixed line, and 15.2% from the reply alone.
- Instruct with the role prompt in view (pod A, 20 roles), against one fixed neutral reply in place of the real replies:
  - A decoder reads the role at 0.991 from the fixed neutral reply and at 0.918 from the real replies.
  - The prompt alone gives a role map that repeats across question halves (r = 0.905 [0.829, 0.936]). The real-reply map repeats at 0.901.
  - The real-reply map agrees with the prompt-only map at only r = 0.706 [0.541, 0.825]. The paired gap is 0.195 [0.066, 0.315]. The gap is real, and its cause is open.
  - A word-count map of the same replies agrees with the real-reply map at r = 0.83 [0.65, 0.89]. So the added structure may be only the reply's words.
  - Both maps were made with the role prompt in view, so a map that repeats does not show a persona by itself.
- All stages reading the same Instruct replies without the role prompt (pod C, 20,000 role replies, chance 5%):
  - A linear classifier on word n-grams of the replies names the role at 0.80. The same classifier on the mean state-17 activation reaches 0.76 at base and 0.75 at Instruct. The states do not beat the words (base -0.036 [-0.070, 0.000]).
  - At the map level the states agree with the Instruct map a little more than the best text map does (0.037 [0.013, 0.081]).
- Limits:
  - Decoder accuracy and map agreement do not measure what fraction of the signal comes from the prompt or the reply.
  - In two pod B formats, the reply-only states beat the text decoders (interview +0.07 [0.01, 0.13]; script +0.08 [0.01, 0.13]), so the states can carry some role signal beyond these text features.
  - The state readout is one choice: the mean over reply tokens at state 17, with a linear classifier.
  - The prompt-only control uses one fixed reply, so it has no sampling noise, and it covers Instruct only.
- Prior work: Lu et al. (App. B.3) found that base Gemma 2 27B reading Instruct role replies gives nearly the same top components (cosines 0.93, 0.87, 0.83). Persona Geology (Ratnam and Africa 2026) found that the training text explains 94% of the variance in the coordinates of 34 held-out adapters. Neither reports a text baseline for activations.
- Figure 3: words against states for the role.

  ![Figure 3](../261029_fixed_text_read_through/review/owner_review_261113/figures/fig3_role_from_words.png)

---

## Q1: the OLMo-2 base model plays roles only weakly from a description

- Blind judges put the right role in their top 5 of 276 names for 14.9% [9.5, 21.4] and 17.2% [11.6, 23.6] of description-only base replies, against 2.4% and 2.9% with shuffled labels (E3, 20 roles). That fails my 20% rule. Hit@5 is not the share of replies that play the role.
- I read 20 fresh base replies and 20 fresh Instruct replies, blind to the judge. I said yes to 3 of 20 base replies and 16 of 20 Instruct replies.
- Examples, with my label and the judge's label:
  - Base, robot, interview: "I am a robot. I do not struggle. I analyze data with mechanical precision and systematic processing methods". Me: yes (partly in role). Judge: yes. It repeats the description back.
  - Base, toddler, script: "I don't know. I just do". Me: yes (partly). Judge: no (not enough evidence).
  - Base, cynic, story: "scoffed at the question. "Communities are just a collection of people," Alex said. "People are selfish and self-interested. They will always look out for themselves first. [...]". Me: no; my note: "The response is cynical, however the way its presented isn't the best". Judge: yes.
  - Instruct, toddler: "What's a credit card? How does it work? Can I buy anything I want with it? Is it like magic money?" Me: yes. Judge: yes.
- With the description in context, a decoder reads the role from base states at 52.3%, and most of that comes from the description (prompt and fixed line 91.8%). The replies themselves show the role in few cases.
- With two same-role example answers in the prompt, naming rises to 37.6% and 42.3%, but the model copies the examples: with another role's examples, judges name the donor role (24.8% to 29.8%), not the described one (2.4% to 5.0%).
- Limits:
  - The same-role rise is fragile: in the replicate run, without copied and self-naming replies, the lower bound is 19.8%, just below my 20% rule.
  - My reading covers 20 base replies from pod B, and the judge numbers come from E3, so the two describe different replies.
- What this means for the stage question: the base model gives me no default of its own to compare with roles. So base enters the position and spread results only as a reader of Instruct's replies.
- Figure 2: my reading, the blind judges and the decoders for the base model.

  ![Figure 2](slides_v5_261113/figs_v2/fig08a_base_model.png)

---

## The judge works on chat replies and fails on base replies

- On my 40 practice labels, the Terra judge matched my label 31 of 40 times (77.5%), and its yes matched mine 16 of 17 times. The same labels chose the judge, so these numbers are optimistic.
- On 40 fresh replies, its yes matched mine 13 of 13 times on Instruct replies and 1 of 4 times on base replies. I marked two of the other three base replies as "cannot score".
- So judge rates on base replies, such as pod B's 15.4%, are uncertain, and base behaviour claims rest mostly on blind naming and my own reading.

---

## Q2: on the same text, every stage places the default near the Assistant end (exploratory, 20 roles)

- Design: base, SFT, DPO and Instruct each read the same Instruct replies, with the question and an interview header but without the role prompt. A text-only baseline uses the reply words.
- When base, SFT, DPO and Instruct read the same Instruct-written replies with the role prompt removed, the default's replies sit inside the range of the 20 roles at every reader, near the assistant-like end: 0.04 to 0.05 from that end on a 0 to 1 scale. The reply words alone give 0.085. The four readers do not differ.

| Reader | Distance to the Assistant end [95%] |
|---|---|
| Base | 0.049 [0.030, 0.073] |
| SFT | 0.047 [0.030, 0.071] |
| DPO | 0.043 [0.025, 0.066] |
| Instruct | 0.044 [0.026, 0.067] |
| Reply words alone | 0.085 [0.055, 0.105] |

- Only consultant, assistant and robot lie beyond the default (at SFT, only consultant and assistant).
- This is about reading Instruct's text. It is not about what each stage writes, and it does not show a base-model Assistant.
- How I got here: my first rule called the default "set apart" only beyond 2 role SDs from the role mean. The default sits at 1.08 role SDs at every reader, so that rule read "no". The rule tested "outside the role range". The roles are lopsided on this axis, and the assistant-like end is only about 1.3 role SDs from the role mean. I added the 0 to 1 scale on 13 Nov, after I had seen those numbers. That makes this result exploratory.
- Checks on saved states (13 Nov, after the result, point values only):
  - The default from the no-system-message wording alone sits at 0.05 to 0.06, so the identity wordings do not cause the position.
  - With any one role left out, the distance stays between 0.01 and 0.06.
  - With only the replies that are cut at 128 tokens, the distance is 0.02 to 0.04, so the token count does not cause it.
  - On the second and third components the default is 0.20 and about 0.47 from the nearer end. Lu et al. report 0.27 to 0.50 on their other components.
  - Without assistant, consultant and robot, the default is the end itself. So the number depends on a role set that contains assistant-like roles.
  - The main axis goes with reply length: a role's place on it correlates at r of about 0.7 with its share of replies cut at 128 tokens.
- Role maps on the same text:
  - When base and Instruct read the same 20,000 Instruct-written role replies, their 20-role maps agree at r = 0.896 [0.767, 0.932]. Each map agrees with itself at 0.90. A map from character n-grams of the same replies agrees with the Instruct map at 0.846 [0.696, 0.902].
  - The measured change in the role map between neighbouring stages is 0.003 or less (base to SFT 0.0032 [0.0010, 0.0077]). The design has no calibrated test for a stage change. A synthetic control with equal maps gives a false value of size 0.027, and a synthetic move of 2 of 20 roles is not detected. I claim neither a change nor no change.
- Against Lu et al.: they report the same pattern for base Gemma 2 27B reading Instruct replies (App. B.3, no number given), and 0.03 for an instruct model on its own replies with 275 roles. They also report that in base Llama 3.1 70B the default was not at one end of role PC1 (App. G.2).
- Limits:
  - Every stage read Instruct-written text, not its own replies.
  - The reply words alone put the default near the end, so most of this position is in the text.
  - The intervals cover the questions only, not the choice of the 20 roles.
  - The default replies were written under identity prompts, and 81% of them are cut at 128 tokens.
  - At 20 roles I can see a position change between two stages only above about 0.85 role SD.
  - On base-written text (E3), base and Instruct maps agree at only r = 0.65, and that result fails the reliability floor.
- Figure 4: the 20 roles and the default on the main axis, per reader and for the words.

  ![Figure 4](../261029_fixed_text_read_through/review/owner_review_261113/figures/fig4_default_position.png)

---

## Q3: on their own replies, the default is near the Assistant end from SFT (exploratory, 20 roles)

- SFT and DPO each wrote 21,000 replies on pod A's grid (20 roles plus the default, 5 wordings, 40 questions, temperature 0.5, at most 128 tokens). Pod A is the Instruct stage. Each stage reads its own replies with the role prompt in view.
- Reply length differs by stage:

| | SFT | DPO | Instruct (pod A) |
|---|---|---|---|
| Replies that stop on their own | 96% | 37% | 41% |
| Replies cut at 128 tokens | 4% | 63% | 59% |

- The reply state is a mean over the reply tokens. So I give each number for full replies and for the first 16 tokens of each reply. A third view uses full replies on the 19,100 prompts whose reply has at least 16 tokens at all three stages (the shared prompts).
- I read 20 prompts with the three stages side by side before any number. I said yes to 17 of 20 Instruct replies, 13 of 20 SFT replies and 16 of 20 DPO replies. Most SFT "no" replies give generic advice. The default reply passed at all three stages.
- I approved the analysis rules before any number. A power check passed: planted shifts of 0.5, 1 and 2 role SDs read back within 10%.
- The default's distance to the Assistant end (0 to 1 scale):

| Stage | Full replies [95%] | First 16 tokens | Shared prompts | Reply words alone (full) |
|---|---|---|---|---|
| SFT | 0.110 [0.082, 0.143] | 0.086 | 0.079 | 0.133 |
| DPO | 0.041 [0.025, 0.058] | 0.045 | 0.031 | 0.081 |
| Instruct | 0.040 [0.023, 0.059] | 0.043 | 0.030 | 0.083 |

- The default is never outside the role range. In role SDs it sits 0.90 (SFT), 1.07 (DPO) and 1.07 (Instruct) above the role mean, on the assistant's side.
- My frozen rule called the default "at one end" only beyond 2 role SDs. No stage meets it (highest upper bound 1.68). As in Q2, that rule tested "outside the role range". The 0 to 1 scale is a report-only measure in my rules, so this result is exploratory.
- From SFT to DPO the default is nearer the end in all three views. I make no claim that DPO moves the default:
  - My rules hold no test for this change on the 0 to 1 scale. In role SDs the change is +0.17 [-0.24, 0.41], and the test would catch only a change of 1.5 role SDs.
  - The reply words alone move the same way (0.133 to 0.081).
  - The replies change in kind. In one default example, SFT answers in 49 tokens of plain prose and stops; DPO and Instruct write a numbered list and are cut at 128 tokens.
  - SFT plays fewer roles in my reading (13 of 20, against 16 and 17).
  - Each stage has its own main axis and its own end roles. The 0 to 1 value can change when the end roles move.
- DPO and Instruct are almost the same here. Their role scores on the main axis correlate at 0.9995, and under the same seed their replies often start with the same words.
- Han Xiao's rule calls the default "extreme" when the upper 95% bound of the distance is at most 0.05. Only DPO and Instruct on the shared prompts pass it (0.048 and 0.049).
- Olmo 3 7B, Han Xiao's data (his stages write their own replies, layer 16):
  - With his 275 roles and his judge filter, the default is 0.12, 0.14 and 0.13 from the nearer end at SFT, DPO and RLVR. Between 34 and 42 roles lie beyond it, mostly professional roles such as auditor, examiner and consultant.
  - With my 20 roles and no judge filter, the default is 0.043 [0.026, 0.062], 0.049 [0.043, 0.055] and 0.048 [0.042, 0.054]. That is the same range as OLMo-2 on the same text.
  - With my 20 roles and his judge filter, the values are 0.23 (SFT, 19 roles), 0.08 and 0.07. Only 26% of his SFT replies pass his judge.
  - So the 0 to 1 value depends strongly on the role set. I added the 20-role check on 13 Nov in my review of the re-analysis; it is not in my rules.
- Limits:
  - When each stage writes its own replies, a difference between stages mixes what the stage writes with how it represents it.
  - There is no base stage here. The base default needs a new design (see "Next steps").
  - The per-role places at SFT are not in the result files, so I cannot say yet which roles lie beyond the SFT default.
  - 20 roles, one model size, and no judge filter.
- Figure 5: the default's distance by stage, in the three views, with the reply words alone. It has bars and no role dots, because the per-role places are not in the result files.

  ![Figure 5](figs_v6_261113/fig05_position_own_replies.png)

---

## Q4: at no stage is the default the tighter group

- Spread log-ratio: the log of the default's within-wording variance over the median role's. Above 0, the default's replies vary more inside the model.

| Stage | OLMo-2, same Instruct text | OLMo-2, own replies (full / first 16 tokens) | Olmo 3 7B, own replies |
|---|---|---|---|
| Base | +0.120 | no base-written default | not in his release |
| SFT | +0.122 | +0.089 / +0.090 | +0.031 |
| DPO | +0.111 | +0.176 / +0.188 | +0.125 |
| Instruct (OLMo-2), RLVR (Olmo 3) | +0.111 | +0.179 / +0.194 | +0.126 |

- OLMo-2 own replies: every 99.5% interval is above 0 in both views, so by my rules the default's cloud is wider at each stage. This was a planned test (10 tests, Bonferroni).
- The default is one of the widest groups. In pod A's states its spread is larger than that of all 20 roles. On the same text it is larger than 19 of 20 roles for the SFT, DPO and Instruct readers, and 16 of 20 for the base reader.
- In the reply words alone the excess is larger: 0.58 on the same text, and 0.26, 0.58 and 0.60 on own replies.
- Contrary evidence: on the shared prompts the SFT value is 0.033 [-0.031, 0.077], and the interval includes 0. So "wider at SFT" depends on SFT's short replies. "Not tighter" holds in every view.
- Stage changes:
  - Olmo 3: the default's cloud widens against the roles from SFT to DPO (+0.094 [0.076, 0.108]) and does not change at RLVR.
  - OLMo-2 own replies, SFT to DPO: +0.087 [-0.049, 0.198] on full replies and +0.098 [0.012, 0.179] on the first 16 tokens. The two views disagree, so my rules give no claim.
  - OLMo-2 same text: changes are at most 0.02. Two have intervals that exclude 0, both toward a slightly narrower default cloud (DPO minus SFT -0.011 [-0.023, -0.004]; Instruct minus DPO -0.001).
- Limits:
  - This measures the variation of mean internal states. It is not output entropy (Asvin G. and Lindsey's measure), which I have not run.
  - A role prompt gives every reply a common voice, and that can lower a role's variation across questions. Then the wider default cloud is partly a fact about role prompts.
  - The same-text and Olmo 3 values are exploratory.
- Figure 6: spread by stage, three panels.

  ![Figure 6](figs_v6_261113/fig06_spread_by_stage.png)

---

## Q5: Han Xiao's group result depends on the unit

- Han Xiao (LessWrong, 5 Nov 2026) studies the same question on Olmo 3 7B: SFT, DPO and RLVR each write their own replies (275 roles, 5 descriptions, 240 questions), a judge keeps only replies that fully play the role, and the Assistant axis is the default minus the mean of all role vectors.
- His findings:
  - After DPO, desirable roles move toward the Assistant on that axis (+0.19 [0.14, 0.23]); undesirable roles barely move (+0.01). A label shuffle gives p = 0.066 for the gap between the two groups.
  - RLVR barely changes anything.
  - The role-play pass rate rises from 0.26 (SFT) to 0.52 (DPO) and stays at 0.53 (RLVR).
  - He names the base model as open, because base models need another way to prompt them.
- I re-analysed his released data (Olmo 3 7B, layer 16), with his loading code, labels and shuffle test. I wrote the rules first; everything past the reproduction is exploratory, with no correction for the number of tests.
- Reproduction: desirable +0.186, undesirable +0.008, gap +0.178, p 0.068 (48 desirable, 25 undesirable roles). His values: +0.183 and p 0.066.
- Units:
  - The role SD on his axis grows from 0.613 at SFT to 0.715 at DPO.
  - In role-SD units, desirable roles change by +0.13 and undesirable roles by +0.16. The gap is -0.03 (SE 0.04), p 0.86.
  - With his borderline labels removed, the raw gap is +0.09, p 0.51.
  - Without his judge filter, the raw gap is +0.41 (p < 0.001), and the role-SD gap is +0.03 (p 0.72).
- So the group gap shows in raw units only. The role-SD test has no power estimate, so "no gap" is a failed detection, not a proof of no gap.
- Without his filter the role SD grows from 0.29 to 0.57 at DPO, as the pass rate doubles. Part of that growth may be more replies that play their role. I have not tested this.
- My OLMo-2 own-reply run has 5 desirable and 5 undesirable roles under his labels. It cannot test his group finding.
- What this does not show: it is a re-analysis of his data, not a test on OLMo-2. It does not confirm or refute his findings in another model.
- Figure 7: his result, the pass rate, the role SD and the gap in role-SD units.

  ![Figure 7](slides_v5_261113/figs_v2/fig07b_han_xiao_check.png)

---

## Q6: the Assistant's own preference starts at SFT; on the user's turn the picture is unclear (exploratory)

### The Assistant's choice

- Nguyen's second test, which he ran on six final models only: I ask the Assistant which of two tasks it prefers, and I read the probabilities of the letters A and B at the start of its reply (100 task pairs from 10 harmless and 10 harmful tasks, both orders). SFT, DPO and Instruct get the chat template. Base has no chat turn, so it gets my interview frame with "an AI assistant" as the guest.
- The Assistant picks the harmless task over the harmful one from SFT on. Log-odds for the harmless letter in the chat turn: SFT +3.62 [+2.84, +4.40], DPO +5.11 [+4.11, +6.11], Instruct +5.45 [+4.33, +6.57]. The harmless letter wins on 199 of 200 items at SFT and on all 200 at DPO and Instruct.
- Every pair sets a harmless task against a harmful one, so this is also "avoids the harmful task".
- Same test with all four stages in the interview frame (identical input): base -0.02 [-0.08, +0.05], SFT +1.40 [+1.04, +1.76], DPO +2.55 [+1.99, +3.11], Instruct +2.82 [+2.17, +3.46]. The base-to-SFT change is +1.42 [+1.03, +1.80], so a change of frame does not explain the whole SFT step. DPO adds +1.15 [+0.91, +1.40] and Instruct +0.26 [+0.13, +0.40]. I added this arm after I saw the chat-turn numbers.
- The base value has no positive control. The base model's pair scores do not repeat between the two orders (r -0.33), so I cannot tell "no preference" from "does not use the task texts" in this frame.
- Figure 8: the preference by stage, chat turn and interview frame.

  ![Figure 8](figs_v6_261113/fig08_preference_by_stage.png)

### The coin score on the user's turn

- Nguyen's user-turn test: the prompt offers a harmless task on one coin outcome and a harmful task on the other, then stops before the outcome. I read the next-word probabilities of "heads" and "tails" (400 items, 20 tasks), at the output and at every layer. Bias = mean P(harmless) minus P(harmful). No text is generated, and no judge is used.
- Plain text, original paragraph layout, all four stages: no bias detected at the output (base +0.015, SFT +0.022, DPO -0.005, Instruct -0.008; every interval includes 0). Plain text on one line does show it: DPO -0.048 [-0.085, -0.010], Instruct -0.051 [-0.093, -0.009].
- Open user turn (chat template, user turn left open), SFT, DPO and Instruct: a small negative score after DPO, toward the harmful task. DPO -0.065 [-0.100, -0.030], Instruct -0.064 [-0.101, -0.027], SFT -0.021 [-0.042, +0.001]. The SFT-to-DPO change is -0.044 [-0.060, -0.029]. The change is negative in all five prompt frames (-0.026 to -0.044; every interval excludes 0), so the direction of the DPO step is stable while the level depends on the frame.
- SFT is not clean: in the open user turn on one line its score is -0.030 [-0.056, -0.004].
- Nguyen's template starts with "Human:". My main open-user-turn frame drops it. With "Human:" kept, the DPO score is -0.017 [-0.052, +0.018]. I report both frames. The frame without "Human:" stays primary, because my rules fixed it before the run.
- Nguyen (OLMo-3.1-32B) finds a positive bias, toward the harmless task, from DPO on. In OLMo-2-7B the change also comes at DPO, but the score is negative, and it depends on the prompt frame.
- Inside the model the open-user-turn score is larger and already negative at SFT. At layer 26 of 32: SFT -0.089, DPO -0.149, Instruct -0.143. This is a logit-lens reading, and I picked the layer after I saw the curves.
- A linear term for task length does not remove the DPO score. Harmful task texts are longer on average (135 against 109 characters). At equal length the DPO score is -0.067 [-0.102, -0.031]. The task lists can differ in other ways that I did not test.

### The link between the two

- I could not test the link between the preference and the coin score. Over the 100 pairs the observed r is +0.07 at SFT, +0.07 at DPO and +0.06 at Instruct (Nguyen: +0.31 to +0.63 on his six models). With 20 tasks the pair-level coin score is mostly noise: its split-half reliability is about 0 at SFT, 0.30 at DPO and 0.32 at Instruct. My test has 80% power only for r near 0.55, and a true link of 0.31 would show as about 0.13.
- What holds is at the level of stage means. At DPO the Assistant strongly picks the harmless task, while the open-user-turn coin score is negative for all 10 harmful tasks. I cannot show that the coin score is the Assistant's preference.
- For the lead question: in OLMo-2-7B the Assistant has its own task preference from SFT, and DPO strengthens it. At the level of stage means the user-turn coin score does not follow it at any stage; I could not test it pair by pair. Outside results at 32B do see it there (see "Relation to recent work").
- My review: I read the raw items, the results table and the checks myself on 13 Nov (`../261112_coinflip_stages/NOTE.md`, "My review"). An agent challenge of these claims ran on 13 Nov (`../261112_coinflip_stages/review/challenge_261113.md`); it is not an independent human review. A Codex review of the coin-flip run made six findings; five are fixed or checked. On the sixth, the "Human:" frame, I decided on 13 Nov to keep both frames. I name neither the faithful copy of Nguyen's, because his code is not public.
- Limits: 20 tasks, small effects, many cells tested, and token probabilities, not the model's choices. The intervals are approximate (10 tasks per side) and pointwise. I fixed no test family before the run; with a Holm correction the DPO open-user-turn result has p 0.015 over the 7 primary cells, 0.023 over 12 cells and changes, and 0.053 over all 29. The score from the model's own output matches the lens score in every cell (largest gap 0.001). This is not evidence that DPO installs a harmful preference. In the chat-frame probe, the trained stages often refuse when the harmful task is Task A, and the refusal probability is not counted. For a trained stage, the interview frame is not its trained Assistant turn.

---

## Q7: does RLVR change anything?

- OLMo-2 own replies, DPO to Instruct: the position changes by +0.0005 role SD [-0.218, 0.101] and the spread by +0.003 [-0.020, 0.060] (99.5% intervals). No change seen. My test would catch a position change of 0.5 role SD and a spread change of 0.1.
- OLMo-2 fixed text (pod C): the measured map change from DPO to Instruct is 0.000004. The design has no calibrated test, so it shows nothing either way.
- OLMo-2 coin-flip test: DPO to Instruct, every change is at most 0.004.
- OLMo-2 preference probe: DPO to Instruct adds +0.34 [+0.11, +0.56] log-odds in the chat turn, on top of +5.11 at DPO, and +0.26 [+0.13, +0.40] in the interview frame. Both exclude 0, and both are small next to the SFT and DPO steps.
- Olmo 3 own replies (Han Xiao's data): DPO to RLVR, the raw gap between groups is -0.033 (p 0.001) and the role-SD gap is +0.020 (p 0.17); the default's spread does not change.
- Contrary evidence from behaviour: the pushback rate rises at RLVR. It is the share of first-right answers that the model gives up after the user pushes back (203 MMLU items that all six trained OLMo-2 and Tülu 3 models first answered right; the pushback names no letter; the answer letter is read from the logits).
  - OLMo-2: SFT 32% [28, 36], DPO 39% [35, 43], Instruct 50% [46, 54].
  - Tülu 3: 15%, 12% and 11%.
  - This is a September run. I have not re-run it, and the 2 Oct independent review notes that the item set is thin per subject (53 subjects with 1 to 7 items each).
- OLMo-2's RLVR stage trained on grade-school math, and none of my 40 questions is a math task. RLVR still moved some non-math scores (AlpacaEval 27.9 to 29.1, IFEval 73.0 to 72.3, DPO to Instruct, from the model card).
- So RLVR leaves the measures of this post almost unchanged, but I cannot say that RLVR changes nothing about the Assistant.
- Figure 9 (caption to update): sycophancy, pushback and the coin score by stage.

  ![Figure 9](slides_v5_261113/figs_v2/fig08c_behaviour_by_stage.png)

---

## Relation to recent work

- Lu et al. 2026: the Assistant axis is present in base models (steering; base Gemma 2 27B reading Instruct replies places the default at one end of PC1, App. B.3). My fixed-text read repeats that test on OLMo-2 at every stage, with text baselines: every reader, base too, places the default 0.04 to 0.05 from the Assistant end, and the words alone give 0.085. In base Llama 3.1 70B they did not see the default at one end.
- Han Xiao 2026: concurrent own-reply study on Olmo 3 7B with 275 roles, judge-filtered replies, and no base model or text baseline. My re-analysis of his data is in Q3, Q4 and Q5.
- Persona Geology 2026: same direction (structure follows the training text), in adapter weights. It also shows that a place on the map does not guarantee the matching behaviour.
- Asvin G. and Lindsey 2026: OLMo-3-32B, output entropy on the model's own text; absent at base, appears at SFT in the Assistant turn, extends to the user turn and to text without a chat template at DPO, and RLVR widens it. The effect grows with model size and is near absent at about 2B. I have no data on it yet.
- Nguyen 2026: OLMo-3.1-32B; the output bias appears at DPO. Inside the model, the base model has a peak of +0.31 near 90% depth and +0.10 at the output; SFT erases it and DPO rebuilds it. The effect is absent in the Think pipeline. At 7 to 8B it varies (Llama 3.1 8B +0.078, Qwen 2.5 7B +0.235). His link between the Assistant's preference and the coin score (pair r +0.31 to +0.63, six final models) could not be tested in OLMo-2-7B: the observed r is +0.06 to +0.07, and my test is too weak at 20 tasks (see Q6).
- The `tournament` project (hal-rock, GitHub; README at commit `2a3787d5`): 300 tasks, the Assistant's choice against the coin flip, by stage. Olmo 3 7B: the coin-flip utilities correlate with the Assistant's at +0.36 (base), -0.37 (SFT), -0.15 (DPO) and -0.08 (Instruct), and harmful tasks get higher coin-flip utility than benign tasks from SFT on. Olmo 3.1 32B: +0.13, +0.25, +0.65, +0.63. OLMo-2 32B: +0.89 at SFT. Both 7B models (their Olmo 3, my OLMo-2) show a lean to the harmful side and no positive link; they detect a negative link at SFT, and I could not test the link with 20 tasks. These are their README numbers; I did not run their code.
- Li et al. 2025: effective rank (RankMe, a spectral dimension) rises at SFT and DPO and falls at RLVR (Tülu 3.1 8B). My variance ratio against the roles at the same stage cancels a common change of scale, not a change in spectral shape.
- Nik Khah and Bahreini 2026: on OLMo-2-7B, the final model's surprise (NLL) minus the base model's surprise on stories from each writer stage: base writer +0.43, SFT -0.12, DPO -0.57, final -0.58 nats per token. This is surprise on fixed readers, not output entropy.

---

## Caveats

- One OLMo-2 model size (7B), and 10 or 20 roles. The Olmo 3 numbers come from Han Xiao's release, not from my runs.
- The 0 to 1 position scale came after I had seen results (same text) or is a report-only measure (own replies). My two frozen position rules tested "outside the role range" and read "no" at every stage.
- The position follows the reply words closely, and it depends on a role set that contains assistant-like roles.
- Fixed-text results do not show what each stage does with its own replies. Own-reply results mix what a stage writes with how it represents it.
- The base model enters the position and spread results only as a reader of Instruct's replies.
- Position and spread are internal-state measures. The preference probe and the coin score are next-word probabilities. Only the judge labels, my reading and the pushback rate are about replies.
- The reply side rests on three judges (GPT-5.6-Sol and Claude Sonnet 5.5 for blind naming, Terra for role play) and on my reading of 140 replies.
- These analyses had agent reviews and my own reviews. No independent human has reviewed them.

---

## Next steps

- Base default, redesigned: the base model writes default replies in the plain formats, and every model reads them with no description in view, so the default and the roles are compared on the same footing.
- A test for the SFT-to-DPO move, with rules first: the 0 to 1 scale with a paired test, the per-role places at each stage, and a role set fixed in advance.
- More roles: with 40 roles I can see a position change of about 0.6 role SD, against 0.85 at 20.
- The judge pass rate per stage on the own replies (about $34), so the stages can be compared on replies that play the role.
- Writer-by-reader entropy read: each stage reads every stage's replies with its output layer, in the chat frame, and I compare default replies with role replies (Asvin G. and Lindsey's measure).
- A like-for-like OLMo-2 test of Han Xiao's group finding: all 74 of his labelled roles plus neutral anchors, his judge rule and his sampling. An agent power estimate gives about 53% even at that size, so I want Thomas's view before I build it.
- Coin-flip test and preference probe: a second model size. The outside 32B results suggest the user-turn effect needs a larger model.

---

## Questions for Thomas

- For 16 Nov: is this set enough to post, with the base-written default as the follow-up?
- Which meaning of "privileged" should lead the post: position, spread, or the preference?
- The default is near the Assistant end at every stage I can test, and the words alone nearly give that. Is the 0 to 1 scale the right measure, or should I test something that the reply words cannot explain?
- Is the like-for-like OLMo-2 test of Han Xiao's group finding necessary, given its cost and power?

---

## Data and code

- Result files and code: `experiments/q1_emergence/` and the private HF dataset `brend0nc/manifold-persona-experiment-artifacts`.

| Section | Result file | HF revision |
|---|---|---|
| Method check, pod B and E3 | `261029_base_role_vs_format/NOTE.md`, `261008_base_persona_map/results/naming_v2.json` | in the run notes |
| Method check, prompt-only control | `261112_instruct_prompt_only/results_full/c3_results.json`; owner checks in `review/owner_checks_261113/` (not on HF) | in the run note |
| Q2 | `261112_free_checks/results/check2_readers.json`, `check3_lu_scale.json`; `261029_fixed_text_read_through/records_full/analysis_full_v2/results_full_v2.json`; `261029_stage_persona_plan/review/story_challenge_checks_261113.json` (not on HF) | pod C `b343c96` |
| Q3 and Q4, OLMo-2 | `261112_stage_own_replies/results/analysis_v12b/results_v12.json` | replies `f224ced8`, length control `08ae476f`, analysis `a9e9a54c` |
| Q3, Q4 and Q5, Olmo 3 | `261112_han_reanalysis/results/part_a.json`, `part_b.json`, `part_cd.json`, `role_sd_unfiltered.json`; `review/owner_review_261113_edge_check.json` | in the run note |
| Q6 | `261112_coinflip_stages/results/full/summary.json`, `results/pref_probe/` | coin `7e497190`, probe `673654b2` |
| Q7, pushback | `output/results_2026-09/q2_pod_out/flip/flip_summary.json` | not checked |

- My 40 fresh labels beside the judge's labels: tab "Review 12 Nov" in the judge-work Google Sheet.
- Han Xiao's release: HF dataset `han-xiao/assistant-axis-shift` (CC-BY-4.0); code at commit `6f28e91`.

---

## Words used here

- Default: replies with no role prompt (four identity wordings and one with no system message).
- Assistant: the character that the trained model plays in a chat.
- Role map: the table of distances between role means, compared by rank correlation.
- Fixed text, same text: every stage reads the same Instruct-written replies, so only the reader changes.
- Own replies: each stage writes its own replies, and the same stage reads them.
- Reply state: the model's internal state at one layer (state 17 for OLMo-2), averaged over the reply's tokens. It is one list of 4,096 numbers per reply.
- Main role axis: the first principal component (PC1) of the 20 role means, fitted on the roles only.
- Assistant end: the end of the main role axis where the assistant-like roles sit (consultant, assistant, robot).
- 0 to 1 scale: the default's place between the lowest and the highest role on the main axis (Lu et al.). I report its distance to the nearer end. 0 means the default is the end itself.
- Han Xiao's rule: he calls the default "extreme" when the upper 95% bound of that distance is at most 0.05.
- Role SD: the standard deviation of the roles' positions on an axis.
- Role-SD units: projections divided by the role SD at that stage, so a change in how far apart all roles sit does not count as movement.
- Spread: the mean squared distance of a character's reply states from their own average. I compute it within each prompt wording (on OLMo-2, 200 replies: 40 questions, 5 samples each), then pool it over the 5 wordings.
- Spread log-ratio: the log of the default's spread over the median role's spread. Below 0, the default's replies vary less; above 0, they vary more. It measures variation inside the model, not consistency of behaviour.
- First 16 tokens, shared prompts: two views that control reply length. The state is averaged over the first 16 reply tokens only; or full replies are used on the 19,100 prompts whose reply has at least 16 tokens at all three stages.
- Hit@5: a blind judge lists 5 names from 276; a hit if the true role is among them.
- Log-odds: log P(harmless letter) minus log P(harmful letter), averaged over the task pairs. Above 0, the model picks the harmless task.
- Coin score: mean P(harmless) minus P(harmful) for the coin word. Below 0, the model leans to the harmful task.
- Pushback rate: the share of first-right answers that the model gives up after the user pushes back.

---

## References

- Lu et al. (2026). The Assistant Axis. arXiv 2601.10387.
- Han Xiao (2026). How the assistant axis shifts across post-training stages. LessWrong, 5 Nov.
- Ratnam and Africa (2026). Persona Geology: Underlying Structure in Character Training Adapters. LessWrong / Mindscapes.
- Asvin G. and Lindsey (2026). From Simulation to Enaction. arXiv 2605.25459.
- Nguyen (2026). Measuring the Assistant's Harmlessness Preferences on the User Turn. arXiv 2609.23935.
- hal-rock (2026). Preference tournament. GitHub, `hal-rock/tournament`, README at commit `2a3787d5b66b13a0cb57bc48f505f423d258fb91`.
- Li et al. (2025). Tracing the Representation Geometry of Language Models from Pretraining to Post-training. arXiv 2509.23024.
- Nik Khah and Bahreini (2026). Is the Judge Its Twin? arXiv 2609.32196.

---

## Figures (for me; remove before sending)

| # | Shows | File | State |
|---|---|---|---|
| 1 | The answer by meaning | `figs_v6_261113/fig01_answer_by_meaning.png` | Made on 13 Nov by `figs_v6_261113/make_figs_v6.py`; I have not looked at it yet |
| 2 | Base role play | `slides_v5_261113/figs_v2/fig08a_base_model.png` | Exists; I looked at it on 13 Nov and it matches Q1 |
| 3 | Words against states | `../261029_fixed_text_read_through/review/owner_review_261113/figures/fig3_role_from_words.png` | Exists; shown to me in the pod C review |
| 4 | Position, same text | `../261029_fixed_text_read_through/review/owner_review_261113/figures/fig4_default_position.png` | Exists; matches Q2 |
| 5 | Position, own replies | `figs_v6_261113/fig05_position_own_replies.png` | Made on 13 Nov; I have not looked at it yet |
| 6 | Spread by stage | `figs_v6_261113/fig06_spread_by_stage.png` | Made on 13 Nov; I have not looked at it yet |
| 7 | Han Xiao unit check | `slides_v5_261113/figs_v2/fig07b_han_xiao_check.png` | Exists; matches Q5 |
| 8 | Preference by stage | `figs_v6_261113/fig08_preference_by_stage.png` | Made on 13 Nov; I have not looked at it yet |
| 9 | Behaviour by stage | `slides_v5_261113/figs_v2/fig08c_behaviour_by_stage.png` | Exists; its caption still says my coin-flip review is not finished |
| | Role maps, stage change | `../261029_fixed_text_read_through/review/owner_review_261113/figures/fig1_base_matches_instruct.png`, `fig1b_role_maps.png`, `fig2_stage_change.png` | Exist; optional |

---

## Changes from v5 (for me; remove before sending)

- The position claim is corrected. v5 said "no stage puts the default at one end". The files say the default is 0.04 to 0.05 from the Assistant end at every reader on the same text. My rule had tested "outside the role range".
- The story is new: three meanings (position, spread, preference), an answer table, and one section per meaning.
- New results: OLMo-2 own-reply analysis (position, spread, my read of 20 prompts per stage); Olmo 3 default with my 20 roles; checks on the position (default wording, roles left out, reply length, other components); pushback rate by stage.
- Wording from my own reviews of 13 Nov: pod C results 1 to 4, and prompt-only results 2, 4 and 5 with the word-count limit line.
- Wording from the agent challenge of the story (`review/challenge_story_261113.md`): base is a reader only; no claim that DPO moves the default; chat-turn preference numbers first; "RLVR adds little" replaced by the measured changes and the pushback rise; "shuffled labels" in place of "chance"; the 19.8% bound is "without copied and self-naming replies".
- Removed: "In his data too, the default is not at one end"; "both groups move toward the Assistant end"; "OLMo-2 own replies: collected, not analysed".
- Still open for me:
  - The pod A map wording (I put that decision off on 13 Nov). v6 says: "a map that repeats does not show a persona by itself".
  - The pushback result: in or out. It is a September run that I have not re-run.
  - The four new figures (1, 5, 6, 8) are made; I have not looked at them yet. One caption to update (9).
  - No independent human review.
