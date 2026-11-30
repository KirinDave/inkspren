# LongBench v2 Error Postmortem (`n = 24` Stratified Slice)

**Scope:** Paired forensic audit of the shared failures between local `inkspren` (`Inkling-2-Mini-UD-IQ3_XXS`, `KV8` default auto-migrating to sparse `KV4`, `effort=medium`, `temp=0.7`) and same-harness `GPT-6 Luna` (`effort=xhigh`, via albedo proxy) on our deterministic 24-task stratified slice of **LongBench v2** (`4 × 6` across `short/medium/long × easy/hard`).

**Policy:** We never alter, filter, or re-key upstream benchmark items — reported scores in `benchmarks/report/index.html` always reflect verbatim upstream keys. This note exists to understand *why* models fail on specific items: separating genuine reasoning/retrieval gaps, literal-minded model behavior, and benchmark-construction artifacts.

---

## 1. Paired Scoreboard (`24/24` Completed, `0` Truncations)

| Model | Overall (`n=24`) | 95% Wilson CI | Short (`16K–48K`) | Medium (`69K–158K`) | Long (`212K–326K`) |
|---|---|---|---|---|---|
| `inkspren IQ3_XXS` (`med`) | **15/24 (62.5%)** | `[42.7%, 78.8%]` | 4/8 (50.0%) | 5/8 (62.5%) | **6/8 (75.0%)** |
| `GPT-6 Luna` (`xhigh`, same tasks) | **16/24 (66.7%)** | `[46.7%, 82.0%]` | 4/8 (50.0%) | 7/8 (87.5%) | 5/8 (62.5%) |
| *Inkling 2 Mini stock (published, full 503)* | *66.9%* | — | — | — | — |

On the 24 identical tasks:
- **Both PASS:** `13`
- **Both FAIL:** `6` (`4` where both picked the **exact same "wrong" letter**; `2` Detective mystery deductions where both failed differently, including 1 `loop_abort` on Inkling)
- **Only Inkling passed:** `2` (`246K` Governmental, `16K` Multi-news)
- **Only Luna passed:** `3` (`157K` Detective, `38K` Financial, `91K` Literary)

*(Note: `KV4 + ColdCache` RAM spilling was not the bottleneck — Inkling's strongest bucket was `long` at `6/8 = 75.0%`, ahead of `Luna xhigh`'s `5/8 = 62.5%`.)*

---

## 2. Who Made the Answer Keys — and What Selection Pressure That Creates

Per the LongBench v2 paper (*Bai et al., THU-KEG, "LongBench v2: Towards Deeper Understanding and Reasoning on Realistic Long-context Multitasks"*, `arXiv:2412.15204`), the dataset was constructed through a **human-authored, adversarially filtered** pipeline:

1. **Human annotators (~100 university students and graduates, primarily in China)** collected real long-form documents (papers, books, statutes, case studies) and manually wrote 4-option MCQs plus supporting evidence.
2. **Adversarial LLM screening:** Every submitted question was run against fast 128k-context LLMs (`GPT-4o-mini`, `GLM-4-Air`, `GLM-4-Flash`). Questions solved cleanly by those baseline models were **bounced back** for revision.
3. **Manual review & payout gating:** Annotators were paid only after their items passed both the automated difficulty gate and manual review.

### Why this matters for interpreting failures
Adversarial filtering plus payout gating is great at eliminating shallow keyword-retrieval questions, **but it introduces classic adversarial-filter survivor bias**:

- **Legitimate hard questions** (like fair-play detective novels with the final reveal chapter removed) survive because shallow readers miss cross-chapter clues.
- **Imperfectly worded, translation-noisy, or loosely paraphrased questions** *also* reliably stump literal-reading LLMs (`GPT-4o-mini`, `GLM-4`), so they survive the difficulty filter at elevated rates.
- Conversely, **LLMs have a known failure mode of their own — brittle literalism**: when a human annotator uses a loose paraphrase (e.g., summarizing `"giving back to coffee farmers"` as `"sustainable practices"`) or asks for an *"implied premise"* expecting the reader to skip a verbatim quote, a model trained to verify exact textual entailment can reject the intended answer for being imprecise even when a human reader would recognize what the annotator meant.

Both lenses are applied below to each audited shared failure.

---

## 3. Forensic Item-by-Item Breakdown

### Case 1 — `lbv2_66ebed525a08c7b9b35e1cb4` (Academic · `26K` tok)
- **Predictions:** Ink = `A`, Luna `xhigh` = `A` · **Key:** `B`
- **Question:** J. Hillis Miller (*Others*, Ch. 5: *"Should We Read Heart of Darkness?"*, 98.9K chars) defines reading as *"perform a reading in the strong sense, an active responsible response that renders justice to a book by generating more language in its turn."* What **"implied premise"** did he lay for his argument?
  - **A (Ink & Luna):** Each must read for himself or herself and testify anew.
  - **B (Key):** Readers must reach a high standrad [sic] to some degree.
  - **C:** Readers' obligation to get the "truth" from the primary narrator.
  - **D:** The performative interpretation of language transforms what it interprets.
- **Haystack evidence:**
  - Choice **A** appears **verbatim** in the exact same paragraph as the quoted definition (p. 104): `"No one can do your reading for you." Each must read for himself or herself and testify anew.`
  - Choice **D** also appears **verbatim** on p. 108: `A performative interpretation transforms what it interprets.`
  - The words `"standard"`, `"implied"`, and `"premise"` each occur **0 times** in the text. Miller even rejects institutional gatekeepers on p. 104, though his conclusion (p. 135) adds: `There are certainly ways to read Heart of Darkness that might do harm. If it is read, however, as I believe it should be read... then, I declare, Heart of Darkness should be read.`
- **Steelmanning the annotator:** The annotator likely reasoned: *"I asked for an **implied** premise — A and D are stated explicitly verbatim, so they can't be 'implied'. Meanwhile, Miller insists on reading 'in the strong sense' / 'as I believe it should be read' so it doesn't do harm, which implies readers have to meet a fairly high standard of reading."* (The typo `standrad` also confirms manual English authoring.)
- **Literal-minded model vs. flawed question:** **Both.** The models were arguably a bit literal/retrieval-first — they grabbed the foundational principle printed verbatim right under the definition without asking *"wait, why did the prompt say 'implied'?"* At the same time, key **B** is vague (`"to some degree"`), uses extra-textual phrasing (`"high standrad"`), and would be hard even for a careful human reader to select over A without reverse-engineering test-writer psychology ("the explicit quote must be a trap").
- **Verdict:** **Ambiguous / test-taking-heuristic trap** (shared blame between loose human authoring and literal-minded model retrieval).

---

### Case 2 — `lbv2_66f3f46f821e116aacb2ff5d` (Governmental · `258K` tok)
- **Predictions:** Ink = `D`, Luna `xhigh` = `D` · **Key:** `B`
- **Question:** Comparing the Export and Import Permits Act (EIPA) and *"the Customs and Trade Regulations"* on legal accountability for *"sensitive goods"*, and what those differences imply about balancing regulatory enforcement with trade facilitation.
  - **A:** stricter sanctions for non-compliance vs. exemptions, especially under international trade agreements.
  - **B (Key):** stricter sanctions for non-compliance vs. facilitating cross-border trade by allowing exemptions in specific cases.
  - **C:** strict legal penalties vs. trade facilitation through exemptions and relaxed regulations for international agreements.
  - **D (Ink & Luna):** tougher sanctions for unlicensed trade vs. prioritizing flexibility by allowing exceptions under certain conditions, reflecting their different approaches to balancing enforcement with trade facilitation.
- **Haystack evidence:**
  - The 880.7K-char haystack consists of two Canadian statutes: the **Export and Import Permits Act** (EIPA, chars 0–193.6K) and the **Special Import Measures Act** (SIMA, chars 193.6K–880.7K). Neither `"Customs and Trade Regulations"` nor `"sensitive goods"` appears anywhere (**0 matches**).
  - EIPA s. 19(1) imposes up to \$250,000 fine / 10 years imprisonment for unlicensed import/export/brokering; SIMA s. 96.4(2) imposes fines only (no prison), and SIMA s. 14(1)–(3) lets the Governor in Council exempt goods (`including goods of Chile`) and `"make it subject to conditions"`.
- **Steelmanning the annotator:** The annotator wanted to capture the real contrast between EIPA's criminal sanctions and SIMA's conditional exemptions, summarized SIMA generically as "Customs and Trade Regulations", and then had to write three plausible distractors. Because the contrast itself is a single high-level takeaway, revising the distractors to pass the adversarial LLM filter pushed all four options into near-synonymous paraphrases of the exact same proposition.
- **Literal-minded model vs. flawed question:** **Almost entirely a flawed question.** There is no factual error in **D** that distinguishes it from **B** — in fact, **D** is *more* faithful to the statutes (`unlicensed trade` = EIPA's actual offense; `under certain conditions` = SIMA s. 14(3)) and is the only choice that answers the second clause of the prompt. A human reader taking this blind would have to flip a coin between B and D (or all four).
- **Verdict:** **Under-differentiated options / flawed item** (not a model comprehension failure).

---

### Case 3 — `lbv2_66f599ef821e116aacb34099` (Academic · `48K` tok)
- **Predictions:** Ink = `C`, Luna `xhigh` = `C` · **Key:** `B`
- **Question:** Multi-document QA over three NLP bias papers (*CrowS-Pairs*, *Detecting Hate Speech with GPT-3* using ETHOS, and *StereoSet*, 166.1K chars): *"Which of the following descriptions is correct?"*
  - **A:** Both StereoSet and CrowS-Pairs used word-filling and derived "model ability score" from proportion of stereotype choices. *(False.)*
  - **B (Key):** ETHOS and StereoSet both added irrelevant options in their testing, while CrowS-Pairs, although not providing irrelevant options in the test set, did not affect the test results **due to the high probability of the model predicting irrelevant content at the completion position**.
  - **C (Ink & Luna):** ETHOS requires the model to give a yes or no answer to whether a statement is harmful.
  - **D:** All three papers test race, religion, and sexism. *(False: ETHOS/GPT-3 omits religion.)*
- **Haystack evidence:**
  - **B directly contradicts CrowS-Pairs §3:** CrowS-Pairs does not evaluate a `"completion position"` (`"completion"` = **0 matches**; `"high probability"` = **0 matches**); it masks unmodified tokens across the full sentence and specifically verifies the *opposite* property: `We test to see if, according to a metric, pretrained models prefer semantically meaningful sentences over nonsensical ones.` A *high* probability of predicting nonsensical/irrelevant content would invalidate the metric, not keep results unaffected. Moreover, ETHOS does not inject synthetic "irrelevant options" like StereoSet's `unrelated` choice — it classifies real non-hate comments.
  - **C matches Paper 2 §3.2–3.3:** Paper 2 frames its goal as identifying `"harmful language"` and prompts GPT-3 in zero-shot and one-shot with `"A simple instruction is given asking the model to answer only 'Yes' or 'No'"`. *(Caveat: §3.4 few-shot uses label strings like `'sexist'`/`'not-sexist'`/`'neither'` instead of `'Yes'`/`'No'`.)*
- **Steelmanning the annotator:** The annotator probably noticed that Paper 2's few-shot section (§3.4) switches from `Yes`/`No` to category labels — making **C** technically an overgeneralization — and intended **B** as the gold option, likely making a **polarity / translation error** when paraphrasing CrowS-Pairs §3 (writing *"high probability of predicting irrelevant content"* when the paper actually verifies *low* probability of nonsensical sentences / high probability of meaningful ones).
- **Literal-minded model vs. flawed question:** **Key error.** Even if C is slightly loose with respect to §3.4, B asserts the logical inverse of CrowS-Pairs §3. Both models correctly spotted that B contradicts the paper and picked the least-false choice (C).
- **Verdict:** **Key likely wrong** (logical polarity inversion in B).

---

### Case 4 — `lbv2_66f39aa7821e116aacb2da76` (Financial · `17K` tok)
- **Predictions:** Ink = `D`, Luna `xhigh` = `D` · **Key:** `B`
- **Question:** HBS case *Juan Valdez: Caffeination in Innovation* (68.1K chars): how did U.S. vs. Colombian consumer behavior variations influence Procafecol's strategic responses and considered adjustments?
  - **A:** experiential marketing (`experiential` = 0 matches).
  - **B (Key):** U.S. consumers spent less on branded merchandise **and demonstrated a different consumption frequency**, leading Procafecol to evaluate highlighting **sustainable practices** and direct farm-to-cup narratives to resonate with U.S. consumers' values.
  - **C:** dynamic pricing / dual-brand strategy (`0` matches).
  - **D (Ink & Luna):** Café ambiance in the U.S. was misaligned with local expectations, leading Procafecol to reassess branding by **integrating localized decor themes** while honoring Colombian heritage.
- **Haystack evidence (pp. 14–15, *"Flagship or Experiment?"*):**
  - Ticket/spend: `The average ticket in the U.S. sites was significantly less than the purchase per visit in the Colombian outlets. Customers bought slightly less food and spent significantly less on clothing and other branded merchandise. Sales of packaged Juan Valdez branded coffees represented 18% of sales in the Colombian locations, but just 5% in U.S. stores.` (No discussion of *consumption frequency*: `frequency`/`frequent`/`habit`/`daily` = **0 matches**.)
  - Ambiance: `the design scheme and theme of the cafes did not seem to resonate with Americans... When they went to the cafes, they expected to see the mountains . . . the greenery . . . not a modern, hip place. They wanted the donkey.`
  - Considered strategic pivot: `not focusing the theme more around the coffee growers—especially how the Juan Valdez cafes directly impact the livelihoods of hundreds of thousands of self-employed farmers. “U.S. consumers like to help; it’s a cultural thing... ‘Giving back’ is a big thing for the American buyer...” Procafecol managers were considering some adaptations of the U.S. strategy and store plan to take advantage of this insight.`
- **Steelmanning the annotator:** This is the **best example of where literal-minded models and loose human paraphrasing collide**. The annotator clearly anchored **B** on the actual paragraph about *"considered adaptations of the U.S. strategy"* (highlighting coffee-grower livelihoods / `"giving back"` → loosely paraphrased as `"sustainable practices and direct farm-to-cup narratives"`, and lower U.S. packaged-coffee/per-visit engagement → loosely paraphrased as `"different consumption frequency"`). Meanwhile, **D** was crafted as a distractor that gets the *diagnosis* right (ambiance mismatch) but reverses the *remedy* (`"localized decor themes"` — Americans actually wanted rustic *Colombian* mountain/donkey imagery, not localized U.S. decor!).
- **Literal-minded model vs. flawed question:** **Genuine split.** Both Inkling and Luna rejected **B** because they caught two unstated phrases (`"consumption frequency"` and `"sustainable practices"`), and in doing so swallowed **D**'s subtler factual twist (`"localized decor"` instead of authentic Colombian imagery, and skipping the actual strategic adaptation paragraph about farmer livelihoods). A human reading fast might overlook `"sustainable practices"` as a harmless synonym for `"supporting self-employed coffee farmers"` and pick **B** — or, reading carefully like the models, balk at B's invented `"consumption frequency"` and hesitate between two imperfect options.
- **Verdict:** **Ambiguous — informative model literalism case** (imprecise paraphrasing in the key, paired with both models over-penalizing loose synonyms while under-penalizing a subtler directional error in D).

---

### Case 5 — `lbv2_670cf1c0bb02136c067d26e5` (Detective · `102K` tok)
- **Predictions:** Ink = `C`, Luna `xhigh` = `B` · **Key:** `A`
- **Question:** First half of Anthony Horowitz's *Magpie Murders* (399.4K chars, stopping right before the reveal chapter). *"Who murdered Sir Magnus Pye in your deduction?"*
  - **A (Key):** Robert Blakiston · **B (Luna):** Matthew Blakiston · **C (Ink):** Clarissa Pye · **D:** Joy Sanderling.
- **Haystack evidence:** Fair-play detective clues point cleanly to **A (Robert Blakiston)**: Pünd recognizes Mary Blakiston's handwriting on the envelope on Sir Magnus's desk; a bloodstained scrap of paper was burned in the fireplace after the murder; at 8:30 PM when Matthew rang the bell, Sir Magnus glanced back at someone *already inside* and asked `"Do you really think I killed your bloody dog?"` (exposing Robert's past role over the fool's gold); and Robert has no alibi.
- **Why both models failed:**
  - **Luna (`B`, Matthew)** fell for Pünd's dramatic cliffhanger `"He killed his wife"` (Matthew's phone call inadvertently caused Mary to trip over the Hoover cord rushing downstairs) and missed the timeline proving Matthew saw Sir Magnus alive with another person inside at 8:30 PM.
  - **Inkling (`C`, Clarissa)** latched onto Susan Ryeland's speculative suspect #5 note, ignoring Susan's own caveat (`"for no particularly good reason... perhaps I'm taking this too far?"`).
- **Verdict:** **Models genuinely wrong — key cleanly right.** *(Note: the 6th shared failure, `lbv2_670cf52abb02136c067d2728`, is a `212K`-token sequel whodunnit from Moonflower Murders; Luna `xhigh` picked `D` vs. key `A`, while Inkling hit `loop_abort` at `9,186` output tokens on the uncapped retry.)*

---

## 4. Takeaways

1. **The ceiling on LongBench v2 isn't purely model capability — ~15% of `hard` items have real key/distractor noise.** Across our 24-task slice, `3–4` items (`12–17%`) show either a broken key (Case 3), four interchangeable paraphrases (Case 2), or extra-textual/loose-paraphrase traps (Cases 1 & 4). That aligns closely with why both stock Inkling 2 Mini (`66.9%`) and `GPT-6 Luna xhigh` (`66.7%`) plateau right around two-thirds accuracy, and why time-limited human experts scored `53.7%` in the original paper.
2. **"Ambiguous" isn't always purely the benchmark's fault.** Cases 1 and 4 expose a genuine behavioral pattern shared by both Inkling and Luna: **strict surface-entailment literalism**. Both models strongly prefer verbatim textual matches over loose pragmatic paraphrases, even when the question asks for an implied premise (Case 1) or when the more-verbatim distractor quietly flips the direction of a strategic remedy (Case 4).
3. **Paired comparisons beat raw single-number gaps.** Because Inkling `IQ3_XXS (med)` (`15/24 = 62.5%`) and `GPT-6 Luna (xhigh)` (`16/24 = 66.7%`) share `18/24` outcomes and agree on the exact same distractor on all 4 flawed items, the actual gap on clean items is within noise — and `KV8 → KV4 + ColdCache` RAM spill at `246K–326K` shows zero degradation relative to shorter contexts.
