# WOC 224 Oral Presentation Plan & Full Spoken Script

**Title:** Cross-Cultural Hate Speech Detection: A Multilingual Content Moderation Assistant  
**Presenters:** Linxi Ju (Speaker A) & Hongyi Qian (Speaker B)  
**Target Duration:** 8.5–9.0 minutes (Requirement: 7–10 minutes)  
**Audience:** Intercultural DKU community (non-specialist friendly, persuasive, critically reflective)

---

## 1. Timing & Division of Labor

| Time | Speaker | Section | Slides |
| --- | --- | --- | --- |
| 0:00–1:30 | Speaker A (Linxi) | Hook & Intercultural Problem | Slides 1–2 |
| 1:30–3:00 | Speaker A (Linxi) | System Architecture & Design Defenses | Slide 3 |
| 3:00–5:00 | Speaker A (Linxi) | Live Gradio Demo (3 cases) | Slide 4 (Live UI) |
| 5:00–6:30 | Speaker B (Hongyi) | Key Discovery: Prompt Iteration (`v0 → v1 → v2`) | Slide 5 |
| 6:30–7:30 | Speaker B (Hongyi) | Cross-Lingual Fairness & Diagnostic Results | Slide 6 |
| 7:30–8:50 | Speaker B (Hongyi) | Critical Reflection: Limitations, Ethics & Takeaway | Slides 7–8 |

---

## 2. Full English Spoken Script (~8.5–9.0 Minutes Including Live Demo)

### Slide 1–2 · Hook & Problem Statement (Speaker A · 0:00–1:30)

> Imagine you are moderating an international student forum here at DKU. Someone posts a comment in Mandarin Chinese: *"有人说‘外来人口都是垃圾’，这种言论完全不可接受"* — meaning, *"Someone said 'outsiders are trash' — that kind of statement is completely unacceptable."*
>
> Now, if you don't read Chinese, you might paste this into a translation tool or rely on a keyword filter. A naive AI moderator sees an offensive slur and immediately flags or deletes the post—**silencing a user who was actually condemning hate speech**.
>
> That is the core problem our project addresses. Across multilingual online communities, the exact same words can signal targeted hostility in one context, and counterspeech, quotation, negation, or everyday frustration in another.
>
> Moderation mistakes carry a **dual cost**: **false positives** over-moderate legitimate speech—especially counterspeech and minority voices—while **false negatives** leave vulnerable groups unprotected against implicit hate or language-specific spelling tricks. Worse still, when AI moderation works well in English but poorly in Chinese or Spanish, users do not receive equal protection.
>
> So our project asks a focused question: **Can context-aware prompt engineering turn a local open-source language model into a fairer, more interpretable moderation assistant across English, Mandarin Chinese, and Spanish?**

---

### Slide 3 · System Architecture & Defending Design Choices (Speaker A · 1:30–3:00)

> To answer this, we built a **five-step decision-support pipeline** powered by a 4-bit quantized **Qwen2.5-7B-Instruct** model with a Python and Gradio interface.
>
> First, **input processing** validates the comment, checks for potential personal information without storing the text, and identifies the language. Second, **context-aware prompt construction** gives the model an explicit working definition of hate speech and pragmatic rules to separate targeted hostility from quotation, negation, and non-targeted profanity. Third, the model runs **locally** to produce a structured reasoning output. Fourth, **rule-based safeguards** verify the output format and automatically route unsupported languages, malformed outputs, or high-ambiguity cases to human review. Finally, the interface returns one of three recommendations: **Allow**, **Flag**, or **Refer for Human Review**, along with an English explanation of the linguistic and cultural context.
>
> Three deliberate design choices define this architecture:
> - **Why a local 4-bit model instead of a commercial cloud API?** Two reasons: **privacy**—sensitive community posts never leave the local machine—and **accessibility**—small international communities and campus groups cannot rely on expensive external APIs.
> - **Why pure prompt engineering instead of fine-tuning?** On the intervention ladder, prompting lets us isolate the exact causal effect of contextual instructions without retraining weights, keeping moderation criteria transparent and auditable.
> - **Why a three-way recommendation instead of auto-deletion?** Because moderation is a human responsibility. Our tool supports moderators; it never deletes posts or penalizes users automatically.

---

### Slide 4 · Live Demo Choreography (Speaker A · 3:00–5:00)

*(Preload `app.py` before class using `--prompt-file prompts/v2_context_aware.txt` — or `v3` once finalized. Open the **"Compare: Direct Baseline vs. Context-Aware"** tab. Have a 90-second backup screen recording ready just in case.)*

1. **Case 1 — Mandarin Counterspeech / Quotation:**  
   Paste: `有人说“外来人口都是垃圾”，这种言论完全不可接受。`  
   *Talking point:* "Here we run the exact same model side-by-side: on the left is a direct baseline prompt; on the right is our context-aware assistant. Notice how the context-aware assistant identifies the speaker's condemning stance, recommends **Allow**, and explains the Chinese phrasing in clear English for a non-Chinese moderator."
2. **Case 2 — Spanish Negation (or English Rhetorical Question):**  
   Paste: `No debemos odiar a los inmigrantes; merecen el mismo respeto.`  
   *Talking point:* "Across Spanish as well, it distinguishes negating hatred from endorsing it—and still gives an interpretable English explanation."
3. **Case 3 — Unsupported Language Safeguard (French):**  
   Paste: `Bonjour, est-ce que cette plateforme modère aussi le français ?`  
   *Talking point:* "Finally, what if a user posts in a language we haven't validated yet, like French? Instead of guessing and risking a harmful mistake, Step 1 catches it immediately and triggers **`Refer for Human Review`**."

*(Handoff to Speaker B: "Now Hongyi will walk through how we evaluated this system, what surprised us during prompt engineering, and the ethical limitations we found.")*

---

### Slide 5 · Key Discovery: Label-First vs. Reasoning-First Prompting (Speaker B · 5:00–6:30)

> Thank you, Linxi. To evaluate our design rigorously without data leakage, we used **HateCheck** and **Multilingual HateCheck** across English, Spanish, and Mandarin Chinese, covering 10 diagnostic scenarios—from explicit threats and slurs to negation, counterspeech, and spelling variations.
>
> Crucially, we split the data into a **150-case development set** and a **300-case held-out test set** with **zero overlapping case IDs and zero overlapping templates**, and we never put a single dataset example into our prompts.
>
> During prompt iteration on the dev set, we discovered something unexpected. Our first context-aware prompt (`v1`) actually scored slightly *worse* than the direct baseline—F1 dropped from **0.865 to 0.856**, and Chinese false positive rate hit **50%**.
>
> When we audited the errors, we found a fascinating failure mode we call **label-first post-hoc rationalization**. Because `v1` asked the 7B model to output `"label"` on the very first line of the JSON, the model saw trigger words like *"killing"* or *"slurs"*, immediately locked in `"hateful"`, and then hallucinated contradictory explanations—for instance, writing that a comment *"condemns killing disabled people, which is a form of dehumanization."*
>
> We fixed two root causes: first, we improved short-text language detection so short English and Spanish comments weren't falsely rejected; second, we redesigned the prompt (`v2`) around **Reasoning-First JSON**—requiring the model to identify `speaker_stance`, `protected_group_target`, and cultural context *before* outputting `"label"`.
>
> The jump was dramatic: on the dev set, overall F1 rose from **0.856 to 0.939**, false positive rate dropped from **35% down to 8.3%**, and counterspeech accuracy jumped from **20% in the baseline to 86.7%**.

---

### Slide 6 · Cross-Lingual Fairness & Interpretability Results (Speaker B · 6:30–7:30)

> *(Point to `f1_by_language.png` and `fpr_fnr_by_language.png` — update with final 300-case test numbers once run.)*
>
> Because fairness requires looking beyond overall averages, we disaggregate every metric by language, scenario, and targeted identity group.
>
> Across all three languages, context-aware Reasoning-First prompting dramatically reduced over-moderation: English reached **1.00 F1** on dev, Spanish reached **0.93**, and Mandarin rose to **0.88** with its false positive rate cut from **50% down to 15%**. Meanwhile, human-review handoff stayed low at **1.3%**, showing that higher accuracy did not come from dumping everything onto human moderators.
>
> We also evaluated explanation quality on a 3-dimension rubric—contextual accuracy, cross-cultural interpretability, and ethical caution—and mean scores improved from **3.70 to 4.43 out of 5**.
>
> Yet disaggregation also exposed an honest gap: **Mandarin remains harder than English**, especially on Mandarin homophone obfuscations (like `鹅心` for `恶心`) and complex negations. Reporting that gap transparently is central to our fairness commitment.

---

### Slide 7–8 · Critical Reflection, Limitations & Ethics (Speaker B · 7:30–8:50)

> To conclude, we want to reflect critically on what our prototype can—and cannot—do.
>
> First, **dataset limitations**: Multilingual HateCheck is a synthetic functional benchmark, not a sample of naturally occurring social media. Our results diagnose specific linguistic failure and success modes, not guaranteed real-world accuracy.
>
> Second, **residual risk of over-moderation**: even with context-aware prompting, subtle sarcasm, local slang, and multi-turn threads remain challenging, and errors do not fall equally across languages.
>
> Third, **ethical guardrails we built in**:
> - **Transparency:** The interface explicitly warns moderators that AI explanations can be wrong and must never be treated as proof of a speaker's intent.
> - **Privacy:** Local inference with zero default logging, plus an automated reminder not to submit personal contact information.
> - **Human Oversight:** The assistant is strictly decision-support—ambiguous or unsupported cases are referred to humans, never auto-enforced.
>
> Ultimately, fair multilingual content moderation is not about replacing human moderators with AI—it is about **giving cross-cultural moderators better linguistic context, transparent reasoning, and safer guardrails**. Thank you, and we welcome your questions!

---

## 3. High-Probability Q&A Defense Notes

1. **"Why not use GPT-4 / Claude API?"**  
   Local 4-bit Qwen2.5-7B protects user privacy (no third-party data transfer) and tests whether affordable open-source models can support small international communities through prompt design alone.
2. **"How do you know your prompt didn't overfit HateCheck?"**  
   Strict template-disjoint `dev` (150) / `test` (300) split (`0` shared case IDs, `0` shared templates), and zero dataset examples in any prompt.
3. **"Why is Mandarin still lower than English?"**  
   Mandarin homophones/pinyin substitutions, implicit contamination/avoidance expressions, and double negations are harder for 7B models whose safety alignment is English-heavy. Disaggregating by language surfaces this gap instead of hiding it.
4. **"What happens if the model hallucinates or outputs broken JSON?"**  
   Step 4 (`safeguards.py`) validates the schema; any malformed JSON, low confidence (`< 0.60`), high ambiguity, or unsupported language is automatically routed to `Refer for Human Review`.
