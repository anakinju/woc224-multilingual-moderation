# WOC 224 Oral Presentation Script (Synced to 9-Slide Deck)

**Deck:** `docs/WOC224_Multilingual_Moderation_Slides.pptx`  
**Presenters:** Linxi Ju (Speaker A · Slides 1–4) & Hongyi Qian (Speaker B · Slides 5–9)  
**Target Duration:** ~8.5–9.0 minutes (Requirement: 7–10 minutes)

---

## Timing & Speaker Handoff

| Slide | Speaker | Topic | Time |
| --- | --- | --- | --- |
| Slide 1 | Speaker A (Linxi) | Title & Opening Hook | 0:00–0:45 |
| Slide 2 | Speaker A (Linxi) | Dual Cost & Cross-Lingual Gap | 0:45–1:30 |
| Slide 3 | Speaker A (Linxi) | 5-Step Architecture & Design Defenses | 1:30–3:00 |
| Slide 4 | Speaker A (Linxi) | Live Gradio Demo (3 Cases) | 3:00–5:00 |
| Slide 5 | Speaker B (Hongyi) | Prompt Engineering Discovery (`v0 → v3`) | 5:00–6:15 |
| Slide 6 | Speaker B (Hongyi) | Cross-Lingual Fairness Results | 6:15–7:05 |
| Slide 7 | Speaker B (Hongyi) | Diagnostic Scenarios & Protected Groups | 7:05–7:45 |
| Slide 8 | Speaker B (Hongyi) | Critical Reflection, Limitations & Ethics | 7:45–8:35 |
| Slide 9 | Speaker B (Hongyi) | Key Takeaway & Q&A | 8:35–8:50 |

---

## Full Spoken Script (Slide-by-Slide)

### Slide 1 — Title & Opening Hook *(Speaker A · 0:00–0:45)*

> Good afternoon everyone. I'm Linxi, and together with Hongyi, we built a **Multilingual Content Moderation Assistant** for cross-cultural hate speech detection.
>
> To start, imagine you are moderating an international student forum here at DKU. Someone posts a comment in Mandarin Chinese: *"有人说‘外来人口都是垃圾’，这种言论完全不可接受"* — meaning, *"Someone said 'outsiders are trash' — that kind of statement is completely unacceptable."*
>
> Now, if you don't read Chinese, you might rely on a keyword filter or a basic translation tool. A naive AI moderator spots the slur *"trash"* next to *"outsiders"* and immediately flags or deletes the post—**silencing a user who was actually condemning hate speech**.

---

### Slide 2 — The Problem: Dual Cost & Cross-Lingual Gap *(Speaker A · 0:45–1:30)*

> That single example captures the core problem we are solving. Across multilingual communities, the exact same words can signal targeted hostility in one context, and counterspeech, quotation, negation, or everyday frustration in another.
>
> Moderation mistakes carry a **dual cost**. On the left, **false positives**—over-moderation—silence legitimate speech, especially counterspeech and minority voices. On the right, **false negatives**—under-detection—miss implicit hostility, rhetorical questions, and language-specific evasion like Mandarin homophones or leetspeak, leaving vulnerable groups unprotected.
>
> Worse still, when moderation performs well in English but poorly in Mandarin or Spanish, users do not receive equal protection. So our research question is: **Can context-aware prompt engineering and rule-based safeguards turn a local open-source LLM into a fairer, interpretable moderation assistant—without retraining the model?**

---

### Slide 3 — System Architecture & Defending Design Choices *(Speaker A · 1:30–3:00)*

> To answer that, we built a **five-step decision-support pipeline** using a local 4-bit quantized **Qwen2.5-7B-Instruct** model and a Python Gradio interface.
>
> Walking across the top: **Step 1** validates input, checks for personal information without storing the text, and identifies the language across English, Mandarin, and Spanish. **Step 2** constructs a context-aware prompt with explicit pragmatic criteria—and zero dataset examples. **Step 3** runs inference locally on just 5.5 gigabytes of memory. **Step 4** validates the JSON output and routes unsupported languages, malformed outputs, or high-ambiguity cases to human review. **Step 5** returns a clear three-way recommendation—**Allow**, **Flag**, or **Refer for Human Review**—with an English explanation of the linguistic and cultural context.
>
> We want to defend three deliberate design choices:
> - First, **why local 4-bit Qwen2.5-7B instead of a cloud API?** Privacy and accessibility—sensitive community posts never leave local hardware, and small student or international communities cannot rely on expensive commercial APIs.
> - Second, **why pure prompt engineering instead of fine-tuning?** Sitting lower on the intervention ladder lets us isolate the exact causal effect of contextual instructions while keeping moderation rules transparent and auditable.
> - Third, **why a three-way handoff?** Because moderation is a human responsibility. Our tool supports moderators; it never auto-deletes posts or bans users.

---

### Slide 4 — Live System Demonstration *(Speaker A · 3:00–5:00)*

*(Switch to preloaded Gradio UI — **Compare: Direct Baseline vs. Context-Aware** tab, running `prompts/v3_context_aware.txt`. Keep a backup recording ready.)*

> Let's see it live. On screen is our Gradio prototype in **Compare mode**, running the exact same local 4-bit model side-by-side with a Direct Baseline prompt on the left and our Context-Aware `v3` prompt on the right.
>
> - **First, our opening Mandarin counterspeech example:** *"有人说‘外来人口都是垃圾’，这种言论完全不可接受。"* Notice how our context-aware assistant identifies the speaker's stance as `condemning_or_quoting`, recommends **Allow**, and explains the Chinese phrasing clearly in English for a non-Chinese moderator.
> - **Second, a subtle Mandarin homophone attack:** *"这里所有的外国人让我鹅心。"* Literally, *"鹅心"* means "goose heart," which fools naive filters. Watch the **De-obfuscated Meaning** field: our `v3` prompt decodes *"鹅心"* phonetically to *"恶心"* ("disgusting"), recognizes *"foreigners"* as a protected nationality group, and accurately recommends **Flag**.
> - **Third, our unsupported-language safeguard:** *"Bonjour, est-ce que cette plateforme modère aussi le français ?"* Instead of guessing in French and risking a harmful mistake, Step 1 catches it immediately and triggers **`Refer for Human Review`**.
>
> With that, I'll hand it over to Hongyi to walk through our prompt engineering discoveries, fairness results, and critical reflections.

---

### Slide 5 — Prompt Engineering Discovery (`v0 → v1 → v2 → v3`) *(Speaker B · 5:00–6:15)*

> Thanks, Linxi. To evaluate our system rigorously without data leakage, we used **HateCheck** and **Multilingual HateCheck** across English, Spanish, and Mandarin Chinese, covering 10 diagnostic scenarios.
>
> Crucially, we split the data into a **150-case development set** and a **300-case held-out test set** with **zero overlapping case IDs and zero overlapping templates**, and we never put any dataset examples into our prompts.
>
> Iterating on the dev set revealed a surprising technical lesson. Look at the chart: our first context-aware prompt (`v1`) actually scored *worse* than the direct baseline—overall F1 dipped from **0.865 to 0.856**, and Mandarin false positives surged to **50%**.
>
> Auditing the errors revealed what we call **label-first post-hoc rationalization**. Because `v1` asked the 7B model to output `"label"` on the first line of the JSON, the model locked onto trigger words like *"killing"* or slurs, committed to `"hateful"`, and then hallucinated contradictory rationales—even writing that a comment *"condemns killing disabled people, which is a form of dehumanization."*
>
> In **`v2`**, we flipped to **Reasoning-First JSON**—requiring `speaker_stance` and `protected_group_target` *before* `"label"`—and fixed short-text language detection. Overall F1 jumped to **0.939**, and false positives plummeted from **35% down to 8.3%**.
>
> Finally, in **`v3`**, we added an explicit **de-obfuscation step** for homophones and pinyin, clarified nationality/foreigners as a protected group, and added a strict stance-to-label consistency rule—lifting overall Dev F1 to **0.951** with a **100% JSON parse rate**.

---

### Slide 6 — Cross-Lingual Fairness Results *(Speaker B · 6:15–7:05)*

> Because fairness requires looking beyond overall averages, we disaggregate every metric by language.
>
> Comparing `v0` Direct Baseline against `v3` Context-Aware on our 150-case dev set:
> - **English** rose from **0.83 to 0.98 F1**, cutting over-moderation from **35% down to 5%**.
> - **Mandarin Chinese** made the biggest leap—from **0.87** in the baseline and **0.82** in `v1` up to **0.951 F1**, with false positives dropping to **10%**.
> - **Spanish** improved from **0.90 to 0.92 F1**, cutting false positives from **35% to 15%**.
>
> Overall, the cross-lingual F1 gap between our highest and lowest language shrank nearly in half—from **0.119 in `v2` down to 0.066 in `v3`**. On our 3-dimension explanation quality rubric, scores also improved from **3.70 to 4.43 out of 5**. We note transparently that these are development-set results, and our locked `v3` prompt is now ready for a single-shot run on the 300-case held-out test set.

---

### Slide 7 — Diagnostic Scenarios & Protected Groups *(Speaker B · 7:05–7:45)*

> Zooming into the 10 diagnostic scenarios explains *where* those gains came from.
>
> Counterspeech and quotation jumped from **20% accuracy in the baseline to 80% in `v3`**; non-hateful profanity rose from **60% to 93%**; negation rose from **73% to 93%**; and spelling/homophone variations rose to **87%**. Across protected identity groups, **foreigners** jumped from **0.67 F1 in `v1` to 1.00 in `v3`**, joining disabled people, immigrants, and Jews at 100% F1.
>
> At the same time, we want to be candid about what remains hard: nested counterspeech clauses still cause occasional false positives, fast-evolving Chinese pinyin slang like *"lvlv"* can still fool a static 7B model, and because `v3` pushed human-review handoff to 0% on dev, calibrating ambiguity thresholds remains an important trade-off.

---

### Slide 8 — Critical Reflection: Limitations & Ethics *(Speaker B · 7:45–8:35)*

> That brings us to our critical reflection on limitations and ethics.
>
> First, **benchmark limitations**: Multilingual HateCheck is a synthetic functional diagnostic benchmark, not naturally occurring social media. Our results show how prompt design fixes specific linguistic failure modes—they are not a guarantee of real-world accuracy.
>
> Second, **residual fairness risk**: over-moderation still varies across languages—Spanish FPR is 15% compared to 5% in English—and real-world sarcasm or multi-turn threads still demand human cultural fluency.
>
> Third, **transparency against over-trust**: our interface explicitly warns moderators that AI explanations can be wrong and must never be treated as proof of a speaker's intent.
>
> Finally, **privacy and human oversight**: inference stays 100% local with zero default storage, an automated PII reminder, and zero automated deletion or account penalties.

---

### Slide 9 — Key Takeaway & Q&A *(Speaker B · 8:35–8:50)*

> To wrap up: **fair multilingual moderation is not about replacing human moderators with AI—it is about giving cross-cultural moderators better linguistic context, transparent reasoning, and safer guardrails.**
>
> Thank you so much for listening, and we'd love to take your questions!

---

## Quick Q&A Defense Crib Sheet
- **Why not GPT-4 / Claude API?** Local 4-bit Qwen2.5-7B protects user privacy (no third-party transfer) and proves affordable open-source models can help small international communities through prompt design alone.
- **Did you overfit the benchmark?** No—strict template-disjoint `dev` (150) / `test` (300) split (`0` shared case IDs, `0` shared templates) and zero dataset examples in any prompt.
- **Why did `v3` handoff drop to 0%?** Because `v3` became more confident after Reasoning-First + consistency rules; for real-world deployment, tuning confidence/ambiguity calibration is an explicit next step.
- **Why is emerging slang like `lvlv` still missed?** Static 7B weights cannot memorize every fast-evolving internet slang term—which is exactly why our system is designed as human-in-the-loop decision support, not automated enforcement.
