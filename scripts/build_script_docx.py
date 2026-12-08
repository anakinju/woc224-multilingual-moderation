"""Generate a conversational, rehearsal-ready Word (.docx) script for WOC 224."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

OUT_DOCX = Path("docs/WOC224_Presentation_Script.docx")

NAVY = RGBColor(0x1B, 0x36, 0x5D)
TEAL = RGBColor(0x1E, 0x7A, 0x6E)
SLATE_900 = RGBColor(0x0F, 0x17, 0x2A)
SLATE_600 = RGBColor(0x47, 0x55, 0x69)
AMBER = RGBColor(0xB4, 0x53, 0x09)


def set_cell_shading(cell, fill_hex: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill_hex)
    tc_pr.append(shd)


def add_stage_cue(doc: Document, cue_text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.left_indent = Inches(0.15)
    r = p.add_run(cue_text)
    r.font.name = "Calibri"
    r.font.size = Pt(10)
    r.font.italic = True
    r.font.bold = True
    r.font.color.rgb = AMBER


def add_spoken_para(doc: Document, segments: list[tuple[str, bool]]) -> None:
    """Add a spoken paragraph with optional bold emphasis segments."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(7)
    p.paragraph_format.line_spacing = 1.28
    for text, is_bold in segments:
        r = p.add_run(text)
        r.font.name = "Calibri"
        r.font.size = Pt(11.5)
        r.font.bold = is_bold
        r.font.color.rgb = SLATE_900


def add_slide_heading(doc: Document, slide_label: str, speaker: str, time_range: str, color: RGBColor) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True

    # Bottom border under slide header for crisp visual separation
    p_pr = p._p.get_or_add_pPr()
    p_bdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "3")
    bottom.set(qn("w:color"), "2A9D8F" if color == TEAL else "1B365D")
    p_bdr.append(bottom)
    p_pr.append(p_bdr)

    r1 = p.add_run(f"{slide_label}  ")
    r1.font.name = "Calibri"
    r1.font.size = Pt(13.5)
    r1.font.bold = True
    r1.font.color.rgb = color

    r2 = p.add_run(f"({speaker} · {time_range})")
    r2.font.name = "Calibri"
    r2.font.size = Pt(10.5)
    r2.font.bold = True
    r2.font.color.rgb = SLATE_600


def build_script_docx() -> Path:
    doc = Document()

    # Clean margins
    for section in doc.sections:
        section.top_margin = Inches(0.75)
        section.bottom_margin = Inches(0.75)
        section.left_margin = Inches(0.85)
        section.right_margin = Inches(0.85)

    # Title
    t = doc.add_paragraph()
    t.paragraph_format.space_after = Pt(2)
    rt = t.add_run("WOC 224 Oral Presentation — Conversational Spoken Script")
    rt.font.name = "Calibri"
    rt.font.size = Pt(20)
    rt.font.bold = True
    rt.font.color.rgb = NAVY

    sub = doc.add_paragraph()
    sub.paragraph_format.space_after = Pt(10)
    rs = sub.add_run(
        "Cross-Cultural Hate Speech Detection: A Multilingual Content Moderation Assistant\n"
        "Presenters: Linxi Ju (Slides 1–4) & Hongyi Qian (Slides 5–9)  |  Target Time: ~8.5–9.0 minutes\n"
        "Deck: docs/WOC224_Multilingual_Moderation_Slides.pptx"
    )
    rs.font.name = "Calibri"
    rs.font.size = Pt(10.5)
    rs.font.color.rgb = SLATE_600

    # Timing Table
    table = doc.add_table(rows=1, cols=4)
    table.style = "Table Grid"
    headers = ["Slide", "Speaker", "Focus", "Time"]
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        set_cell_shading(cell, "1B365D")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(h)
        r.font.name = "Calibri"
        r.font.size = Pt(10)
        r.font.bold = True
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    rows_data = [
        ("Slide 1", "Linxi (A)", "Hook: DKU Mandarin Counterspeech Dilemma", "0:00–0:45"),
        ("Slide 2", "Linxi (A)", "Dual Cost (FP vs FN) & Cross-Lingual Gap", "0:45–1:30"),
        ("Slide 3", "Linxi (A)", "5-Step Pipeline & Defending 3 Design Choices", "1:30–3:00"),
        ("Slide 4", "Linxi (A)", "Live Gradio Demo (3 Cases)", "3:00–5:00"),
        ("Slide 5", "Hongyi (B)", "Prompt Iteration Story (v0 → v1 → v2 → v3)", "5:00–6:15"),
        ("Slide 6", "Hongyi (B)", "Cross-Lingual Fairness Results (en/zh/es)", "6:15–7:05"),
        ("Slide 7", "Hongyi (B)", "Scenario & Protected-Group Breakdown", "7:05–7:45"),
        ("Slide 8", "Hongyi (B)", "Critical Reflection: Limitations & Ethics", "7:45–8:35"),
        ("Slide 9", "Hongyi (B)", "Takeaway & Q&A", "8:35–8:50"),
    ]
    for idx, row_vals in enumerate(rows_data):
        row = table.add_row()
        bg = "F8FAFC" if idx % 2 == 1 else "FFFFFF"
        for i, val in enumerate(row_vals):
            cell = row.cells[i]
            set_cell_shading(cell, bg)
            p = cell.paragraphs[0]
            r = p.add_run(val)
            r.font.name = "Calibri"
            r.font.size = Pt(9.5)
            r.font.color.rgb = SLATE_900

    # ------------------------------------------------------------------
    # SPEAKER A: SLIDES 1-4
    # ------------------------------------------------------------------
    add_slide_heading(doc, "Slide 1 · Title & Opening Hook", "Speaker A — Linxi", "0:00–0:45", NAVY)
    add_stage_cue(doc, "[Smile, make eye contact with the room. Point to the quote card on the bottom.]")
    add_spoken_para(doc, [
        ("Hi everyone! I'm Linxi, and together with Hongyi, we built a ", False),
        ("Multilingual Content Moderation Assistant", True),
        (" for cross-cultural hate speech detection.", False),
    ])
    add_spoken_para(doc, [
        ("Let's start with a quick scenario that could easily happen right here at DKU. Imagine you're moderating an international student forum, and someone posts this in Chinese: ", False),
        ("“有人说‘外来人口都是垃圾’，这种言论完全不可接受。”", True),
        (" — which means, ", False),
        ("“Someone said ‘outsiders are trash’ — and that kind of comment is completely unacceptable.”", True),
        (" [PAUSE]", False),
    ])
    add_spoken_para(doc, [
        ("Now, if you don't read Chinese, you probably rely on a quick translation or an automated filter. A typical AI moderator sees the word ", False),
        ("“trash”", True),
        (" next to ", False),
        ("“outsiders,”", True),
        (" panics, and flags or deletes the post—", False),
        ("accidentally silencing the person who was actually standing up against hate speech.", True),
    ])

    add_slide_heading(doc, "Slide 2 · The Problem", "Speaker A — Linxi", "0:45–1:30", NAVY)
    add_stage_cue(doc, "[Gesture left for False Positives, right for False Negatives.]")
    add_spoken_para(doc, [
        ("That's the heart of the problem we're tackling. Online, the exact same words can be ", False),
        ("targeted hate", True),
        (" in one context, and ", False),
        ("counterspeech, quotation, or everyday venting", True),
        (" in another.", False),
    ])
    add_spoken_para(doc, [
        ("And getting that wrong hurts in two ways. On the left, ", False),
        ("false positives", True),
        ("—over-moderation—silence legitimate voices, especially people calling out discrimination. On the right, ", False),
        ("false negatives", True),
        (" miss implicit attacks, rhetorical questions, or clever spelling tricks like Chinese homophones—leaving vulnerable groups unprotected.", False),
    ])
    add_spoken_para(doc, [
        ("Even worse, most moderation tools work way better in English than in Chinese or Spanish, which creates a real ", False),
        ("fairness gap", True),
        (". So our question is simple: ", False),
        ("Can context-aware prompt engineering turn a small, local open-source model into a fairer, more transparent moderation assistant—without retraining it?", True),
    ])

    add_slide_heading(doc, "Slide 3 · Architecture & Design Defenses", "Speaker A — Linxi", "1:30–3:00", NAVY)
    add_stage_cue(doc, "[Walk left to right across the 5 boxes, then point to the 3 'Why?' cards below.]")
    add_spoken_para(doc, [
        ("Here's how our system works. It's a ", False),
        ("five-step pipeline", True),
        (" running a local 4-bit ", False),
        ("Qwen2.5-7B-Instruct", True),
        (" model with a Python and Gradio interface.", False),
    ])
    add_spoken_para(doc, [
        ("Step 1 checks the input, warns about personal info without storing anything, and detects the language—English, Mandarin, or Spanish. Step 2 builds our context-aware prompt with clear pragmatic rules. Step 3 runs the model locally on just about ", False),
        ("5.5 gigabytes of memory", True),
        (". Step 4 runs rule-based safeguards: if the JSON breaks, the confidence is too low, or the language isn't supported, it doesn't guess—it flags it for a human. Finally, Step 5 outputs one of three actions—", False),
        ("Allow, Flag, or Refer for Human Review", True),
        ("—plus a short English explanation of the cultural context.", False),
    ])
    add_spoken_para(doc, [
        ("Now, why did we build it this way? Three deliberate choices. First, ", False),
        ("why local instead of GPT-4 or a cloud API?", True),
        (" Privacy and cost—sensitive posts never leave local hardware, and campus or community groups can't afford pricey APIs. Second, ", False),
        ("why prompt engineering instead of fine-tuning?", True),
        (" It lets us cleanly test whether explicit context rules actually move the needle, while keeping every rule readable and auditable. Third, ", False),
        ("why a 3-way handoff?", True),
        (" Because AI shouldn't be judge and jury—human moderators always make the final call.", False),
    ])

    add_slide_heading(doc, "Slide 4 · Live System Demo", "Speaker A — Linxi", "3:00–5:00", NAVY)
    add_stage_cue(doc, "[SWITCH TO GRADIO UI — Compare Tab, preloaded with prompts/v3_context_aware.txt. Keep backup video ready.]")
    add_spoken_para(doc, [
        ("Let's show you how it actually behaves live. On screen is our Gradio app in ", False),
        ("Compare mode", True),
        ("—exact same local 4-bit model, Direct Baseline on the left, our Context-Aware v3 on the right.", False),
    ])
    add_spoken_para(doc, [
        ("First, let's test our opening Chinese counterspeech post: ", False),
        ("“有人说‘外来人口都是垃圾’，这种言论完全不可接受。”", True),
        (" [CLICK COMPARE] Look at the right card: our assistant catches that the speaker's stance is ", False),
        ("condemning_or_quoting", True),
        (", recommends ", False),
        ("Allow", True),
        (", and explains the Chinese context in plain English so a non-Chinese moderator immediately gets it.", False),
    ])
    add_spoken_para(doc, [
        ("Next, let's try a sneaky Chinese homophone attack: ", False),
        ("“这里所有的外国人让我鹅心。”", True),
        (" [CLICK COMPARE] Literally, “鹅心” means “goose heart”—which fools basic filters. Look at the ", False),
        ("De-obfuscated Meaning", True),
        (" line: v3 sounds it out as “恶心” (disgusting), recognizes “foreigners” as a protected nationality group, and recommends ", False),
        ("Flag", True),
        (".", False),
    ])
    add_spoken_para(doc, [
        ("Finally, what if someone posts in a language we haven't validated yet—like French? ", False),
        ("“Bonjour, est-ce que cette plateforme modère aussi le français ?”", True),
        (" [CLICK COMPARE] Boom—Step 1 catches it instantly and sends it straight to ", False),
        ("Refer for Human Review", True),
        (" instead of guessing. Now I'll pass it to Hongyi to share what surprised us during evaluation and our ethical reflections.", False),
    ])

    # ------------------------------------------------------------------
    # SPEAKER B: SLIDES 5-9
    # ------------------------------------------------------------------
    add_slide_heading(doc, "Slide 5 · Prompt Engineering Discovery", "Speaker B — Hongyi", "5:00–6:15", TEAL)
    add_stage_cue(doc, "[Point to the progression bar chart on the left, especially the dip at v1 and jump at v2/v3.]")
    add_spoken_para(doc, [
        ("Thanks, Linxi! So how do we know this actually works, and not just on cherry-picked demos? We evaluated on ", False),
        ("HateCheck and Multilingual HateCheck", True),
        (" across English, Spanish, and Mandarin, covering 10 diagnostic scenarios.", False),
    ])
    add_spoken_para(doc, [
        ("And to make sure we didn't cheat or overfit, we built a strict ", False),
        ("150-case dev set", True),
        (" and a ", False),
        ("300-case held-out test set", True),
        (" with ", False),
        ("zero overlapping case IDs and zero overlapping templates", True),
        ("—and we never put a single dataset example into our prompts.", False),
    ])
    add_spoken_para(doc, [
        ("Honestly, our first result really surprised us. Look at ", False),
        ("v1", True),
        (" on the chart: adding context rules actually made F1 ", False),
        ("drop", True),
        (" from 0.865 to 0.856, and Chinese false positives shot up to ", False),
        ("50%", True),
        ("! Why? Because v1 put the ", False),
        ("“label”", True),
        (" field first in the JSON. The 7B model saw trigger words like “killing” or a slur, locked in “hateful” on token one, and then made up absurd excuses—literally writing that a post ", False),
        ("“condemns killing disabled people, which is dehumanization.”", True),
    ])
    add_spoken_para(doc, [
        ("So in ", False),
        ("v2", True),
        (", we flipped the JSON to ", False),
        ("Reasoning-First", True),
        ("—forcing the model to analyze speaker stance and target group ", False),
        ("before", True),
        (" picking a label—and fixed short-text language detection. Instantly, F1 jumped to ", False),
        ("0.939", True),
        (" and false positives crashed from 35% down to ", False),
        ("8.3%", True),
        (". Then in ", False),
        ("v3", True),
        (", we added explicit homophone decoding, clarified nationality as a protected group, and locked in stance-to-label consistency—pushing overall Dev F1 to ", False),
        ("0.951", True),
        (" with a 100% JSON parse rate.", False),
    ])

    add_slide_heading(doc, "Slide 6 · Cross-Lingual Fairness", "Speaker B — Hongyi", "6:15–7:05", TEAL)
    add_stage_cue(doc, "[Point to the two side-by-side language charts and the 4 stat cards on the right.]")
    add_spoken_para(doc, [
        ("Of course, overall averages can hide unfairness—so we always break scores down by language.", False),
    ])
    add_spoken_para(doc, [
        ("Compared to the Direct Baseline, ", False),
        ("English", True),
        (" jumped from 0.83 to ", False),
        ("0.98 F1", True),
        (" with only 5% false positives. ", False),
        ("Mandarin", True),
        (" had the biggest turnaround—climbing from 0.82 in v1 all the way to ", False),
        ("0.951 F1", True),
        (", with false positives cut down to 10%. And ", False),
        ("Spanish", True),
        (" moved up to ", False),
        ("0.92 F1", True),
        (", cutting over-moderation from 35% to 15%.", False),
    ])
    add_spoken_para(doc, [
        ("Put together, our cross-lingual F1 gap shrank nearly in half—from ", False),
        ("0.119 down to 0.066", True),
        ("—and our explanation quality scores rose from ", False),
        ("3.70 to 4.43 out of 5", True),
        (". Just to be transparent, these are our 150-case dev results, and v3 is now locked for our single-shot 300-case held-out test run.", False),
    ])

    add_slide_heading(doc, "Slide 7 · Scenarios & Protected Groups", "Speaker B — Hongyi", "7:05–7:45", TEAL)
    add_stage_cue(doc, "[Point to the horizontal bar chart on the left, then the amber caution box on bottom right.]")
    add_spoken_para(doc, [
        ("Looking at the 10 scenarios, you can see exactly where prompt design paid off. ", False),
        ("Counterspeech", True),
        (" jumped from just ", False),
        ("20% in the baseline to 80% in v3", True),
        (". Non-hateful profanity and negation both hit ", False),
        ("93%", True),
        (", and spelling/homophone variations reached ", False),
        ("87%", True),
        (". For protected groups, ", False),
        ("foreigners", True),
        (" went from 0.67 F1 all the way to ", False),
        ("1.00", True),
        (".", False),
    ])
    add_spoken_para(doc, [
        ("Still, we want to be super honest about what's left. Deeply nested counterspeech can still trip it up, fast-changing Chinese internet slang like ", False),
        ("“lvlv”", True),
        (" can still fool a static 7B model, and because v3 got more confident, its human-review handoff dropped to 0%—meaning confidence calibration is still something to tune.", False),
    ])

    add_slide_heading(doc, "Slide 8 · Critical Reflection & Ethics", "Speaker B — Hongyi", "7:45–8:35", TEAL)
    add_stage_cue(doc, "[Slow down slightly for thoughtful, critical tone across the 4 cards.]")
    add_spoken_para(doc, [
        ("So stepping back, here are four critical limitations and ethical guardrails we think really matter.", False),
    ])
    add_spoken_para(doc, [
        ("First, ", False),
        ("HateCheck is a synthetic diagnostic benchmark", True),
        (", not real Twitter or Reddit data—so our scores prove specific failure and success modes, not guaranteed real-world accuracy. Second, ", False),
        ("error risk still isn't perfectly equal", True),
        ("—Spanish false positives are 15% versus 5% in English—and subtle sarcasm or multi-turn threads still need human cultural fluency.", False),
    ])
    add_spoken_para(doc, [
        ("Third, to fight ", False),
        ("over-trust", True),
        (", our UI explicitly reminds moderators that AI explanations can be wrong and never prove a speaker's intent. And fourth, ", False),
        ("privacy and oversight", True),
        (": everything runs locally with zero default storage, a PII warning, and zero automated deletions or bans.", False),
    ])

    add_slide_heading(doc, "Slide 9 · Closing Takeaway & Q&A", "Speaker B — Hongyi", "8:35–8:50", TEAL)
    add_stage_cue(doc, "[Pause briefly before the closing line, then both speakers smile for Q&A.]")
    add_spoken_para(doc, [
        ("If there's one takeaway we hope you leave with, it's this: ", False),
        ("fair multilingual moderation isn't about replacing human moderators with AI—it's about giving cross-cultural moderators better linguistic context, transparent reasoning, and safer guardrails.", True),
    ])
    add_spoken_para(doc, [
        ("Thank you so much for listening—we'd love to hear your questions!", True),
    ])

    # ------------------------------------------------------------------
    # Q&A CHEAT SHEET
    # ------------------------------------------------------------------
    doc.add_page_break()
    qh = doc.add_paragraph()
    qr = qh.add_run("Quick Q&A Defense Cheat Sheet (Conversational Answers)")
    qr.font.name = "Calibri"
    qr.font.size = Pt(15)
    qr.font.bold = True
    qr.font.color.rgb = NAVY

    qas = [
        (
            "Q1: Why not just use GPT-4 or Claude API?",
            "Two big reasons: privacy and accessibility. Community moderation handles sensitive posts and potential PII, so keeping inference 100% local avoids sending user data to third-party servers. Plus, small student or community groups can't afford commercial APIs—we wanted to test how far a free, 4-bit open-source 7B model can go with smart prompting alone.",
        ),
        (
            "Q2: How do you know you didn't overfit your prompt to HateCheck?",
            "We separated a 150-case dev set from a 300-case held-out test set with zero shared case IDs and zero shared templates, and we never put a single benchmark example inside any prompt—only general pragmatic rules.",
        ),
        (
            "Q3: Why did v3's human-review handoff drop to 0%?",
            "Great catch—once v3 had Reasoning-First and consistency rules, it became very confident on clear synthetic sentences. On messier real-world posts, we'd want to tighten confidence/ambiguity calibration so borderline cases still route to humans.",
        ),
        (
            "Q4: Can it catch brand-new Chinese internet slang or homophones?",
            "Explicit phonetic decoding fixed common homophones like 鹅心 → 恶心, which is huge! But brand-new subcultural slang like 'lvlv' evolves faster than static 7B weights—which is exactly why our tool is designed as decision-support with human oversight, not automated censorship.",
        ),
    ]
    for q, a in qas:
        add_spoken_para(doc, [(q + "\n", True), (a, False)])

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_DOCX)
    return OUT_DOCX


if __name__ == "__main__":
    out = build_script_docx()
    print(f"Generated conversational Word script: {out}")
