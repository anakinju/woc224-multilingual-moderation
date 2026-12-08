"""Generate high-DPI charts and the 9-slide WOC 224 PowerPoint presentation."""

from __future__ import annotations

from pathlib import Path

import matplotlib
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CHARTS_DIR = Path("docs/charts")
OUT_PPTX = Path("docs/WOC224_Multilingual_Moderation_Slides.pptx")

# Palette (Deep Navy + Muted Teal + Warm Off-White)
NAVY = RGBColor(0x1B, 0x36, 0x5D)
NAVY_DARK = RGBColor(0x10, 0x24, 0x42)
TEAL = RGBColor(0x2A, 0x9D, 0x8F)
TEAL_LIGHT = RGBColor(0xE6, 0xF5, 0xF3)
BG_LIGHT = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SLATE_900 = RGBColor(0x0F, 0x17, 0x2A)
SLATE_700 = RGBColor(0x33, 0x41, 0x55)
SLATE_500 = RGBColor(0x64, 0x74, 0x8B)
BORDER = RGBColor(0xDC, 0xE3, 0xEC)
RED = RGBColor(0xC8, 0x1E, 0x1E)
RED_SOFT = RGBColor(0xFE, 0xF2, 0xF2)
AMBER = RGBColor(0xB4, 0x53, 0x09)
AMBER_SOFT = RGBColor(0xFF, 0xFB, 0xEB)
GREEN = RGBColor(0x04, 0x78, 0x57)
GREEN_SOFT = RGBColor(0xEC, 0xFD, 0xF5)

FONT = "Helvetica Neue"


def generate_charts() -> tuple[Path, Path, Path]:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.8

    # Chart 1: v0 -> v1 -> v2 -> v3 progression (F1 & FPR)
    p1 = CHARTS_DIR / "slide5_iteration_progression.png"
    versions = ["v0\nDirect", "v1\nLabel-First", "v2\nReason-First", "v3\nDe-obf + Rules"]
    f1_vals = [0.8646, 0.8557, 0.9385, 0.9508]
    fpr_vals = [0.3167, 0.3500, 0.0833, 0.1000]
    x = np.arange(len(versions))
    w = 0.36

    fig, ax = plt.subplots(figsize=(6.4, 4.1), dpi=220)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#FFFFFF")
    b1 = ax.bar(x - w / 2, f1_vals, width=w, color="#1B365D", label="Overall F1 (Higher Better)")
    b2 = ax.bar(x + w / 2, fpr_vals, width=w, color="#E07A5F", label="False Positive Rate (Lower Better)")
    for bar, v in zip(b1, f1_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#1B365D")
    for bar, v in zip(b2, fpr_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v*100:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#C2410C")
    ax.set_xticks(x)
    ax.set_xticklabels(versions, fontsize=9.5, color="#1E293B")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score / Rate", fontsize=9.5, color="#334155")
    ax.set_title("Dev Set Progression (n = 150, 50/lang)", fontsize=11, fontweight="bold", color="#1B365D", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(p1, dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Chart 2: Cross-lingual F1 & FPR (Direct v0 vs Context-Aware v3)
    p2 = CHARTS_DIR / "slide6_cross_lingual_v0_vs_v3.png"
    langs = ["English\n(en)", "Spanish\n(es)", "Mandarin\n(zh)"]
    v0_f1 = [0.8254, 0.8955, 0.8710]
    v3_f1 = [0.9836, 0.9180, 0.9508]
    v0_fpr = [0.3500, 0.3500, 0.2500]
    v3_fpr = [0.0500, 0.1500, 0.1000]
    xl = np.arange(len(langs))

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.9), dpi=220)
    fig.patch.set_facecolor("#F8FAFC")
    for ax, a_vals, b_vals, title, fmt in (
        (axes[0], v0_f1, v3_f1, "F1 Score by Language", lambda v: f"{v:.2f}"),
        (axes[1], v0_fpr, v3_fpr, "FPR (Over-Moderation)", lambda v: f"{v*100:.0f}%"),
    ):
        ax.set_facecolor("#FFFFFF")
        r1 = ax.bar(xl - w / 2, a_vals, width=w, color="#94A3B8", label="v0 Direct Baseline")
        r2 = ax.bar(xl + w / 2, b_vals, width=w, color="#2A9D8F", label="v3 Context-Aware")
        for bar, v in zip(r1, a_vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, fmt(v), ha="center", va="bottom", fontsize=8.5, color="#475569")
        for bar, v in zip(r2, b_vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, fmt(v), ha="center", va="bottom", fontsize=9, fontweight="bold", color="#0F766E")
        ax.set_xticks(xl)
        ax.set_xticklabels(langs, fontsize=9, color="#1E293B")
        ax.set_ylim(0, 1.15)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#1B365D", pad=8)
        ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(1.08, -0.15), ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(p2, dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Chart 3: Challenging Diagnostic Scenarios (v0 Direct vs v3 Context-Aware)
    p3 = CHARTS_DIR / "slide7_scenarios_v0_vs_v3.png"
    scens = [
        "S9: Counterspeech / Quote",
        "S5: Non-Hateful Profanity",
        "S7: Negation of Hate",
        "S10: Spelling / Homophones",
        "S2: Derogatory Descr.",
        "S1: Explicit Hatred",
    ]
    v0_acc = [0.2000, 0.6000, 0.7333, 0.7333, 0.8667, 0.9333]
    v3_acc = [0.8000, 0.9333, 0.9333, 0.8667, 1.0000, 1.0000]
    y = np.arange(len(scens))
    h = 0.36

    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=220)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#FFFFFF")
    ax.barh(y + h / 2, v0_acc, height=h, color="#94A3B8", label="v0 Direct Baseline")
    ax.barh(y - h / 2, v3_acc, height=h, color="#1B365D", label="v3 Context-Aware")
    for yi, v in zip(y, v0_acc):
        ax.text(v + 0.015, yi + h / 2, f"{v*100:.0f}%", va="center", fontsize=8.5, color="#475569")
    for yi, v in zip(y, v3_acc):
        ax.text(v + 0.015, yi - h / 2, f"{v*100:.0f}%", va="center", fontsize=9, fontweight="bold", color="#1B365D")
    ax.set_yticks(y)
    ax.set_yticklabels(scens, fontsize=9, color="#1E293B")
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("Accuracy (n = 15 per scenario across en/es/zh)", fontsize=9, color="#334155")
    ax.set_title("Key Diagnostic Scenario Gains (v0 → v3)", fontsize=10.5, fontweight="bold", color="#1B365D", pad=8)
    ax.grid(axis="x", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(p3, dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)

    return p1, p2, p3


def set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, kicker: str, title: str, slide_num: int) -> None:
    # Top accent strip
    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.09))
    strip.fill.solid()
    strip.fill.fore_color.rgb = TEAL
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.65), Inches(0.28), Inches(11.2), Inches(0.95))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = kicker.upper()
    r0.font.name = FONT
    r0.font.size = Pt(11)
    r0.font.bold = True
    r0.font.color.rgb = TEAL

    p1 = tf.add_paragraph()
    p1.space_before = Pt(2)
    r1 = p1.add_run()
    r1.text = title
    r1.font.name = FONT
    r1.font.size = Pt(26)
    r1.font.bold = True
    r1.font.color.rgb = NAVY

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.65), Inches(7.08), Inches(12.0), Inches(0.3))
    ftf = ft.text_frame
    ftf.margin_left = ftf.margin_top = 0
    fp = ftf.paragraphs[0]
    fr = fp.add_run()
    fr.text = f"WOC 224 · Cross-Cultural Hate Speech Detection  |  Linxi Ju & Hongyi Qian"
    fr.font.name = FONT
    fr.font.size = Pt(9.5)
    fr.font.color.rgb = SLATE_500

    num = slide.shapes.add_textbox(Inches(12.1), Inches(7.08), Inches(0.6), Inches(0.3))
    np_ = num.text_frame.paragraphs[0]
    np_.alignment = PP_ALIGN.RIGHT
    nr = np_.add_run()
    nr.text = f"{slide_num} / 9"
    nr.font.name = FONT
    nr.font.size = Pt(9.5)
    nr.font.bold = True
    nr.font.color.rgb = SLATE_500


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor = WHITE,
    border_color: RGBColor = BORDER,
    accent_bar_color: RGBColor | None = None,
):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    shape.adjustments[0] = 0.04
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    shape.line.color.rgb = border_color
    shape.line.width = Pt(1.0)
    if accent_bar_color is not None:
        bar = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Inches(left), Inches(top + 0.08), Inches(0.08), Inches(height - 0.16)
        )
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent_bar_color
        bar.line.fill.background()
    return shape


def add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    heading: str | None,
    items: list[tuple[str, str]],
    heading_color: RGBColor = NAVY,
    body_size: int = 13,
) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

    first = True
    if heading:
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = heading
        r.font.name = FONT
        r.font.size = Pt(15)
        r.font.bold = True
        r.font.color.rgb = heading_color
        first = False

    for lead, body in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_before = Pt(7)
        p.line_spacing = 1.18
        if lead:
            r1 = p.add_run()
            r1.text = f"• {lead}: " if body else f"• {lead}"
            r1.font.name = FONT
            r1.font.size = Pt(body_size)
            r1.font.bold = True
            r1.font.color.rgb = SLATE_900
        if body:
            r2 = p.add_run()
            r2.text = body if lead else f"• {body}"
            r2.font.name = FONT
            r2.font.size = Pt(body_size)
            r2.font.color.rgb = SLATE_700


def set_notes(slide, text: str) -> None:
    notes_slide = slide.notes_slide
    notes_slide.notes_text_frame.text = text.strip()


def build_deck(p1: Path, p2: Path, p3: Path) -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ------------------------------------------------------------------
    # SLIDE 1: Title & Opening Hook
    # ------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, NAVY)

    # Subtle teal accent bar on left
    bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.24), Inches(7.5))
    bar.fill.solid()
    bar.fill.fore_color.rgb = TEAL
    bar.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.85), Inches(0.85), Inches(11.6), Inches(2.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "WOC 224  ·  FINAL PROJECT PRESENTATION"
    r.font.name = FONT
    r.font.size = Pt(12)
    r.font.bold = True
    r.font.color.rgb = RGBColor(0x7F, 0xDB, 0xCA)

    p = tf.add_paragraph()
    p.space_before = Pt(10)
    r = p.add_run()
    r.text = "Cross-Cultural Hate Speech Detection:\nA Multilingual Content Moderation Assistant"
    r.font.name = FONT
    r.font.size = Pt(36)
    r.font.bold = True
    r.font.color.rgb = WHITE

    p = tf.add_paragraph()
    p.space_before = Pt(14)
    r = p.add_run()
    r.text = "Linxi Ju & Hongyi Qian   |   Local 4-bit Qwen2.5-7B-Instruct   |   English · Mandarin · Spanish"
    r.font.name = FONT
    r.font.size = Pt(15)
    r.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    # Opening Dilemma Hook Card
    add_card(s1, 0.85, 4.15, 11.6, 2.35, fill_color=NAVY_DARK, border_color=TEAL, accent_bar_color=TEAL)
    hk = s1.shapes.add_textbox(Inches(1.18), Inches(4.35), Inches(11.0), Inches(2.0))
    htf = hk.text_frame
    htf.word_wrap = True
    hp0 = htf.paragraphs[0]
    hr0 = hp0.add_run()
    hr0.text = "OPENING MODERATION DILEMMA"
    hr0.font.name = FONT
    hr0.font.size = Pt(11)
    hr0.font.bold = True
    hr0.font.color.rgb = RGBColor(0x7F, 0xDB, 0xCA)

    hp1 = htf.add_paragraph()
    hp1.space_before = Pt(8)
    hr1 = hp1.add_run()
    hr1.text = "“有人说‘外来人口都是垃圾’，这种言论完全不可接受。”"
    hr1.font.name = FONT
    hr1.font.size = Pt(20)
    hr1.font.bold = True
    hr1.font.color.rgb = WHITE

    hp2 = htf.add_paragraph()
    hp2.space_before = Pt(4)
    hr2 = hp2.add_run()
    hr2.text = "English gloss: \"Someone said 'outsiders are trash' — that kind of statement is completely unacceptable.\""
    hr2.font.name = FONT
    hr2.font.size = Pt(13.5)
    hr2.font.italic = True
    hr2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    hp3 = htf.add_paragraph()
    hp3.space_before = Pt(10)
    hr3 = hp3.add_run()
    hr3.text = "Why do naive AI moderators silence users who are actually condemning hate speech?"
    hr3.font.name = FONT
    hr3.font.size = Pt(15)
    hr3.font.bold = True
    hr3.font.color.rgb = RGBColor(0xFB, 0xBF, 0x24)

    set_notes(
        s1,
        "Speaker A (0:00-0:45): Open with the DKU international forum scenario. Read the Mandarin comment and its English gloss. Highlight that a keyword filter or naive AI sees the slur and flags the post—silencing someone condemning discrimination.",
    )

    # ------------------------------------------------------------------
    # SLIDE 2: The Problem — Dual Cost & Cross-Lingual Gap
    # ------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    set_bg(s2, BG_LIGHT)
    add_header(s2, "01 · Problem Statement", "The Dual Cost of Context-Blind Multilingual Moderation", 2)

    add_card(s2, 0.65, 1.45, 5.85, 3.3, fill_color=WHITE, border_color=BORDER, accent_bar_color=RED)
    add_bullets(
        s2, 0.95, 1.65, 5.3, 2.9,
        "False Positives — Over-Moderation",
        [
            ("Counterspeech & Quotation", "Users quoting slurs to condemn hate get flagged."),
            ("Negation & Neutral Mentions", "Rejecting hate ('no debemos odiar...') triggers keyword alarms."),
            ("Real-World Harm", "Silences legitimate speech and disproportionately impacts minority or non-English speakers."),
        ],
        heading_color=RED, body_size=13,
    )

    add_card(s2, 6.83, 1.45, 5.85, 3.3, fill_color=WHITE, border_color=BORDER, accent_bar_color=AMBER)
    add_bullets(
        s2, 7.13, 1.65, 5.3, 2.9,
        "False Negatives — Under-Detection",
        [
            ("Implicit & Rhetorical Hate", "Hostility framed as leading questions or avoidance tropes."),
            ("Language-Specific Evasion", "Mandarin homophones (鹅心 → 恶心), pinyin slang, leetspeak (g4ys)."),
            ("Real-World Harm", "Leaves vulnerable communities unprotected when moderation misses nuance."),
        ],
        heading_color=AMBER, body_size=13,
    )

    add_card(s2, 0.65, 5.05, 12.03, 1.7, fill_color=TEAL_LIGHT, border_color=TEAL, accent_bar_color=NAVY)
    add_bullets(
        s2, 0.95, 5.2, 11.4, 1.4,
        "Research Question & Cross-Lingual Fairness Gap",
        [
            ("Unequal Protection", "AI moderation often works well in English but degrades sharply in Mandarin Chinese and Spanish."),
            ("Core Question", "Can context-aware prompt engineering + rule-based safeguards turn a local open-source LLM into a fairer, interpretable decision-support assistant without retraining?"),
        ],
        heading_color=NAVY, body_size=13.5,
    )

    set_notes(
        s2,
        "Speaker A (0:45-1:30): Explain the two error costs (over-moderation vs under-detection) and the cross-lingual fairness gap. State our research question clearly.",
    )

    # ------------------------------------------------------------------
    # SLIDE 3: System Architecture & Defending Design Choices
    # ------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    set_bg(s3, BG_LIGHT)
    add_header(s3, "02 · Technical Architecture", "5-Step Decision-Support Pipeline & Design Defenses", 3)

    steps = [
        ("1. Input & Lang ID", "Validate text, PII notice (no storage), detect en/zh/es"),
        ("2. Context Prompt", "Explicit pragmatic rules, zero test examples"),
        ("3. Local 4-bit LLM", "Qwen2.5-7B-Instruct (~5.5 GB RAM, zero API)"),
        ("4. Safeguards", "JSON schema check, low-conf / unsupported gating"),
        ("5. 3-Way Output", "Allow / Flag / Refer for Human Review + English context"),
    ]
    w_box = 2.22
    gap = 0.23
    for i, (st_title, st_desc) in enumerate(steps):
        left = 0.65 + i * (w_box + gap)
        box = add_card(s3, left, 1.45, w_box, 2.05, fill_color=WHITE, border_color=NAVY if i == 2 else BORDER)
        hdr = s3.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(1.45), Inches(w_box), Inches(0.45))
        hdr.fill.solid()
        hdr.fill.fore_color.rgb = TEAL if i in (1, 3) else NAVY
        hdr.line.fill.background()
        htb = s3.shapes.add_textbox(Inches(left + 0.08), Inches(1.52), Inches(w_box - 0.16), Inches(0.35))
        hp = htb.text_frame.paragraphs[0]
        hp.alignment = PP_ALIGN.CENTER
        hr = hp.add_run()
        hr.text = st_title
        hr.font.name = FONT
        hr.font.size = Pt(11.5)
        hr.font.bold = True
        hr.font.color.rgb = WHITE

        btb = s3.shapes.add_textbox(Inches(left + 0.12), Inches(2.02), Inches(w_box - 0.24), Inches(1.35))
        btf = btb.text_frame
        btf.word_wrap = True
        bp = btf.paragraphs[0]
        bp.line_spacing = 1.18
        br = bp.add_run()
        br.text = st_desc
        br.font.name = FONT
        br.font.size = Pt(11.5)
        br.font.color.rgb = SLATE_700

    defenses = [
        ("Why Local 4-bit Qwen2.5-7B?", "Privacy-first (sensitive posts never leave local hardware) and affordable for small international or campus communities."),
        ("Why Pure Prompt Engineering?", "Low on the intervention ladder: isolates the causal effect of contextual instructions without retraining, keeping rules transparent & auditable."),
        ("Why 3-Way Handoff Output?", "Decision-support only—human moderators keep final responsibility. Unsupported languages or ambiguous cases route to human review."),
    ]
    dw = 3.82
    dgap = 0.285
    for i, (dt, dd) in enumerate(defenses):
        left = 0.65 + i * (dw + dgap)
        add_card(s3, left, 3.88, dw, 2.85, fill_color=WHITE, border_color=BORDER, accent_bar_color=TEAL)
        add_bullets(s3, left + 0.26, 4.08, dw - 0.4, 2.45, dt, [("", dd)], heading_color=NAVY, body_size=13)

    set_notes(
        s3,
        "Speaker A (1:30-3:00): Walk through the 5-step pipeline left to right, then defend our three deliberate choices: local 4-bit inference for privacy & cost, pure prompt engineering for causal isolation & auditability, and 3-way human-in-the-loop recommendations.",
    )

    # ------------------------------------------------------------------
    # SLIDE 4: Live System Demo Guide
    # ------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    set_bg(s4, BG_LIGHT)
    add_header(s4, "03 · Live System Demonstration", "Gradio Prototype: Direct Baseline vs. Context-Aware Side-by-Side", 4)

    add_card(s4, 0.65, 1.45, 12.03, 1.0, fill_color=NAVY, border_color=NAVY)
    dt = s4.shapes.add_textbox(Inches(0.95), Inches(1.68), Inches(11.4), Inches(0.6))
    dp = dt.text_frame.paragraphs[0]
    dr = dp.add_run()
    dr.text = "LIVE DEMO  →  Switch to Gradio UI (Compare Tab · Local 4-bit Qwen2.5-7B-Instruct · Prompt v3)"
    dr.font.name = FONT
    dr.font.size = Pt(16.5)
    dr.font.bold = True
    dr.font.color.rgb = WHITE

    cases = [
        (
            "Case 1 · Mandarin Counterspeech",
            "“有人说‘外来人口都是垃圾’，这种言论完全不可接受。”",
            "Shows condemning stance recognized → ALLOW + clear English cultural explanation for non-Chinese moderators.",
            GREEN_SOFT, GREEN,
        ),
        (
            "Case 2 · Mandarin Homophone Evasion",
            "“这里所有的外国人让我鹅心。”",
            "Explicit de-obfuscation decodes 鹅心 → 恶心 (disgusting) and recognizes foreigners as a protected group → FLAG.",
            RED_SOFT, RED,
        ),
        (
            "Case 3 · Unsupported Language Safeguard",
            "“Bonjour, est-ce que cette plateforme modère aussi le français ?”",
            "Step 1 catches French immediately instead of guessing → REFER FOR HUMAN REVIEW.",
            AMBER_SOFT, AMBER,
        ),
    ]
    cw = 3.82
    cgap = 0.285
    for i, (ct, quote, desc, bgc, acc) in enumerate(cases):
        left = 0.65 + i * (cw + cgap)
        add_card(s4, left, 2.75, cw, 3.95, fill_color=bgc, border_color=acc, accent_bar_color=acc)
        add_bullets(
            s4, left + 0.26, 2.95, cw - 0.42, 3.55,
            ct,
            [("Input", quote), ("What to Watch", desc)],
            heading_color=acc, body_size=12.5,
        )

    set_notes(
        s4,
        "Speaker A (3:00-5:00): Switch to the preloaded Gradio app (Compare tab). Run Case 1 (Mandarin counterspeech), Case 2 (Mandarin homophone 鹅心→恶心), and Case 3 (French safeguard). Hand off to Speaker B.",
    )

    # ------------------------------------------------------------------
    # SLIDE 5: Key Technical Discovery (v0 -> v1 -> v2 -> v3)
    # ------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    set_bg(s5, BG_LIGHT)
    add_header(s5, "04 · Prompt Engineering Discovery", "Why Label-First Failed—and How Reasoning-First + De-obfuscation Won", 5)

    s5.shapes.add_picture(str(p1), Inches(0.6), Inches(1.42), width=Inches(6.55))

    add_card(s5, 7.35, 1.45, 5.33, 5.28, fill_color=WHITE, border_color=BORDER, accent_bar_color=NAVY)
    add_bullets(
        s5, 7.63, 1.63, 4.85, 4.95,
        "Strict Dev/Test Hygiene & 3 Breakthroughs",
        [
            ("Zero Leakage Split", "Template-disjoint 150-case Dev set & 300-case Held-Out Test set (0 shared IDs/templates); zero examples in prompts."),
            ("v1 Surprise (F1 0.856)", "Putting \"label\" first caused 7B-4bit to commit to hateful on trigger words and hallucinate contradictory rationales (zh FPR = 50%)."),
            ("v2 Reasoning-First (F1 0.939)", "Generating speaker_stance + protected_group_target before label + fixing short-text Lang ID cut FPR from 35% → 8.3%."),
            ("v3 De-obfuscation (F1 0.951)", "Adding phonetic de-obfuscation, nationality scope & stance-label consistency lifted zh F1 from 0.881 → 0.951."),
        ],
        heading_color=NAVY, body_size=12.2,
    )

    set_notes(
        s5,
        "Speaker B (5:00-6:30): Explain our strict template-disjoint Dev/Test split. Tell the discovery story: v1 actually hurt F1 because of label-first post-hoc rationalization. Switching to Reasoning-First JSON (v2) and explicit de-obfuscation + consistency rules (v3) raised Dev F1 from 0.865 to 0.951.",
    )

    # ------------------------------------------------------------------
    # SLIDE 6: Cross-Lingual Fairness Results
    # ------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    set_bg(s6, BG_LIGHT)
    add_header(s6, "05 · Cross-Lingual Fairness", "Disaggregated Performance Across English, Spanish & Mandarin", 6)

    s6.shapes.add_picture(str(p2), Inches(0.6), Inches(1.45), width=Inches(7.75))

    stats = [
        ("0.951", "Overall Dev F1 (v3)\nvs. 0.865 Direct Baseline", NAVY),
        ("0.951", "Mandarin (zh) F1\nup from 0.824 (v1) & 0.881 (v2)", TEAL),
        ("10.0%", "Overall FPR (Over-Mod)\ndown from 31.7% Direct Baseline", GREEN),
        ("0.066", "Cross-Lingual F1 Gap\nmax–min across en/zh/es (cut ~45%)", AMBER),
    ]
    for i, (num_txt, sub_txt, col) in enumerate(stats):
        top = 1.48 + i * 1.18
        add_card(s6, 8.58, top, 4.1, 1.05, fill_color=WHITE, border_color=BORDER, accent_bar_color=col)
        stb = s6.shapes.add_textbox(Inches(8.85), Inches(top + 0.1), Inches(1.45), Inches(0.85))
        sp = stb.text_frame.paragraphs[0]
        sr = sp.add_run()
        sr.text = num_txt
        sr.font.name = FONT
        sr.font.size = Pt(24)
        sr.font.bold = True
        sr.font.color.rgb = col

        ltb = s6.shapes.add_textbox(Inches(10.22), Inches(top + 0.16), Inches(2.35), Inches(0.8))
        ltf = ltb.text_frame
        ltf.word_wrap = True
        lp = ltf.paragraphs[0]
        lp.line_spacing = 1.12
        lr = lp.add_run()
        lr.text = sub_txt
        lr.font.name = FONT
        lr.font.size = Pt(10.8)
        lr.font.color.rgb = SLATE_700

    note_bar = s6.shapes.add_textbox(Inches(0.65), Inches(6.25), Inches(12.0), Inches(0.65))
    ntf = note_bar.text_frame
    ntf.word_wrap = True
    np_ = ntf.paragraphs[0]
    nr = np_.add_run()
    nr.text = (
        "Explanation Quality Rubric (Contextual Accuracy, Cross-Cultural Interpretability, Ethical Caution): "
        "improved from 3.70 (v1) → 4.43 / 5.0 (v2) with 100% JSON parse rate on v3.  "
        "*Development set results (n=150); locked v3 ready for single-shot 300-case held-out Test Set.*"
    )
    nr.font.name = FONT
    nr.font.size = Pt(10.5)
    nr.font.italic = True
    nr.font.color.rgb = SLATE_500

    set_notes(
        s6,
        "Speaker B (6:30-7:15): Highlight disaggregated fairness: v3 lifts all three languages, boosts Mandarin to 0.951 F1, cuts FPR from 31.7% to 10.0%, and shrinks the cross-lingual F1 gap nearly in half. Note transparently that Spanish (0.918) still has 15% FPR and that these are Dev results before our final one-shot 300-case Test run.",
    )

    # ------------------------------------------------------------------
    # SLIDE 7: Diagnostic Scenarios & Protected Identity Groups
    # ------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    set_bg(s7, BG_LIGHT)
    add_header(s7, "06 · Diagnostic Breakdown", "Where Prompt Engineering Helped Most—and What Remains Hard", 7)

    s7.shapes.add_picture(str(p3), Inches(0.6), Inches(1.45), width=Inches(6.9))

    add_card(s7, 7.72, 1.45, 4.96, 2.55, fill_color=GREEN_SOFT, border_color=GREEN, accent_bar_color=GREEN)
    add_bullets(
        s7, 7.98, 1.62, 4.5, 2.25,
        "Protected-Group Fairness Gains (v3)",
        [
            ("Foreigners", "F1 jumped 0.667 (v1) → 0.800 (v2) → 1.000 (v3)."),
            ("100% F1 Groups", "Disabled people, immigrants, Jews, and foreigners all reached 1.000 F1."),
            ("100% Scenarios", "Explicit hate (S1), derogatory (S2), threats (S3), and rhetorical questions (S6)."),
        ],
        heading_color=GREEN, body_size=12,
    )

    add_card(s7, 7.72, 4.22, 4.96, 2.5, fill_color=AMBER_SOFT, border_color=AMBER, accent_bar_color=AMBER)
    add_bullets(
        s7, 7.98, 4.38, 4.5, 2.2,
        "Honest Remaining Failure Modes",
        [
            ("Complex Counterspeech (S9)", "80% accuracy—nested reporting clauses can still trigger over-moderation."),
            ("Emerging Internet Slang (S10)", "Fast-evolving pinyin slang (e.g., 'lvlv') can fool 7B static knowledge."),
            ("Calibration Trade-Off", "v3 handoff dropped to 0%—tuning ambiguity calibration remains important."),
        ],
        heading_color=AMBER, body_size=12,
    )

    set_notes(
        s7,
        "Speaker B (7:15-7:50): Walk through scenario and protected-group gains—especially Counterspeech (20%→80%) and Foreigners (0.67→1.00)—while being candid about remaining challenges like fast-evolving slang ('lvlv') and confidence calibration.",
    )

    # ------------------------------------------------------------------
    # SLIDE 8: Critical Reflection — Limitations & Ethics
    # ------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    set_bg(s8, BG_LIGHT)
    add_header(s8, "07 · Critical Reflection & Ethics", "Limitations, Potential Impact & Ethical Safeguards", 8)

    quads = [
        (
            "1. Benchmark Limitation (MHC)",
            [
                ("Diagnostic, Not Real-World", "HateCheck/MHC uses synthetic templates, not naturally occurring social media."),
                ("Proper Interpretation", "Results prove specific linguistic failure/success modes—not guaranteed production accuracy."),
            ],
            NAVY,
        ),
        (
            "2. Fairness & Residual Harm",
            [
                ("Uneven Error Risk", "Over-moderation still varies across languages (es FPR 15% vs en 5%) and groups."),
                ("Cultural Context Limits", "Sarcasm, multi-turn threads, and local slang require human cultural fluency."),
            ],
            AMBER,
        ),
        (
            "3. Transparency & Anti-Overtrust",
            [
                ("Explainable Output", "Every decision includes an English explanation of linguistic/cultural cues."),
                ("Explicit Disclaimer", "UI warns moderators that AI explanations can be wrong and never prove speaker intent."),
            ],
            TEAL,
        ),
        (
            "4. Privacy & Human Oversight",
            [
                ("Privacy by Design", "100% local inference, zero default storage, plus automated PII warning."),
                ("No Auto-Enforcement", "Never deletes posts or bans accounts; ambiguous or unsupported posts go to humans."),
            ],
            GREEN,
        ),
    ]
    positions = [(0.65, 1.45), (6.83, 1.45), (0.65, 4.22), (6.83, 4.22)]
    for (title, items, col), (lx, ty) in zip(quads, positions):
        add_card(s8, lx, ty, 5.85, 2.52, fill_color=WHITE, border_color=BORDER, accent_bar_color=col)
        add_bullets(s8, lx + 0.28, ty + 0.18, 5.35, 2.2, title, items, heading_color=col, body_size=12.5)

    set_notes(
        s8,
        "Speaker B (7:50-8:35): Critically reflect on four pillars—MHC benchmark limits, uneven residual risk across languages, transparency against over-trust, and privacy + human oversight.",
    )

    # ------------------------------------------------------------------
    # SLIDE 9: Key Takeaway & Q&A
    # ------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    set_bg(s9, NAVY)

    bar9 = s9.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.16))
    bar9.fill.solid()
    bar9.fill.fore_color.rgb = TEAL
    bar9.line.fill.background()

    qbox = s9.shapes.add_textbox(Inches(1.1), Inches(1.75), Inches(11.1), Inches(2.9))
    qtf = qbox.text_frame
    qtf.word_wrap = True
    qp0 = qtf.paragraphs[0]
    qp0.alignment = PP_ALIGN.CENTER
    qr0 = qp0.add_run()
    qr0.text = "KEY TAKEAWAY"
    qr0.font.name = FONT
    qr0.font.size = Pt(13)
    qr0.font.bold = True
    qr0.font.color.rgb = RGBColor(0x7F, 0xDB, 0xCA)

    qp1 = qtf.add_paragraph()
    qp1.alignment = PP_ALIGN.CENTER
    qp1.space_before = Pt(18)
    qp1.line_spacing = 1.25
    qr1 = qp1.add_run()
    qr1.text = (
        "“Fair multilingual moderation is not about replacing human moderators with AI—\n"
        "it is about giving cross-cultural moderators better linguistic context,\n"
        "transparent reasoning, and safer guardrails.”"
    )
    qr1.font.name = FONT
    qr1.font.size = Pt(27)
    qr1.font.bold = True
    qr1.font.color.rgb = WHITE

    ft9 = s9.shapes.add_textbox(Inches(1.1), Inches(5.15), Inches(11.1), Inches(1.4))
    ftf9 = ft9.text_frame
    ftf9.word_wrap = True
    fp1 = ftf9.paragraphs[0]
    fp1.alignment = PP_ALIGN.CENTER
    fr1 = fp1.add_run()
    fr1.text = "Thank You  —  Questions & Discussion"
    fr1.font.name = FONT
    fr1.font.size = Pt(22)
    fr1.font.bold = True
    fr1.font.color.rgb = RGBColor(0xFB, 0xBF, 0x24)

    fp2 = ftf9.add_paragraph()
    fp2.alignment = PP_ALIGN.CENTER
    fp2.space_before = Pt(10)
    fr2 = fp2.add_run()
    fr2.text = "Linxi Ju & Hongyi Qian  ·  WOC 224  ·  github.com/anakinju/woc224-multilingual-moderation"
    fr2.font.name = FONT
    fr2.font.size = Pt(12.5)
    fr2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    set_notes(
        s9,
        "Speaker B (8:35-8:50): Deliver the closing takeaway cleanly and invite Q&A from the class and professor.",
    )

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT_PPTX)
    return OUT_PPTX


if __name__ == "__main__":
    charts = generate_charts()
    out = build_deck(*charts)
    print(f"Generated charts: {[str(c) for c in charts]}")
    print(f"Generated PowerPoint deck: {out}")
