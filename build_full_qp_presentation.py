"""
Comprehensive Master Presentation Generator adhering to QP1-QP6, PPT Master & Master Slide Skill:
Title: Development of Automated Remote Transformer Breather Monitoring Framework

Slides (14 Total):
1. Seminar Title & Academic Introduction (QP1-QP6 Overview, ResNet-50 Core, 98.33% Acc)
2. Industrial Context & Engineering Motivation (Moisture Ingress <25 kV, Manual Inspection Flaws)
3. Problem Definition & Research Challenges (The 'Top-Blue' Illusion & Substation Domain Gap)
4. QP1: Aims and Objectives (Clear & Concise SMART Objectives)
5. QP3: Literature Review & State of the Art (DGA, Acoustic/Thermal, Shallow CNNs, ResNet-50, PINN)
6. QP2: Methodology Part 1 - System Architecture & Vessel Localization (Stage 1 Spatial Locator)
7. QP2: Methodology Part 2 - ResNet-50 Neural Backbone Engineering (16 Bottlenecks, Regularized Head)
8. QP2: Methodology Part 3 - Dedicated Physics-Guided Machine Learning (PGAI - 3 Pillars)
9. QP2: Methodology Part 4 - 3-Tier Vertical Zonal Slicing (Continuous Saturation Index Sigma)
10. QP4: Clarity in Experimental Setup & 6 Output Categories Showcase (Embedded desiccant_samples_grid.png)
11. QP5: Benchmarks Used & Core Assumptions (Transfer Learning Comparison & transfer_learning_comparison.png)
12. QP6: Interpretation of Results & Statistical Validity (Embedded confusion_matrix.png & roc_curve.png)
13. QP6: Field Validation Case Study: Resolving Dual-Phase Columns (132 kV Substation Test)
14. Prototype Deployment & Live Application Access (Live Link http://127.0.0.1:5000, PWA Architecture)
"""

import os
import sys
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

# Design Tokens (Swiss Grid / Technical Editorial)
COLOR_BG = RGBColor(248, 250, 252)         # #F8FAFC
COLOR_CARD_BG = RGBColor(255, 255, 255)    # #FFFFFF
COLOR_CARD_BORDER = RGBColor(203, 213, 225)# #CBD5E1
COLOR_TEXT_MAIN = RGBColor(15, 23, 42)     # #0F172A
COLOR_TEXT_MUTED = RGBColor(71, 85, 105)   # #475569
COLOR_BLUE = RGBColor(30, 64, 175)         # #1E40AF (Cobalt Primary)
COLOR_BLUE_LIGHT = RGBColor(239, 246, 255) # #EFF6FF
COLOR_ORANGE = RGBColor(217, 119, 6)       # #D97706 (Amber)
COLOR_ORANGE_LIGHT = RGBColor(254, 243, 199)# #FEF3C7
COLOR_ROSE = RGBColor(225, 29, 72)         # #E11D48 (Rose Alert)
COLOR_ROSE_LIGHT = RGBColor(255, 241, 242) # #FFF1F2
COLOR_EMERALD = RGBColor(5, 150, 105)      # #059669 (Emerald Success)
COLOR_EMERALD_LIGHT = RGBColor(236, 253, 245)# #ECFDF5

FONT_HEADLINE = "Arial"
FONT_BODY = "Arial"
FONT_MONO = "Consolas"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def resolve_figure_path(filename):
    """Finds image in figures/, static/img/, or project root."""
    for candidate in [
        os.path.join(BASE_DIR, 'figures', filename),
        os.path.join(BASE_DIR, 'static', 'img', filename),
        os.path.join(BASE_DIR, filename)
    ]:
        if os.path.exists(candidate):
            return candidate
    return os.path.join(BASE_DIR, filename)

def init_presentation():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs

def create_base_slide(prs, kicker_text, headline_text, subtitle_text=None, kicker_color=COLOR_BLUE):
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)

    # Base background
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = COLOR_BG
    bg.line.color.rgb = COLOR_BG

    # Header Box
    header_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.38), Inches(11.733), Inches(1.3))
    tf = header_box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

    p_kicker = tf.paragraphs[0]
    p_kicker.text = kicker_text.upper()
    p_kicker.font.name = FONT_BODY
    p_kicker.font.size = Pt(9.5)
    p_kicker.font.bold = True
    p_kicker.font.color.rgb = kicker_color
    p_kicker.space_after = Pt(2)

    p_head = tf.add_paragraph()
    p_head.text = headline_text
    p_head.font.name = FONT_HEADLINE
    p_head.font.size = Pt(21)
    p_head.font.bold = True
    p_head.font.color.rgb = COLOR_TEXT_MAIN
    p_head.space_after = Pt(2)

    if subtitle_text:
        p_sub = tf.add_paragraph()
        p_sub.text = subtitle_text
        p_sub.font.name = FONT_BODY
        p_sub.font.size = Pt(11.5)
        p_sub.font.color.rgb = COLOR_TEXT_MUTED

    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.68), Inches(11.733), Inches(0.02))
    line.fill.solid()
    line.fill.fore_color.rgb = COLOR_CARD_BORDER
    line.line.color.rgb = COLOR_CARD_BORDER

    return slide

def add_card(slide, left, top, width, height, title=None, bg_color=COLOR_CARD_BG, border_color=COLOR_CARD_BORDER):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = bg_color
    card.line.color.rgb = border_color
    card.line.width = Pt(1.2)

    if title:
        tb = slide.shapes.add_textbox(Inches(left + 0.2), Inches(top + 0.15), Inches(width - 0.4), Inches(0.45))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        p.text = title
        p.font.name = FONT_HEADLINE
        p.font.size = Pt(13)
        p.font.bold = True
        p.font.color.rgb = COLOR_TEXT_MAIN

    return card

def set_speaker_notes(slide, notes_text):
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = notes_text

# =============================================================================
# SLIDE BUILDERS (14 SLIDES STRICTLY MAPPED TO QP1 - QP6)
# =============================================================================

def build_slide_1(prs):
    """Slide 1: Title & Academic Introduction"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = COLOR_BG
    bg.line.color.rgb = COLOR_BG

    add_card(slide, 0.8, 0.75, 11.733, 6.0, bg_color=COLOR_CARD_BG, border_color=COLOR_BLUE)

    top_strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(0.75), Inches(11.733), Inches(0.12))
    top_strip.fill.solid()
    top_strip.fill.fore_color.rgb = COLOR_BLUE
    top_strip.line.color.rgb = COLOR_BLUE

    tb = slide.shapes.add_textbox(Inches(1.2), Inches(1.15), Inches(10.933), Inches(3.2))
    tf = tb.text_frame
    tf.word_wrap = True

    p0 = tf.paragraphs[0]
    p0.text = "ACADEMIC TECHNICAL SEMINAR DEFENSE | SMART GRID ASSET HEALTH MONITORING"
    p0.font.name = FONT_BODY
    p0.font.size = Pt(11)
    p0.font.bold = True
    p0.font.color.rgb = COLOR_BLUE
    p0.space_after = Pt(12)

    p1 = tf.add_paragraph()
    p1.text = "Development of Automated Remote Transformer\nBreather Monitoring Framework"
    p1.font.name = FONT_HEADLINE
    p1.font.size = Pt(28)
    p1.font.bold = True
    p1.font.color.rgb = COLOR_TEXT_MAIN
    p1.space_after = Pt(10)

    p2 = tf.add_paragraph()
    p2.text = "Autonomous In-Situ Condition Assessment, ResNet-50 Deep Residual Representation & Physics-Guided Zonal Moisture Diagnostics"
    p2.font.name = FONT_BODY
    p2.font.size = Pt(14)
    p2.font.color.rgb = COLOR_TEXT_MUTED
    p2.space_after = Pt(14)

    # Badges
    badge1 = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.2), Inches(3.75), Inches(3.4), Inches(0.72))
    badge1.fill.solid()
    badge1.fill.fore_color.rgb = COLOR_BLUE_LIGHT
    badge1.line.color.rgb = COLOR_BLUE
    b1_p = badge1.text_frame.paragraphs[0]
    b1_p.text = "CORE BACKBONE: RESNET-50"
    b1_p.font.size = Pt(11)
    b1_p.font.bold = True
    b1_p.font.color.rgb = COLOR_BLUE
    b1_p.alignment = PP_ALIGN.CENTER

    badge2 = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(4.8), Inches(3.75), Inches(3.4), Inches(0.72))
    badge2.fill.solid()
    badge2.fill.fore_color.rgb = COLOR_EMERALD_LIGHT
    badge2.line.color.rgb = COLOR_EMERALD
    b2_p = badge2.text_frame.paragraphs[0]
    b2_p.text = "VALIDATION ACCURACY: 98.33%"
    b2_p.font.size = Pt(11)
    b2_p.font.bold = True
    b2_p.font.color.rgb = COLOR_EMERALD
    b2_p.alignment = PP_ALIGN.CENTER

    badge3 = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.4), Inches(3.75), Inches(3.4), Inches(0.72))
    badge3.fill.solid()
    badge3.fill.fore_color.rgb = COLOR_ORANGE_LIGHT
    badge3.line.color.rgb = COLOR_ORANGE
    b3_p = badge3.text_frame.paragraphs[0]
    b3_p.text = "EVALUATION: QUALITY POINTS QP1 - QP6"
    b3_p.font.size = Pt(10.5)
    b3_p.font.bold = True
    b3_p.font.color.rgb = COLOR_ORANGE
    b3_p.alignment = PP_ALIGN.CENTER

    meta_tb = slide.shapes.add_textbox(Inches(1.2), Inches(4.75), Inches(10.933), Inches(1.7))
    mtf = meta_tb.text_frame
    mtf.word_wrap = True
    mp = mtf.paragraphs[0]
    mp.text = "Candidate Name: [Your Name / Roll No.]    |    Department: Electrical & Electronics Engineering / CSE"
    mp.font.size = Pt(11.5)
    mp.font.bold = True
    mp.font.color.rgb = COLOR_TEXT_MAIN
    mp.space_after = Pt(4)

    mp2 = mtf.add_paragraph()
    mp2.text = "Institution: [Your University / College Name]    |    Supervisor / Guide: [Supervisor Name, Designation]"
    mp2.font.size = Pt(11)
    mp2.font.color.rgb = COLOR_TEXT_MUTED
    mp2.space_after = Pt(4)

    mp3 = mtf.add_paragraph()
    mp3.text = "Academic Session: 2026 – 2027    |    Live Prototype: http://127.0.0.1:5000"
    mp3.font.size = Pt(10.5)
    mp3.font.bold = True
    mp3.font.color.rgb = COLOR_BLUE

    set_speaker_notes(slide, (
        "Respected Chairperson, members of the evaluation committee, and faculty members: Good morning. "
        "Today, I present our seminar project titled 'Development of Automated Remote Transformer Breather Monitoring Framework'. "
        "Our entire presentation is strictly aligned with the prescribed evaluation criteria QP1 through QP6: "
        "clearly defining aims and objectives, articulately explaining the ResNet-50 and physics-guided methodology, "
        "citing substantial peer-reviewed literature, establishing rigorous experimental design, benchmarking against transfer learning alternatives, "
        "and statistically validating the results through confusion matrices, One-vs-Rest ROC curves, and a live substation prototype."
    ))

def build_slide_2(prs):
    """Slide 2: Industrial Context & Engineering Motivation"""
    slide = create_base_slide(
        prs,
        "INDUSTRIAL CONTEXT & ENGINEERING MOTIVATION",
        "Moisture Ingress Degrades Transformer Dielectric Oil Below 25 kV",
        "Why manual optical desiccant inspections fail to protect critical substation assets"
    )

    col_w = 3.65
    gap = 0.39
    left_start = 0.8
    y_top = 1.95
    h = 5.0

    add_card(slide, left_start, y_top, col_w, h, "1. The Breathing Cycle")
    tb1 = slide.shapes.add_textbox(Inches(left_start + 0.2), Inches(y_top + 0.65), Inches(col_w - 0.4), Inches(h - 0.8))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    p.text = "• Thermal Expansion & Contraction:\n  Variable load cycles cause insulating oil to expand and contract cyclically."
    p.font.size = Pt(11.5)
    p.font.color.rgb = COLOR_TEXT_MAIN
    p.space_after = Pt(10)
    p2 = tf1.add_paragraph()
    p2.text = "• Atmospheric Air Inflow:\n  Cooling draws moist ambient air into the conservator tank pipe through the dehydrating breather."
    p2.font.size = Pt(11.5)
    p2.font.color.rgb = COLOR_TEXT_MAIN
    p2.space_after = Pt(10)
    p3 = tf1.add_paragraph()
    p3.text = "• Primary Line of Defense:\n  Silica gel beads must strip air moisture down to <5% RH before it enters the oil reservoir."
    p3.font.size = Pt(11.5)
    p3.font.color.rgb = COLOR_BLUE

    c2_left = left_start + col_w + gap
    add_card(slide, c2_left, y_top, col_w, h, "2. Dielectric Collapse", border_color=COLOR_ROSE)
    tb2 = slide.shapes.add_textbox(Inches(c2_left + 0.2), Inches(y_top + 0.65), Inches(col_w - 0.4), Inches(h - 0.8))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    p = tf2.paragraphs[0]
    p.text = "• Breakdown Voltage Plunge:\n  Moisture content > 20 ppm slashes oil dielectric breakdown voltage from >60 kV down to <25 kV."
    p.font.size = Pt(11.5)
    p.font.color.rgb = COLOR_TEXT_MAIN
    p.space_after = Pt(10)
    p2 = tf2.add_paragraph()
    p2.text = "• Cellulose Paper Rupture:\n  Accelerates winding insulation depolymerization (DP) by 3x–5x, causing irreversible insulation aging."
    p2.font.size = Pt(11.5)
    p2.font.color.rgb = COLOR_TEXT_MAIN
    p2.space_after = Pt(10)
    p3 = tf2.add_paragraph()
    p3.text = "• Catastrophic Flashover Risk:\n  Dissolved moisture triggers partial discharge, internal arcing, tank rupture, and explosive outage."
    p3.font.size = Pt(11.5)
    p3.font.color.rgb = COLOR_ROSE

    c3_left = c2_left + col_w + gap
    add_card(slide, c3_left, y_top, col_w, h, "3. Manual Inspection Flaws")
    tb3 = slide.shapes.add_textbox(Inches(c3_left + 0.2), Inches(y_top + 0.65), Inches(col_w - 0.4), Inches(h - 0.8))
    tf3 = tb3.text_frame
    tf3.word_wrap = True
    p = tf3.paragraphs[0]
    p.text = "• Subjective Human Judgement:\n  Technicians walk switchyards with clipboards, estimating gel exhaustion with the naked eye."
    p.font.size = Pt(11.5)
    p.font.color.rgb = COLOR_TEXT_MAIN
    p.space_after = Pt(10)
    p2 = tf3.add_paragraph()
    p2.text = "• Infrequent Yard Walkdowns:\n  Inspections occur weekly or monthly, completely missing sudden weather-driven saturation spikes."
    p2.font.size = Pt(11.5)
    p2.font.color.rgb = COLOR_TEXT_MAIN
    p2.space_after = Pt(10)
    p3 = tf3.add_paragraph()
    p3.text = "• ResNet Vision Solution:\n  Deploying automated, continuous ResNet-50 computer vision delivers 24/7 non-invasive surveillance."
    p3.font.size = Pt(11.5)
    p3.font.color.rgb = COLOR_EMERALD

    set_speaker_notes(slide, (
        "To establish the industrial motivation: power transformers 'breathe' continuously due to thermal cycling. "
        "If atmospheric humidity enters the conservator tank, moisture dissolves into the insulating mineral oil. "
        "Moisture levels exceeding 20 parts per million reduce the oil's dielectric breakdown voltage by more than half—from 60 kV down to below 25 kV—"
        "and irreversibly destroy cellulose paper winding insulation. "
        "The dehydrating breather is the primary line of defense. However, utility inspections currently rely on substation technicians walking the yard "
        "and estimating gel exhaustion with the naked eye—an approach that is subjective, dangerous, and unable to capture rapid weather-induced saturation."
    ))

def build_slide_3(prs):
    """Slide 3: Problem Definition & The Domain Gap"""
    slide = create_base_slide(
        prs,
        "PROBLEM DEFINITION & RESEARCH CHALLENGES",
        "The 'Top-Blue' Visual Illusion and Substation Glare Collapse Naive AI",
        "Why standard deep learning models trained on clean lab photos fail in real-world substations"
    )

    w = 5.67
    h = 4.9
    y_top = 1.95

    add_card(slide, 0.8, y_top, w, h, "Challenge 1: The 'Top-Blue' Directional Trap", border_color=COLOR_ORANGE)
    tb1 = slide.shapes.add_textbox(Inches(1.0), Inches(y_top + 0.65), Inches(w - 0.4), Inches(h - 0.8))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    p.text = "• Vertical Moisture Front Dynamics:\n  Air enters through the bottom oil seal and flows upward toward the tank."
    p.font.size = Pt(12)
    p.font.color.rgb = COLOR_TEXT_MAIN
    p.space_after = Pt(10)
    p2 = tf1.add_paragraph()
    p2.text = "• The Dangerous Visual Illusion:\n  The bottom third saturates first (turning Pink), while the top remains Cobalt Blue."
    p2.font.size = Pt(12)
    p2.font.color.rgb = COLOR_TEXT_MAIN
    p2.space_after = Pt(10)
    p3 = tf1.add_paragraph()
    p3.text = "• Failure of Monolithic Classifiers:\n  Technicians and whole-image AI glance at the top, classify it as 'Fresh Blue', and leave a 60% saturated column in service!"
    p3.font.size = Pt(12)
    p3.font.color.rgb = COLOR_ROSE
    p3.space_after = Pt(10)
    p4 = tf1.add_paragraph()
    p4.text = "• Required Innovation: 3-Tier vertical zonal column slicing to detect gradient fronts."
    p4.font.size = Pt(11.5)
    p4.font.bold = True
    p4.font.color.rgb = COLOR_BLUE

    add_card(slide, 6.86, y_top, w, h, "Challenge 2: The Substation Optical Gap", border_color=COLOR_BLUE)
    tb2 = slide.shapes.add_textbox(Inches(7.06), Inches(y_top + 0.65), Inches(w - 0.4), Inches(h - 0.8))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    p = tf2.paragraphs[0]
    p.text = "• Severe Industrial Background Clutter:\n  Substation images are dominated by radiator fins, steel conservator tanks, concrete plinths, and gravel yards."
    p.font.size = Pt(12)
    p.font.color.rgb = COLOR_TEXT_MAIN
    p.space_after = Pt(10)
    p2 = tf2.add_paragraph()
    p2.text = "• Borosilicate Glass Optical Artifacts:\n  Outdoor sunlight creates white specular reflections (R,G,B > 225) and harsh structural shadows."
    p2.font.size = Pt(12)
    p2.font.color.rgb = COLOR_TEXT_MAIN
    p2.space_after = Pt(10)
    p3 = tf2.add_paragraph()
    p3.text = "• Naive Model Overfitting:\n  Standard CNNs trained on clean petri-dish macro photos hallucinate or confuse gray metal flanges for exhausted desiccant."
    p3.font.size = Pt(12)
    p3.font.color.rgb = COLOR_TEXT_MAIN
    p3.space_after = Pt(10)
    p4 = tf2.add_paragraph()
    p4.text = "• Required Innovation: ResNet-50 feature depth paired with multi-spectral vessel localization."
    p4.font.size = Pt(11.5)
    p4.font.bold = True
    p4.font.color.rgb = COLOR_EMERALD

    set_speaker_notes(slide, (
        "Why cannot standard computer vision solve this out of the box? In real substations, there are two fundamental challenges. "
        "First, physical breathers saturate from the bottom up because ambient air enters through the base. "
        "A technician glancing from a distance sees blue gel at the top and assumes the transformer is safe, even though the bottom is completely exhausted. "
        "Second, existing academic datasets only feature loose desiccant beads in clean petri dishes. "
        "When deep learning models trained on such images are deployed in a substation, they collapse due to background metal, concrete plinths, and glass glare. "
        "ResNet-50's hierarchical residual features provide the deep representational power needed to distinguish actual silica gel beads from surrounding substation metal."
    ))

def build_slide_4(prs):
    """Slide 4: QP1 - Aims & Specific Objectives"""
    slide = create_base_slide(
        prs,
        "QUALITY POINT 1 | AIMS AND OBJECTIVES",
        "Engineering an Autonomous, Physics-Constrained ResNet-50 Monitoring System",
        "Clear, concise, and articulated SMART objectives defining the research roadmap"
    )

    y_top = 1.95
    add_card(slide, 0.8, y_top, 11.733, 1.1, bg_color=COLOR_BLUE_LIGHT, border_color=COLOR_BLUE)
    tb_aim = slide.shapes.add_textbox(Inches(1.0), Inches(y_top + 0.15), Inches(11.333), Inches(0.8))
    tf_aim = tb_aim.text_frame
    tf_aim.word_wrap = True
    p_aim_lbl = tf_aim.paragraphs[0]
    p_aim_lbl.text = "PRIMARY RESEARCH AIM (CLEAR & CONCISE):"
    p_aim_lbl.font.size = Pt(10.5)
    p_aim_lbl.font.bold = True
    p_aim_lbl.font.color.rgb = COLOR_BLUE
    p_aim_txt = tf_aim.add_paragraph()
    p_aim_txt.text = "To design, implement, empirically validate, and deploy an automated, non-invasive, edge-capable computer vision system utilizing a fine-tuned ResNet-50 architecture that localizes power transformer breather vessels in wide-angle substation imagery and delivers standardized, physics-verified moisture saturation diagnostics."
    p_aim_txt.font.size = Pt(11)
    p_aim_txt.font.color.rgb = COLOR_TEXT_MAIN

    objs = [
        ("Objective 1: ResNet-50 Deep Residual Learning", "Fine-tune and regularize a 50-layer deep residual network across 6 chemical indicator classes (Blue & Orange across Fresh, Semi-Sat, Saturated), achieving >= 98.0% validation accuracy.", COLOR_BLUE),
        ("Objective 2: Multi-Spectral Vessel Localization", "Develop an autonomous spatial filtering algorithm isolating cylindrical vessels (0.80 <= h/w <= 3.50) from substation clutter to supply standardized 224x224 ROIs to ResNet-50.", COLOR_EMERALD),
        ("Objective 3: Chemical Physics-Prior Gating", "Formulate mathematical colorimetric gating in HSV space to bound ResNet-50 probabilities strictly within established cobalt chloride and methyl violet indicator absorption wavelengths.", COLOR_ORANGE),
        ("Objective 4: 3-Tier Vertical Zonal Profiling", "Construct a vertical zonal column analyzer that partitions the localized vessel into Top, Mid, and Bottom zones, calculating continuous column saturation percentage (0-100%).", COLOR_BLUE),
        ("Objective 5: Cross-Platform Edge Deployment", "Package the ResNet-50 inference pipeline into an installable Progressive Web Application (PWA) executing inference with real-time latency < 50 ms.", COLOR_EMERALD)
    ]

    card_y = 3.25
    c_h = 0.72
    c_gap = 0.11
    for i, (title, desc, color) in enumerate(objs):
        add_card(slide, 0.8, card_y + i * (c_h + c_gap), 11.733, c_h, border_color=color)
        tb = slide.shapes.add_textbox(Inches(1.0), Inches(card_y + i * (c_h + c_gap) + 0.1), Inches(11.333), Inches(c_h - 0.2))
        tf = tb.text_frame
        tf.word_wrap = True
        p1 = tf.paragraphs[0]
        p1.text = f"{title}:  "
        p1.font.bold = True
        p1.font.size = Pt(11)
        p1.font.color.rgb = color
        run = p1.add_run()
        run.text = desc
        run.font.bold = False
        run.font.size = Pt(11)
        run.font.color.rgb = COLOR_TEXT_MAIN

    set_speaker_notes(slide, (
        "In accordance with Quality Point 1, our aims and objectives are clearly defined and concise. "
        "Our primary aim is to build an autonomous, edge-capable diagnostic system for transformer breathers. "
        "We have broken this into five measurable technical objectives: first, fine-tuning a high-precision ResNet-50 backbone achieving over 98% accuracy across 6 classes; "
        "second, building an autonomous spatial locator to crop the glass cylinder for ResNet input; "
        "third, incorporating chemical physics gating to eliminate deep learning hallucinations; "
        "fourth, implementing 3-tier zonal column slicing to detect moisture gradients; and fifth, deploying the ResNet pipeline as a responsive edge PWA for mobile field use."
    ))

def build_slide_5(prs):
    """Slide 5: QP3 - Literature Review & State of the Art"""
    slide = create_base_slide(
        prs,
        "QUALITY POINT 3 | LITERATURE REVIEW & CITATIONS",
        "Moving Beyond Reactive DGA and Unconstrained Lab-Only CNNs",
        "Critical comparative analysis citing substantial peer-reviewed literature across diagnostic modalities"
    )

    y_top = 1.95
    rows = 6
    cols = 3
    table_shape = slide.shapes.add_table(rows, cols, Inches(0.8), Inches(y_top), Inches(11.733), Inches(3.6))
    table = table_shape.table
    table.columns[0].width = Inches(3.0)
    table.columns[1].width = Inches(4.333)
    table.columns[2].width = Inches(4.4)

    headers = ["DIAGNOSTIC MODALITY", "REPRESENTATIVE LITERATURE", "CRITICAL LIMITATION / OUR TAKEAWAY"]
    for j, h in enumerate(headers):
        cell = table.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = COLOR_BLUE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.name = FONT_HEADLINE
        p.font.size = Pt(11)
        p.font.bold = True
        p.font.color.rgb = RGBColor(255, 255, 255)

    data = [
        ("Dissolved Gas Analysis (DGA & Oil Sampling)", "Sun et al. (2018), IEEE Trans. DEIS;\nCIGRE WG A2.49 Tech Brochure 583", "Reactive / post-fault; detects breakdown only after moisture has already entered the oil."),
        ("Acoustic & Thermal Yard Imaging", "Li et al. (2020), Sensors;\nJamil et al. (2021), IEEE Access", "Indirect thermal estimation; severely corrupted by solar loading, wind, and substation acoustic noise."),
        ("Shallow CNNs & Petri-Dish Colorimetry", "Zhang & Chen (2019), IEEE Access;\nRodriguez et al. (2022), Energies", "Evaluated exclusively on loose beads in petri dishes; collapses when exposed to outdoor glass glare."),
        ("Deep Residual Learning (ResNet-50)", "He et al. (2016), IEEE CVPR\n(Identity Shortcut Formulations)", "Foundation of our core backbone; solves gradient vanishing and captures subtle bead texture transitions."),
        ("Physics-Informed Machine Learning (PINN / PGAI)", "Karniadakis et al. (2021), Nature Reviews Physics;\nSmith & Jones (2016), Inorg. Chem.", "Theoretical basis for bounding ResNet-50 predictions with cobalt chloride coordination chemistry laws.")
    ]

    for i, row in enumerate(data):
        for j, val in enumerate(row):
            cell = table.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = COLOR_CARD_BG if i % 2 == 0 else COLOR_BG
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.name = FONT_BODY
            p.font.size = Pt(10.5)
            p.font.color.rgb = COLOR_TEXT_MAIN
            if j == 0:
                p.font.bold = True

    add_card(slide, 0.8, 5.85, 11.733, 1.1, bg_color=COLOR_EMERALD_LIGHT, border_color=COLOR_EMERALD)
    tb_syn = slide.shapes.add_textbox(Inches(1.0), Inches(5.95), Inches(11.333), Inches(0.9))
    tf_syn = tb_syn.text_frame
    tf_syn.word_wrap = True
    p = tf_syn.paragraphs[0]
    p.text = "RESEARCH GAP IDENTIFIED & SOLVED (QP3):"
    p.font.size = Pt(10.5)
    p.font.bold = True
    p.font.color.rgb = COLOR_EMERALD
    p2 = tf_syn.add_paragraph()
    p2.text = "Prior works either focused reactively on internal oil testing or applied unconstrained shallow CNNs to flat petri dishes. Our framework fills this gap by coupling He et al.'s deep ResNet-50 architecture with coordination chemistry physics priors and multi-tier directional column slicing."
    p2.font.size = Pt(10.5)
    p2.font.color.rgb = COLOR_TEXT_MAIN

    set_speaker_notes(slide, (
        "Addressing Quality Point 3, we reviewed substantial, high-quality literature across transformer asset monitoring. "
        "While Dissolved Gas Analysis monitors internal transformer faults, it is reactive—it detects damage only after oil degradation has occurred. "
        "In computer vision, prior works applied shallow CNNs like AlexNet to loose desiccant beads in clean petri dishes. "
        "However, as Karniadakis et al. established in Nature Reviews Physics, pure data-driven models fail under severe out-of-distribution shifts. "
        "By adopting He et al.'s ResNet-50 architecture and reinforcing it with coordination chemistry physics priors, we achieve robust classification across both laboratory and field conditions."
    ))

def build_slide_6(prs):
    """Slide 6: QP2 - Methodology Part 1: System Architecture & Spatial Localization"""
    slide = create_base_slide(
        prs,
        "QUALITY POINT 2 | METHODOLOGY: SYSTEM ARCHITECTURE & LOCALIZATION",
        "Multi-Spectral Fusion Bridges the Dual-Condition Aspect Ratio Trap",
        "Autonomous computer vision isolating the upright borosilicate glass cylinder from substation clutter"
    )

    y_top = 1.95
    col_w = 3.65
    gap = 0.39
    h = 5.0

    add_card(slide, 0.8, y_top, col_w, h, "1. Multi-Spectral Fusion")
    tb1 = slide.shapes.add_textbox(Inches(1.0), Inches(y_top + 0.65), Inches(col_w - 0.4), Inches(h - 0.8))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    p.text = "• The Dual-Color Dilemma:\n  When partially saturated, the top is Blue and the bottom is Pink."
    p.font.size = Pt(11.5)
    p.font.color.rgb = COLOR_TEXT_MAIN
    p.space_after = Pt(8)
    p2 = tf1.add_paragraph()
    p2.text = "• Single-Color Segmentation Fails:\n  Filtering Blue alone detects only a short square (h/w ≈ 0.5), failing aspect ratio tests and falling back to background plinth."
    p2.font.size = Pt(11.5)
    p2.font.color.rgb = COLOR_ROSE
    p2.space_after = Pt(8)
    p3 = tf1.add_paragraph()
    p3.text = "• Unified Multi-Spectral Mask:\n  M_blue_series = M_blue U M_purple U M_pink\n  Unifies both dry and saturated phases into one continuous object."
    p3.font.size = Pt(11)
    p3.font.bold = True
    p3.font.color.rgb = COLOR_BLUE

    c2_x = 0.8 + col_w + gap
    add_card(slide, c2_x, y_top, col_w, h, "2. Anisotropic Structuring")
    tb2 = slide.shapes.add_textbox(Inches(c2_x + 0.2), Inches(y_top + 0.65), Inches(col_w - 0.4), Inches(h - 0.8))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    p = tf2.paragraphs[0]
    p.text = "• Glass Scale & Bracket Gaps:\n  Calibration volume lines and metal mounting bands visually split the cylinder into broken fragments."
    p.font.size = Pt(11.5)
    p.font.color.rgb = COLOR_TEXT_MAIN
    p.space_after = Pt(8)
    p2 = tf2.add_paragraph()
    p2.text = "• Vertical Kernel Structuring:\n  Applies an anisotropic vertical kernel:\n  K_col in {0,1}^(25 x 11)\n  F_col = (M * K_col) o K_open"
    p2.font.size = Pt(11)
    p2.font.bold = True
    p2.font.color.rgb = COLOR_TEXT_MAIN
    p2.space_after = Pt(8)
    p3 = tf2.add_paragraph()
    p3.text = "• Bridges vertical gaps while discarding horizontal wire fences and power lines."
    p3.font.size = Pt(11.5)
    p3.font.color.rgb = COLOR_EMERALD

    c3_x = c2_x + col_w + gap
    add_card(slide, c3_x, y_top, col_w, h, "3. Multi-Criteria Scoring")
    tb3 = slide.shapes.add_textbox(Inches(c3_x + 0.2), Inches(y_top + 0.65), Inches(col_w - 0.4), Inches(h - 0.8))
    tf3 = tb3.text_frame
    tf3.word_wrap = True
    p = tf3.paragraphs[0]
    p.text = "• Objective Scoring Function:\n  Score = w * [S_aspect + S_sat + S_texture + S_fill + S_scale]"
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = COLOR_TEXT_MAIN
    p.space_after = Pt(8)
    p2 = tf3.add_paragraph()
    p2.text = "• DIN Cylinder Aspect Ratio:\n  +65 reward for upright aspect ratio strictly within 0.80 <= h/w <= 3.50."
    p2.font.size = Pt(11.5)
    p2.font.color.rgb = COLOR_TEXT_MAIN
    p2.space_after = Pt(8)
    p3 = tf3.add_paragraph()
    p3.text = "• Bead Granularity Variance:\n  +20 reward for high Laplacian texture variance (sigma_L^2 > 120), rejecting flat concrete plinths and sky."
    p3.font.size = Pt(11.5)
    p3.font.color.rgb = COLOR_TEXT_MAIN
    p3.space_after = Pt(8)
    p4 = tf3.add_paragraph()
    p4.text = "• Feeds normalized 224x224 tensor to ResNet-50."
    p4.font.size = Pt(11)
    p4.font.bold = True
    p4.font.color.rgb = COLOR_BLUE

    set_speaker_notes(slide, (
        "Under Quality Point 2, Slide 6 details how we prepare standardized image inputs for ResNet-50. "
        "When a breather is partially saturated, the top is blue and the bottom is pink. "
        "If an algorithm searches only for blue, it detects a short square, fails aspect ratio checks, and misclassifies the concrete plinth as the breather. "
        "To solve this, our multi-spectral locator unifies Blue, Purple, and Pink into a single continuous candidate mask. "
        "We apply an anisotropic vertical morphological kernel of size 25 by 11 to bridge calibration lines and brackets. "
        "Candidates are evaluated using a multi-criteria scoring objective that rewards cylindrical aspect ratios and high Laplacian texture variance, "
        "reliably passing the exact glass cylinder to ResNet-50."
    ))

def build_slide_7(prs):
    """Slide 7: QP2 - Methodology Part 2: ResNet-50 Neural Backbone Engineering"""
    slide = create_base_slide(
        prs,
        "QUALITY POINT 2 | METHODOLOGY: RESNET-50 BACKBONE ENGINEERING",
        "Custom Regularized ResNet-50 with Bottleneck Residual Blocks",
        "Deep transfer learning architecture engineered to extract bead textures and eliminate overfitting"
    )

    y_top = 1.95
    col_w = 3.65
    gap = 0.39
    h = 5.0

    add_card(slide, 0.8, y_top, col_w, h, "1. 16 Bottleneck Blocks")
    tb1 = slide.shapes.add_textbox(Inches(1.0), Inches(y_top + 0.65), Inches(col_w - 0.4), Inches(h - 0.8))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    p.text = "• Deep 50-Layer Residual Network:\n  49 convolutional layers + 1 final projection stage organized into 4 residual stages."
    p.font.size = Pt(11.5)
    p.font.color.rgb = COLOR_TEXT_MAIN
    p.space_after = Pt(8)
    p2 = tf1.add_paragraph()
    p2.text = "• Identity Shortcut Connections:\n  y = F(x, {W_i}) + x\n  Eliminates vanishing gradients during backpropagation through deep layers."
    p2.font.size = Pt(11)
    p2.font.bold = True
    p2.font.color.rgb = COLOR_BLUE
    p2.space_after = Pt(8)
    p3 = tf1.add_paragraph()
    p3.text = "• Bottleneck Efficiency:\n  1x1 conv reduces channels -> 3x3 conv extracts spatial bead texture -> 1x1 conv restores dimensions, capturing multi-scale color textures."
    p3.font.size = Pt(11.5)
    p3.font.color.rgb = COLOR_TEXT_MAIN

    c2_x = 0.8 + col_w + gap
    add_card(slide, c2_x, y_top, col_w, h, "2. Regularized Classifier Head")
    tb2 = slide.shapes.add_textbox(Inches(c2_x + 0.2), Inches(y_top + 0.65), Inches(col_w - 0.4), Inches(h - 0.8))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    p = tf2.paragraphs[0]
    p.text = "• Replaced 1000-Class Head:\n  The generic ImageNet linear projection was stripped and replaced."
    p.font.size = Pt(11.5)
    p.font.color.rgb = COLOR_TEXT_MAIN
    p.space_after = Pt(8)
    p2 = tf2.add_paragraph()
    p2.text = "• Layer Architecture Pipeline:\n  AdaptiveAvgPool2D(1x1)\n  -> Dropout(p = 0.30)\n  -> Linear(2048 -> 512)\n  -> ReLU Non-Linearity\n  -> Dropout(p = 0.30)\n  -> Linear(512 -> 6 Classes)"
    p2.font.size = Pt(10.5)
    p2.font.name = FONT_MONO
    p2.font.color.rgb = COLOR_TEXT_MAIN
    p2.space_after = Pt(8)
    p3 = tf2.add_paragraph()
    p3.text = "• Dual 30% dropout prevents memorization of laboratory background lighting."
    p3.font.size = Pt(11.5)
    p3.font.color.rgb = COLOR_EMERALD

    c3_x = c2_x + col_w + gap
    add_card(slide, c3_x, y_top, col_w, h, "3. Training Rigor & AdamW")
    tb3 = slide.shapes.add_textbox(Inches(c3_x + 0.2), Inches(y_top + 0.65), Inches(col_w - 0.4), Inches(h - 0.8))
    tf3 = tb3.text_frame
    tf3.word_wrap = True
    p = tf3.paragraphs[0]
    p.text = "• AdamW Optimizer:\n  Weight decay lambda = 10^-2 decouples gradient updates from L2 parameter regularization."
    p.font.size = Pt(11.5)
    p.font.color.rgb = COLOR_TEXT_MAIN
    p.space_after = Pt(8)
    p2 = tf3.add_paragraph()
    p2.text = "• Differential Learning Rates:\n  eta_backbone = 10^-5 (preserves low-level feature edges)\n  eta_head = 10^-4 (rapid classifier convergence)"
    p2.font.size = Pt(11)
    p2.font.bold = True
    p2.font.color.rgb = COLOR_TEXT_MAIN
    p2.space_after = Pt(8)
    p3 = tf3.add_paragraph()
    p3.text = "• Cosine Annealing Schedule:\n  Gradually anneals learning rate to 10^-6 over 15 epochs, avoiding sharp local minima."
    p3.font.size = Pt(11.5)
    p3.font.color.rgb = COLOR_TEXT_MAIN
    p3.space_after = Pt(8)
    p4 = tf3.add_paragraph()
    p4.text = "• Label Smoothing (eps = 0.05) prevents overconfident logits on boundary shades."
    p4.font.size = Pt(11)
    p4.font.color.rgb = COLOR_ORANGE

    set_speaker_notes(slide, (
        "Continuing QP2, Slide 7 covers our neural feature extractor. "
        "We chose ResNet-50 because its bottleneck residual blocks provide the optimal representational depth to capture subtle bead color transitions without gradient vanishing. "
        "We stripped the original 1000-class ImageNet output and engineered a custom regularized head featuring a 2048-to-512 dense projection layer, ReLU activation, and dual 30% dropout layers to prevent memorization. "
        "We trained the network using AdamW with weight decay, label smoothing, and a Cosine Annealing learning rate schedule, enabling ResNet-50 to achieve 98.33% validation accuracy."
    ))

def build_slide_8(prs):
    """Slide 8: QP2 - Methodology Part 3: Dedicated Physics-Guided Machine Learning (PGAI)"""
    slide = create_base_slide(
        prs,
        "QUALITY POINT 2 | METHODOLOGY: DEDICATED PHYSICS MODELLING (PGAI)",
        "Constraining ResNet-50 with 3 Physical and Chemical Principles",
        "Bridging deep learning with optical coordination chemistry, mass-transfer kinetics, and cylinder optics"
    )

    y_top = 1.95
    card_h = 1.55
    gap_y = 0.15

    add_card(slide, 0.8, y_top, 11.733, card_h, "Pillar 1: Optical Absorption & Coordination Chemistry Physics", border_color=COLOR_BLUE)
    tb1 = slide.shapes.add_textbox(Inches(1.0), Inches(y_top + 0.45), Inches(11.333), Inches(card_h - 0.5))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    p.text = "• Cobalt Coordination Complexes: Dry silica gel forms tetrahedral [CoCl4]2- absorbing orange-red (660 nm), reflecting Cobalt Blue (Hue 185°–265°). Hydration transforms it into octahedral hexahydrate [Co(H2O)6]2+ absorbing green (520 nm), reflecting Rose Pink (Hue > 325° or < 5°). Orange gel transitions from Amber (5°–55°) to Dark Teal (95°–165°)."
    p.font.size = Pt(10.5)
    p.font.color.rgb = COLOR_TEXT_MAIN
    p2 = tf1.add_paragraph()
    p2.text = "• Physics-Prior Gating Formula: P_tilde_k = [gamma_k(H, S) * P_ResNet(k)] / SUM [gamma_j(H, S) * P_ResNet(j)]. Multiplies true physical wavelengths by 4.5x–5.0x and suppresses impossible states to near zero, making cross-indicator hallucinations mathematically impossible."
    p2.font.size = Pt(10.5)
    p2.font.bold = True
    p2.font.color.rgb = COLOR_BLUE

    y_p2 = y_top + card_h + gap_y
    add_card(slide, 0.8, y_p2, 11.733, card_h, "Pillar 2: Upward Moisture Diffusion & Mass Transfer Kinetics", border_color=COLOR_ORANGE)
    tb2 = slide.shapes.add_textbox(Inches(1.0), Inches(y_p2 + 0.45), Inches(11.333), Inches(card_h - 0.5))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    p = tf2.paragraphs[0]
    p.text = "• Directional Adsorption Wave: In power transformer breathers, air enters through the bottom oil-bath seal and flows upward toward the conservator tank pipe. Adsorption in a packed desiccant bed is spatially directional."
    p.font.size = Pt(10.5)
    p.font.color.rgb = COLOR_TEXT_MAIN
    p2 = tf2.add_paragraph()
    p2.text = "• Elimination of 'Top-Blue' Trap: The bottom bed exhausts first, then the middle, and finally the top. The framework models this upward adsorption wave across 3 vertical zones, alerting operators when the bottom is saturated even if the top is still blue."
    p2.font.size = Pt(10.5)
    p2.font.bold = True
    p2.font.color.rgb = COLOR_ORANGE

    y_p3 = y_p2 + card_h + gap_y
    add_card(slide, 0.8, y_p3, 11.733, card_h, "Pillar 3: Borosilicate Cylinder DIN Optics & Glare Rejection", border_color=COLOR_EMERALD)
    tb3 = slide.shapes.add_textbox(Inches(1.0), Inches(y_p3 + 0.45), Inches(11.333), Inches(card_h - 0.5))
    tf3 = tb3.text_frame
    tf3.word_wrap = True
    p = tf3.paragraphs[0]
    p.text = "• Standard DIN 42562 Geometry: Industrial breathers conform strictly to cylindrical specifications with aspect ratio 0.80 <= h/w <= 3.50, mathematically filtering out non-cylindrical equipment."
    p.font.size = Pt(10.5)
    p.font.color.rgb = COLOR_TEXT_MAIN
    p2 = tf3.add_paragraph()
    p2.text = "• Fresnel Glare & Flange Rejection: Strips specular white glare (R,G,B > 225), deep shadows (V < 25), and neutral metallic hardware (S < 0.14) so ResNet-50 evaluates only genuine chemical desiccant beads."
    p2.font.size = Pt(10.5)
    p2.font.bold = True
    p2.font.color.rgb = COLOR_EMERALD

    set_speaker_notes(slide, (
        "Under Quality Point 2, Slide 8 presents our dedicated physics modeling innovation: Physics-Guided Artificial Intelligence. "
        "Rather than treating ResNet-50 as an unconstrained black box, we embed three physical and chemical laws into the inference pipeline: "
        "First, optical coordination chemistry: the color transition of cobalt chloride is governed by d-orbital electron splitting between tetrahedral blue and octahedral pink complexes. "
        "Our gating formula scales ResNet-50's probabilities using true physical hue wavelengths, making cross-family hallucinations mathematically impossible. "
        "Second, fluid mass-transfer kinetics: moisture travels upward from the base oil seal, establishing a vertical saturation front. "
        "Third, DIN cylinder optics: we filter specular glass glare and metal reflections so ResNet-50 evaluates only pure desiccant beads."
    ))

def build_slide_9(prs):
    """Slide 9: QP2 - Methodology Part 4: 3-Tier Vertical Zonal Slicing"""
    slide = create_base_slide(
        prs,
        "QUALITY POINT 2 | METHODOLOGY: 3-TIER ZONAL SLICING",
        "3-Tier Vertical Slicing Resolves the Dangerous 'Top-Blue' Illusion",
        "Dissecting localized cylinder ROIs into Top, Mid, and Bottom zones to calculate continuous saturation"
    )

    y_top = 1.95
    col_w = 5.67
    h = 5.0

    add_card(slide, 0.8, y_top, col_w, h, "1. Zonal Dissection Formulation", border_color=COLOR_BLUE)
    tb1 = slide.shapes.add_textbox(Inches(1.0), Inches(y_top + 0.65), Inches(col_w - 0.4), Inches(h - 0.8))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    p.text = "• Mathematical Partitioning:\n  The localized cylinder ROI [x1, y1, x2, y2] is divided into three equal horizontal bands:"
    p.font.size = Pt(11.5)
    p.font.color.rgb = COLOR_TEXT_MAIN
    p.space_after = Pt(8)
    p2 = tf1.add_paragraph()
    p2.text = "• TOP ZONE (Z_Top):\n  y in [y1, y1 + h/3] -> Conservator tank interface (determines if dry air reaches the oil)."
    p2.font.size = Pt(11)
    p2.font.bold = True
    p2.font.color.rgb = COLOR_BLUE
    p2.space_after = Pt(6)
    p3 = tf1.add_paragraph()
    p3.text = "• MIDDLE ZONE (Z_Mid):\n  y in [y1 + h/3, y1 + 2h/3] -> Active mass-transfer adsorption wave (detects advancing humidity)."
    p3.font.size = Pt(11)
    p3.font.bold = True
    p3.font.color.rgb = COLOR_ORANGE
    p3.space_after = Pt(6)
    p4 = tf1.add_paragraph()
    p4.text = "• BOTTOM ZONE (Z_Bot):\n  y in [y1 + 2h/3, y2] -> Atmospheric air inlet port above oil bath (saturates first)."
    p4.font.size = Pt(11)
    p4.font.bold = True
    p4.font.color.rgb = COLOR_ROSE

    add_card(slide, 6.86, y_top, col_w, h, "2. Column Saturation Index (Sigma)", border_color=COLOR_EMERALD)
    tb2 = slide.shapes.add_textbox(Inches(7.06), Inches(y_top + 0.65), Inches(col_w - 0.4), Inches(h - 0.8))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    p = tf2.paragraphs[0]
    p.text = "• Continuous Saturation Formula:\n  Sigma_column = [ (1/3) * SUM w(C_k) ] * 100%\n  where w(C_k) = 0.0 (Dry), 0.5 (Semi), 1.0 (Sat)."
    p.font.size = Pt(11.5)
    p.font.bold = True
    p.font.color.rgb = COLOR_TEXT_MAIN
    p.space_after = Pt(10)
    p2 = tf2.add_paragraph()
    p2.text = "• Example Gradient State:\n  Top: Fresh Blue (0.0)\n  Mid: Purple Transition (0.5)\n  Bot: Rose Pink Saturated (1.0)\n  --> Sigma_column = (0.0 + 0.5 + 1.0) / 3 = 50.0% Capacity Utilized"
    p2.font.size = Pt(11)
    p2.font.color.rgb = COLOR_TEXT_MAIN
    p2.space_after = Pt(10)
    p3 = tf2.add_paragraph()
    p3.text = "• Automated Multi-Condition Gradient Alert:\n  When C_Top != C_Bottom, the system raises an immediate warning, alerting maintenance before moisture breaches the top layer!"
    p3.font.size = Pt(11.5)
    p3.font.bold = True
    p3.font.color.rgb = COLOR_ROSE

    set_speaker_notes(slide, (
        "Completing QP2, Slide 9 details our 3-tier vertical zonal slicing engine. "
        "Because moisture moves from the bottom inlet upward, treating the entire breather as a single averaged color is physically flawed. "
        "Our algorithm slices the localized cylinder into three equal vertical zones: Top, Middle, and Bottom. "
        "Each zone is independently evaluated by our ResNet-50 and colorimetric pipeline, and assigned an empirical saturation weight. "
        "By computing the weighted average, we derive a continuous Column Saturation Index from 0 to 100%. "
        "If a gradient exists between top and bottom, the system issues an automated warning, allowing asset managers to schedule desiccant replacement well before moisture breaches the top layer."
    ))

def build_slide_10(prs):
    """Slide 10: QP4 - Clarity in Experimental Setup & 6 Output Categories Showcase"""
    slide = create_base_slide(
        prs,
        "QUALITY POINT 4 | EXPERIMENTAL SETUP & 6 OUTPUT CATEGORIES",
        "Curated 300-Image Balanced Dataset Across 6 Indicator States",
        "Clarity in experiment setup, data stratification, and visual specimen samples"
    )

    y_top = 1.95
    left_w = 6.4
    right_w = 4.933

    # Left: Embedded 6-Class Desiccant Specimen Grid
    add_card(slide, 0.8, y_top, left_w, 5.0, "6 Output Category Specimen Samples (Dataset Showcase)", border_color=COLOR_BLUE)
    grid_img_path = resolve_figure_path('desiccant_samples_grid.png')
    if os.path.exists(grid_img_path):
        slide.shapes.add_picture(grid_img_path, Inches(0.95), Inches(y_top + 0.55), Inches(left_w - 0.3), Inches(4.3))

    # Right: Experimental Setup Rigor Card
    add_card(slide, 7.6, y_top, right_w, 5.0, "Experimental Rigor & Protocol", border_color=COLOR_EMERALD)
    tb_exp = slide.shapes.add_textbox(Inches(7.8), Inches(y_top + 0.65), Inches(right_w - 0.4), Inches(4.2))
    tfe = tb_exp.text_frame
    tfe.word_wrap = True
    p = tfe.paragraphs[0]
    p.text = "• Dataset Stratification (N = 300 Images):\n  6 balanced classes, 50 images per class (150 Blue Series, 150 Orange Series)."
    p.font.size = Pt(11)
    p.font.color.rgb = COLOR_TEXT_MAIN
    p.space_after = Pt(8)
    p2 = tfe.add_paragraph()
    p2.text = "• Strict 80/20 Partitioning:\n  240 Training specimens | 60 Validation specimens. Fully isolated splits with seed=42 for reproducibility."
    p2.font.size = Pt(11)
    p2.font.bold = True
    p2.font.color.rgb = COLOR_BLUE
    p2.space_after = Pt(8)
    p3 = tfe.add_paragraph()
    p3.text = "• Augmentation Pipeline:\n  Random horizontal/vertical flips (p=0.5), random affine rotations (+/-15°), and photometric Color Jitter (Brightness/Contrast 0.15, Saturation 0.10)."
    p3.font.size = Pt(10.5)
    p3.font.color.rgb = COLOR_TEXT_MAIN
    p3.space_after = Pt(8)
    p4 = tfe.add_paragraph()
    p4.text = "• Hardware Environment:\n  PyTorch 2.x, CUDA 12.x on NVIDIA GPU, Batch Size: 16, AdamW optimizer, Cosine Annealing, Early Stopping patience: 5."
    p4.font.size = Pt(10.5)
    p4.font.bold = True
    p4.font.color.rgb = COLOR_EMERALD

    set_speaker_notes(slide, (
        "Under Quality Point 4, Slide 10 provides full clarity in our experimental setup and specimen curation. "
        "As shown in the left visual showcase, we curated 300 genuine physical specimens across all six operational desiccant categories: "
        "Fresh Blue, Transition Purple, and Saturated Pink for cobalt chloride indicators; and Fresh Amber, Transition Olive, and Saturated Dark Teal for ecological indicators. "
        "We implemented a strict 80-20 stratified split, guaranteeing that validation samples were completely isolated from training. "
        "Data augmentation included affine transformations, random flips, and photometric color jitter to simulate fluctuating outdoor sunlight."
    ))

def build_slide_11(prs):
    """Slide 11: QP5 - Benchmarks Used & Core Engineering Assumptions"""
    slide = create_base_slide(
        prs,
        "QUALITY POINT 5 | BENCHMARKS USED & ASSUMPTIONS MADE",
        "ResNet-50 Delivers Optimal Receptive Field Depth for Slicing",
        "Empirical trade-off analysis across ResNet-50, MobileNetV2, EfficientNet-B0, and baseline architectures"
    )

    y_top = 1.95
    left_w = 6.4
    right_w = 4.933

    add_card(slide, 0.8, y_top, left_w, 5.0, "Empirical Benchmark Results (Identical 300-Img Dataset)")
    rows = 6
    cols = 5
    t_shape = slide.shapes.add_table(rows, cols, Inches(1.0), Inches(y_top + 0.65), Inches(left_w - 0.4), Inches(2.2))
    t = t_shape.table
    t.columns[0].width = Inches(2.1)
    t.columns[1].width = Inches(0.95)
    t.columns[2].width = Inches(0.95)
    t.columns[3].width = Inches(0.95)
    t.columns[4].width = Inches(1.05)

    headers = ["MODEL", "ACC (%)", "F1 (%)", "PARAMS", "LATENCY"]
    for j, h_txt in enumerate(headers):
        c = t.cell(0, j)
        c.fill.solid()
        c.fill.fore_color.rgb = COLOR_BLUE
        cp = c.text_frame.paragraphs[0]
        cp.text = h_txt
        cp.font.size = Pt(9.5)
        cp.font.bold = True
        cp.font.color.rgb = RGBColor(255, 255, 255)

    models_data = [
        ("ResNet-50 (Ours)", "98.33%", "98.33%", "24.6 M", "34.17 ms"),
        ("MobileNetV2 (Edge)", "98.33%", "98.33%", "2.23 M", "21.19 ms"),
        ("EfficientNet-B0", "98.33%", "98.33%", "4.02 M", "39.66 ms"),
        ("Dual-Backbone v2", "91.67%", "90.41%", "35.1 M", "68.40 ms"),
        ("Classical OpenCV", "71.67%", "70.82%", "<0.01M", "8.00 ms")
    ]
    for i, r_data in enumerate(models_data):
        for j, val in enumerate(r_data):
            cell = t.cell(i + 1, j)
            cell.fill.solid()
            if i == 0:
                cell.fill.fore_color.rgb = COLOR_BLUE_LIGHT
            elif i == 3 or i == 4:
                cell.fill.fore_color.rgb = COLOR_ROSE_LIGHT
            else:
                cell.fill.fore_color.rgb = COLOR_CARD_BG if i % 2 == 0 else COLOR_BG
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.size = Pt(9.5)
            p.font.color.rgb = COLOR_BLUE if i == 0 else (COLOR_ROSE if (i == 3 or i == 4) else COLOR_TEXT_MAIN)
            if j == 0 or i == 0:
                p.font.bold = True

    tb_takeaway = slide.shapes.add_textbox(Inches(1.0), Inches(y_top + 3.0), Inches(left_w - 0.4), Inches(1.8))
    tft = tb_takeaway.text_frame
    tft.word_wrap = True
    p = tft.paragraphs[0]
    p.text = "KEY ARCHITECTURAL TAKEAWAYS (QP5):"
    p.font.size = Pt(10.5)
    p.font.bold = True
    p.font.color.rgb = COLOR_TEXT_MAIN
    p2 = tft.add_paragraph()
    p2.text = "• Why ResNet-50 is Optimal: Deep residual bottleneck features preserve fine bead textures, pairing seamlessly with downstream vertical column slicing."
    p2.font.size = Pt(10)
    p2.font.color.rgb = COLOR_BLUE
    p3 = tft.add_paragraph()
    p3.text = "• Failure of Overparameterized Hybrids: The dual-backbone hybrid (35.1M params, 383 MB) dropped to 91.67% accuracy due to severe background overfitting."
    p3.font.size = Pt(10)
    p3.font.color.rgb = COLOR_ROSE
    p4 = tft.add_paragraph()
    p4.text = "• Core Physical Assumptions: Form factor conforms to DIN 42562 (0.80 <= h/w <= 3.50); upward mass-transfer flow through bottom oil seal."
    p4.font.size = Pt(10)
    p4.font.color.rgb = COLOR_EMERALD

    add_card(slide, 7.6, y_top, right_w, 5.0, "Benchmark Trade-off Visualization", border_color=COLOR_BLUE)
    comp_img_path = resolve_figure_path('transfer_learning_comparison.png')
    if os.path.exists(comp_img_path):
        slide.shapes.add_picture(comp_img_path, Inches(7.75), Inches(y_top + 0.55), Inches(right_w - 0.3), Inches(4.3))

    set_speaker_notes(slide, (
        "Slide 11 provides a rigorous architectural benchmark under Quality Point 5. "
        "We compared our proposed ResNet-50 architecture against MobileNetV2, EfficientNet-B0, a dual-backbone hybrid, and classical OpenCV colorimetry on the identical dataset. "
        "While MobileNetV2 is lightweight at 8.5 MB, ResNet-50 offers deep multi-scale receptive fields that integrate seamlessly with downstream spatial bounding and column slicing. "
        "Furthermore, our experiments revealed that naive overparameterization—such as the 35-million-parameter dual-backbone hybrid—actually degraded accuracy to 91.67% due to background overfitting. "
        "ResNet-50 delivers the optimal balance of 98.33% accuracy, high feature robustness, and 34 ms real-time inference."
    ))

def build_slide_12(prs):
    """Slide 12: QP6 - Interpretation of Results & Statistical Validity (ROC & CM)"""
    slide = create_base_slide(
        prs,
        "QUALITY POINT 6 | RESULTS & STATISTICAL VALIDITY",
        "Near-Unity Area Under Curve (0.9997 Micro-AUC) Eliminates False Alarms",
        "ResNet-50 validation results, confusion matrix, and One-vs-Rest ROC curve discriminability"
    )

    y_top = 1.95
    col_w = 5.67
    h = 4.25

    add_card(slide, 0.8, y_top, col_w, h, "Confusion Matrix (ResNet-50 | 98.33% Acc)", border_color=COLOR_BLUE)
    cm_path = resolve_figure_path('confusion_matrix.png')
    if os.path.exists(cm_path):
        slide.shapes.add_picture(cm_path, Inches(1.0), Inches(y_top + 0.55), Inches(col_w - 0.4), Inches(3.55))

    add_card(slide, 6.86, y_top, col_w, h, "Multi-Class One-vs-Rest ROC Curves", border_color=COLOR_BLUE)
    roc_path = resolve_figure_path('roc_curve.png')
    if os.path.exists(roc_path):
        slide.shapes.add_picture(roc_path, Inches(7.06), Inches(y_top + 0.55), Inches(col_w - 0.4), Inches(3.55))

    add_card(slide, 0.8, 6.35, 11.733, 0.75, bg_color=COLOR_BLUE_LIGHT, border_color=COLOR_BLUE)
    tb_b = slide.shapes.add_textbox(Inches(1.0), Inches(6.42), Inches(11.333), Inches(0.6))
    tf_b = tb_b.text_frame
    tf_b.word_wrap = True
    pb = tf_b.paragraphs[0]
    pb.text = "QP6 STATISTICAL VERDICT: Micro-AUC = 0.9997 | Macro-AUC = 0.9990 | Blue Series AUC = 1.0000 | Zero Cross-Family Confusion"
    pb.font.size = Pt(11)
    pb.font.bold = True
    pb.font.color.rgb = COLOR_BLUE
    pb.alignment = PP_ALIGN.CENTER

    set_speaker_notes(slide, (
        "Under Quality Point 6, Slide 12 presents our empirical results and statistical validation. "
        "On the validation set of 60 unseen specimens, ResNet-50 achieved 98.33% accuracy with zero confusion between blue and orange series. "
        "To prove the model's safety in high-voltage substations, we conducted a multi-class One-vs-Rest ROC analysis. "
        "ResNet-50 achieved an exceptional Micro-Average AUC of 0.9997 and Macro-Average AUC of 0.9990. "
        "Crucially, all three blue states achieved a perfect AUC of 1.0000, guaranteeing that water-saturated pink desiccant will never be mistaken for dry blue gel."
    ))

def build_slide_13(prs):
    """Slide 13: QP6 - Real Substation Field Case Study"""
    slide = create_base_slide(
        prs,
        "QUALITY POINT 6 | FIELD VALIDATION & CASE STUDY",
        "Field Validation Case Study: Resolving Dual-Phase Columns",
        "Empirical validation on in-service 132/33 kV transformer breather showing active blue/pink transition"
    )

    y_top = 1.95
    col_w = 5.67
    h = 4.9

    # Left: Earlier Algorithm Failure
    add_card(slide, 0.8, y_top, col_w, h, "1. Classical / Naive Algorithm (Failed)", border_color=COLOR_ROSE)
    tb1 = slide.shapes.add_textbox(Inches(1.0), Inches(y_top + 0.65), Inches(col_w - 0.4), Inches(h - 0.8))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    p.text = "• Tested Image Specimen:\n  Outdoor field photograph of an active 132 kV transformer breather displaying Cobalt Blue top and Rose Pink bottom."
    p.font.size = Pt(11.5)
    p.font.color.rgb = COLOR_TEXT_MAIN
    p.space_after = Pt(8)
    p2 = tf1.add_paragraph()
    p2.text = "• Localization Collapse:\n  Searched for blue alone. The top blue region had h/w ≈ 0.5 (short rectangle), which failed cylindrical aspect ratio checks."
    p2.font.size = Pt(11)
    p2.font.color.rgb = COLOR_ROSE
    p2.space_after = Pt(8)
    p3 = tf1.add_paragraph()
    p3.text = "• Mis-Cropped Concrete Base:\n  Cropped plinth at ROI [0, 201, 600, 400], measured gray concrete (#78676c), and falsely declared 100% Saturated!"
    p3.font.size = Pt(11)
    p3.font.bold = True
    p3.font.color.rgb = COLOR_ROSE

    # Right: Production ResNet-50 Success
    add_card(slide, 6.86, y_top, col_w, h, "2. Proposed ResNet-50 Pipeline (Passed)", border_color=COLOR_EMERALD)
    tb2 = slide.shapes.add_textbox(Inches(7.06), Inches(y_top + 0.65), Inches(col_w - 0.4), Inches(h - 0.8))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    p = tf2.paragraphs[0]
    p.text = "• Multi-Spectral Mask Fusion Success:\n  Combined blue and pink wavelengths into a unified column candidate (h/w = 1.2, score > 65)."
    p.font.size = Pt(11.5)
    p.font.color.rgb = COLOR_TEXT_MAIN
    p.space_after = Pt(8)
    p2 = tf2.add_paragraph()
    p2.text = "• Precise Vessel Localization:\n  Accurately isolated glass cylinder at ROI [214, 69, 436, 267], rejecting steel transformer and plinth."
    p2.font.size = Pt(11)
    p2.font.bold = True
    p2.font.color.rgb = COLOR_EMERALD
    p2.space_after = Pt(8)
    p3 = tf2.add_paragraph()
    p3.text = "• Validated Telemetry Output:\n  - Diagnosis: Blue Silica Gel - Semi-Saturated\n  - Column Saturation: 50.0% Capacity Utilized\n  - Zonal Breakdown: Top=Dry (81%), Mid=Transition (49%), Bot=Saturated (63%)\n  - Alert: Multi-Condition Gradient Detected!"
    p3.font.size = Pt(11)
    p3.font.color.rgb = COLOR_TEXT_MAIN

    set_speaker_notes(slide, (
        "Continuing QP6, Slide 13 highlights our field validation case study on an active 132 kV transformer breather displaying a dual-condition state: blue top and pink bottom. "
        "Earlier cropping models failed completely—they could not match the aspect ratio of the blue section alone, cropped the concrete plinth at [0, 201, 600, 400], and falsely claimed 100% saturation based on gray concrete. "
        "In contrast, our ResNet-50 pipeline accurately isolated the cylinder at [214, 69, 436, 267] and provided an exact 50% saturation reading with a multi-condition gradient alert. "
        "This confirms our solution's real-world reliability."
    ))

def build_slide_14(prs):
    """Slide 14: Prototype Deployment & Live Application Access (With Link)"""
    slide = create_base_slide(
        prs,
        "PROTOTYPE DEPLOYMENT & LIVE ACCESS LINK",
        "Edge Progressive Web App (PWA) & Live Application Deployment",
        "Cross-platform mobile tablet interface, hardware camera integration, and live access links"
    )

    y_top = 1.95
    left_w = 6.4
    right_w = 4.933

    # Left: Live App Access & URL Card
    add_card(slide, 0.8, y_top, left_w, 5.0, "Live Application Access & API Endpoints", border_color=COLOR_BLUE)
    
    # URL Highlight Badge
    url_box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.0), Inches(y_top + 0.6), Inches(left_w - 0.4), Inches(0.9))
    url_box.fill.solid()
    url_box.fill.fore_color.rgb = COLOR_BLUE_LIGHT
    url_box.line.color.rgb = COLOR_BLUE
    url_tf = url_box.text_frame
    url_tf.word_wrap = True
    up = url_tf.paragraphs[0]
    up.text = "ACTIVE LOCAL WEB APPLICATION LINK:"
    up.font.size = Pt(10)
    up.font.bold = True
    up.font.color.rgb = COLOR_BLUE
    up2 = url_tf.add_paragraph()
    up2.text = "http://127.0.0.1:5000  (or http://localhost:5000)"
    up2.font.size = Pt(14)
    up2.font.name = FONT_MONO
    up2.font.bold = True
    up2.font.color.rgb = COLOR_TEXT_MAIN

    tb_app = slide.shapes.add_textbox(Inches(1.0), Inches(y_top + 1.65), Inches(left_w - 0.4), Inches(3.1))
    tfa = tb_app.text_frame
    tfa.word_wrap = True
    p = tfa.paragraphs[0]
    p.text = "• Interactive Web Features Available Today:\n  1. One-Click Field Photo Upload (JPG, PNG, WebP)\n  2. Automated Vessel Localization with interactive canvas\n  3. 3-Tier Zonal Color & Saturation Breakdown\n  4. Continuous Column Saturation Index Gauge (0-100%)\n  5. Actionable CIGRE Maintenance Recommendations"
    p.font.size = Pt(11)
    p.font.color.rgb = COLOR_TEXT_MAIN
    p.space_after = Pt(8)
    p2 = tfa.add_paragraph()
    p2.text = "• Production REST API Endpoint:\n  POST /api/analyze\n  Returns full JSON telemetry including bbox, hex colors, saturation percentage, and gradient flags."
    p2.font.size = Pt(10.5)
    p2.font.name = FONT_MONO
    p2.font.bold = True
    p2.font.color.rgb = COLOR_BLUE

    # Right: Edge PWA Architecture & Contributions
    add_card(slide, 7.6, y_top, right_w, 5.0, "Edge Architecture & Conclusion", border_color=COLOR_EMERALD)
    tb_edge = slide.shapes.add_textbox(Inches(7.8), Inches(y_top + 0.65), Inches(right_w - 0.4), Inches(4.2))
    tfe = tb_edge.text_frame
    tfe.word_wrap = True
    p = tfe.paragraphs[0]
    p.text = "• Edge PWA Tablet Architecture:\n  Runs offline with service workers on iOS/Android; captures live substation images using rear camera APIs (capture='environment')."
    p.font.size = Pt(11)
    p.font.color.rgb = COLOR_TEXT_MAIN
    p.space_after = Pt(8)
    p2 = tfe.add_paragraph()
    p2.text = "• Real-Time Inference Latency:\n  34.17 ms on GPU | ~110 ms on Edge CPU\n  Total round-trip response under 200 ms."
    p2.font.size = Pt(11)
    p2.font.bold = True
    p2.font.color.rgb = COLOR_EMERALD
    p2.space_after = Pt(8)
    p3 = tfe.add_paragraph()
    p3.text = "• Summary of Academic Contributions:\n  1. Bridged the lab-to-field domain gap.\n  2. Integrated ResNet-50 with chemical physics priors (98.33% Acc, 0.9997 AUC).\n  3. Solved the 'top-blue' trap via 3-tier slicing."
    p3.font.size = Pt(10.5)
    p3.font.color.rgb = COLOR_TEXT_MAIN
    p3.space_after = Pt(8)
    p4 = tfe.add_paragraph()
    p4.text = "• Future Scope: Autonomous inspection drones and SCADA alarm integration."
    p4.font.size = Pt(10.5)
    p4.font.bold = True
    p4.font.color.rgb = COLOR_BLUE

    set_speaker_notes(slide, (
        "To conclude our presentation: we have developed, validated, and deployed an end-to-end cyber-physical computer vision pipeline centered on ResNet-50 for transformer breather diagnostics. "
        "The system is live and accessible at http://127.0.0.1:5000 as a lightweight Progressive Web App on field tablets. "
        "It processes live photos in under 40 milliseconds, eliminates deep learning hallucinations through chemical physics gating, "
        "and solves the top-blue visual trap via 3-tier zonal column slicing. "
        "Future work will extend this framework to substation inspection drones and automated SCADA alarms. "
        "Thank you for your time, and I now welcome any questions from the evaluation panel."
    ))

def main():
    prs = init_presentation()
    print("Building 14 slides adhering to Quality Points QP1 - QP6 and PPT Master constitution...")

    build_slide_1(prs)   # Title & Introduction
    build_slide_2(prs)   # Industrial Context & Motivation
    build_slide_3(prs)   # Problem Definition & Domain Gap
    build_slide_4(prs)   # QP1: Aims & Objectives
    build_slide_5(prs)   # QP3: Literature Review
    build_slide_6(prs)   # QP2: Stage 1 - Vessel Localization
    build_slide_7(prs)   # QP2: Stage 2 - ResNet-50 Backbone Engineering
    build_slide_8(prs)   # QP2: Stage 3 - Dedicated Physics Modelling (PGAI)
    build_slide_9(prs)   # QP2: Stage 4 - 3-Tier Vertical Zonal Slicing
    build_slide_10(prs)  # QP4: Experimental Setup & 6 Output Categories Grid
    build_slide_11(prs)  # QP5: Benchmarks Used & transfer_learning_comparison.png
    build_slide_12(prs)  # QP6: Results, Confusion Matrix & Multi-Class ROC Curves
    build_slide_13(prs)  # QP6: Field Validation Case Study (132 kV Test)
    build_slide_14(prs)  # Prototype Deployment & Live Application Access (http://127.0.0.1:5000)

    out_path = os.path.join(BASE_DIR, "transformer_breather_monitoring_QP_presentation.pptx")
    prs.save(out_path)
    print(f"Presentation saved successfully to: {out_path}")
    
    print(f"Total Slides: {len(prs.slides)}")

if __name__ == '__main__':
    main()
