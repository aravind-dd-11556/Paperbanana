"""Generate a NEET-style PDF from a diagram image + MCQ questions JSON."""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# ── Colour palette (NEET textbook feel) ─────────────────────────────────────
_GREEN   = colors.HexColor("#1a7a4a")   # header / correct-answer accent
_BLUE    = colors.HexColor("#1a3a6a")   # question numbers
_LIGHT   = colors.HexColor("#e8f5e9")   # answer-key row background
_GREY    = colors.HexColor("#f5f5f5")   # option row background
_BORDER  = colors.HexColor("#c8e6c9")

_DIFF_COLOUR = {
    "easy":   colors.HexColor("#2e7d32"),
    "medium": colors.HexColor("#e65100"),
    "hard":   colors.HexColor("#b71c1c"),
}

PAGE_W, PAGE_H = A4
MARGIN = 1.8 * cm


def _styles():
    base = getSampleStyleSheet()

    title = ParagraphStyle(
        "NEETTitle",
        parent=base["Title"],
        fontSize=18,
        textColor=_GREEN,
        spaceAfter=4,
        alignment=TA_CENTER,
        fontName="Helvetica-Bold",
    )
    subtitle = ParagraphStyle(
        "NEETSubtitle",
        parent=base["Normal"],
        fontSize=10,
        textColor=colors.grey,
        spaceAfter=2,
        alignment=TA_CENTER,
    )
    section = ParagraphStyle(
        "NEETSection",
        parent=base["Heading2"],
        fontSize=13,
        textColor=_GREEN,
        spaceBefore=14,
        spaceAfter=6,
        fontName="Helvetica-Bold",
        borderPad=4,
    )
    q_label = ParagraphStyle(
        "NEETQLabel",
        parent=base["Normal"],
        fontSize=11,
        textColor=_BLUE,
        fontName="Helvetica-Bold",
        spaceAfter=2,
    )
    q_body = ParagraphStyle(
        "NEETQBody",
        parent=base["Normal"],
        fontSize=11,
        spaceAfter=4,
        alignment=TA_JUSTIFY,
        leading=15,
    )
    option = ParagraphStyle(
        "NEETOption",
        parent=base["Normal"],
        fontSize=10,
        leading=14,
    )
    explanation = ParagraphStyle(
        "NEETExplanation",
        parent=base["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#555555"),
        leading=13,
        alignment=TA_JUSTIFY,
    )
    ncert = ParagraphStyle(
        "NEETNcert",
        parent=base["Normal"],
        fontSize=8,
        textColor=colors.HexColor("#777777"),
        leading=11,
        spaceAfter=6,
    )
    footer = ParagraphStyle(
        "NEETFooter",
        parent=base["Normal"],
        fontSize=8,
        textColor=colors.grey,
        alignment=TA_CENTER,
    )
    return {
        "title": title,
        "subtitle": subtitle,
        "section": section,
        "q_label": q_label,
        "q_body": q_body,
        "option": option,
        "explanation": explanation,
        "ncert": ncert,
        "footer": footer,
    }


def _make_header_footer(subject: str):
    """Return a header/footer callback with the correct subject label."""
    label = f"PaperBanana · NEET {subject}"

    def _header_footer(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(_GREEN)
        canvas.rect(0, PAGE_H - 0.55 * cm, PAGE_W, 0.55 * cm, fill=1, stroke=0)
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 9)
        canvas.drawCentredString(PAGE_W / 2, PAGE_H - 0.38 * cm, label)

        canvas.setFillColor(colors.grey)
        canvas.setFont("Helvetica", 8)
        canvas.drawCentredString(PAGE_W / 2, 0.6 * cm, f"Page {doc.page}")
        canvas.restoreState()

    return _header_footer


def generate_neet_pdf(
    questions_json: str | Path,
    diagram_image: str | Path | None = None,
    output_pdf: str | Path | None = None,
    subject: str = "Biology",
) -> Path:
    """Generate a NEET-style PDF from a questions JSON file and optional diagram image.

    Args:
        questions_json:  Path to the ``*_questions.json`` produced by NEETPipeline.
        diagram_image:   Path to the PNG/JPG diagram (optional).
        output_pdf:      Where to write the PDF.  Defaults to same dir as JSON,
                         same stem with ``.pdf`` extension.

    Returns:
        Path to the generated PDF.
    """
    questions_json = Path(questions_json)
    data = json.loads(questions_json.read_text())

    if output_pdf is None:
        output_pdf = questions_json.with_suffix(".pdf")
    output_pdf = Path(output_pdf)

    s = _styles()
    doc = SimpleDocTemplate(
        str(output_pdf),
        pagesize=A4,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=MARGIN + 0.6 * cm,   # leave room for the green bar
        bottomMargin=MARGIN,
        title=data.get("topic", "NEET Biology"),
        author="PaperBanana",
    )

    story = []

    # ── Cover / header ────────────────────────────────────────────────────────
    story.append(Spacer(1, 0.4 * cm))
    story.append(Paragraph(data.get("topic", "NEET Biology"), s["title"]))
    story.append(Paragraph(f"NEET {subject} · Diagram-Based MCQ Set", s["subtitle"]))
    story.append(Paragraph(
        f"Source: {data.get('source_question', '')}",
        ParagraphStyle("src", parent=s["subtitle"], fontSize=8, textColor=colors.darkgrey),
    ))
    story.append(Spacer(1, 0.3 * cm))

    # Thin divider
    story.append(Table(
        [[""]],
        colWidths=[PAGE_W - 2 * MARGIN],
        style=TableStyle([("LINEBELOW", (0, 0), (-1, -1), 1.5, _GREEN)]),
    ))
    story.append(Spacer(1, 0.4 * cm))

    # ── Diagram image ─────────────────────────────────────────────────────────
    if diagram_image and Path(diagram_image).exists():
        story.append(Paragraph("Diagram", s["section"]))
        max_w = PAGE_W - 2 * MARGIN
        max_h = 10 * cm
        img = Image(str(diagram_image), width=max_w, height=max_h, kind="proportional")
        # Centre the image in a single-cell table
        img_table = Table([[img]], colWidths=[max_w])
        img_table.setStyle(TableStyle([
            ("ALIGN",       (0, 0), (-1, -1), "CENTER"),
            ("VALIGN",      (0, 0), (-1, -1), "MIDDLE"),
            ("BOX",         (0, 0), (-1, -1), 0.5, _BORDER),
            ("BACKGROUND",  (0, 0), (-1, -1), colors.white),
            ("TOPPADDING",  (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(img_table)
        story.append(Spacer(1, 0.5 * cm))

    # ── Questions ─────────────────────────────────────────────────────────────
    story.append(Paragraph("Multiple Choice Questions", s["section"]))

    questions = data.get("questions", [])
    opt_labels = ("A", "B", "C", "D")

    for q in questions:
        qnum  = q.get("question_number", "?")
        diff  = q.get("difficulty", "medium").lower()
        d_col = _DIFF_COLOUR.get(diff, colors.grey)

        # Question label row with difficulty badge
        label_para = Paragraph(f"Q{qnum}.", s["q_label"])
        diff_para  = Paragraph(
            f'<font color="#{d_col.hexval()[2:].upper()}">'
            f'[{diff.upper()}]</font>',
            ParagraphStyle("diff", parent=s["q_label"], fontSize=9),
        )
        hdr = Table(
            [[label_para, diff_para]],
            colWidths=[1.5 * cm, PAGE_W - 2 * MARGIN - 1.5 * cm],
        )
        hdr.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING",  (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ]))
        story.append(hdr)

        # Question text
        story.append(Paragraph(q.get("question", ""), s["q_body"]))

        # Options
        opts = q.get("options", {})
        for lbl in opt_labels:
            text = opts.get(lbl, "")
            story.append(
                Table(
                    [[Paragraph(f"<b>({lbl})</b>  {text}", s["option"])]],
                    colWidths=[PAGE_W - 2 * MARGIN],
                    style=TableStyle([
                        ("BACKGROUND",    (0, 0), (-1, -1), _GREY),
                        ("LEFTPADDING",   (0, 0), (-1, -1), 8),
                        ("TOPPADDING",    (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [_GREY]),
                    ]),
                )
            )
            story.append(Spacer(1, 0.08 * cm))

        story.append(Spacer(1, 0.6 * cm))

    # ── Answer Key ────────────────────────────────────────────────────────────
    story.append(PageBreak())
    story.append(Paragraph("Answer Key & Explanations", s["section"]))
    story.append(Spacer(1, 0.3 * cm))

    for q in questions:
        qnum    = q.get("question_number", "?")
        correct = q.get("correct_answer", "")
        diff    = q.get("difficulty", "medium").lower()
        expl    = q.get("explanation", "")
        ncert   = q.get("ncert_reference", "")
        d_col   = _DIFF_COLOUR.get(diff, colors.grey)

        # Answer row
        ans_row = Table(
            [[
                Paragraph(f"<b>Q{qnum}</b>", s["q_label"]),
                Paragraph(
                    f'<b>Answer: <font color="#{_GREEN.hexval()[2:].upper()}">'
                    f'({correct})</font></b>',
                    s["q_label"],
                ),
                Paragraph(
                    f'<font color="#{d_col.hexval()[2:].upper()}">[{diff.upper()}]</font>',
                    ParagraphStyle("diff2", parent=s["option"], fontSize=9),
                ),
            ]],
            colWidths=[1.5 * cm, 5 * cm, PAGE_W - 2 * MARGIN - 6.5 * cm],
            style=TableStyle([
                ("BACKGROUND",    (0, 0), (-1, -1), _LIGHT),
                ("TOPPADDING",    (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING",   (0, 0), (-1, -1), 8),
                ("BOX",           (0, 0), (-1, -1), 0.5, _BORDER),
                ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
            ]),
        )
        story.append(ans_row)

        if expl:
            story.append(Paragraph(f"<i>{expl}</i>", s["explanation"]))
        if ncert:
            story.append(Paragraph(f"Reference: {ncert}", s["ncert"]))
        story.append(Spacer(1, 0.5 * cm))

    # ── Build ─────────────────────────────────────────────────────────────────
    hf = _make_header_footer(subject)
    doc.build(story, onFirstPage=hf, onLaterPages=hf)
    return output_pdf
