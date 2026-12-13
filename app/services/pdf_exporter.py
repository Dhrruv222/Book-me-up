"""Publication-grade Illustrated Edition PDF Exporter (ReportLab).

Preserves 100% of the original book text verbatim while seamlessly weaving
character portraits, overview, and full-width cinematic scene illustrations
into a clean literary layout.
"""

from __future__ import annotations

from collections import defaultdict
from html import escape
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.models import BookProject, SceneIllustration


def _scaled_rl_image(image_path: Path, max_w: float, max_h: float) -> RLImage:
    with PILImage.open(image_path) as im:
        iw, ih = im.size
    ratio = min(max_w / max(1, iw), max_h / max(1, ih))
    return RLImage(str(image_path), width=iw * ratio, height=ih * ratio)


def _draw_page_footer(canvas, doc) -> None:
    page_num = canvas.getPageNumber()
    if page_num <= 1:
        return
    canvas.saveState()
    canvas.setFont("Times-Roman", 9)
    canvas.setFillColor(colors.HexColor("#6b655c"))
    canvas.drawCentredString(letter[0] / 2.0, 0.52 * inch, f"— {page_num} —")
    canvas.restoreState()


def export_illustrated_pdf(
    project: BookProject,
    project_dir: Path,
    output_pdf_path: Path,
) -> Path:
    """Build a complete illustrated edition PDF with verbatim narrative text."""
    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_pdf_path),
        pagesize=letter,
        leftMargin=0.95 * inch,
        rightMargin=0.95 * inch,
        topMargin=0.90 * inch,
        bottomMargin=0.88 * inch,
        title=f"{project.title} — Illustrated Edition",
        author=project.author,
    )
    usable_w = letter[0] - doc.leftMargin - doc.rightMargin

    base = getSampleStyleSheet()
    ink = colors.HexColor("#1d1b18")
    muted = colors.HexColor("#5e574d")
    accent = colors.HexColor("#8a6234")

    s_kicker = ParagraphStyle(
        "Kicker",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=12,
        textColor=accent,
        alignment=TA_CENTER,
        spaceAfter=14,
    )
    s_cover_title = ParagraphStyle(
        "CoverTitle",
        parent=base["Title"],
        fontName="Times-Bold",
        fontSize=30,
        leading=36,
        textColor=ink,
        alignment=TA_CENTER,
        spaceAfter=12,
    )
    s_cover_author = ParagraphStyle(
        "CoverAuthor",
        parent=base["Normal"],
        fontName="Times-Italic",
        fontSize=15,
        leading=20,
        textColor=muted,
        alignment=TA_CENTER,
        spaceAfter=24,
    )
    s_overview = ParagraphStyle(
        "Overview",
        parent=base["Normal"],
        fontName="Times-Roman",
        fontSize=11.5,
        leading=17.5,
        textColor=ink,
        alignment=TA_JUSTIFY,
        spaceAfter=12,
    )
    s_section_title = ParagraphStyle(
        "SectionTitle",
        parent=base["Heading1"],
        fontName="Times-Bold",
        fontSize=20,
        leading=25,
        textColor=ink,
        alignment=TA_LEFT,
        spaceBefore=6,
        spaceAfter=14,
    )
    s_char_name = ParagraphStyle(
        "CharName",
        parent=base["Heading3"],
        fontName="Times-Bold",
        fontSize=13,
        leading=16,
        textColor=ink,
        spaceAfter=3,
    )
    s_char_meta = ParagraphStyle(
        "CharMeta",
        parent=base["Normal"],
        fontName="Times-Italic",
        fontSize=9.5,
        leading=13,
        textColor=accent,
        spaceAfter=5,
    )
    s_char_desc = ParagraphStyle(
        "CharDesc",
        parent=base["Normal"],
        fontName="Times-Roman",
        fontSize=10.2,
        leading=14.5,
        textColor=ink,
    )
    s_chapter_title = ParagraphStyle(
        "ChapterTitle",
        parent=base["Heading1"],
        fontName="Times-Bold",
        fontSize=21,
        leading=27,
        textColor=ink,
        alignment=TA_CENTER,
        spaceBefore=12,
        spaceAfter=18,
    )
    s_body = ParagraphStyle(
        "BookBody",
        parent=base["Normal"],
        fontName="Times-Roman",
        fontSize=11.5,
        leading=18.2,
        textColor=ink,
        alignment=TA_JUSTIFY,
        firstLineIndent=16,
        spaceAfter=9,
    )
    s_body_first = ParagraphStyle(
        "BookBodyFirst",
        parent=s_body,
        firstLineIndent=0,
    )
    s_caption = ParagraphStyle(
        "SceneCaption",
        parent=base["Normal"],
        fontName="Times-Italic",
        fontSize=9.5,
        leading=13.5,
        textColor=muted,
        alignment=TA_CENTER,
        spaceBefore=6,
        spaceAfter=16,
    )

    story = []

    # 1. Cover Page
    story.append(Spacer(1, 1.35 * inch))
    story.append(Paragraph("BOOK ME UP &nbsp;•&nbsp; CINEMATIC ILLUSTRATED EDITION", s_kicker))
    story.append(Paragraph(escape(project.title), s_cover_title))
    story.append(Paragraph(f"by {escape(project.author)}", s_cover_author))
    story.append(HRFlowable(width="42%", thickness=1, color=accent, spaceBefore=6, spaceAfter=24))

    if project.spoiler_safe_overview:
        story.append(Paragraph(escape(project.spoiler_safe_overview), s_overview))
    if project.world_overview:
        story.append(Spacer(1, 0.1 * inch))
        story.append(Paragraph(escape(project.world_overview), s_overview))

    story.append(PageBreak())

    # 2. Characters & Visual Identity Gallery
    if project.characters:
        story.append(Paragraph("Dramatis Personae &amp; Visual Identities", s_section_title))
        story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#d6cfc3"), spaceAfter=14))

        for char in project.characters:
            portrait_flowable = Spacer(1.35 * inch, 1.35 * inch)
            if char.canonical_portrait_path:
                abs_p = project_dir / char.canonical_portrait_path
                if abs_p.exists():
                    portrait_flowable = _scaled_rl_image(abs_p, 1.45 * inch, 1.45 * inch)

            meta_line = f"{char.role} • {char.species_or_type.title()}"
            desc_text = char.spoiler_safe_description or char.permanent_physical_traits
            right_col = [
                Paragraph(escape(char.name), s_char_name),
                Paragraph(escape(meta_line), s_char_meta),
                Paragraph(escape(desc_text), s_char_desc),
            ]
            row = Table([[portrait_flowable, right_col]], colWidths=[1.65 * inch, usable_w - 1.65 * inch])
            row.setStyle(
                TableStyle(
                    [
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 0),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 14),
                    ]
                )
            )
            story.append(KeepTogether([row]))

        story.append(PageBreak())

    # Map scenes by (chapter_index, after_paragraph_index)
    scenes_by_anchor: dict[tuple[int, int], list[SceneIllustration]] = defaultdict(list)
    for sc in project.scenes:
        if sc.image_path:
            scenes_by_anchor[(sc.chapter_index, sc.after_paragraph_index)].append(sc)

    # 3. Complete Verbatim Chapters with Seamlessly Integrated Illustrations
    for ch_idx, chapter in enumerate(project.chapters):
        if ch_idx > 0:
            story.append(PageBreak())
        story.append(Paragraph(escape(chapter.title), s_chapter_title))
        story.append(HRFlowable(width="30%", thickness=0.6, color=accent, spaceAfter=18))

        for p_idx, para in enumerate(chapter.paragraphs):
            safe_para = escape(para.text).replace("\n", "<br/>")
            story.append(Paragraph(safe_para, s_body_first if p_idx == 0 else s_body))

            for sc in scenes_by_anchor.get((chapter.index, para.index), []):
                if not sc.image_path:
                    continue
                abs_scene = project_dir / sc.image_path
                if abs_scene.exists():
                    img_flow = _scaled_rl_image(abs_scene, usable_w, 3.85 * inch)
                    cap_text = f"<b>{escape(sc.title)}</b> — {escape(sc.caption)}" if sc.caption else escape(sc.title)
                    story.append(
                        KeepTogether(
                            [
                                Spacer(1, 0.14 * inch),
                                img_flow,
                                Paragraph(cap_text, s_caption),
                            ]
                        )
                    )

    doc.build(story, onFirstPage=_draw_page_footer, onLaterPages=_draw_page_footer)
    return output_pdf_path
