"""Verbatim book ingestion for .txt, .md, .epub, and .pdf files.

Design guarantee: The original narrative text is NEVER shortened, paraphrased,
or removed. Every paragraph is indexed verbatim so illustrations attach cleanly
between paragraphs without altering the author's prose.
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from bs4 import BeautifulSoup
import fitz  # PyMuPDF

from app.models import BookChapter, BookParagraph

CHAPTER_HEADING_RE = re.compile(
    r"^(?:#{1,3}\s*)?(?:chapter|part|prologue|epilogue|book|act)\b[^\n]{0,120}$",
    re.IGNORECASE,
)


def parse_book_file(file_path: Path, original_filename: str | None = None) -> tuple[str, str, list[BookChapter]]:
    """Parse a book into (title, author, chapters) preserving verbatim text."""
    name = original_filename or file_path.name
    suffix = Path(name).suffix.lower()

    if suffix in {".txt", ".md", ".markdown"}:
        raw_text = _read_text_with_fallback(file_path)
        return _parse_plain_text(raw_text, fallback_title=Path(name).stem)
    if suffix == ".epub":
        return _parse_epub(file_path, fallback_title=Path(name).stem)
    if suffix == ".pdf":
        return _parse_pdf(file_path, fallback_title=Path(name).stem)

    raise ValueError(f"Unsupported book format '{suffix}'. Supported formats: .txt, .md, .epub, .pdf")


def _read_text_with_fallback(file_path: Path) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return file_path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return file_path.read_text(encoding="utf-8", errors="replace")


def _clean_title_from_stem(stem: str) -> str:
    cleaned = re.sub(r"[_\-]+", " ", stem).strip()
    return cleaned.title() if cleaned else "Untitled Book"


def _extract_frontmatter_metadata(lines: list[str], fallback_title: str) -> tuple[str, str, int]:
    """Detect optional title/author header lines without discarding narrative prose."""
    title = _clean_title_from_stem(fallback_title)
    author = "Unknown Author"
    start_idx = 0

    non_empty = [(i, ln.strip()) for i, ln in enumerate(lines[:15]) if ln.strip()]
    if not non_empty:
        return title, author, 0

    first_i, first_line = non_empty[0]
    if first_line.lower().startswith("title:"):
        title = first_line.split(":", 1)[1].strip() or title
        start_idx = first_i + 1
    elif first_line.startswith("# ") and not CHAPTER_HEADING_RE.match(first_line):
        title = first_line[2:].strip() or title
        start_idx = first_i + 1
    elif len(first_line) <= 90 and not CHAPTER_HEADING_RE.match(first_line) and len(non_empty) > 1:
        second_i, second_line = non_empty[1]
        if second_line.lower().startswith("by ") or second_line.lower().startswith("author:"):
            title = first_line
            author = re.sub(r"^(?:by\s+|author:\s*)", "", second_line, flags=re.IGNORECASE).strip() or author
            start_idx = second_i + 1
            return title, author, start_idx

    # Check subsequent header lines for Author: / By ...
    for idx, line in non_empty[1:4]:
        if idx < start_idx:
            continue
        if line.lower().startswith("author:"):
            author = line.split(":", 1)[1].strip() or author
            start_idx = idx + 1
        elif line.lower().startswith("by ") and len(line) <= 80:
            author = line[3:].strip() or author
            start_idx = idx + 1

    return title, author, start_idx


def _split_paragraphs_verbatim(block_text: str) -> list[BookParagraph]:
    """Split text into paragraphs on blank lines, preserving exact paragraph text."""
    raw_blocks = re.split(r"\n\s*\n+", block_text.strip())
    paragraphs: list[BookParagraph] = []
    for raw in raw_blocks:
        # Preserve internal line text cleanly without removing words
        text = raw.strip()
        if text:
            paragraphs.append(BookParagraph(index=len(paragraphs), text=text))
    return paragraphs


def _parse_plain_text(raw_text: str, fallback_title: str) -> tuple[str, str, list[BookChapter]]:
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    title, author, start_idx = _extract_frontmatter_metadata(lines, fallback_title)
    body_lines = lines[start_idx:]

    chapters: list[BookChapter] = []
    current_title: str | None = None
    current_buffer: list[str] = []

    def flush_chapter() -> None:
        nonlocal current_buffer, current_title
        body = "\n".join(current_buffer).strip()
        if not body:
            current_buffer = []
            return
        paras = _split_paragraphs_verbatim(body)
        if paras:
            ch_title = current_title or (f"Chapter {len(chapters) + 1}" if chapters else "Chapter 1")
            chapters.append(BookChapter(index=len(chapters), title=ch_title, paragraphs=paras))
        current_buffer = []

    for line in body_lines:
        stripped = line.strip()
        if stripped and CHAPTER_HEADING_RE.match(stripped) and len(stripped) <= 120:
            flush_chapter()
            current_title = re.sub(r"^#{1,3}\s*", "", stripped).strip()
        else:
            current_buffer.append(line)

    flush_chapter()

    if not chapters:
        paras = _split_paragraphs_verbatim(normalized)
        if not paras:
            raise ValueError("The uploaded file contains no readable text.")
        chapters = [BookChapter(index=0, title="Chapter 1", paragraphs=paras)]

    # If a single very long chapter had no headings, segment cleanly into reading sections
    # without deleting or modifying a single word.
    if len(chapters) == 1 and len(chapters[0].paragraphs) > 35:
        all_paras = chapters[0].paragraphs
        chunk_size = 20
        segmented: list[BookChapter] = []
        for start in range(0, len(all_paras), chunk_size):
            chunk = all_paras[start : start + chunk_size]
            reindexed = [BookParagraph(index=i, text=p.text) for i, p in enumerate(chunk)]
            segmented.append(
                BookChapter(
                    index=len(segmented),
                    title=f"Section {len(segmented) + 1}",
                    paragraphs=reindexed,
                )
            )
        chapters = segmented

    return title, author, chapters


def _parse_epub(file_path: Path, fallback_title: str) -> tuple[str, str, list[BookChapter]]:
    title = _clean_title_from_stem(fallback_title)
    author = "Unknown Author"
    chapters: list[BookChapter] = []

    with zipfile.ZipFile(file_path, "r") as zf:
        # Locate OPF package via META-INF/container.xml
        opf_path = None
        if "META-INF/container.xml" in zf.namelist():
            container_xml = ET.fromstring(zf.read("META-INF/container.xml"))
            for elem in container_xml.iter():
                if elem.tag.endswith("rootfile") and "full-path" in elem.attrib:
                    opf_path = elem.attrib["full-path"]
                    break

        spine_files: list[str] = []
        if opf_path and opf_path in zf.namelist():
            opf_dir = str(Path(opf_path).parent).replace("\\", "/")
            opf_root = ET.fromstring(zf.read(opf_path))

            # Metadata
            for elem in opf_root.iter():
                tag = elem.tag.lower()
                if tag.endswith("title") and elem.text and elem.text.strip():
                    title = elem.text.strip()
                elif tag.endswith("creator") and elem.text and elem.text.strip():
                    author = elem.text.strip()

            manifest: dict[str, str] = {}
            for elem in opf_root.iter():
                if elem.tag.endswith("item") and "id" in elem.attrib and "href" in elem.attrib:
                    href = elem.attrib["href"]
                    full = f"{opf_dir}/{href}" if opf_dir and opf_dir != "." else href
                    manifest[elem.attrib["id"]] = full

            for elem in opf_root.iter():
                if elem.tag.endswith("itemref") and "idref" in elem.attrib:
                    target = manifest.get(elem.attrib["idref"])
                    if target and target in zf.namelist():
                        spine_files.append(target)

        if not spine_files:
            spine_files = sorted(
                n for n in zf.namelist() if n.lower().endswith((".xhtml", ".html", ".htm"))
            )

        for item_name in spine_files:
            html_bytes = zf.read(item_name)
            soup = BeautifulSoup(html_bytes, "html.parser")
            heading = soup.find(["h1", "h2", "h3"])
            ch_title = heading.get_text(" ", strip=True) if heading else f"Chapter {len(chapters) + 1}"

            p_tags = soup.find_all("p")
            paras: list[BookParagraph] = []
            for p in p_tags:
                txt = p.get_text(" ", strip=True)
                if txt:
                    paras.append(BookParagraph(index=len(paras), text=txt))

            if not paras:
                fallback_txt = soup.get_text("\n\n", strip=True)
                paras = _split_paragraphs_verbatim(fallback_txt)

            if paras:
                chapters.append(BookChapter(index=len(chapters), title=ch_title, paragraphs=paras))

    if not chapters:
        raise ValueError("Could not extract readable chapters from EPUB file.")

    return title, author, chapters


def _parse_pdf(file_path: Path, fallback_title: str) -> tuple[str, str, list[BookChapter]]:
    doc = fitz.open(file_path)
    try:
        meta = doc.metadata or {}
        pdf_title = (meta.get("title") or "").strip()
        pdf_author = (meta.get("author") or "").strip()
        pages_text = [page.get_text("text") for page in doc]
    finally:
        doc.close()

    combined = "\n\n".join(t.strip() for t in pages_text if t.strip())
    if not combined.strip():
        raise ValueError("The uploaded PDF contains no extractable text (scanned PDFs require OCR).")

    parsed_title, parsed_author, chapters = _parse_plain_text(combined, fallback_title=fallback_title)
    final_title = pdf_title if pdf_title else parsed_title
    final_author = pdf_author if pdf_author else parsed_author
    return final_title, final_author, chapters
