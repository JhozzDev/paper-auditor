"""PDF -> paragraph chunks with page, section, bbox and an explicit scanned-PDF flag.

PyMuPDF is the primary reader; pdfplumber is a fallback when it is unavailable.
OCR is never silently invented: a scanned PDF is reported as such.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from ..schema import Chunk
from ..text import split_sentences

HEADINGS = {
    "abstract", "summary", "introduction", "background", "results", "result",
    "discussion", "methods", "method", "materials and methods", "experimental",
    "conclusion", "conclusions", "references", "references and notes",
    "acknowledgements", "acknowledgments", "author contributions",
    "competing interests", "additional information", "online content",
    "supplementary", "supplementary materials", "online methods",
    "statistical analysis", "study design", "data availability", "code availability",
}
TOP_LEVEL = {
    "abstract", "summary", "introduction", "background", "results", "discussion",
    "methods", "materials and methods", "online methods", "conclusion", "conclusions",
    "references", "references and notes", "acknowledgements", "acknowledgments",
    "supplementary", "supplementary materials", "data availability", "code availability",
}
TITLE_NOISE = {
    "article", "original article", "review article", "research article", "brief report",
    "editorial", "perspective", "correspondence", "letters", "contents", "abstract",
}
MAX_PARA_CHARS = 4000


def _span_bold(span: dict) -> bool:
    return "bold" in (span.get("font") or "").lower() or bool(span.get("flags", 0) & 16)


def _clean(text: str) -> str:
    text = re.sub(r"-\n(?=[a-z])", "", text)  # de-hyphenate line wraps
    return re.sub(r"\s+", " ", text).strip()


def _normalise_heading(line: str) -> str:
    text = re.sub(r"^(?:\d+(?:\.\d+)*|[IVX]+)[.)]?\s+", "", line.strip())
    return text.strip(" :")


_RUN_IN = re.compile(r"^([A-Z][A-Za-z][A-Za-z ]{1,40})\.\s+(\S.*)$")


def _run_in_heading(text: str) -> tuple[str, str] | None:
    """Science-style run-in headings: "Discussion. The data resulting..."."""
    match = _RUN_IN.match(text)
    if match and match.group(1).strip().lower() in HEADINGS:
        return match.group(1).strip(), match.group(2)
    return None


def _is_heading(line: str, size: float = 0.0, bold: bool = False,
                body: float = 0.0, allow_font: bool = True) -> bool:
    """Only vocabulary headings or ALL-CAPS section lines.

    Bold title-case lines are usually table headers ("P Value") or figure
    labels; accepting them turned a table header into the section of 20 chunks.
    """
    raw = line.strip()
    if not raw or len(raw) > 90 or len(raw.split()) > 12:
        return False
    if raw.endswith((".", ",", ";", "?")) or ". " in raw:
        return False  # a sentence, or a run-in heading carrying body text
    if any(char.isdigit() for char in raw) or any(char in raw for char in "†‡§%*&#|<>^"):
        return False
    word = _normalise_heading(raw)
    if word.lower() in HEADINGS:
        return True
    if word.lower() in TITLE_NOISE:
        return False
    words = word.split()
    if word.isupper() and 2 <= len(words) <= 6:
        return all(part.isalpha() and len(part) >= 2 for part in words)
    # Bold subsection headings are clearly larger than the body; table headers
    # are bold at body size, so the size gap is what separates them.
    return (allow_font and bold and body > 0 and size >= body + 0.5
            and len(words) >= 2 and word[:1].isupper())


def _ends_sentence(text: str) -> bool:
    return bool(re.search(r"[.!?:;]$", text.rstrip()))


def _body_size(lines: list[tuple]) -> float:
    """Character-weighted mode: figure labels are many lines but few words."""
    weight: Counter[float] = Counter()
    for text, size, *_ in lines:
        if size:
            weight[round(size * 2) / 2] += len(text)
    return weight.most_common(1)[0][0] if weight else 0.0


def _is_reference(text: str) -> bool:
    return bool(re.search(r"\((?:19|20)\d{2}[a-z]?\)", text)) \
        and len(text) > 40 and text.rstrip().endswith(".")


def _place_heading(name: str, container: str) -> tuple[str, str]:
    """Keep the parent section in the label: "Methods: Sequencing strategy"."""
    if name.lower() in TOP_LEVEL:
        return name, name
    return (f"{container}: {name}" if container else name), container


def _section_slug(section: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", section.lower()).strip("-")
    return (slug or "body")[:32]


def _boilerplate(pages: list[tuple[int, list[tuple]]]) -> set[str]:
    """Lines repeated on half the pages are running heads/footers, not content."""
    counts: Counter[str] = Counter()
    for _, lines in pages:
        seen = {re.sub(r"\s+", " ", text).strip().lower()
                for text, *_ in lines if len(text) < 140}
        counts.update(seen)
    threshold = max(3, len(pages) // 2)
    return {text for text, count in counts.items() if count >= threshold}


def _page_title(lines: list[tuple]) -> str:
    """The title is the largest long type on page 1, usually two or three lines.

    Short runs at a huge size are drop caps or journal logos ("T", "Science
    Journals"), so only lines long enough to be prose compete for the title.
    """
    long_lines = [(text, size) for text, size, *_ in lines if len(text) >= 20]
    if not long_lines:
        long_lines = [(text, size) for text, size, *_ in lines if len(text) >= 8]
    if not long_lines:
        return ""
    top = max(size for _, size in long_lines)
    if top < 10:
        return ""
    picked = [text for text, size, *_ in lines
              if abs(round(size, 1) - round(top, 1)) <= 0.2
              and text.strip().lower() not in TITLE_NOISE]
    title = re.sub(r"\s+", " ", " ".join(picked[:5])).strip()
    low = title.lower().strip(" .")
    if len(title) < 15 or low in TITLE_NOISE:
        return ""
    if any(bad in low for bad in ("www.", "doi:", "http://", "https://")):
        return ""
    return title[:200]


def _split_large(text: str, limit: int = MAX_PARA_CHARS) -> list[str]:
    if len(text) <= limit:
        return [text]
    out: list[str] = []
    current = ""
    for part in split_sentences(text):
        if current and len(current) + len(part) + 1 > limit:
            out.append(current.strip())
            current = part
        else:
            current = f"{current} {part}".strip()
    if current:
        out.append(current.strip())
    return out


def _paragraphs(text: str) -> list[str]:
    return [part for part in _split_large(_clean(text)) if len(part) >= 40]


def _id_for(paper_id: str, page_no: int, section: str, idx: int,
            rel_path: str | None) -> str:
    if rel_path:
        return (f"{paper_id}:file:{rel_path}:L{page_no}-{page_no}:"
                f"s{_section_slug(section)}:c{idx}")
    return f"{paper_id}:p{page_no}:s{_section_slug(section)}:c{idx}"


def _emit(chunks: list[Chunk], paper_id: str, page_no: int, section: str,
          text: str, bbox, kind: str, rel_path: str | None,
          counts: dict[tuple[int, str], int]) -> None:
    for paragraph in _paragraphs(text):
        key = (page_no, _section_slug(section))
        counts[key] = counts.get(key, 0) + 1
        chunks.append(Chunk(
            id=_id_for(paper_id, page_no, section, counts[key], rel_path),
            paper_id=paper_id, kind=kind, text=paragraph, page=page_no,
            section=section, bbox=bbox,
            label=f"p. {page_no} / {section}",
            file=rel_path or "paper.pdf",
            meta={"section_source": "vocabulary" if section.lower() in HEADINGS else "font"},
        ))


def extract_pdf_chunks(paper_id: str, pdf_path: str | Path, kind: str = "text",
                       rel_path: str | None = None,
                       max_pages: int | None = None) -> tuple[list[Chunk], dict]:
    """Read a PDF. Returns chunks plus diagnostics; never raises on a bad file."""
    path = Path(pdf_path)
    info = {"path": str(path), "pages": 0, "scanned": False, "title": "", "error": None,
            "reader": None, "chars": 0}
    try:
        import pymupdf as fitz  # PyMuPDF >= 2.0
    except ImportError:
        try:
            import fitz  # older PyMuPDF
        except ImportError:
            fitz = None
    if fitz is not None:
        return _extract_fitz(paper_id, path, kind, rel_path, max_pages, info, fitz)
    return _extract_pdfplumber(paper_id, path, kind, rel_path, max_pages, info)


def _extract_fitz(paper_id, path, kind, rel_path, max_pages, info, fitz) -> tuple[list[Chunk], dict]:
    chunks: list[Chunk] = []
    info["reader"] = "pymupdf"
    try:
        with fitz.open(str(path)) as doc:
            info["pages"] = doc.page_count
            pages: list[tuple[int, list[tuple]]] = []
            for page_no, page in enumerate(doc, start=1):
                if max_pages and page_no > max_pages:
                    break
                try:
                    raw = page.get_text("dict")
                except Exception:
                    raw = {}
                lines: list[tuple] = []
                for block_no, block in enumerate(raw.get("blocks", [])):
                    if block.get("type") != 0:
                        continue  # image block
                    for line in block.get("lines", []):
                        raw_spans = line.get("spans") or []
                        text = "".join(span.get("text", "") for span in raw_spans).strip()
                        if not text:
                            continue
                        spans = [span for span in raw_spans if span.get("text", "").strip()]
                        size = max((span.get("size", 0.0) for span in spans), default=0.0)
                        bold = any(_span_bold(span) for span in spans)
                        all_bold = all(_span_bold(span) for span in spans)
                        head = ""
                        if spans and _span_bold(spans[0]) and not all_bold:
                            head = spans[0].get("text", "").strip()
                            for span in spans[1:]:
                                if not _span_bold(span):
                                    break
                                head = f"{head} {span.get('text', '').strip()}".strip()
                        bbox = [round(float(v), 1) for v in line.get("bbox", [])]
                        lines.append((text, size, bold, block_no, bbox, head, all_bold))
                info["chars"] += sum(len(text) for text, *_ in lines)
                pages.append((page_no, lines))

            if pages:
                info["title"] = _page_title(pages[0][1])
            meta_title = (doc.metadata or {}).get("title", "") or ""
            if not info["title"] and len(meta_title.strip()) >= 15:
                info["title"] = meta_title.strip()[:200]
            boiler = _boilerplate(pages)
            section = "Front matter"
            container = ""
            counts: dict[tuple[int, str], int] = {}
            for page_no, lines in pages:
                body = _body_size(lines)
                title_size = max((size for text, size, *_ in lines if len(text) >= 20),
                                 default=0.0)
                if page_no > 1 and section == "Front matter":
                    section = "Body"  # unheaded main text is not front matter
                buffer: list[tuple[str, str, list]] = []
                para: list[str] = []

                def flush(para=para, buffer=buffer):
                    if not para:
                        return
                    text = "\n".join(para)  # keep line breaks so _clean can de-hyphenate
                    para.clear()
                    if buffer and buffer[-1][0] == section \
                            and not _ends_sentence(buffer[-1][1]) and text[:1].islower():
                        buffer[-1] = (section, f"{buffer[-1][1]} {text}", buffer[-1][2])
                    else:
                        buffer.append((section, text, bbox))

                block_no = None
                prev_bold = ""
                prev_reference = False
                for text, size, bold, line_block, bbox, head, all_bold in lines:
                    if text.isdigit() and len(text) <= 4:
                        continue  # page number
                    if re.sub(r"\s+", " ", text).strip().lower() in boiler:
                        continue
                    if head.endswith(".") and ". " in text:
                        phrase, _, rest = text.partition(". ")
                        label = re.match(r"(?:fig|table|extended data|supplementary)\b",
                                         phrase, re.IGNORECASE)
                        if (rest and not label and len(phrase) <= 90 and phrase[:1].isupper()
                                and 1 <= len(phrase.split()) <= 12):
                            if prev_bold and para and para[-1] == prev_bold:
                                phrase = f"{prev_bold} {phrase}"
                                para.pop()  # heading wrapped onto the previous line
                            flush()
                            block_no = None
                            prev_bold = ""
                            section, container = _place_heading(
                                _normalise_heading(phrase) or section, container)
                            para.append(rest)
                            continue
                    run_in = _run_in_heading(text)
                    if run_in:
                        flush()
                        block_no = None
                        prev_bold = ""
                        heading, text = run_in
                        section, container = _place_heading(heading, container)
                        para.append(text)
                        continue
                    # Page 1 font headings are abstract subheads; skip the title line.
                    allow_font = page_no > 1 or size < title_size - 0.2
                    if _is_heading(text, size, bold, body, allow_font):
                        flush()
                        block_no = None
                        prev_bold = ""
                        section, container = _place_heading(
                            _normalise_heading(text) or section, container)
                        continue
                    extended = re.match(r"^Extended Data (?:Fig|Table)", text)
                    if extended and section != "Extended Data":
                        flush()
                        block_no = None
                        section = container = "Extended Data"
                    reference = _is_reference(text)
                    if reference and prev_reference and section != "References":
                        flush()
                        block_no = None
                        section = container = "References"
                    prev_reference = reference
                    if line_block != block_no:
                        flush()
                        block_no = line_block
                    para.append(text)
                    prev_bold = text if all_bold and not text.endswith(".") else ""
                flush()
                for sec, text, box in buffer:
                    _emit(chunks, paper_id, page_no, sec, text, box, kind, rel_path, counts)
            if info["pages"] and info["chars"] < 50 * info["pages"]:
                info["scanned"] = True
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return chunks, info


def _extract_pdfplumber(paper_id, path, kind, rel_path, max_pages, info) -> tuple[list[Chunk], dict]:
    chunks: list[Chunk] = []
    info["reader"] = "pdfplumber"
    try:
        import pdfplumber
    except ImportError:
        info["error"] = "neither PyMuPDF nor pdfplumber is installed"
        return chunks, info
    try:
        with pdfplumber.open(str(path)) as pdf:
            info["pages"] = len(pdf.pages)
            section = "Front matter"
            counts: dict[tuple[int, str], int] = {}
            for page_no, page in enumerate(pdf.pages, start=1):
                if max_pages and page_no > max_pages:
                    break
                text = page.extract_text() or ""
                info["chars"] += len(text)
                if not info["title"] and text.strip():
                    info["title"] = text.splitlines()[0].strip()[:200]
                current: list[str] = []
                for line in text.splitlines():
                    if _is_heading(line):
                        if current:
                            _emit(chunks, paper_id, page_no, section, "\n".join(current),
                                  list(page.bbox), kind, rel_path, counts)
                            current = []
                        section = _normalise_heading(line) or section
                    else:
                        current.append(line)
                if current:
                    _emit(chunks, paper_id, page_no, section, "\n".join(current),
                          list(page.bbox), kind, rel_path, counts)
            if info["pages"] and info["chars"] < 50 * info["pages"]:
                info["scanned"] = True
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return chunks, info
