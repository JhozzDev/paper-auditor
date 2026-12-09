"""PDF -> paragraph chunks with page, section, bbox and an explicit scanned-PDF flag.

PyMuPDF is the primary reader; pdfplumber is a fallback when it is unavailable.
OCR is never silently invented: a scanned PDF is reported as such.

Changes in this version:
* Structured abstracts (BACKGROUND / METHODS / RESULTS / CONCLUSIONS on page 1) are
  labelled "Abstract: Results" etc. instead of leaking their last label ("Conclusions")
  into the unheaded introduction that follows.
* When the abstract ends and no "Introduction" heading follows (NEJM style), the next
  paragraph is labelled "Introduction" with meta.section_source == "inferred".
* Paragraphs split across blocks/columns are rejoined through `_clean`, so a hyphenated
  word ("immunother-" + "apy") is de-hyphenated instead of being glued with a space.
  Soft hyphens (U+00AD) and Unicode hyphens are handled.
* `info["truncated"]` / `info["pages_read"]` are set when `max_pages` cuts the PDF.
* `info["path"]` no longer leaks an absolute path.
* `meta["section_source"]` is one of vocabulary | font | abstract | inferred | default.
"""
from __future__ import annotations

import asyncio
import re
import traceback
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
# Structured-abstract labels (NEJM, JAMA, Lancet, BMJ...). Only the first group may *open* an
# abstract on page 1; once open, every label in the set stays inside it.
ABSTRACT_ENTRY = {"background", "objective", "objectives", "purpose", "aims", "importance",
                  "context", "design", "setting"}
ABSTRACT_SUBHEADS = ABSTRACT_ENTRY | {
    "participants", "patients", "methods", "measurements", "main outcome measures",
    "results", "findings", "conclusion", "conclusions", "interpretation", "funding",
}
ABSTRACT_LAST = {"conclusion", "conclusions", "interpretation", "funding"}
TITLE_NOISE = {
    "article", "original article", "review article", "research article", "brief report",
    "editorial", "perspective", "correspondence", "letters", "contents", "abstract",
    "untitled", "microsoft word", "microsoft word - document", "document", "pdf",
    "pdf document", "adobe acrobat document", "unknown",
}
_GENERIC_PREFIX = re.compile(
    r"^(?:(?:original|research|review)\s+article|brief\s+report|editorial)\s*[:.\-–—]?\s*",
    re.IGNORECASE)
MAX_PARA_CHARS = 4000


def _span_bold(span: dict) -> bool:
    return "bold" in (span.get("font") or "").lower() or bool(span.get("flags", 0) & 16)


def _clean(text: str) -> str:
    # De-hyphenate line wraps, including Unicode hyphens and soft hyphens, then drop
    # any leftover soft hyphen ("Medicine \u00adDivision").
    text = re.sub(r"[-\u2010\u2011\u00ad]\s*\n\s*(?=[a-z])", "", text)
    text = text.replace("\u00ad", "")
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
    if word.lower() in HEADINGS or word.lower() in ABSTRACT_SUBHEADS:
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


def _label_heading(name: str, container: str, page_no: int, state: dict) -> tuple[str, str, str]:
    """Resolve a heading to (section, container, source), tracking a structured abstract.

    state["abstract"]: None -> "open" -> "last" -> "closed".
    A structured abstract can only open on page 1 with an entry label (Background, ...);
    inside it, "Methods"/"Results"/"Conclusions" stay "Abstract: ...".
    """
    low = name.strip().lower()
    state["pending_close"] = False
    mode = state["abstract"]
    if low == "abstract":
        state["abstract"] = "open"
        return "Abstract", "Abstract", "vocabulary"
    opens = mode is None and page_no == 1 and low in ABSTRACT_ENTRY
    if low in ABSTRACT_SUBHEADS and (mode in {"open", "last"} or opens):
        state["abstract"] = "last" if (low in ABSTRACT_LAST or mode == "last") else "open"
        return f"Abstract: {name.strip().title()}", "Abstract", "abstract"
    if mode in {"open", "last"}:
        state["abstract"] = "closed"
    section, new_container = _place_heading(name, container)
    return section, new_container, ("vocabulary" if low in HEADINGS else "font")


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


def is_generic_title(title: str) -> bool:
    """True when a PDF metadata title is empty or a journal boilerplate label."""
    raw = re.sub(r"\s+", " ", (title or "")).strip()
    stripped = _GENERIC_PREFIX.sub("", raw).strip(" .:-–—")
    low = stripped.lower()
    if len(low) < 12 or low in TITLE_NOISE:
        return True
    if low.endswith(".pdf") or any(bad in low for bad in ("www.", "doi:", "http://", "https://")):
        return True
    return False


def resolve_title(metadata_title: str, page_title: str) -> tuple[str, str]:
    """Metadata first; largest page-1 line if that is empty or generic."""
    raw = re.sub(r"\s+", " ", (metadata_title or "")).strip()
    stripped = _GENERIC_PREFIX.sub("", raw).strip()
    if raw and not is_generic_title(raw):
        chosen = stripped if stripped and not is_generic_title(stripped) else raw
        return chosen[:200], "pdf_metadata"
    page = re.sub(r"\s+", " ", (page_title or "")).strip()
    if page and not is_generic_title(page):
        return page[:200], "page1_largest_line"
    return "", ""


def choose_title(pdf_title: str, folder_name: str) -> str:
    """Last resort after metadata and the page-1 line: the folder name."""
    title = (pdf_title or "").strip()
    if title and not is_generic_title(title):
        return title[:200]
    return (folder_name or "paper")[:200]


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


def _join_lowercase_continuations(chunks: list[Chunk]) -> list[Chunk]:
    """Glue a chunk that resumes in lowercase onto the previous text chunk.

    Two-column and page breaks often split one sentence into two chunks. The
    kept chunk keeps its id; the fragment is not emitted on its own.
    """
    kept: list[Chunk] = []
    for chunk in chunks:
        text = chunk.text.lstrip()
        prev = kept[-1] if kept else None
        if (prev is not None and prev.kind == "text" and chunk.kind == "text"
                and prev.file == chunk.file and text[:1].islower()
                and abs((chunk.page or 0) - (prev.page or 0)) <= 1
                and (prev.section == chunk.section
                     or not re.search(r"[.!?][\"')\]]*$", prev.text.rstrip()))):
            merged = prev.text.rstrip()
            if merged.endswith("-"):
                merged = merged[:-1] + text
            else:
                merged = f"{merged} {text}"
            kept[-1] = prev.model_copy(update={"text": merged})
            continue
        kept.append(chunk)
    return kept


def _column_order(lines: list[tuple], width: float) -> list[tuple]:
    """Two-column pages: read the left column top-to-bottom, then the right.

    Only when most lines are narrower than a full-width line and both halves
    have several lines; otherwise the reader's native order is kept.
    """
    if width <= 0 or len(lines) < 8:
        return lines
    mid = width / 2.0

    def box(line):
        bbox = line[4] if len(line) > 4 else []
        return bbox if len(bbox) >= 4 else [0.0, 0.0, 0.0, 0.0]

    narrow = [line for line in lines if box(line)[2] - box(line)[0] < 0.62 * width]
    if len(narrow) < 0.7 * len(lines):
        return lines
    left = sum(1 for line in narrow if (box(line)[0] + box(line)[2]) / 2.0 < mid)
    right = len(narrow) - left
    if min(left, right) < 4:
        return lines
    return sorted(lines, key=lambda line: (
        0 if (box(line)[0] + box(line)[2]) / 2.0 < mid else 1, box(line)[1]))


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
          counts: dict[tuple[int, str], int], source: str | None = None) -> None:
    for paragraph in _paragraphs(text):
        key = (page_no, _section_slug(section))
        counts[key] = counts.get(key, 0) + 1
        chunks.append(Chunk(
            id=_id_for(paper_id, page_no, section, counts[key], rel_path),
            paper_id=paper_id, kind=kind, text=paragraph, page=page_no,
            section=section, bbox=bbox,
            label=f"p. {page_no} / {section}",
            file=rel_path or "paper.pdf",
            meta={"section_source": source
                  or ("vocabulary" if section.lower() in HEADINGS else "font")},
        ))


def _finalize_page_stats(info: dict) -> None:
    """Fill the scanned-PDF diagnostics shared by both readers."""
    stats = info.get("page_stats") or []
    info["chars_total"] = sum(item["chars"] for item in stats)
    info["pages_with_text"] = sum(item["chars"] >= 50 for item in stats)
    info["pages_scanned"] = sum(item["scanned"] for item in stats)
    pages = max(info.get("pages") or 0, 1)
    info["scanned"] = (info["pages_scanned"] * 2 > pages
                       or info["chars_total"] < 200 * pages)


def _ocr_pages(doc, info: dict, paper_id: str, kind: str, rel_path: str | None,
               counts: dict, chunks: list[Chunk], llm, cfg) -> None:
    """Transcribe rendered pages with the active provider and emit normal chunks."""
    if not info.get("scanned") or llm is None or not getattr(cfg, "ocr_enabled", False):
        return
    # OCR only the affected pages (scanned or almost no native text), never all pages.
    candidates = [item["page"] for item in info.get("page_stats", [])
                  if item.get("scanned") or item.get("chars", 0) < 50]
    limit = max(1, getattr(cfg, "ocr_max_pages", 12))
    pages, info["ocr_omitted"] = candidates[:limit], candidates[limit:]

    async def gather():
        async def one(page_no):
            pixmap = doc[page_no - 1].get_pixmap(dpi=getattr(cfg, "ocr_dpi", 110))
            return page_no, await llm.ocr_page(pixmap.tobytes("png"), page_no)
        return await asyncio.gather(*(one(page_no) for page_no in pages))

    try:
        results = asyncio.run(gather())
    except Exception as exc:
        info["error"] = ((info.get("error") or "") +
                         f" OCR stage failed: {traceback.format_exc()}").strip()
        return
    try:
        for page_no, (text, reason) in results:
            if not text:
                info.setdefault("ocr_failed", []).append(page_no)
                continue
            info["ocr_pages"].append(page_no)
            info.setdefault("ocr_quality", []).append({"page": page_no, "chars": len(text)})
            page = doc[page_no - 1]
            section = "Front matter" if page_no == 1 else "Body"
            for block in re.split(r"\n\s*\n", text):
                lines = [line.strip() for line in block.splitlines() if line.strip()]
                if not lines:
                    continue
                if _is_heading(lines[0]):
                    section = _normalise_heading(lines[0]) or section
                    lines = lines[1:]
                if not lines:
                    continue
                _emit(chunks, paper_id, page_no, section, "\n".join(lines),
                      [0.0, 0.0, float(page.rect.width), float(page.rect.height)],
                      kind, rel_path, counts, "ocr")
    except Exception:
        info["error"] = ((info.get("error") or "") +
                         f" OCR chunking failed: {traceback.format_exc()}").strip()
    info["ocr_applied"] = bool(info["ocr_pages"])


def extract_pdf_chunks(paper_id: str, pdf_path: str | Path, kind: str = "text",
                       rel_path: str | None = None,
                       max_pages: int | None = None,
                       llm=None, cfg=None) -> tuple[list[Chunk], dict]:
    """Read a PDF. Returns chunks plus diagnostics; never raises on a bad file."""
    path = Path(pdf_path)
    info = {"path": rel_path or path.name, "pages": 0, "pages_read": 0, "truncated": False,
            "scanned": False, "title": "", "error": None, "reader": None, "chars": 0,
            "chars_total": 0, "pages_with_text": 0, "pages_scanned": 0,
            "page_stats": [], "ocr_applied": False, "ocr_pages": [], "ocr_omitted": [],
            "ocr_failed": [], "ocr_quality": []}
    try:
        import pymupdf as fitz  # PyMuPDF >= 2.0
    except ImportError:
        try:
            import fitz  # older PyMuPDF
        except ImportError:
            fitz = None
    if fitz is not None:
        return _extract_fitz(paper_id, path, kind, rel_path, max_pages, info, fitz,
                             llm, cfg)
    return _extract_pdfplumber(paper_id, path, kind, rel_path, max_pages, info)


def _extract_fitz(paper_id, path, kind, rel_path, max_pages, info, fitz,
                  llm=None, cfg=None) -> tuple[list[Chunk], dict]:
    chunks: list[Chunk] = []
    info["reader"] = "pymupdf"
    try:
        with fitz.open(str(path)) as doc:
            info["pages"] = doc.page_count
            pages: list[tuple[int, list[tuple]]] = []
            for page_no, page in enumerate(doc, start=1):
                if max_pages and page_no > max_pages:
                    info["truncated"] = True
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
                page_chars = sum(len(text) for text, *_ in lines)
                info["chars"] += page_chars
                image_blocks = [block for block in raw.get("blocks", [])
                                if block.get("type") == 1]
                page_area = abs(page.rect.width * page.rect.height) or 1
                large_image = False
                for block in image_blocks:
                    box = block.get("bbox") or []
                    if len(box) < 4:
                        continue
                    area = abs(box[2] - box[0]) * abs(box[3] - box[1])
                    large_image |= area >= 0.3 * page_area
                info["page_stats"].append(
                    {"page": page_no, "chars": page_chars, "images": len(image_blocks),
                     "scanned": page_chars < 50 and large_image})
                pages.append((page_no, _column_order(lines, float(page.rect.width))))
            info["pages_read"] = len(pages)

            page_title = _page_title(pages[0][1]) if pages else ""
            meta_title = (doc.metadata or {}).get("title", "") or ""
            info["title"], info["title_source"] = resolve_title(meta_title, page_title)
            boiler = _boilerplate(pages)
            section = "Front matter"
            container = ""
            source = "default"
            state = {"abstract": None, "pending_close": False}
            counts: dict[tuple[int, str], int] = {}
            for page_no, lines in pages:
                body = _body_size(lines)
                title_size = max((size for text, size, *_ in lines if len(text) >= 20),
                                 default=0.0)
                if page_no > 1:
                    if state["pending_close"]:
                        # The abstract's last paragraph ended on the previous page.
                        section = container = "Introduction"
                        source = "inferred"
                    elif state["abstract"] in {"open", "last"} and section.startswith("Abstract"):
                        section = container = "Body"  # abstract never closed: stop guessing
                        source = "default"
                    elif section == "Front matter":
                        section = "Body"  # unheaded main text is not front matter
                        source = "default"
                    if state["abstract"] in {"open", "last"}:
                        state["abstract"] = "closed"
                    state["pending_close"] = False
                buffer: list[tuple[str, str, list, str]] = []
                para: list[str] = []

                def flush(para=para, buffer=buffer):
                    if not para:
                        return
                    text = "\n".join(para)  # keep line breaks so _clean can de-hyphenate
                    para.clear()
                    if buffer and buffer[-1][0] == section \
                            and not _ends_sentence(buffer[-1][1]) and text[:1].islower():
                        # Same paragraph continued in another block/column: join with a
                        # newline so _clean can remove a trailing hyphen ("immunother-" "apy").
                        buffer[-1] = (section, f"{buffer[-1][1]}\n{text}",
                                      buffer[-1][2], buffer[-1][3])
                    else:
                        buffer.append((section, text, bbox, source))
                    if (state["abstract"] == "last" and section.startswith("Abstract")
                            and _ends_sentence(text)):
                        state["pending_close"] = True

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
                            section, container, source = _label_heading(
                                _normalise_heading(phrase) or "Body", container, page_no, state)
                            para.append(rest)
                            continue
                    run_in = _run_in_heading(text)
                    if run_in:
                        flush()
                        block_no = None
                        prev_bold = ""
                        heading, text = run_in
                        section, container, source = _label_heading(
                            heading, container, page_no, state)
                        para.append(text)
                        continue
                    # Page 1 font headings are abstract subheads; skip the title line.
                    allow_font = page_no > 1 or size < title_size - 0.2
                    if _is_heading(text, size, bold, body, allow_font):
                        flush()
                        block_no = None
                        prev_bold = ""
                        section, container, source = _label_heading(
                            _normalise_heading(text) or "Body", container, page_no, state)
                        continue
                    extended = re.match(r"^Extended Data (?:Fig|Table)", text)
                    if extended and section != "Extended Data":
                        flush()
                        block_no = None
                        section = container = "Extended Data"
                        source = "inferred"
                    reference = _is_reference(text)
                    if reference and prev_reference and section != "References":
                        flush()
                        block_no = None
                        section = container = "References"
                        source = "inferred"
                    prev_reference = reference
                    if line_block != block_no:
                        flush()
                        block_no = line_block
                        if state["pending_close"]:
                            # The abstract's last paragraph is over and no heading follows:
                            # the unheaded text that comes next is the introduction.
                            section = container = "Introduction"
                            source = "inferred"
                            state["pending_close"] = False
                            state["abstract"] = "closed"
                    para.append(text)
                    prev_bold = text if all_bold and not text.endswith(".") else ""
                flush()
                for sec, text, box, src in buffer:
                    _emit(chunks, paper_id, page_no, sec, text, box, kind, rel_path, counts, src)
            _finalize_page_stats(info)
            _ocr_pages(doc, info, paper_id, kind, rel_path, counts, chunks, llm, cfg)
            chunks = _join_lowercase_continuations(chunks)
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
                    info["truncated"] = True
                    break
                info["pages_read"] = page_no
                text = page.extract_text() or ""
                info["chars"] += len(text)
                info["page_stats"].append(
                    {"page": page_no, "chars": len(text), "images": 0,
                     "scanned": len(text.strip()) < 50})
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
            meta = getattr(pdf, "metadata", None) or {}
            meta_title = meta.get("Title") or meta.get("title") or ""
            info["title"], info["title_source"] = resolve_title(meta_title, info.get("title", ""))
            _finalize_page_stats(info)
            if info.get("pages_scanned"):
                info["error"] = ((info.get("error") or "") +
                                 " scanned pages detected by the fallback reader; "
                                 "OCR requires PyMuPDF").strip()
            chunks = _join_lowercase_continuations(chunks)
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return chunks, info