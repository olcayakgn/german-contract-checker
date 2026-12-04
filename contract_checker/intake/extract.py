"""Document → text, entirely on this machine.

PDF pages that carry a usable text layer are read with PyMuPDF. Pages without
one (scans) and image files are rendered/opened and OCR'd with Tesseract. The
result keeps per-page provenance (method + OCR confidence) so the UI can show
how trustworthy the text is before anything else happens to it.
"""

from __future__ import annotations

import io
import re
import shutil
from dataclasses import dataclass, field

import pymupdf
import pytesseract
from PIL import Image, ImageOps, ImageSequence

from ..config import settings
from ..safety.limits import MAX_DOCUMENT_CHARS, MAX_PDF_PAGES, MAX_UPLOAD_MB
from .segment import looks_like_heading

PDF_SUFFIXES = (".pdf",)
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")
MIN_TEXT_LAYER_CHARS = 60  # fewer real characters than this → treat the page as a scan


class OCRUnavailable(RuntimeError):
    pass


class DocumentTooLarge(ValueError):
    pass


@dataclass
class HiddenSpan:
    """Text that is in the PDF but not visible on the page — a classic injection carrier."""

    page: int
    reason: str  # 'white text' | 'tiny font' | 'transparent' | 'off-page'
    text: str


@dataclass
class OcrWord:
    """One OCR token with its box in pixels of the *prepared* image (see `_prepare_for_ocr`)."""

    text: str
    left: int
    top: int
    width: int
    height: int
    conf: float
    line: tuple[int, int, int] = (0, 0, 0)  # (block, paragraph, line) from Tesseract


@dataclass
class PageText:
    number: int  # 1-based
    text: str
    method: str  # 'text' (PDF text layer) | 'ocr'
    confidence: float | None = None  # mean Tesseract word confidence 0–100, OCR pages only
    chars: int = 0
    words: list[OcrWord] = field(default_factory=list)  # OCR pages only, in reading order
    size: tuple[int, int] | None = None  # (width, height) of the prepared OCR image, OCR pages


@dataclass
class ExtractedDocument:
    filename: str
    pages: list[PageText] = field(default_factory=list)
    hidden: list[HiddenSpan] = field(default_factory=list)  # excluded from `text`
    truncated_pages: int = 0  # pages beyond MAX_PDF_PAGES that were not processed

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text.strip())

    @property
    def ocr_pages(self) -> int:
        return sum(1 for p in self.pages if p.method == "ocr")

    @property
    def mean_confidence(self) -> float | None:
        confs = [p.confidence for p in self.pages if p.confidence is not None]
        return sum(confs) / len(confs) if confs else None

    def summary(self) -> str:
        n = len(self.pages)
        parts = [f"{n} page{'s' if n != 1 else ''}"]
        if self.ocr_pages:
            parts.append(f"{self.ocr_pages} via OCR")
            if self.mean_confidence is not None:
                parts.append(f"mean confidence {self.mean_confidence:.0f} %")
        else:
            parts.append("text layer")
        return ", ".join(parts)


# --------------------------------------------------------------------------- text cleanup
_HYPHEN_BREAK = re.compile(r"(\w)-\n(?=[a-zäöüß])")  # "Miet-\nvertrag" → "Mietvertrag"
_MARKER_START = re.compile(
    r"^(§|\(\d+\)|\d+[.)]|[a-z]\)|[IVX]+\.|-|•|Artikel|Art\.|Ziffer)", re.IGNORECASE
)
_SENTENCE_END = (".", ":", ";", "!", "?")
MIN_WRAPPED_LINE = 50  # a line this long without final punctuation is a wrapped sentence


def _join_soft_breaks(text: str) -> str:
    """Join line breaks that only exist because the layout wrapped a sentence.

    A break is kept when the line is short (headings, 'zwischen', signatures),
    ends a sentence, or the next line starts a numbered item.
    """
    lines = text.split("\n")
    out: list[str] = []
    for i, ln in enumerate(lines):
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        out.append(ln)
        if not ln or not nxt:
            out.append("\n")
            continue
        wrapped = (
            len(ln) >= MIN_WRAPPED_LINE
            and not ln.endswith(_SENTENCE_END)
            and not _MARKER_START.match(nxt)
            and not looks_like_heading(ln)
        )
        out.append(" " if wrapped else "\n")
    return "".join(out)


def clean_text(text: str) -> str:
    """Normalise whitespace, join hyphenated and soft line breaks, keep paragraph breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = _HYPHEN_BREAK.sub(r"\1", text)
    text = _join_soft_breaks(text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# --------------------------------------------------------------------------- line geometry
# Text objects in a PDF do not reliably correspond to visual lines: justified
# paragraphs are often written word by word with stretched gaps, which makes
# PyMuPDF (and sometimes Tesseract) report one "line" per word, while tightly
# kerned words may lose the space between them ("Straße67"). Both the text layer
# and OCR therefore go through the same geometric reconstruction: cluster items
# by their vertical centre, order them by x, and derive spaces and paragraph
# breaks from the gaps.
LINE_TOLERANCE = 0.45  # fraction of line height a glyph centre may deviate and still be on the line
SPACE_GAP = 0.16  # horizontal gap, in units of font size, that counts as a word boundary
PARAGRAPH_GAP = 0.6  # vertical gap, in units of line height, that starts a new paragraph


@dataclass
class _Item:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    size: float  # font size (chars) or box height (words)
    ref: object = None  # OcrWord for OCR items

    @property
    def yc(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def h(self) -> float:
        return max(self.y1 - self.y0, 0.1)


def _cluster_lines(items: list[_Item]) -> list[list[_Item]]:
    """Group items into visual lines by vertical position; each line sorted left to right."""
    lines: list[list[_Item]] = []
    centres: list[float] = []
    heights: list[float] = []
    for it in sorted(items, key=lambda i: (i.yc, i.x0)):
        if lines and abs(it.yc - centres[-1]) <= LINE_TOLERANCE * heights[-1]:
            line = lines[-1]
            line.append(it)
            n = len(line)
            centres[-1] += (it.yc - centres[-1]) / n  # running mean keeps the line centred
            heights[-1] = sorted(x.h for x in line)[n // 2]
        else:
            lines.append([it])
            centres.append(it.yc)
            heights.append(it.h)
    for line in lines:
        line.sort(key=lambda i: i.x0)
    return lines


def _line_text(line: list[_Item], glyphs: bool) -> str:
    """Join a line's items. For glyphs, insert spaces where the horizontal gap says so.

    Space glyphs are only trusted when they really sit between their neighbours.
    Word processors export stray whitespace runs drawn over the visible text
    ("i n der" for "in der"), so a space glyph overlapping a letter is ignored and
    the horizontal gap decides. A glyph repeating the previous character at the
    same position (fake bold) is dropped.
    """
    if not glyphs:
        return " ".join(it.text for it in line)
    out: list[str] = []
    prev: _Item | None = None
    spaces: list[_Item] = []
    for it in line:
        if it.text.isspace():
            spaces.append(it)
            continue
        if prev is not None:
            tol = 0.05 * min(it.size, prev.size)
            if it.text == prev.text and abs(it.x0 - prev.x0) <= tol and abs(it.x1 - prev.x1) <= tol:
                continue  # duplicate glyph drawn twice
            gap = it.x0 - prev.x1
            between = any(s.x0 >= prev.x1 - tol and s.x1 <= it.x0 + tol for s in spaces)
            if between or gap > SPACE_GAP * min(it.size, prev.size):
                out.append(" ")
        out.append(it.text)
        prev = it
        spaces = []
    return "".join(out).strip()


def _assemble(lines: list[list[_Item]], glyphs: bool) -> str:
    """Lines to text; a larger-than-usual vertical gap becomes a blank line."""
    out: list[str] = []
    prev_bottom: float | None = None
    prev_h = 0.0
    for line in lines:
        text = _line_text(line, glyphs)
        if not text:
            continue
        top = min(it.y0 for it in line)
        bottom = max(it.y1 for it in line)
        h = sorted(it.h for it in line)[len(line) // 2]
        if prev_bottom is not None and top - prev_bottom > PARAGRAPH_GAP * max(h, prev_h):
            out.append("")
        out.append(text)
        prev_bottom, prev_h = bottom, h
    return "\n".join(out)


# --------------------------------------------------------------------------- OCR
def tesseract_available(lang: str | None = None) -> bool:
    cmd = settings.tesseract_cmd or shutil.which("tesseract")
    if not cmd:
        return False
    try:
        pytesseract.pytesseract.tesseract_cmd = cmd
        langs = pytesseract.get_languages(config="")
    except Exception:  # noqa: BLE001
        return False
    return (lang or settings.tesseract_lang) in langs


def _prepare_for_ocr(img: Image.Image) -> Image.Image:
    img = ImageOps.exif_transpose(img)
    img = img.convert("L")  # greyscale
    if img.width < 1500:  # small photo/scan: upscale so glyphs reach ~300 dpi size
        scale = 1500 / img.width
        img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
    return ImageOps.autocontrast(img)


def ocr_image_detailed(
    img: Image.Image, lang: str | None = None
) -> tuple[str, float | None, list[OcrWord], tuple[int, int]]:
    """OCR one image. Returns (text, mean word confidence, words with boxes, prepared size).

    Word boxes refer to the prepared (greyscale, possibly upscaled) image, which
    `_prepare_for_ocr` reproduces deterministically — that is what the visual
    redaction draws on.
    """
    lang = lang or settings.tesseract_lang
    if settings.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd
    if not tesseract_available(lang):
        raise OCRUnavailable(
            f"Tesseract with language '{lang}' is not available "
            "(brew install tesseract tesseract-lang)."
        )
    prepared = _prepare_for_ocr(img)
    data = pytesseract.image_to_data(prepared, lang=lang, output_type=pytesseract.Output.DICT)
    confs: list[float] = []
    items: list[_Item] = []
    for i, word in enumerate(data["text"]):
        if not word or not word.strip():
            continue
        try:
            c = float(data["conf"][i])
        except (TypeError, ValueError):
            c = -1
        if c >= 0:
            confs.append(c)
        left, top = data["left"][i], data["top"][i]
        width, height = data["width"][i], data["height"][i]
        w = OcrWord(word, left, top, width, height, c)
        items.append(_Item(left, top, left + width, top + height, word, height, w))
    # Visual lines from geometry (not Tesseract's line numbers, which split justified text).
    lines = _cluster_lines(items)
    words: list[OcrWord] = []
    for n, line in enumerate(lines):
        _restore_section_sign(line)
        for it in line:
            it.ref.line = (0, 0, n)
            words.append(it.ref)
    text = clean_text(_assemble(lines, glyphs=False))
    return text, (sum(confs) / len(confs) if confs else None), words, prepared.size


_SECTION_MISREADS = {"8", "$", "&"}
_SECTION_NUMBER = re.compile(r"\d{1,3}[a-z]?\.?")


def _restore_section_sign(line: list[_Item]) -> None:
    """Tesseract's German model reads a heading's '§' as '8', '$' or '&'; put it back.

    Only at the start of a line shaped like a heading ("8 5 Mietsicherheit"), so numbers
    inside sentences are left alone. Without this, scans lose their clause numbering.
    """
    if (
        len(line) >= 3
        and line[0].text in _SECTION_MISREADS
        and _SECTION_NUMBER.fullmatch(line[1].text)
        and line[2].text[:1].isupper()
    ):
        line[0].text = line[0].ref.text = "§"


def ocr_image(img: Image.Image, lang: str | None = None) -> tuple[str, float | None]:
    """OCR one image. Returns (text, mean word confidence)."""
    text, conf, _, _ = ocr_image_detailed(img, lang)
    return text, conf


# --------------------------------------------------------------------------- PDF / images
# --------------------------------------------------------------------------- hidden text
HIDDEN_MIN_FONT_PT = 3.5
WHITE_THRESHOLD = 240  # every RGB channel above this counts as white


def _is_hidden(span: dict, page_rect: pymupdf.Rect) -> str | None:
    text = span.get("text", "")
    if not text.strip():
        return None
    if span.get("alpha", 255) == 0:
        return "transparent"
    if span.get("size", 10) < HIDDEN_MIN_FONT_PT:
        return "tiny font"
    color = int(span.get("color", 0))
    r, g, b = (color >> 16) & 255, (color >> 8) & 255, color & 255
    if min(r, g, b) > WHITE_THRESHOLD:
        return "white text"
    x0, y0, x1, y1 = span.get("bbox", (0, 0, 0, 0))
    if x1 < page_rect.x0 or x0 > page_rect.x1 or y1 < page_rect.y0 or y0 > page_rect.y1:
        return "off-page"
    return None


def _page_text_layer(page: pymupdf.Page, page_no: int) -> tuple[str, list[HiddenSpan]]:
    """Text of a page rebuilt from glyph geometry, with invisible spans removed."""
    items: list[_Item] = []
    hidden: list[HiddenSpan] = []
    for block in page.get_text("rawdict").get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                chars = span.get("chars", [])
                span_text = "".join(ch.get("c", "") for ch in chars)
                reason = _is_hidden({**span, "text": span_text}, page.rect)
                if reason:
                    hidden.append(HiddenSpan(page_no, reason, span_text.strip()[:200]))
                    continue
                size = float(span.get("size", 10) or 10)
                for ch in chars:
                    x0, y0, x1, y1 = ch["bbox"]
                    items.append(_Item(x0, y0, x1, y1, ch["c"], size))
    text = _assemble(_cluster_lines(items), glyphs=True)
    if len(re.sub(r"\s+", "", text)) < MIN_TEXT_LAYER_CHARS:
        return "", hidden
    return text, hidden


def check_size(data: bytes, filename: str) -> None:
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise DocumentTooLarge(f"{filename} is larger than {MAX_UPLOAD_MB} MB")


def extract_pdf(data: bytes, filename: str, force_ocr: bool = False) -> ExtractedDocument:
    check_size(data, filename)
    if not data.lstrip().startswith(b"%PDF"):
        raise ValueError(f"{filename} is not a PDF (missing %PDF header)")
    doc = ExtractedDocument(filename)
    total_chars = 0
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        if pdf.is_encrypted and not pdf.authenticate(""):
            raise ValueError(f"{filename} is password-protected")
        if len(pdf) > MAX_PDF_PAGES:
            doc.truncated_pages = len(pdf) - MAX_PDF_PAGES
        for i, page in enumerate(pdf, start=1):
            if i > MAX_PDF_PAGES:
                break
            layer, hidden = ("", []) if force_ocr else _page_text_layer(page, i)
            doc.hidden.extend(hidden)
            if layer:
                text = clean_text(layer)
            else:
                pix = page.get_pixmap(dpi=settings.ocr_dpi, colorspace=pymupdf.csGRAY)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                text, conf, words, size = ocr_image_detailed(img)
                doc.pages.append(PageText(i, text, "ocr", conf, len(text), words, size))
                total_chars += len(text)
                continue
            doc.pages.append(PageText(i, text, "text", None, len(text)))
            total_chars += len(text)
            if total_chars > MAX_DOCUMENT_CHARS:
                raise DocumentTooLarge(
                    f"{filename} has more than {MAX_DOCUMENT_CHARS:,} characters of text"
                )
    return doc


def extract_image(data: bytes, filename: str) -> ExtractedDocument:
    check_size(data, filename)
    doc = ExtractedDocument(filename)
    with Image.open(io.BytesIO(data)) as im:
        im.verify()  # rejects truncated/forged image files before decoding
    with Image.open(io.BytesIO(data)) as im:
        for i, frame in enumerate(ImageSequence.Iterator(im), start=1):  # multi-page TIFF
            text, conf, words, size = ocr_image_detailed(frame.copy())
            doc.pages.append(PageText(i, text, "ocr", conf, len(text), words, size))
    return doc


def extract_document(data: bytes, filename: str, force_ocr: bool = False) -> ExtractedDocument:
    """Dispatch on file type. Raises ValueError for unsupported files."""
    name = filename.lower()
    if name.endswith(PDF_SUFFIXES):
        return extract_pdf(data, filename, force_ocr=force_ocr)
    if name.endswith(IMAGE_SUFFIXES):
        return extract_image(data, filename)
    raise ValueError(f"Unsupported file type: {filename} (expected PDF or image)")
