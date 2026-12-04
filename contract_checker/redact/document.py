"""Visual redaction of the uploaded document itself.

Two paths, both local:

* PDFs with a text layer: PyMuPDF redaction annotations. The matched text is
  physically removed from the content stream (not just covered) and a black box
  with the placeholder label is drawn in its place.
* Scans and images: the OCR word boxes of each page are matched against the
  redacted values and painted over; the output pages are new images, so no
  original pixels survive under the box.

In both cases the result is verified: the redacted PDF is re-read (text layer)
or re-OCR'd (scans) and checked for every original value.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import pymupdf
from PIL import Image, ImageDraw, ImageFont, ImageSequence

from ..config import settings
from ..intake.extract import (
    ExtractedDocument,
    HiddenSpan,
    OcrWord,
    _prepare_for_ocr,
    ocr_image,
)

PREVIEW_DPI = 110
MAX_PREVIEW_PAGES = 30
BOX_PAD_PX = 3


@dataclass
class RedactedDocument:
    pdf: bytes  # always a PDF, also for image uploads
    previews: list[bytes] = field(default_factory=list)  # PNG per page
    hits: dict[str, int] = field(default_factory=dict)  # original value -> boxes drawn
    not_found: list[str] = field(default_factory=list)  # values with no box anywhere
    residual: list[str] = field(default_factory=list)  # values still readable after redaction
    method: str = "text"  # 'text' | 'image'

    @property
    def verified(self) -> bool:
        return not self.residual


# --------------------------------------------------------------------------- helpers
def _variants(value: str) -> list[str]:
    """Search strings for one value: as is, whitespace-collapsed, without spaces, per line."""
    v = value.strip()
    out = [v]
    collapsed = re.sub(r"\s+", " ", v)
    if collapsed != v:
        out.append(collapsed)
    nospace = re.sub(r"\s+", "", v)
    if nospace != collapsed and len(nospace) >= 8:
        out.append(nospace)
    out.extend(ln.strip() for ln in v.splitlines() if len(ln.strip()) >= 4 and ln.strip() != v)
    return out


Mapping = dict[str, "str | list[str]"]  # placeholder -> original, or every spelling seen


def _spellings(mapping: Mapping) -> dict[str, list[str]]:
    """Normalise the redactor's mapping: each placeholder maps to all spellings that
    were replaced by it ("Max-Born Strasse 21" and "Max-Born Straße 21", "Jonas Keller"
    and "Keller"), so the visual redaction hides every one of them."""
    return {ph: [v] if isinstance(v, str) else list(v) for ph, v in mapping.items()}


def _norm_token(tok: str) -> str:
    return re.sub(r"[^0-9a-zäöüß@]", "", tok.lower())


def _render_previews(pdf_bytes: bytes) -> list[bytes]:
    previews: list[bytes] = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        for i, page in enumerate(doc):
            if i >= MAX_PREVIEW_PAGES:
                break
            previews.append(page.get_pixmap(dpi=PREVIEW_DPI).tobytes("png"))
    return previews


def _residual_values(text: str, originals: list[str]) -> list[str]:
    flat = re.sub(r"\s+", " ", text).lower()
    flat_nospace = flat.replace(" ", "")
    found = []
    for v in originals:
        c = re.sub(r"\s+", " ", v.strip()).lower()
        if len(c) >= 4 and (c in flat or c.replace(" ", "") in flat_nospace):
            found.append(v)
    return found


# --------------------------------------------------------------------------- text-layer PDFs
def redact_pdf_text(
    data: bytes, mapping: Mapping, hidden: list[HiddenSpan] | None = None
) -> RedactedDocument:
    """`mapping` is placeholder -> original (or all spellings), as kept by the
    redactor's PlaceholderBook."""
    result = RedactedDocument(pdf=b"", method="text")
    spellings = _spellings(mapping)
    values = [v for vs in spellings.values() for v in vs]
    hits: dict[str, int] = dict.fromkeys(values, 0)
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            for placeholder, originals in spellings.items():
                rects: list[pymupdf.Rect] = []
                for original in originals:
                    found: list[pymupdf.Rect] = []
                    for variant in _variants(original):
                        found = page.search_for(variant)
                        if found:
                            break
                    hits[original] += len(found)
                    rects.extend(found)
                for r in rects:
                    page.add_redact_annot(
                        r,
                        text=placeholder,
                        fill=(0, 0, 0),
                        text_color=(1, 1, 1),
                        fontsize=6,
                        align=1,
                    )
            for span in hidden or []:  # invisible text found at intake: wipe it as well
                for r in page.search_for(span.text[:80]):
                    page.add_redact_annot(r, fill=(0, 0, 0))
            page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE)
        result.pdf = doc.tobytes(garbage=3, deflate=True)
    result.hits = hits
    result.not_found = [v for v, n in hits.items() if n == 0]
    with pymupdf.open(stream=result.pdf, filetype="pdf") as check:
        text = "\n".join(p.get_text() for p in check)
    result.residual = _residual_values(text, values)
    result.previews = _render_previews(result.pdf)
    return result


# --------------------------------------------------------------------------- scans / images
def _match_boxes(words: list[OcrWord], value: str) -> list[tuple[int, int, int, int]]:
    """Boxes (l, t, r, b) of word runs whose normalised text equals the value's."""
    target = _norm_token(value)
    if len(target) < 3:
        return []
    toks = [(_norm_token(w.text), w) for w in words]
    boxes = []
    for start in range(len(toks)):
        acc = ""
        for end in range(start, min(len(toks), start + 12)):
            acc += toks[end][0]
            if not target.startswith(acc):
                break
            if acc == target:
                run = [w for _, w in toks[start : end + 1]]
                # one box per OCR line, so a value wrapped over two lines does not
                # produce a box spanning the whole page width
                for line in sorted({w.line for w in run}):
                    seg = [w for w in run if w.line == line]
                    boxes.append(
                        (
                            min(w.left for w in seg) - BOX_PAD_PX,
                            min(w.top for w in seg) - BOX_PAD_PX,
                            max(w.left + w.width for w in seg) + BOX_PAD_PX,
                            max(w.top + w.height for w in seg) + BOX_PAD_PX,
                        )
                    )
                break
    return boxes


def _paint(img: Image.Image, boxes: list[tuple[int, int, int, int]], label: str) -> None:
    draw = ImageDraw.Draw(img)
    for box in boxes:
        draw.rectangle(box, fill=0)
        try:
            font = ImageFont.load_default(size=max(10, min(18, (box[3] - box[1]) // 2)))
        except TypeError:  # older Pillow without size parameter
            font = ImageFont.load_default()
        draw.text((box[0] + 4, box[1] + 2), label, fill=255, font=font)


def _page_images(data: bytes, filename: str) -> list[Image.Image]:
    name = filename.lower()
    if name.endswith(".pdf"):
        images = []
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            for page in doc:
                pix = page.get_pixmap(dpi=settings.ocr_dpi, colorspace=pymupdf.csGRAY)
                images.append(Image.open(io.BytesIO(pix.tobytes("png"))))
        return images
    with Image.open(io.BytesIO(data)) as im:
        return [frame.copy() for frame in ImageSequence.Iterator(im)]


def redact_scanned(
    data: bytes,
    filename: str,
    extracted: ExtractedDocument,
    mapping: Mapping,
    verify: bool = True,
) -> RedactedDocument:
    """Paint over OCR word boxes. Pages must have been extracted via OCR (words present)."""
    result = RedactedDocument(pdf=b"", method="image")
    spellings = _spellings(mapping)
    values = [v for vs in spellings.values() for v in vs]
    hits: dict[str, int] = dict.fromkeys(values, 0)
    out_pages: list[Image.Image] = []
    for page_img, page in zip(_page_images(data, filename), extracted.pages, strict=False):
        prepared = _prepare_for_ocr(page_img)  # same geometry as the OCR word boxes
        for placeholder, originals in spellings.items():
            for original in originals:
                boxes = _match_boxes(page.words, original)
                if boxes:
                    _paint(prepared, boxes, placeholder)
                    hits[original] += len(boxes)
        out_pages.append(prepared)

    pdf = pymupdf.open()
    for img in out_pages:
        buf = io.BytesIO()
        img.convert("L").save(buf, format="JPEG", quality=80)
        img_doc = pymupdf.open(stream=buf.getvalue(), filetype="jpeg")
        rect = img_doc[0].rect
        page = pdf.new_page(width=rect.width, height=rect.height)
        page.insert_image(rect, stream=buf.getvalue())
    result.pdf = pdf.tobytes()
    pdf.close()

    result.hits = hits
    result.not_found = [v for v, n in hits.items() if n == 0]
    if verify:
        text = "\n".join(ocr_image(img)[0] for img in out_pages)
        result.residual = _residual_values(text, values)
    result.previews = _render_previews(result.pdf)
    return result


# --------------------------------------------------------------------------- dispatcher
def redact_document(
    data: bytes,
    filename: str,
    extracted: ExtractedDocument,
    mapping: Mapping,
    verify_ocr: bool = True,
) -> RedactedDocument:
    """Produce a redacted copy of the upload. Chooses the text-layer path when every page
    came from the text layer, otherwise the image path (word boxes)."""
    if filename.lower().endswith(".pdf") and all(p.method == "text" for p in extracted.pages):
        return redact_pdf_text(data, mapping, extracted.hidden)
    return redact_scanned(data, filename, extracted, mapping, verify=verify_ocr)
