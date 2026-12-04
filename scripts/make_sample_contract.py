"""Create test documents in data/samples/ from the fixture contracts (a tenancy contract,
sample_wohnraummietvertrag, and an employment contract, sample_arbeitsvertrag). For each:

    <name>.pdf        — PDF with a proper text layer
    <name>_scan.pdf   — the same pages rendered to images (no text layer → OCR)
    <name>_page1.png  — first page as an image

All parties, addresses and account numbers in it are fictional.
"""

from __future__ import annotations

import io
from pathlib import Path

import pymupdf

from contract_checker.config import settings

FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures"


def text_pdf(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)  # A4
    rect = pymupdf.Rect(56, 56, 539, 786)
    remaining = text
    while remaining:
        # insert_textbox returns the unused space (>=0) or a negative overflow; use the
        # story-free approach: fill the box, then drop the lines that fitted.
        lines = remaining.split("\n")
        fitted = 0
        for n in range(len(lines), 0, -1):
            chunk = "\n".join(lines[:n])
            shape = page.new_shape()
            rc = shape.insert_textbox(rect, chunk, fontname="helv", fontsize=10.5, lineheight=1.35)
            if rc >= 0:
                shape.commit()
                fitted = n
                break
        if fitted == 0:  # a single line that does not fit: force it
            shape = page.new_shape()
            shape.insert_textbox(rect, lines[0], fontname="helv", fontsize=10.5)
            shape.commit()
            fitted = 1
        remaining = "\n".join(lines[fitted:]).lstrip("\n")
        if remaining:
            page = doc.new_page(width=595, height=842)
    out = doc.tobytes()
    doc.close()
    return out


def scanned_pdf(pdf_bytes: bytes, dpi: int = 200) -> tuple[bytes, bytes]:
    """Render each page to a greyscale image and wrap the images into a new PDF."""
    src = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    out = pymupdf.open()
    first_png = b""
    for i, page in enumerate(src):
        pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
        jpg = pix.tobytes("jpeg", jpg_quality=70)
        if i == 0:
            first_png = pix.tobytes("png")
        img_doc = pymupdf.open(stream=jpg, filetype="jpeg")
        rect = img_doc[0].rect
        pdf_page = out.new_page(width=rect.width, height=rect.height)
        pdf_page.insert_image(rect, stream=jpg)
    data = out.tobytes()
    out.close()
    src.close()
    return data, first_png


def main() -> None:
    settings.ensure_dirs()
    # The tenancy fixture is written under another name: data/samples/sample_mietvertrag.pdf
    # is the hand-made sublease the README walkthrough uses, and must not be overwritten.
    names = {
        "sample_mietvertrag": "sample_wohnraummietvertrag",
        "sample_arbeitsvertrag": "sample_arbeitsvertrag",
    }
    for fixture, name in names.items():
        text = (FIXTURES / f"{fixture}.txt").read_text(encoding="utf-8")
        pdf = text_pdf(text.replace("–", "-").replace("„", '"').replace("“", '"'))
        (settings.samples_dir / f"{name}.pdf").write_bytes(pdf)
        scan, png = scanned_pdf(pdf)
        (settings.samples_dir / f"{name}_scan.pdf").write_bytes(scan)
        (settings.samples_dir / f"{name}_page1.png").write_bytes(png)
        with pymupdf.open(stream=io.BytesIO(pdf).getvalue(), filetype="pdf") as d:
            print(f"Wrote 3 files for {name} to {settings.samples_dir} ({len(d)} pages)")


if __name__ == "__main__":
    main()
