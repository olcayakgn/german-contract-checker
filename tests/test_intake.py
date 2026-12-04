import sys
from pathlib import Path

import pymupdf
import pytest
from PIL import Image

from contract_checker.intake import extract as ex
from contract_checker.intake.extract import clean_text, extract_document, tesseract_available
from contract_checker.intake.segment import segment_contract

FIXTURE = Path(__file__).parent / "fixtures" / "sample_mietvertrag.txt"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from make_sample_contract import scanned_pdf, text_pdf


@pytest.fixture(scope="module")
def contract_text() -> str:
    return FIXTURE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def sample_pdf(contract_text) -> bytes:
    return text_pdf(contract_text.replace("–", "-"))


# ----------------------------------------------------------------------------- cleanup
def test_clean_text_joins_wrapped_lines_but_keeps_structure():
    raw = (
        "§ 7 Kleinreparaturen\n"
        "Die Kosten für kleinere Instandhaltungen an Gegenständen, die dem häufigen Zugriff des Miet-\n"
        "ers unterliegen, trägt der Mieter bis zu einem Betrag von 250,00 EUR je Einzelfall, höchstens\n"
        "jedoch 15 % der Jahresgrundmiete pro Jahr.\n"
        "(1) Erster Absatz endet hier.\n"
        "(2) Zweiter Absatz.\n"
        "zwischen\n"
        "Herrn Jonas Keller\n"
    )
    out = clean_text(raw)
    lines = out.split("\n")
    assert lines[0] == "§ 7 Kleinreparaturen"  # heading not joined with body
    assert "des Mieters unterliegen" in lines[1]  # hyphenation repaired
    assert lines[1].endswith("pro Jahr.")  # wrapped sentence joined
    assert lines[2].startswith("(1)") and lines[3].startswith("(2)")  # markers kept
    assert lines[4] == "zwischen" and lines[5] == "Herrn Jonas Keller"  # short lines kept


# ----------------------------------------------------------------------------- segmentation
def test_segment_fixture_contract(contract_text):
    clauses = segment_contract(contract_text)
    ids = [c.id for c in clauses]
    assert ids == ["Präambel"] + [f"§ {i}" for i in range(1, 15)]
    by = {c.id: c for c in clauses}
    assert by["§ 5"].heading == "Mietsicherheit"
    assert "vier Monatsgrundmieten" in by["§ 5"].text
    assert by["§ 9"].text.startswith("(1) Die Kündigungsfrist")
    assert "Jonas Keller" in by["Präambel"].text
    assert [c.index for c in clauses] == list(range(15))


def test_segment_numbered_styles():
    text = (
        "1. Vertragsgegenstand\nText eins.\n"
        "2. Laufzeit\nText zwei.\n2.1 Beginn\nText zwei eins.\n"
        "Artikel 3 Zahlung\nText drei.\n"
        "IV. Sonstiges\nText vier.\n"
        "1. Dies ist ein Satz, der mit einer Zahl beginnt, aber eine Aufzählung im Text ist.\n"
    )
    ids = [c.id for c in segment_contract(text)]
    assert ids == ["1", "2", "2.1", "Artikel 3", "IV"]


def test_segment_fallback_without_numbering():
    text = "\n\n".join(f"Absatz {i} " + "wort " * 60 for i in range(8))
    clauses = segment_contract(text)
    assert len(clauses) >= 2
    assert all(c.id.startswith("Abschnitt") for c in clauses)


def test_long_clause_is_split():
    text = "§ 1 Lang\n" + "\n".join(f"({i}) " + "x" * 300 for i in range(1, 13))
    clauses = segment_contract(text, max_chars=1000)
    assert [c.id for c in clauses][:2] == ["§ 1 (1/4)", "§ 1 (2/4)"]
    assert all(c.chars <= 1000 for c in clauses)


# ----------------------------------------------------------------------------- extraction
def test_pdf_text_layer_extraction(sample_pdf):
    doc = extract_document(sample_pdf, "vertrag.pdf")
    assert len(doc.pages) == 2 and all(p.method == "text" for p in doc.pages)
    assert doc.mean_confidence is None and "text layer" in doc.summary()
    assert "§ 12 Vermittlungsgebühr" in doc.text
    assert [c.id for c in segment_contract(doc.text)][-1] == "§ 14"


def test_unsupported_type():
    with pytest.raises(ValueError):
        extract_document(b"abc", "vertrag.docx")


def _ocr_lang() -> str | None:
    for lang in ("deu", "eng"):
        if tesseract_available(lang):
            return lang
    return None


def test_whitespace_drawn_over_text_does_not_split_words():
    """Word processors export stray whitespace runs on top of the visible text; a wide
    space glyph covering "in" must not turn it into "i n"."""
    doc = pymupdf.open()
    page = doc.new_page()
    text = "Die Kaution in Höhe von 470 Euro ist fällig. " * 2
    page.insert_text((72, 100), text.strip(), fontsize=11)
    width = pymupdf.get_text_length("Die Kaution ", fontsize=11)
    page.insert_text((72 + width, 100), "    ", fontsize=11)  # overlay covering "in"
    page.insert_text((72, 100), "Die", fontsize=11)  # the same glyphs drawn twice (fake bold)
    out = extract_document(doc.tobytes(), "overlay.pdf").text
    assert "Kaution in Höhe von 470 Euro" in out
    assert "i n" not in out and "DDie" not in out and "Diie" not in out


@pytest.mark.skipif(_ocr_lang() is None, reason="tesseract not installed")
def test_ocr_scanned_pdf_and_image(sample_pdf, monkeypatch):
    monkeypatch.setattr(ex.settings, "tesseract_lang", _ocr_lang())
    scan, png = scanned_pdf(sample_pdf, dpi=150)
    doc = extract_document(scan, "scan.pdf")
    assert all(p.method == "ocr" for p in doc.pages)
    assert doc.mean_confidence and doc.mean_confidence > 60
    assert "Mietvertrag" in doc.text and "Kleinreparaturen" in doc.text
    assert "§ 5" in [c.id for c in segment_contract(doc.text)]

    img_doc = extract_document(png, "page1.png")
    assert img_doc.pages[0].method == "ocr" and "Mietsache" in img_doc.text


def test_force_ocr_on_text_pdf(sample_pdf, monkeypatch):
    if _ocr_lang() is None:
        pytest.skip("tesseract not installed")
    monkeypatch.setattr(ex.settings, "tesseract_lang", _ocr_lang())
    doc = extract_document(sample_pdf, "vertrag.pdf", force_ocr=True)
    assert doc.ocr_pages == 2


def test_prepare_for_ocr_upscales_small_images():
    small = Image.new("RGB", (600, 300), "white")
    prepared = ex._prepare_for_ocr(small)
    assert prepared.mode == "L" and prepared.width >= 1500


def test_pymupdf_version_has_jpeg_export():
    pix = pymupdf.open().new_page().get_pixmap(dpi=20)
    assert pix.tobytes("jpeg", jpg_quality=50)


# ----------------------------------------------------------------------------- justified text
def _justified_pdf() -> bytes:
    """Paragraph written word by word with stretched gaps, as Word/LibreOffice export justified text."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 80), "§ 1 (Mietsache)", fontsize=11)
    lines = [
        "Die Wohnung des Hauptmieters befindet sich in der Max-Born Strasse 21 in der ersten",
        "Etage. Es wird ein Raum zu Wohnzwecken und zur ausschließlichen Nutzung an den",
        "Untermieter vermietet. Der Vermieter hat der Untervermietung schriftlich",
        "zugestimmt.",
    ]
    y = 110
    for ln in lines:
        words = ln.split(" ")
        total = sum(pymupdf.get_text_length(w, fontsize=11) for w in words)
        gap = (450 - total) / max(1, len(words) - 1) if ln != lines[-1] else 3
        x = 72
        for w in words:
            page.insert_text((x, y), w, fontsize=11)
            x += pymupdf.get_text_length(w, fontsize=11) + gap + 1
        y += 14
    page.insert_text((72, y + 14), "Die gesamte Wohnung besteht aus:", fontsize=11)
    page.insert_text(
        (72, y + 28), "einem Zimmer, einer Küche, einem Bad mit WC und Dusche.", fontsize=11
    )
    page.insert_text((72, y + 56), "§ 2 (Mietdauer)", fontsize=11)
    page.insert_text(
        (72, y + 70),
        "Das Untermietverhältnis beginnt am 16.10.2020 und endet am 16.11.2020.",
        fontsize=11,
    )
    return doc.tobytes()


def test_justified_text_layer_is_rebuilt_into_paragraphs():
    doc = extract_document(_justified_pdf(), "just.pdf")
    lines = doc.text.splitlines()
    assert "Der" not in lines and "vermietet." not in lines  # no one-word lines
    para = next(ln for ln in lines if ln.startswith("Die Wohnung des Hauptmieters"))
    assert "Max-Born Strasse 21 in der ersten Etage." in para
    assert para.endswith("Untervermietung schriftlich zugestimmt.")
    assert "§ 1 (Mietsache)" in lines and "§ 2 (Mietdauer)" in lines
    ids = [c.id for c in segment_contract(doc.text)]
    assert ids == ["§ 1", "§ 2"]


@pytest.mark.skipif(_ocr_lang() is None, reason="tesseract not installed")
def test_justified_scan_is_rebuilt_into_paragraphs(monkeypatch):
    monkeypatch.setattr(ex.settings, "tesseract_lang", _ocr_lang())
    scan, _ = scanned_pdf(_justified_pdf(), dpi=200)
    doc = extract_document(scan, "just_scan.pdf")
    lines = doc.text.splitlines()
    assert "Der" not in lines and "Vermieter" not in lines
    assert any("Vermieter hat der Untervermietung" in ln for ln in lines)
    assert doc.pages[0].words and len({w.line for w in doc.pages[0].words}) >= 7  # visual lines


def test_a_date_at_the_start_of_a_wrapped_line_is_not_a_heading():
    from contract_checker.intake.segment import looks_like_heading

    assert not looks_like_heading("31.03. des folgenden Kalenderjahres gewährt und genommen.")
    assert not looks_like_heading("01.02.2027 beginnt das Arbeitsverhältnis.")
    assert looks_like_heading("7.1 Vergütung") and looks_like_heading("12.10 Urlaub")
