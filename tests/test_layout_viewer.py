"""Clause regions on the page and the data handed to the document viewer."""

import sys
from pathlib import Path

import pytest

from contract_checker.analysis.schemas import ClauseAnalysis, Finding
from contract_checker.intake import extract as ex
from contract_checker.intake.extract import OcrWord, PageText, extract_document, tesseract_available
from contract_checker.intake.layout import ClauseRegion, _assign, _Line, base_id, clause_regions
from contract_checker.intake.segment import segment_contract
from contract_checker.ui.viewer import UNANALYSED_COLOR, VERDICT_COLORS, build_regions, legend

FIXTURE = Path(__file__).parent / "fixtures" / "sample_mietvertrag.txt"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from make_sample_contract import scanned_pdf, text_pdf


@pytest.fixture(scope="module")
def sample_pdf() -> bytes:
    return text_pdf(FIXTURE.read_text(encoding="utf-8").replace("–", "-"))


def test_regions_follow_headings_on_text_pdf(sample_pdf):
    doc = extract_document(sample_pdf, "v.pdf")
    clauses = segment_contract(doc.text)
    regs = clause_regions(doc, [c.id for c in clauses], pdf_bytes=sample_pdf)
    by = {}
    for r in regs:
        by.setdefault(r.clause_id, []).append(r)
    assert set(by) == {c.id for c in clauses}  # every clause located
    assert by["Präambel"][0].page == 0 and by["§ 14"][0].page == 1
    assert [r.page for r in by["§ 6"]] == [0, 1]  # § 6 wraps onto page 2
    for r in regs:
        assert 0 <= r.x0 < r.x1 <= 1 and 0 <= r.y0 < r.y1 <= 1
    # clauses appear in document order top to bottom on page 1
    p0 = sorted((r for r in regs if r.page == 0), key=lambda r: r.y0)
    assert [r.clause_id for r in p0] == ["Präambel", "§ 1", "§ 2", "§ 3", "§ 4", "§ 5", "§ 6"]


def test_assign_handles_split_clause_ids_and_unknown_headings():
    lines = [
        _Line(0, "Vorbemerkung", (0.1, 0.05, 0.5, 0.07)),
        _Line(0, "§ 1 Lang", (0.1, 0.10, 0.5, 0.12)),
        _Line(0, "(1) Text", (0.1, 0.13, 0.9, 0.15)),
        _Line(0, "§ 99 Nicht im Vertrag", (0.1, 0.20, 0.9, 0.22)),  # unknown → stays in § 1
        _Line(0, "§ 2 Kurz", (0.1, 0.30, 0.5, 0.32)),
    ]
    regs = _assign(lines, ["Präambel", "§ 1 (1/2)", "§ 1 (2/2)", "§ 2"])
    by = {r.clause_id: r for r in regs}
    assert set(by) == {"Präambel", "§ 1", "§ 2"}
    assert by["§ 1"].y1 > 0.22  # swallowed the unknown heading line
    assert base_id("§ 1 (2/2)") == "§ 1"


def test_ocr_lines_from_words():
    words = [
        OcrWord("§", 10, 10, 8, 12, 90, (0, 0, 1)),
        OcrWord("5", 20, 10, 8, 12, 90, (0, 0, 1)),
        OcrWord("Mietsicherheit", 32, 10, 80, 12, 90, (0, 0, 1)),
        OcrWord("Der", 10, 30, 20, 12, 90, (0, 0, 2)),
        OcrWord("Mieter", 34, 30, 40, 12, 90, (0, 0, 2)),
    ]
    page = PageText(1, "§ 5 Mietsicherheit\nDer Mieter", "ocr", 90, 0, words, (200, 100))
    doc = ex.ExtractedDocument("scan.pdf", [page])
    regs = clause_regions(doc, ["§ 5"])
    assert len(regs) == 1 and regs[0].clause_id == "§ 5" and regs[0].page == 0
    assert regs[0].y1 > 0.4 and regs[0].x1 < 0.7


@pytest.mark.skipif(
    not any(tesseract_available(lang) for lang in ("deu", "eng")), reason="tesseract not installed"
)
def test_regions_on_scanned_pdf(sample_pdf, monkeypatch):
    lang = next(lang for lang in ("deu", "eng") if tesseract_available(lang))
    monkeypatch.setattr(ex.settings, "tesseract_lang", lang)
    scan, _ = scanned_pdf(sample_pdf, dpi=150)
    doc = extract_document(scan, "scan.pdf")
    clauses = segment_contract(doc.text)
    regs = clause_regions(doc, [c.id for c in clauses], pdf_bytes=scan)
    assert {r.clause_id for r in regs} >= {"§ 1", "§ 5", "§ 9", "§ 14"}


def test_build_regions_colours_and_tooltips():
    regs = [ClauseRegion("§ 5", 0, 0.1, 0.5, 0.9, 0.6), ClauseRegion("§ 8", 1, 0.1, 0.2, 0.6, 0.25)]
    results = [
        ClauseAnalysis(
            clause_id="§ 5",
            heading="Mietsicherheit",
            findings=[
                Finding(
                    clause_id="§ 5",
                    verdict="likely_invalid",
                    provision_ids=["BGB-551"],
                    reasoning="Four <monthly> rents exceed the cap " + "x" * 300,
                )
            ],
        )
    ]
    out = build_regions(regs, results, {"§ 5": "Mietsicherheit", "§ 8": "Tierhaltung"})
    assert out[0]["color"] == VERDICT_COLORS["likely_invalid"]
    assert out[0]["label"] == "§ 5 Mietsicherheit — Likely invalid"
    assert out[0]["tooltip"].startswith("Cited: BGB-551. Four &lt;monthly&gt; rents")  # escaped
    assert out[0]["tooltip"].endswith("…") and len(out[0]["tooltip"]) < 300
    assert out[1]["color"] == UNANALYSED_COLOR and "not analysed yet" in out[1]["label"]
    assert len(legend(include_unanalysed=True)) == 5 and len(legend(False)) == 4


def test_lines_are_assigned_in_reading_order_not_stream_order():
    """Placeholder labels drawn into redaction boxes come last in the page's content
    stream; they must still belong to the clause they sit in on the page."""
    from contract_checker.intake.layout import _assign, _Line, _reading_order

    stream = [
        _Line(0, "zwischen", (0.1, 0.15, 0.3, 0.17)),
        _Line(0, "§ 1 (Mietsache)", (0.1, 0.45, 0.4, 0.47)),
        _Line(0, "Die Wohnung …", (0.1, 0.50, 0.9, 0.52)),
        _Line(0, "§ 2 (Mietdauer)", (0.1, 0.70, 0.4, 0.72)),
        _Line(0, "[PERSON_1]", (0.1, 0.20, 0.3, 0.22)),  # appended by apply_redactions
        _Line(0, "[ADRESSE_1]", (0.1, 0.23, 0.3, 0.25)),
    ]
    ordered = _reading_order(stream)
    assert [ln.text for ln in ordered][:3] == ["zwischen", "[PERSON_1]", "[ADRESSE_1]"]
    regions = {r.clause_id: r for r in _assign(ordered, ["Präambel", "§ 1", "§ 2"])}
    assert regions["Präambel"].y1 < regions["§ 1"].y0 < regions["§ 2"].y0
    assert regions["§ 2"].y0 > 0.69  # the party block no longer stretches § 2 upwards
