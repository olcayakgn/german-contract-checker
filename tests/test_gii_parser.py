from pathlib import Path

import pytest

from contract_checker.ingest.gii_parser import parse_gii_xml
from contract_checker.ingest.sources import LawSource

FIXTURE = Path(__file__).parent / "fixtures" / "mini_bgb.xml"

BGB_TENANCY = LawSource(
    "bgb", "BGB", "Bürgerliches Gesetzbuch", ("tenancy",), include=((535, 580),)
)
BGB_ALL = LawSource("bgb", "BGB", "Bürgerliches Gesetzbuch", ("tenancy",), include=None)


@pytest.fixture(scope="module")
def xml_bytes() -> bytes:
    return FIXTURE.read_bytes()


def test_statute_metadata(xml_bytes):
    law = parse_gii_xml(xml_bytes, BGB_TENANCY, retrieved_at="2026-10-28")
    assert law.jurabk == "BGB"
    assert law.title_long == "Bürgerliches Gesetzbuch"
    assert law.version_note.startswith("Zuletzt geändert durch Art. 1 G v. 1.1.2026")


def test_scope_filter_and_repealed(xml_bytes):
    law = parse_gii_xml(xml_bytes, BGB_TENANCY)
    ids = [p.id for p in law.provisions]
    assert ids == ["BGB-551", "BGB-556a"]  # § 433 out of range, § 557b repealed, Anlage not a §
    assert "§ 557b" in law.skipped
    assert "Inhaltsübersicht" in law.skipped
    assert "Anlage 1" in law.skipped


def test_whole_statute_keeps_annex(xml_bytes):
    law = parse_gii_xml(xml_bytes, BGB_ALL)
    ids = [p.id for p in law.provisions]
    assert ids == ["BGB-551", "BGB-556a", "BGB-433", "BGB-Anlage-1"]
    annex = law.provisions[-1]
    assert annex.label == "Anlage 1"
    assert annex.source_url.endswith("/anlage_1.html")


def test_section_record_fields(xml_bytes):
    law = parse_gii_xml(xml_bytes, BGB_TENANCY, retrieved_at="2026-10-28")
    p = law.provisions[0]
    assert p.section == "551"
    assert p.label == "§ 551"
    assert p.title == "Begrenzung und Anlage von Mietsicherheiten"
    assert p.citation == "§ 551 BGB"
    assert p.path == [
        "Buch 2 Recht der Schuldverhältnisse",
        "Abschnitt 8 Einzelne Schuldverhältnisse",
        "Untertitel 2 Mietverhältnisse über Wohnraum",
    ]
    assert p.source_url == "https://www.gesetze-im-internet.de/bgb/__551.html"
    assert p.doknr == "BJNR001950896BJNE052500377"
    assert p.retrieved_at == "2026-10-28"
    assert p.footnotes.startswith("(+++ § 551")


def test_paragraph_split_and_footnote_refs_dropped(xml_bytes):
    law = parse_gii_xml(xml_bytes, BGB_TENANCY)
    p = law.provisions[0]
    assert [a.num for a in p.paragraphs] == ["1", "2", "4"]
    assert p.paragraphs[0].text.startswith("(1) Hat der Mieter")
    assert "Dreifache der auf einen Monat entfallenden Miete" in p.text
    # <FnR/> removed, surrounding sentences kept and joined
    assert "berechtigt. Die erste Teilzahlung" in p.paragraphs[1].text
    assert "F1" not in p.text


def test_nested_list_rendering(xml_bytes):
    law = parse_gii_xml(xml_bytes, BGB_TENANCY)
    p = next(x for x in law.provisions if x.id == "BGB-556a")
    abs2 = p.paragraphs[1].text.splitlines()
    assert abs2[0] == "(2) Die Vertragsparteien können vereinbaren:"
    assert abs2[1] == "1. dass Betriebskosten nach dem erfassten Verbrauch umgelegt werden,"
    assert abs2[2] == "2. dass eine Änderung des Maßstabs nur durch Erklärung in Textform erfolgt."
    assert abs2[3] == "Eine zum Nachteil des Mieters abweichende Vereinbarung ist unwirksam."


def test_cals_table_rendering(xml_bytes):
    law = parse_gii_xml(xml_bytes, BGB_ALL)
    annex = next(x for x in law.provisions if x.id == "BGB-Anlage-1")
    lines = annex.paragraphs[1].text.splitlines()
    assert lines == ["Formel:", "Q | = 2,5 x V", "V | Volumen in m3", "Dabei gilt:"]
