"""Redaction tests. They load the real spaCy German model once per session (a few
seconds), because the point is to verify what actually leaves the machine."""

from pathlib import Path

import pytest

from contract_checker.intake.segment import segment_contract
from contract_checker.redact.engine import (
    DEFAULT_ENTITIES,
    PlaceholderBook,
    Redactor,
    get_analyzer,
    leak_check,
)

FIXTURE = Path(__file__).parent / "fixtures" / "sample_mietvertrag.txt"

PII_IN_FIXTURE = [
    "Jonas Keller",
    "Lena Hartmann",
    "Rosenheimer Straße 88",
    "81669 München",
    "Augustenstraße 5",
    "80333 München",
    "Lindenstraße 14",
    "80331 München",
    "+49 89 4471230",
    "0171 5558821",
    "jonas.keller@example.de",
    "lena.hartmann@example.org",
    "12.03.1991",
    "DE89 3704 0044 0532 0130 00",
    "Immobilien Weber GmbH",
]
MUST_SURVIVE = [
    "1.450,00 EUR",
    "5.800,00 EUR",
    "280,00 EUR",
    "250,00 EUR",
    "vier Monatsgrundmieten",
    "01.12.2026",  # contract start date is not PII and matters legally
    "sechs Monate",
    "78 m²",
    "alle drei Jahre",
    "15 %",
    "Vermieter",
    "Mieterin",
    "Schönheitsreparaturen",
]


@pytest.fixture(scope="module")
def analyzer():
    return get_analyzer()


@pytest.fixture(scope="module")
def redacted(analyzer):
    text = FIXTURE.read_text(encoding="utf-8")
    red = Redactor(analyzer=analyzer)
    clauses = red.redact_clauses(segment_contract(text))
    return red, clauses, "\n".join(c.text for c in clauses)


def test_all_pii_removed(redacted):
    _, _, joined = redacted
    for value in PII_IN_FIXTURE:
        assert value not in joined, value


def test_legally_relevant_content_survives(redacted):
    _, _, joined = redacted
    for value in MUST_SURVIVE:
        assert value in joined, value


def test_placeholders_consistent_across_clauses(redacted):
    _, clauses, _ = redacted
    by = {c.id: c for c in clauses}
    pre = {e.original: e.placeholder for e in by["Präambel"].entities}
    sig = {e.original: e.placeholder for e in by["§ 14"].entities}
    assert pre["Jonas Keller"] == sig["Jonas Keller"] == "[PERSON_1]"
    assert pre["Lena Hartmann"] == sig["Lena Hartmann"] == "[PERSON_2]"
    assert (
        by["§ 14"].text.rstrip().endswith("[PERSON_1] (Vermieter)          [PERSON_2] (Mieterin)")
    )


def test_entity_types_and_lead_ins(redacted):
    _, clauses, _ = redacted
    pre = clauses[0]
    labels = {e.original: e.label for e in pre.entities}
    assert labels["12.03.1991"] == "GEBURTSDATUM"
    assert labels["Rosenheimer Straße 88"] == "ADRESSE"
    assert labels["81669 München"] == "PLZ_ORT"
    assert labels["+49 89 4471230"] == "TELEFON"
    assert "geboren am [GEBURTSDATUM_1]" in pre.text  # lead-in kept, value replaced
    assert "Telefon [TELEFON_1]" in pre.text
    sec3 = next(c for c in clauses if c.id == "§ 3")
    assert "IBAN [IBAN_1]" in sec3.text


def test_no_leaks_reported(redacted):
    red, clauses, _ = redacted
    assert leak_check([c.text for c in clauses], red.book.originals()) == []


def test_leak_check_catches_residual_pii():
    warnings = leak_check(["Kontakt: max@example.com, IBAN DE02120300000000202051"], ["Max Muster"])
    assert any("e-mail" in w for w in warnings) and any("IBAN" in w for w in warnings)
    assert leak_check(["Name [PERSON_1] bleibt"], ["Max Muster"]) == []
    assert leak_check(["Max Muster bleibt"], ["Max Muster"])


def test_manual_terms_and_allowlist(analyzer):
    red = Redactor(analyzer=analyzer, extra_terms=["Projekt Falke"], allowlist={"münchen"})
    r = red.redact("Herr Jonas Keller leitet Projekt Falke in München.")
    assert "[MANUELL_1]" in r.text and "Projekt Falke" not in r.text
    assert "München" in r.text  # allow-listed


def test_ner_false_positives_filtered(analyzer):
    red = Redactor(analyzer=analyzer)
    r = red.redact(
        "Mitvermietet wird der Kellerraum. Dem Mieter werden 2 Haustürschlüssel ausgehändigt."
    )
    assert r.text == r.original  # nothing to redact here
    r2 = red.redact("Der Mieter Herr Müller und Frau Dr. Schmidt-Berger unterschreiben.")
    assert "Müller" not in r2.text and "Schmidt-Berger" not in r2.text


def test_company_address_and_ids(analyzer):
    red = Redactor(analyzer=analyzer)
    r = red.redact(
        "Die Hausverwaltung Nord GmbH & Co. KG, Am Alten Markt 3, 60311 Frankfurt am Main. "
        "Steuer-ID 12 345 678 901. Personalausweis Nr. L01X00T47. Tel. 089/1234567."
    )
    labels = {e.original: e.label for e in r.entities}
    assert labels["Hausverwaltung Nord GmbH & Co. KG"] == "FIRMA"
    assert labels["Am Alten Markt 3"] == "ADRESSE"
    assert labels["60311 Frankfurt am Main"] == "PLZ_ORT"
    assert labels["12 345 678 901"] == "STEUER_ID"
    assert labels["L01X00T47"] == "AUSWEISNUMMER"
    assert labels["089/1234567"] == "TELEFON"


def test_entity_selection_is_respected(analyzer):
    red = Redactor(
        analyzer=analyzer, entities=[e for e in DEFAULT_ENTITIES if e != "EMAIL_ADDRESS"]
    )
    r = red.redact("Mail an jonas.keller@example.de, Tel +49 89 4471230.")
    assert "jonas.keller@example.de" in r.text and "+49 89 4471230" not in r.text


def test_placeholder_book_surname_reuse():
    book = PlaceholderBook()
    assert book.placeholder("PERSON", "Jonas Keller") == "[PERSON_1]"
    assert book.placeholder("PERSON", "Keller") == "[PERSON_1]"
    assert book.placeholder("PERSON", "Lena  Hartmann") == "[PERSON_2]"
    assert book.placeholder("PERSON", "lena hartmann") == "[PERSON_2]"
    assert book.placeholder("EMAIL", "a@b.de") == "[EMAIL_1]"
    assert set(book.originals()) == {"Jonas Keller", "Keller", "Lena  Hartmann", "a@b.de"}
    assert book.spellings["[PERSON_1]"] == ["Jonas Keller", "Keller"]
    assert book.mapping["[PERSON_1]"] == "Jonas Keller"


# ---------------------------------------------------------------- party block / line breaks
UMV_FIXTURE = Path(__file__).parent / "fixtures" / "sample_untermietvertrag.txt"


@pytest.fixture(scope="module")
def untermiet(analyzer):
    red = Redactor(analyzer=analyzer)
    clauses = red.redact_clauses(segment_contract(UMV_FIXTURE.read_text(encoding="utf-8")))
    return red, {c.id: c for c in clauses}


def test_party_block_lines_stay_separate(untermiet):
    """Name, street and PLZ lines each become one placeholder; no newline is eaten and
    nothing from the neighbouring line is pulled into a span."""
    red, by = untermiet
    pre = by["Präambel"].text
    assert "[PERSON_1]\n[ADRESSE_1]\n[PLZ_ORT_1]\n" in pre
    assert "[PERSON_2]\n[ADRESSE_2]\n[PLZ_ORT_2]\n" in pre
    assert red.book.mapping["[PERSON_1]"] == "Kerem Çalışkan"
    assert red.book.mapping["[ADRESSE_1]"] == "Max-Born Strasse 21"
    assert red.book.mapping["[PERSON_2]"] == "Mert Köseoğlu"
    assert red.book.mapping["[ADRESSE_2]"] == "Kolbergstrasse 5 B12"
    for value in red.book.mapping.values():
        assert "\n" not in value and value == value.strip()


def test_bank_block_is_not_one_company(untermiet):
    red, by = untermiet
    sec3 = by["§ 3"].text
    assert "[PERSON_1]\n[FIRMA_1]\nIBAN: [IBAN_1]\nBIC: SSKMDEMMXXX" in sec3
    assert red.book.mapping["[FIRMA_1]"] == "Stadtsparkasse München"


def test_learned_names_and_addresses_recur(untermiet):
    """The parties recur in the bank details, the signature block and the clause
    text (with ß instead of ss) and always get the placeholder from the preamble."""
    red, by = untermiet
    assert "in der [ADRESSE_1] in der ersten Etage" in by["§ 1"].text
    assert by["§ 5"].text.rstrip().endswith("Unterschrift [PERSON_1]\n\nUnterschrift [PERSON_2]")
    joined = "\n".join(c.text for c in by.values())
    for leaked in ["Kerem", "Çalışkan", "Mert", "Köseoğlu", "Max-Born", "Kolberg"]:
        assert leaked not in joined, leaked
    assert "16.10.2020" in joined and "470 Euro" in joined and "München, den 13.10.2020" in joined
    assert leak_check([c.text for c in by.values()], red.book.leak_terms()) == []


def test_noun_before_address_stays(analyzer):
    red = Redactor(analyzer=analyzer)
    r = red.redact("Vermietet wird die Wohnung des Anwesens Lindenstraße 14, 80331 München.")
    assert r.text == "Vermietet wird die Wohnung des Anwesens [ADRESSE_1], [PLZ_ORT_1]."


def test_inline_party_and_title_kept(analyzer):
    red = Redactor(analyzer=analyzer)
    r = red.redact("Mieter: Tolga Aktürk, Max-Born Strasse 21, 80335 München")
    assert r.text == "Mieter: [PERSON_1], [ADRESSE_1], [PLZ_ORT_1]"
    r2 = red.redact(
        "Der Vermieter Herr Keller wohnt in der Rosenheimer Straße 88. Der Keller ist trocken."
    )
    assert (
        r2.text == "Der Vermieter Herr [PERSON_2] wohnt in der [ADRESSE_2]. Der Keller ist trocken."
    )
    r3 = red.redact("Vermieter ist die Immobilien Weber GmbH, vertreten durch Herrn Klaus Weber.")
    assert r3.text == "Vermieter ist die [FIRMA_1], vertreten durch Herrn [PERSON_3]."


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("Max-Born Strasse 21\n80335 München", "Max-Born Strasse 21"),
        ("befindet sich in der Max-Born Straße 21 in der ersten Etage", "Max-Born Straße 21"),
        ("Konrad-Adenauer-Straße 12a, 50667 Köln", "Konrad-Adenauer-Straße 12a"),
        ("Von-der-Tann-Straße 5", "Von-der-Tann-Straße 5"),
        ("Straße des 17. Juni 135, 10623 Berlin", "Straße des 17. Juni 135"),
        ("Herrn Jonas Keller, Rosenheimer Straße 88, 81669 München", "Rosenheimer Straße 88"),
        ("die Wohnung Kaiser Straße 9", "Kaiser Straße 9"),
        ("Unter den Linden 77", "Unter den Linden 77"),
        ("In der Au 5a", "In der Au 5a"),
        ("Berliner Allee 100/102", "Berliner Allee 100/102"),
        ("Kolbergstrasse 5 B12\n80337", "Kolbergstrasse 5 B12"),
        ("beginnt am 16.10.2020 und", None),
        ("Die Miete beträgt 470 Euro", None),
        ("Im Dezember 2020 war", None),
    ],
)
def test_address_pattern(text, want):
    import re

    from contract_checker.redact.recognizers import ADDRESS_PATTERN

    got = [m.group("pii") for m in re.finditer(ADDRESS_PATTERN, text)]
    assert got == ([] if want is None else [want])
