"""German-specific PII recognizers for Presidio.

Presidio's language-agnostic recognizers cover e-mail, IBAN, phone and credit
cards; spaCy's German NER covers person names, places and organisations. The
recognizers here add the structured formats German contracts actually use
(street + number, postcode + city, "geboren am …", company suffixes, tax ids)
and a post-filter that removes the typical NER false positives.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from presidio_analyzer import (
    AnalysisExplanation,
    EntityRecognizer,
    Pattern,
    PatternRecognizer,
    RecognizerResult,
)
from presidio_analyzer.nlp_engine import NlpArtifacts
from presidio_analyzer.predefined_recognizers import PhoneRecognizer

LANG = "de"

# Horizontal whitespace. The patterns deliberately never run across a line break:
# a party block is "Name / Street No / PLZ Ort" on three lines, and `\s` would glue
# them into one entity ("Tolga Aktürk\nStadtsparkasse München\nIBAN").
_HS = r"[^\S\n]"
_NAME = r"[A-ZÄÖÜ][\wäöüß'’.]*"  # capitalised piece of a proper name: "Max", "Bill", "St."
_LINKER = r"(?:von|der|de|dem|den|des|am|an|auf|zu|zur|zum|im|in|und|op|ter|van)"
_CAP_WORD = r"[A-ZÄÖÜ][a-zäöüß\-]+"  # capitalised then lowercase — excludes "IBAN", "BIC"

# "stra(ß|ss|B|fs)e" also catches the usual OCR misreadings of ß in scans.
STREET_SUFFIX = (
    r"(?:stra(?:ß|ss|B|fs|f3)e|str\.|weg|platz|allee|gasse|ring|damm|ufer|chaussee|steig|pfad|"
    r"markt|hof|promenade|zeile|graben|berg|tor)"
)
_STREET_WORD = (
    r"(?:Stra(?:ß|ss|B|fs|f3)e|Str\.|Weg|Platz|Allee|Gasse|Ring|Damm|Ufer|Chaussee|Steig|Pfad|"
    r"Markt|Hof|Promenade|Zeile|Graben|Bleichen)"
)
_LEAD_IN = (
    r"(?:Am|An der|Im|In der|In den|Auf dem|Auf der|Zum|Zur|Unter den|Hinter dem|Vor dem|Bei der)"
)
# What may precede the street word. Hyphen-joined pieces are always part of the name
# ("Konrad-Adenauer-Straße", "Von-der-Tann-Straße"); space-joined pieces only when
# adjective-like ("Rosenheimer Straße", "Alte Poststraße"), plus at most one free
# capitalised word in front of a bare street word ("Max-Born Straße", "Kaiser Straße").
# German capitalises every noun, so anything looser drags "Wohnung" or "Anwesen" in.
_HYPHEN_PIECE = rf"(?:{_NAME}|{_LINKER})-"
_ADJ_PIECE = rf"[A-ZÄÖÜ][a-zäöüß]+(?:er|e|en|es|sche|schen){_HS}"
_FREE_PIECE = rf"{_NAME}{_HS}"
_COMPOUND = rf"[A-ZÄÖÜ][a-zäöüß]*{STREET_SUFFIX}"  # "Lindenstraße", "Bergweg"
_POST = rf"(?:{_HS}(?:des|der|am){_HS}(?:\d{{1,2}}\.{_HS})?{_NAME})?"  # "Straße des 17. Juni"
# House number: "14", "88a", "12-14", "100/102", "3 L20". Trailing whitespace is never
# part of the match — eating the newline after "Strasse 67" would glue the PLZ line on.
_HOUSE_NO = (
    rf"{_HS}*\d{{1,4}}(?:{_HS}?[a-zA-Z]\b)?(?:{_HS}?[-/–]{_HS}?\d{{1,4}}(?:{_HS}?[a-zA-Z]\b)?)?"
    rf"(?:{_HS}[A-Z]\d{{1,3}}\b)?"
)
_NOT_PLACE = (
    r"(?!(?:Januar|Februar|März|April|Mai|Juni|Juli|August|September|Oktober|November|Dezember|"
    r"Monat|Jahr|Tag|Obergeschoss|Erdgeschoss|Dachgeschoss|Stock|Haus|Zimmer|Raum|Keller)\b)"
)
# "Lindenstraße 14", "Rosenheimer Straße 88a", "Max-Born Strasse 21", "Am Alten Markt 3",
# "Straße des 17. Juni 135", "Unter den Linden 77" — not "am 16.10.2020", "470 Euro".
_ADDRESS_CORE = (
    rf"(?:{_LEAD_IN}{_HS})?(?:{_HYPHEN_PIECE}|{_ADJ_PIECE})*"
    rf"(?:{_COMPOUND}|(?:{_FREE_PIECE})?{_STREET_WORD}){_POST}{_HOUSE_NO}"
    rf"|{_LEAD_IN}{_HS}{_NOT_PLACE}{_NAME}(?:{_HS}{_NOT_PLACE}{_NAME})?{_HS}\d{{1,3}}(?:{_HS}?[a-zA-Z]\b)?"
)
ADDRESS_PATTERN = rf"(?<![\w-])(?P<pii>{_ADDRESS_CORE})(?![\d.,]?\d)"
# "80331 München", "60311 Frankfurt am Main", "D-10115 Berlin"
PLZ_ORT_PATTERN = (
    rf"\b(?P<pii>(?:D-)?\d{{5}}{_HS}+{_CAP_WORD}"
    rf"(?:{_HS}(?:am|an der|im|bei|in der|vor der){_HS}{_CAP_WORD}|{_HS}{_CAP_WORD})?)\b"
)
# Only dates introduced as a birth date — contract dates stay visible to the model.
BIRTHDATE_PATTERN = (
    r"(?:geboren\s+am|geb\.\s*am|geb\.|Geburtsdatum:?|Geb\.-Datum:?)\s*"
    r"(?P<pii>\d{1,2}\.\s?\d{1,2}\.\s?(?:\d{4}|\d{2}))\b"
)
# "Immobilien Weber GmbH", "Stadtsparkasse München", "Hausverwaltung Nord GmbH & Co. KG"
COMPANY_PATTERN = (
    rf"\b(?P<pii>(?!(?:Die|Der|Das|Dem|Den|Des|Eine|Einer|Einem|Einen)\b)"
    rf"(?:[A-ZÄÖÜ][\wäöüß&.\-]*{_HS}){{1,4}}"
    rf"(?:GmbH{_HS}&{_HS}Co\.{_HS}KG|GmbH{_HS}&{_HS}Co\.{_HS}KGaA|GmbH|AG|KGaA|KG|OHG|"
    rf"UG(?:{_HS}\(haftungsbeschränkt\))?|e\.{_HS}?K\.|e\.{_HS}?V\.|eG|GbR|SE|Ltd\.|Inc\.)"
    rf"|(?:{_CAP_WORD}{_HS}){{0,2}}(?:Sparkasse|Stadtsparkasse|Kreissparkasse|Volksbank|"
    rf"Raiffeisenbank|Bausparkasse|Hypothekenbank|Landesbank)(?:{_HS}{_CAP_WORD}){{0,2}})\b"
)
# A contract party as it appears in the preamble. spaCy misses unfamiliar names here
# ("Tolga Aktürk" → only "Aktürk", or "Aktürk\nMax-Born" across the line break), and the
# parties are exactly the names that recur through the whole contract. Two shapes:
#   line form   — a line holding nothing but the name, directly above an address line;
#   inline form — a role word, then the name, then the address on the same line
#                 ("Mieter: Tolga Aktürk, Max-Born Strasse 21").
# Titles stay outside the match, so "Herrn [PERSON_1]" keeps its lead-in.
_TITLE = r"(?:Herrn?|Frau|Hr\.|Fr\.|Dr\.|Prof\.|Dipl\.-Ing\.|Familie|Eheleute)"
_NOT_NAME_WORDS = frozenset(
    [
        "vermieter",
        "vermieterin",
        "mieter",
        "mieterin",
        "hauptmieter",
        "hauptmieterin",
        "untermieter",
        "untermieterin",
        "arbeitgeber",
        "arbeitgeberin",
        "arbeitnehmer",
        "arbeitnehmerin",
        "unterschrift",
        "unterschriften",
        "ort",
        "datum",
        "anschrift",
        "adresse",
        "bankverbindung",
        "konto",
        "kontoinhaber",
        "inhaber",
        "name",
        "vorname",
        "nachname",
        "firma",
        "mietsache",
        "wohnung",
        "objekt",
        "zwischen",
        "und",
        "gmbh",
        "ag",
        "kg",
        "kgaa",
        "ohg",
        "ug",
        "gbr",
        "co.",
        "e.k.",
        "e.v.",
        "eg",
        "se",
        "ltd.",
        "inc.",
        "iban",
        "bic",
    ]
)
_NAME_TOKEN = (
    r"(?!(?i:" + "|".join(re.escape(w) for w in sorted(_NOT_NAME_WORDS)) + r")(?![\w'’.-]))"
    r"[^\W\d_][\w'’.-]*"
)
_ROLE = (
    r"(?:Mieter(?:in)?|Vermieter(?:in)?|Hauptmieter(?:in)?|Untermieter(?:in)?|Arbeitnehmer(?:in)?|"
    r"Arbeitgeber(?:in)?|Kontoinhaber(?:in)?|Name|zwischen|und)"
)
_ADDRESS_LINE = (
    rf"(?=(?:[^\n]*\d{{5}}{_HS}+{_CAP_WORD}"
    rf"|[^\n]*(?:{STREET_SUFFIX}|{_STREET_WORD}|\bNr\.)[^\n]*\d"
    rf"|{_LEAD_IN}{_HS}{_NAME}[^\n]*\d))"
)
PARTY_NAME_PATTERN = rf"^(?:{_TITLE}{_HS})*(?P<pii>{_NAME_TOKEN}(?:{_HS}{_NAME_TOKEN}){{1,3}}),?{_HS}*\n{_ADDRESS_LINE}"
PARTY_INLINE_PATTERN = (
    rf"{_ROLE}[:\s]{_HS}*(?:{_TITLE}{_HS})*(?P<pii>{_NAME_TOKEN}(?:{_HS}{_NAME_TOKEN}){{1,3}}?)"
    rf",?{_HS}+(?:{_ADDRESS_CORE})(?![\d.,]?\d)"
)


def _looks_like_name(value: str) -> bool:
    return all(t[0].isupper() for t in value.split())


TAX_ID_PATTERN = r"\b\d{2}\s?\d{3}\s?\d{3}\s?\d{3}\b"  # Steuer-ID, 11 digits
ID_CARD_PATTERN = (
    r"\b[CFGHJKLMNPRTVWXYZ0-9]{9}[0-9]?\b"  # Personalausweis serial (context required)
)


def german_pattern_recognizers() -> list[PatternRecognizer]:
    """Digit-based ids, where Presidio's case-insensitive matching is harmless and its
    context enhancer (Steuer-ID, Ausweis …) is what makes them reliable."""
    return [
        PatternRecognizer(
            supported_entity="DE_TAX_ID",
            supported_language=LANG,
            name="DeTaxIdRecognizer",
            patterns=[Pattern("steuer-id", TAX_ID_PATTERN, 0.3)],
            context=["steuer-id", "steueridentifikationsnummer", "idnr", "steuernummer", "tin"],
        ),
        PatternRecognizer(
            supported_entity="DE_ID_CARD",
            supported_language=LANG,
            name="DeIdCardRecognizer",
            patterns=[Pattern("ausweis", ID_CARD_PATTERN, 0.2)],
            context=["personalausweis", "ausweisnummer", "ausweis", "reisepass", "passnummer"],
        ),
        PhoneRecognizer(
            supported_language=LANG,
            supported_regions=("DE", "AT", "CH"),
            context=["telefon", "tel", "mobil", "handy", "fax", "rufnummer", "telefonnummer"],
        ),
    ]


class RegexGroupRecognizer(EntityRecognizer):
    """Regex recognizer that reports only the `pii` named group.

    Two reasons to use it instead of PatternRecognizer: it is case-sensitive
    (Presidio lower-cases everything, which makes "Vermieter beauftragte
    Immobilien Weber GmbH" one company name), and it can keep lead-in text:
    "geboren am 12.03.1991" → "geboren am [GEBURTSDATUM_1]".
    """

    def __init__(
        self,
        entity: str,
        pattern: str,
        score: float,
        name: str,
        flags: int = 0,
        context: list[str] | None = None,
        check: Callable[[str], bool] | None = None,
    ):
        super().__init__(
            supported_entities=[entity], supported_language=LANG, name=name, context=context
        )
        self._entity = entity
        self._re = re.compile(pattern, flags)
        self._score = score
        self._check = check

    def load(self) -> None:  # nothing to load
        return None

    def analyze(
        self, text: str, entities: list[str], nlp_artifacts: NlpArtifacts | None = None
    ) -> list[RecognizerResult]:
        if self._entity not in entities:
            return []
        results = []
        for m in self._re.finditer(text):
            start, end = trim_span(text, m.start("pii"), m.end("pii"))
            if start >= end or (self._check and not self._check(text[start:end])):
                continue
            explanation = AnalysisExplanation(
                recognizer=self.name, original_score=self._score, pattern_name=self._entity
            )
            results.append(
                RecognizerResult(
                    self._entity,
                    start,
                    end,
                    self._score,
                    analysis_explanation=explanation,
                    recognition_metadata={
                        RecognizerResult.RECOGNIZER_NAME_KEY: self.name,
                        RecognizerResult.RECOGNIZER_IDENTIFIER_KEY: self.id,
                    },
                )
            )
        return results


def trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    """Shrink [start, end) so it neither starts nor ends in whitespace or punctuation
    that belongs to the sentence (a trailing comma, a newline)."""
    while start < end and (text[start].isspace() or text[start] in ",;:"):
        start += 1
    while end > start and (text[end - 1].isspace() or text[end - 1] in ",;:"):
        end -= 1
    return start, end


_TITLE_AT = re.compile(rf"(?:{_TITLE}{_HS}+)+")


def strip_title(text: str, start: int, end: int) -> tuple[int, int]:
    """Keep "Herr"/"Frau"/"Dr." in front of a person span visible: the model needs the
    role word, and "Herr [PERSON_1]" reads better than "[PERSON_1]" for "Herr Keller"."""
    m = _TITLE_AT.match(text, start, end)
    if m and m.end() < end:
        return m.end(), end
    return start, end


PARTY_RECOGNIZER = "DePartyNameRecognizer"
PARTY_INLINE_RECOGNIZER = "DePartyInlineRecognizer"


def german_group_recognizers() -> list[EntityRecognizer]:
    return [
        RegexGroupRecognizer(
            "DE_BIRTHDATE", BIRTHDATE_PATTERN, 0.9, "DeBirthdateRecognizer", flags=re.IGNORECASE
        ),
        RegexGroupRecognizer(
            "DE_ADDRESS",
            ADDRESS_PATTERN,
            0.75,
            "DeAddressRecognizer",
            context=["wohnhaft", "anschrift", "adresse", "wohnung", "anwesen", "mietsache"],
        ),
        RegexGroupRecognizer("DE_PLZ_ORT", PLZ_ORT_PATTERN, 0.7, "DePlzOrtRecognizer"),
        RegexGroupRecognizer("DE_COMPANY", COMPANY_PATTERN, 0.7, "DeCompanyRecognizer"),
        # Scored below DE_COMPANY on purpose: "Stadtsparkasse München" above an IBAN line
        # matches both, and the overlap merge keeps the higher-scored type.
        RegexGroupRecognizer(
            "PERSON",
            PARTY_NAME_PATTERN,
            0.65,
            PARTY_RECOGNIZER,
            flags=re.MULTILINE,
            check=_looks_like_name,
        ),
        RegexGroupRecognizer(
            "PERSON", PARTY_INLINE_PATTERN, 0.65, PARTY_INLINE_RECOGNIZER, check=_looks_like_name
        ),
    ]


# --------------------------------------------------------------------------- NER post-filter
_TITLE_BEFORE = re.compile(r"(?:Herr|Herrn|Frau|Hr\.|Fr\.|Dr\.|Prof\.|Familie|Eheleute)\s*$")
_ROLE_AFTER = re.compile(
    r"^\s*\((?:Vermieter|Mieter|Mieterin|Vermieterin|Arbeitgeber|Arbeitnehmer)"
)
_PLACE_BEFORE = re.compile(r"(?:\d{5}|\bin|\baus|\bzu|\bnach|\bbei)\s*$")
_NER_SOURCE = "SpacyRecognizer"


def _split_at_line_breaks(text: str, results: list[RecognizerResult]) -> list[RecognizerResult]:
    """An NER entity never spans two lines of a contract: "Aktürk\\nMax-Born" is the end
    of a name line and the start of an address line. Split such hits and let each
    piece stand on its own (the single-word rules below then judge them)."""
    out: list[RecognizerResult] = []
    for r in results:
        src = (r.recognition_metadata or {}).get(RecognizerResult.RECOGNIZER_NAME_KEY, "")
        span = text[r.start : r.end]
        if src != _NER_SOURCE or "\n" not in span:
            out.append(r)
            continue
        pos = r.start
        for piece in span.split("\n"):
            start, end = trim_span(text, pos, pos + len(piece))
            pos += len(piece) + 1
            if start < end:
                out.append(
                    RecognizerResult(
                        r.entity_type,
                        start,
                        end,
                        r.score,
                        analysis_explanation=r.analysis_explanation,
                        recognition_metadata=r.recognition_metadata,
                    )
                )
    return out


def filter_ner_false_positives(
    text: str, results: list[RecognizerResult]
) -> list[RecognizerResult]:
    """Drop single-word NER hits that lack any supporting context.

    spaCy's German model happily labels sentence-initial words ("Mitvermietet")
    as PERSON and nouns like "Briefkastenschlüssel" as LOCATION. A one-token
    PERSON is kept only after a title (Herr/Frau …) or before a role marker
    "(Vermieter)"; a one-token LOCATION only after a postcode or a preposition.
    Multi-word hits and all pattern-based hits are kept.
    """
    out: list[RecognizerResult] = []
    for r in _split_at_line_breaks(text, results):
        src = (r.recognition_metadata or {}).get(RecognizerResult.RECOGNIZER_NAME_KEY, "")
        span = text[r.start : r.end]
        if src == _NER_SOURCE and r.entity_type == "PERSON" and len(span.split()) > 1:
            before = text[max(0, r.start - 12) : r.start]
            tokens = [t for t in span.split() if t[0].isalpha()]
            if (
                tokens
                and not all(t[0].isupper() for t in tokens)
                and not _TITLE_BEFORE.search(before)
            ):
                continue  # "fünf Jahren", "diese Wohnung": not a name
        if src == _NER_SOURCE and len(span.split()) == 1:
            before, after = text[max(0, r.start - 12) : r.start], text[r.end : r.end + 16]
            if r.entity_type == "PERSON":
                if not (_TITLE_BEFORE.search(before) or _ROLE_AFTER.match(after)):
                    continue
            elif r.entity_type == "LOCATION":
                if not _PLACE_BEFORE.search(before):
                    continue
            elif r.entity_type == "ORGANIZATION":
                continue
            if not span[0].isupper() or any(ch.isdigit() for ch in span):
                continue
        out.append(r)
    return out
