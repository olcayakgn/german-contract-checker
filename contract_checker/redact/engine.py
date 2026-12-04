"""Local PII redaction (Presidio analyzer + spaCy German NER + German recognizers).

Nothing in this module performs network I/O. The original values are kept only
in the in-memory `PlaceholderBook` of the current session so the UI can show
what was replaced; they are never written to disk or sent anywhere.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

from presidio_analyzer import AnalyzerEngine, RecognizerRegistry, RecognizerResult
from presidio_analyzer.nlp_engine import NlpEngineProvider

from ..config import settings
from ..intake.segment import Clause
from .recognizers import (
    LANG,
    filter_ner_false_positives,
    german_group_recognizers,
    german_pattern_recognizers,
    strip_title,
    trim_span,
)

# Presidio entity -> placeholder label shown to the model, e.g. "[PERSON_1]".
ENTITY_LABELS: dict[str, str] = {
    "PERSON": "PERSON",
    "DE_ADDRESS": "ADRESSE",
    "DE_PLZ_ORT": "PLZ_ORT",
    "LOCATION": "ORT",
    "EMAIL_ADDRESS": "EMAIL",
    "PHONE_NUMBER": "TELEFON",
    "IBAN_CODE": "IBAN",
    "CREDIT_CARD": "KARTENNUMMER",
    "DE_BIRTHDATE": "GEBURTSDATUM",
    "DE_COMPANY": "FIRMA",
    "DE_TAX_ID": "STEUER_ID",
    "DE_ID_CARD": "AUSWEISNUMMER",
    "DATE_TIME": "DATUM",
    "MANUAL": "MANUELL",
}
DEFAULT_ENTITIES: tuple[str, ...] = (
    "PERSON",
    "DE_ADDRESS",
    "DE_PLZ_ORT",
    "LOCATION",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "IBAN_CODE",
    "CREDIT_CARD",
    "DE_BIRTHDATE",
    "DE_COMPANY",
    "DE_TAX_ID",
    "DE_ID_CARD",
)
# Words NER sometimes labels that must stay visible — roles, currencies, statute names.
DEFAULT_ALLOWLIST: frozenset[str] = frozenset(
    w.lower()
    for w in [
        "Vermieter",
        "Vermieterin",
        "Mieter",
        "Mieterin",
        "Mietpartei",
        "Untermieter",
        "Hauptmieter",
        "Arbeitgeber",
        "Arbeitnehmer",
        "Arbeitnehmerin",
        "Verwalter",
        "Hausverwaltung",
        "Makler",
        "Deutschland",
        "Bundesrepublik",
        "EUR",
        "Euro",
        "Cent",
        "BGB",
        "BetrKV",
        "HeizkostenV",
        "WoFlV",
        "WiStrG",
        "WoVermRG",
        "Betriebskostenverordnung",
        "Heizkostenverordnung",
        "Wohnflächenverordnung",
        "Bürgerliches",
        "Gesetzbuch",
        "Mietsache",
        "Mietvertrag",
        "Wohnung",
        "Keller",
        "Kellerraum",
        "Balkon",
        "Küche",
        "Bad",
        "Schönheitsreparaturen",
        "Kleinreparaturen",
        "Kaution",
        "Mietsicherheit",
        "Monatsmiete",
        "Grundmiete",
        "Obergeschoss",
        "Erdgeschoss",
        "Dachgeschoss",
        "Zimmer",
        "Schlüssel",
    ]
)
_NOT_LOADED = {
    "UrlRecognizer",
    "MedicalLicenseRecognizer",
    "UuidRecognizer",
    "MacAddressRecognizer",
    "PhoneRecognizer",  # re-added with German context words in recognizers.py
}
SCORE_THRESHOLD = 0.4


@dataclass
class Entity:
    entity_type: str
    label: str
    original: str
    placeholder: str
    start: int
    end: int
    score: float
    source: str


@dataclass
class RedactionResult:
    original: str
    text: str
    entities: list[Entity] = field(default_factory=list)


@dataclass
class RedactedClause:
    id: str
    heading: str
    text: str  # redacted — the only clause text that may leave the machine
    entities: list[Entity] = field(default_factory=list)


class PlaceholderBook:
    """Stable value → placeholder mapping shared by all clauses of one document."""

    def __init__(self) -> None:
        self._by_value: dict[tuple[str, str], str] = {}
        self._counters: dict[str, int] = {}
        self.mapping: dict[str, str] = {}  # placeholder -> first original (local use only)
        self.spellings: dict[str, list[str]] = {}  # placeholder -> every spelling replaced

    @staticmethod
    def _norm(value: str) -> str:
        # "Max-Born Strasse 21" and "Max-Born Straße 21" are the same address.
        return re.sub(r"\s+", " ", value.strip()).lower().replace("ß", "ss")

    def placeholder(self, label: str, value: str) -> str:
        key = (label, self._norm(value))
        ph = self._by_value.get(key)
        if ph is None and label == "PERSON":  # "Keller" after "Jonas Keller" → same person
            for (lbl, known), known_ph in self._by_value.items():
                if lbl == label and known.split()[-1] == key[1] and " " in known:
                    ph = self._by_value[key] = known_ph
                    break
        if ph is None:
            n = self._counters.get(label, 0) + 1
            self._counters[label] = n
            ph = f"[{label}_{n}]"
            self._by_value[key] = ph
            self.mapping[ph] = value.strip()
            self.spellings[ph] = []
        seen = self.spellings[ph]
        if not any(_same_spelling(v, value) for v in seen):
            seen.append(value.strip())
        return ph

    def originals(self) -> list[str]:
        """Every spelling that was replaced, in order of first appearance."""
        return [v for vs in self.spellings.values() for v in vs]

    def leak_terms(self) -> list[str]:
        """Originals plus the surnames of redacted persons, for the leak check."""
        terms = self.originals()
        for ph, value in self.mapping.items():
            if ph.startswith("[PERSON_") and len(value.split()) > 1:
                terms.append(value.split()[-1])
        return terms


def _same_spelling(a: str, b: str) -> bool:
    return re.sub(r"\s+", " ", a.strip()).lower() == re.sub(r"\s+", " ", b.strip()).lower()


# --------------------------------------------------------------------------- analyzer
def _build_analyzer(spacy_model: str) -> AnalyzerEngine:
    conf = {
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": LANG, "model_name": spacy_model}],
        "ner_model_configuration": {
            "model_to_presidio_entity_mapping": {
                "PER": "PERSON",
                "PERSON": "PERSON",
                "LOC": "LOCATION",
                "GPE": "LOCATION",
                "ORG": "ORGANIZATION",
                "MISC": "MISC",
            },
            # Organisations come from the suffix-based DE_COMPANY pattern instead: spaCy's
            # German ORG label is too noisy on contracts ("Mobil 0171 …").
            "labels_to_ignore": ["MISC", "ORG", "ORGANIZATION"],
            "low_score_entity_names": [],
            "default_score": 0.85,
        },
    }
    nlp_engine = NlpEngineProvider(nlp_configuration=conf).create_engine()
    registry = RecognizerRegistry(supported_languages=[LANG])
    registry.load_predefined_recognizers(languages=[LANG], nlp_engine=nlp_engine)
    for rec in list(registry.recognizers):
        if rec.name in _NOT_LOADED:
            registry.remove_recognizer(rec.name)
    for rec in [*german_pattern_recognizers(), *german_group_recognizers()]:
        registry.add_recognizer(rec)
    return AnalyzerEngine(
        nlp_engine=nlp_engine,
        registry=registry,
        supported_languages=[LANG],
        default_score_threshold=SCORE_THRESHOLD,
    )


@lru_cache(maxsize=1)
def get_analyzer(spacy_model: str | None = None) -> AnalyzerEngine:
    return _build_analyzer(spacy_model or settings.spacy_model)


# --------------------------------------------------------------------------- redaction
class Redactor:
    def __init__(
        self,
        entities: tuple[str, ...] | list[str] = DEFAULT_ENTITIES,
        allowlist: frozenset[str] | set[str] = DEFAULT_ALLOWLIST,
        extra_terms: list[str] | None = None,
        analyzer: AnalyzerEngine | None = None,
    ):
        self.entities = tuple(entities)
        self.allowlist = {w.lower() for w in allowlist}
        self.extra_terms = [t.strip() for t in (extra_terms or []) if t.strip()]
        self._analyzer = analyzer
        self.book = PlaceholderBook()
        self._known: list[tuple[str, float, re.Pattern[str]]] = []  # (type, score, pattern)

    @property
    def analyzer(self) -> AnalyzerEngine:
        if self._analyzer is None:
            self._analyzer = get_analyzer()
        return self._analyzer

    # ---- analysis
    def analyze(self, text: str) -> list[RecognizerResult]:
        """Recognizer hits for one text, with known values of the document added."""
        return self._with_known(text, self._detect(text))

    def _detect(self, text: str) -> list[RecognizerResult]:
        results = self.analyzer.analyze(text=text, language=LANG, entities=list(self.entities))
        results = filter_ner_false_positives(text, results)
        kept = []
        for r in results:
            r.start, r.end = trim_span(text, r.start, r.end)
            if r.start >= r.end or text[r.start : r.end].lower() in self.allowlist:
                continue
            if r.entity_type == "PERSON":  # "Herr Keller" is a person even if "Keller" is not
                r.start, r.end = strip_title(text, r.start, r.end)
            kept.append(r)
        for term in self.extra_terms:
            for m in re.finditer(re.escape(term), text, flags=re.IGNORECASE):
                kept.append(RecognizerResult("MANUAL", m.start(), m.end(), 1.0))
        return kept

    def _with_known(self, text: str, results: list[RecognizerResult]) -> list[RecognizerResult]:
        results = list(results)
        for entity_type, score, pattern in self._known:
            for m in pattern.finditer(text):
                results.append(
                    RecognizerResult(
                        entity_type,
                        m.start(),
                        m.end(),
                        score,
                        recognition_metadata={
                            RecognizerResult.RECOGNIZER_NAME_KEY: KNOWN_VALUE_SOURCE
                        },
                    )
                )
        return _resolve_overlaps(text, results)

    def learn(self, texts: list[str], detections: list[list[RecognizerResult]]) -> None:
        """Remember the document's party names and addresses so that every later
        mention is redacted too — "Tolga Aktürk" above the bank details, where NER only
        sees an unknown surname, or "Max-Born Straße 21" after "Max-Born Strasse 21"."""
        seen: set[tuple[str, str]] = set()
        for text, results in zip(texts, detections, strict=True):
            for r in results:
                value = text[r.start : r.end]
                if r.entity_type == "PERSON" and len(value.split()) > 1:
                    seen.add(("PERSON", value))
                    surname = value.split()[-1].strip(".,")
                    if len(surname) >= 3 and surname.lower() not in self.allowlist:
                        seen.add(("PERSON", surname))
                elif r.entity_type == "DE_ADDRESS":
                    seen.add(("DE_ADDRESS", value))
        # A learned surname inside "Immobilien Weber GmbH" must not turn the company
        # into a person, so learned names score below DE_COMPANY (0.7) and DE_ADDRESS.
        self._known = [
            (etype, 0.6 if etype == "PERSON" else 0.76, _known_pattern(value))
            for etype, value in sorted(seen)
        ]

    # ---- replacement
    def redact(self, text: str) -> RedactionResult:
        return self._replace(text, self.analyze(text))

    def _replace(self, text: str, results: list[RecognizerResult]) -> RedactionResult:
        entities: list[Entity] = []
        for r in results:  # reading order, so numbering follows the document
            original = text[r.start : r.end]
            label = ENTITY_LABELS.get(r.entity_type, r.entity_type)
            ph = self.book.placeholder(label, original)
            src = (r.recognition_metadata or {}).get(RecognizerResult.RECOGNIZER_NAME_KEY, "manual")
            entities.append(
                Entity(r.entity_type, label, original, ph, r.start, r.end, r.score, src)
            )
        out = text
        for ent in reversed(entities):
            out = out[: ent.start] + ent.placeholder + out[ent.end :]
        return RedactionResult(text, out, entities)

    def redact_clauses(self, clauses: list[Clause]) -> list[RedactedClause]:
        """Two passes over the document: detect everywhere, learn the names and
        addresses found, then replace with the learned values applied as well."""
        texts = [c.text for c in clauses]
        detections = [self._detect(t) for t in texts]
        self.learn(texts, detections)
        out = []
        for c, text, found in zip(clauses, texts, detections, strict=True):
            res = self._replace(text, self._with_known(text, found))
            out.append(RedactedClause(c.id, c.heading, res.text, res.entities))
        return out


KNOWN_VALUE_SOURCE = "KnownValueRecognizer"


def _known_pattern(value: str) -> re.Pattern[str]:
    """Whole-word, case-sensitive pattern for a learned value; whitespace is flexible,
    ß/ss are interchangeable and a genitive -s may follow a name ("Aktürks")."""
    tokens = [re.sub(r"ß|ss", "(?:ß|ss)", re.escape(t)) for t in value.split()]
    return re.compile(r"(?<![\w-])" + r"\s+".join(tokens) + r"s?(?![\w-])")


def replace_known(text: str, spellings: dict[str, list[str]]) -> str:
    """Replace values the redaction already knows (placeholder → spellings) in new text,
    for example a chat question that names a party. Longest spelling first."""
    pairs = [(v, ph) for ph, values in spellings.items() for v in values]
    for value, placeholder in sorted(pairs, key=lambda p: -len(p[0])):
        text = _known_pattern(value).sub(placeholder, text)
    return text


def restore_known(text: str, spellings: dict[str, list[str]]) -> str:
    """The reverse of `replace_known`: put the real values back for the user's own eyes.

    Runs on the user's machine after the model has finished; the result is shown or
    downloaded, never sent anywhere and never saved."""
    for placeholder, values in spellings.items():
        if values:
            text = text.replace(placeholder, values[0])
    return text


def _is_ner(r: RecognizerResult) -> bool:
    return (r.recognition_metadata or {}).get(
        RecognizerResult.RECOGNIZER_NAME_KEY
    ) == "SpacyRecognizer"


def _merge_union(results: list[RecognizerResult]) -> list[RecognizerResult]:
    """Overlapping results become one span covering their union; the type comes
    from the higher-scored (then longer) result."""
    ordered = sorted(results, key=lambda r: (-r.score, -(r.end - r.start), r.start))
    merged: list[RecognizerResult] = []
    for r in ordered:
        hit = next((k for k in merged if r.start < k.end and k.start < r.end), None)
        if hit is None:
            merged.append(r)
            continue
        hit.start, hit.end = min(hit.start, r.start), max(hit.end, r.end)
    return merged


def _resolve_overlaps(text: str, results: list[RecognizerResult]) -> list[RecognizerResult]:
    """Settle overlapping hits.

    Pattern hits (address, IBAN, learned names …) are precise about their edges,
    so where an NER guess overlaps one, the pattern span stands and the NER hit is
    cut back to what lies outside it: "des Anwesens Lindenstraße 14" keeps the
    noun "Anwesens" and redacts only the address. A cut-back LOCATION is dropped
    (it is almost always that preceding noun); a cut-back PERSON survives only if
    it still reads as a name — "Tolga Aktürk" left of an address, not a lone word.
    Pattern hits among themselves, and NER hits among themselves, merge by union.
    """
    patterns = _merge_union([r for r in results if not _is_ner(r)])
    ner: list[RecognizerResult] = []
    for r in (x for x in results if _is_ner(x)):
        pieces = [(r.start, r.end)]
        cut = False
        for k in patterns:
            nxt = []
            for s, e in pieces:
                if s < k.end and k.start < e:
                    cut = True
                    if s < k.start:
                        nxt.append((s, k.start))
                    if k.end < e:
                        nxt.append((k.end, e))
                else:
                    nxt.append((s, e))
            pieces = nxt
        for s, e in pieces:
            s, e = trim_span(text, s, e)
            if s >= e:
                continue
            piece = text[s:e]
            if cut and (r.entity_type != "PERSON" or len(piece.split()) < 2):
                continue
            ner.append(
                RecognizerResult(
                    r.entity_type,
                    s,
                    e,
                    r.score,
                    analysis_explanation=r.analysis_explanation,
                    recognition_metadata=r.recognition_metadata,
                )
            )
    return sorted(patterns + _merge_union(ner), key=lambda r: r.start)


# --------------------------------------------------------------------------- leak check
_LEAK_PATTERNS = {
    "e-mail": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "IBAN": re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]){11,30}\b"),
    "phone": re.compile(r"(?:\+49|0049|\b0)\s?\d{2,5}[\s/-]?\d{3,}(?:[\s-]?\d{2,})*"),
    "postcode+city": re.compile(r"\b\d{5}\s+[A-ZÄÖÜ][a-zäöüß]+"),
}


def leak_check(redacted_texts: list[str], originals: list[str]) -> list[str]:
    """Return human-readable warnings for anything that still looks like PII."""
    warnings: list[str] = []
    joined = "\n".join(redacted_texts)
    for value in originals:
        if len(value) < 4:
            continue
        pattern = r"(?<![\w-])" + r"\s+".join(map(re.escape, value.split())) + r"(?![\w-])"
        if re.search(pattern, joined, flags=re.IGNORECASE):
            warnings.append(f"redacted value still present: “{value}”")
    for name, pat in _LEAK_PATTERNS.items():
        for m in pat.finditer(joined):
            warnings.append(f"looks like {name}: “{m.group(0)}”")
    return warnings
