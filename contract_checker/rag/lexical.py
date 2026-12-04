"""Lexical (BM25) side of hybrid retrieval, plus query expansion for legal terms.

Dense embeddings capture meaning; BM25 catches the exact statutory vocabulary
("Mietsicherheit", "Kündigungsfrist", "Betriebskosten") that a clause often
repeats verbatim. Contract language and statute language also diverge in
predictable ways ("Kaution" in the contract, "Sicherheit" in § 551 BGB), which
the synonym table bridges. Expansion only changes *what is retrieved*; the
model still sees nothing but statute text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

# Contract wording -> statutory wording. Keys and values are matched as lowercase tokens.
LEGAL_SYNONYMS: dict[str, tuple[str, ...]] = {
    "kaution": ("sicherheit", "mietsicherheit", "sicherheitsleistung"),
    "mietkaution": ("sicherheit", "mietsicherheit"),
    "schönheitsreparaturen": (
        "zustand",
        "erhalten",
        "vertragsgemäßen",
        "unangemessen",
        "benachteiligen",
    ),
    "renovierung": ("zustand", "erhalten", "vertragsgemäßen", "unangemessen"),
    "renoviert": ("zustand", "erhalten", "vertragsgemäßen", "unangemessen"),
    "kleinreparaturen": (
        "zustand",
        "erhalten",
        "vertragsgemäßen",
        "unangemessen",
        "benachteiligen",
    ),
    "instandhaltungen": ("zustand", "erhalten", "vertragsgemäßen", "unangemessen"),
    "nebenkosten": ("betriebskosten",),
    "nebenkostenabrechnung": ("betriebskosten", "abrechnung"),
    "hausverwaltung": ("verwaltungskosten", "betriebskosten"),
    "verwaltungskosten": ("betriebskosten",),
    "makler": ("wohnungsvermittler", "vermittlung", "entgelt"),
    "maklerprovision": ("wohnungsvermittler", "entgelt", "vermittlung"),
    "provision": ("entgelt", "vermittlung"),
    "haustiere": ("vertragsgemäßer", "gebrauch", "unangemessen", "benachteiligen"),
    "tierhaltung": ("vertragsgemäßer", "gebrauch", "unangemessen", "benachteiligen"),
    "untervermietung": ("gebrauchsüberlassung", "dritte", "erlaubnis"),
    "untermiete": ("gebrauchsüberlassung", "dritte", "erlaubnis"),
    "kündigungsfrist": ("kündigung", "frist", "ordentlichen"),
    "kündigungsverzicht": ("kündigungsrecht", "ausgeschlossen", "höchstens", "vier", "jahre"),
    "verzicht": ("kündigungsrecht", "ausgeschlossen", "höchstens", "vier", "jahre"),
    "verzichten": ("kündigungsrecht", "ausgeschlossen", "höchstens", "vier", "jahre"),
    "mieterhöhung": ("miete", "erhöhung", "vergleichsmiete"),
    "staffelmiete": ("staffelmiete", "miete", "erhöhung"),
    "indexmiete": ("indexmiete", "preisindex"),
    "mietpreisbremse": ("vergleichsmiete", "angespannten", "wohnungsmärkten", "miethöhe"),
    "heizkosten": ("heizungsanlage", "wärmeverbrauch", "wärme", "verteilen", "nutzfläche"),
    "heizkostenabrechnung": ("heizungsanlage", "wärmeverbrauch", "verteilen", "abrechnung"),
    "warmwasserkosten": ("warmwasserversorgungsanlage", "warmwasserverbrauch", "verteilen"),
    "umgelegt": ("verteilen", "umzulegen", "umlegen"),
    "umlage": ("verteilen", "umzulegen", "umlegen"),
    "prozent": ("hundert",),
    "wohnfläche": ("grundfläche", "wohnfläche", "nutzfläche"),
    "mängel": ("mangel", "minderung", "mängel"),
    "minderung": ("minderung", "mangel"),
    "aufrechnung": ("aufrechnung", "zurückbehaltungsrecht"),
    "vertragsstrafe": ("vertragsstrafe", "pauschalierung", "schadensersatz"),
    "agb": ("allgemeine", "geschäftsbedingungen"),
    "formularvertrag": ("allgemeine", "geschäftsbedingungen"),
    "verzug": ("verzug", "verzugszinsen"),
    "mahngebühr": ("verzug", "schadensersatz", "pauschale"),
    "übergabeprotokoll": ("rückgabe", "zustand"),
    "auszug": ("rückgabe", "beendigung"),
    # sublets: the exceptions in § 549 Abs. 2 decide which protective rules apply at all
    "untermietvertrag": (
        "gebrauchsüberlassung",
        "dritte",
        "vorübergehenden",
        "selbst",
        "bewohnten",
    ),
    "untermieter": ("dritte", "erlaubnis", "vorübergehenden", "selbst", "bewohnten"),
    "hauptmieter": ("vermieter", "dritte", "weitervermieten"),
    "zimmer": ("teil", "wohnung", "selbst", "bewohnten", "einrichtungsgegenständen"),
    "möbliert": ("einrichtungsgegenständen", "selbst", "bewohnten"),
    # fixed terms and automatic endings
    "befristet": ("zeitmietvertrag", "bestimmte", "zeit", "befristung", "grund"),
    "befristung": ("zeitmietvertrag", "bestimmte", "zeit", "grund"),
    "mietdauer": ("bestimmte", "zeit", "unbestimmte", "zeitmietvertrag"),
    "endet": ("beendigung", "auflösend", "bedingt", "ablauf"),
    "aufgelöst": ("beendigung", "auflösend", "bedingt"),
    "automatisch": ("auflösend", "bedingt"),
    # payment terms and rent that follows another contract
    "fälligkeit": ("fälligkeit", "entrichten", "werktag"),
    "voraus": ("fälligkeit", "entrichten", "werktag"),
    "zahlbar": ("fälligkeit", "entrichten", "werktag"),
    "änderungen": ("erhöhung", "vereinbarungen", "miethöhe", "nachteil"),
    # form, incorporation by reference, severability (§§ 305 ff.)
    "schriftform": ("schriftform", "textform", "individualabrede", "vorrang"),
    "schriftlichen": ("schriftform", "textform", "individualabrede"),
    "bezugnahme": ("einbeziehung", "vertragsbestandteil", "geschäftsbedingungen", "kenntnis"),
    "bestandteil": ("einbeziehung", "vertragsbestandteil", "geschäftsbedingungen"),
    "salvatorische": ("teilweise", "unwirksamkeit", "nichteinbeziehung", "übrigen"),
    "unwirksamkeit": ("teilweise", "unwirksamkeit", "nichteinbeziehung", "übrigen"),
}

_STOP = {
    "der",
    "die",
    "das",
    "des",
    "dem",
    "den",
    "ein",
    "eine",
    "einer",
    "eines",
    "einem",
    "einen",
    "und",
    "oder",
    "aber",
    "auch",
    "nicht",
    "ist",
    "sind",
    "war",
    "wird",
    "werden",
    "wurde",
    "zu",
    "zum",
    "zur",
    "im",
    "in",
    "an",
    "auf",
    "aus",
    "bei",
    "mit",
    "nach",
    "von",
    "vor",
    "für",
    "über",
    "unter",
    "durch",
    "gegen",
    "ohne",
    "um",
    "als",
    "wie",
    "so",
    "dass",
    "daß",
    "wenn",
    "es",
    "er",
    "sie",
    "ihm",
    "ihr",
    "ihn",
    "sich",
    "hat",
    "haben",
    "kann",
    "können",
    "muss",
    "müssen",
    "darf",
    "dürfen",
    "soll",
    "sollen",
    "sowie",
    "bzw",
    "je",
    "dieser",
    "diese",
    "dieses",
    "diesem",
    "diesen",
    "jeder",
    "jede",
    "jedes",
    "nur",
    "noch",
    "schon",
    "bis",
    "ab",
    "mieter",
    "vermieter",
    "miete",
    "mietvertrag",
    "vertrag",
    "partei",
    "parteien",
    "vertragsparteien",
}
_TOKEN_RE = re.compile(r"[a-zäöüß0-9]+")
_SUFFIXES = ("ungen", "en", "er", "es", "e", "n", "s")


def _stem(tok: str) -> str:
    for suf in _SUFFIXES:
        if tok.endswith(suf) and len(tok) - len(suf) >= 5:
            return tok[: -len(suf)]
    return tok


def tokenize(text: str) -> list[str]:
    toks = _TOKEN_RE.findall(text.lower().replace("§", " § ").replace("%", " prozent "))
    return [_stem(t) for t in toks if len(t) > 2 and t not in _STOP]


# Employment contracts: the same idea with the vocabulary of the labour statutes.
EMPLOYMENT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "probezeit": ("probezeit", "längstens", "sechs", "monaten", "zwei", "wochen"),
    "kündigungsfrist": ("kündigung", "frist", "arbeitsverhältnis", "bestanden", "kalendermonats"),
    "urlaub": ("erholungsurlaub", "mindesturlaub", "werktage"),
    "urlaubstage": ("erholungsurlaub", "mindesturlaub", "werktage"),
    "urlaubsanspruch": ("erholungsurlaub", "mindesturlaub", "werktage"),
    "gehalt": ("vergütung", "arbeitsentgelt", "mindestlohn"),
    "stundenlohn": ("mindestlohn", "zeitstunde", "brutto"),
    "lohn": ("vergütung", "arbeitsentgelt", "mindestlohn"),
    "überstunden": ("arbeitszeit", "werktägliche", "vergütung", "mehrarbeit"),
    "mehrarbeit": ("arbeitszeit", "werktägliche", "verlängert"),
    "befristet": ("befristung", "kalendermäßig", "sachlichen", "grund"),
    "befristung": ("kalendermäßig", "sachlichen", "grund", "zwei", "jahren"),
    "krankheit": ("arbeitsunfähigkeit", "entgeltfortzahlung", "sechs", "wochen"),
    "krankmeldung": ("arbeitsunfähigkeit", "anzeige", "ärztliche", "bescheinigung"),
    "arbeitsunfähigkeit": ("entgeltfortzahlung", "krankheit", "bescheinigung"),
    "ausschlussfrist": ("verjährung", "erleichterung", "mindestlohn", "verzicht"),
    "ausschlussfristen": ("verjährung", "erleichterung", "mindestlohn", "verzicht"),
    "verfallen": ("verjährung", "verzicht", "verwirkung", "mindestlohn"),
    "vertragsstrafe": ("vertragsstrafe", "allgemeine", "geschäftsbedingungen"),
    "versetzung": ("weisungsrecht", "ort", "billigem", "ermessen"),
    "tätigkeit": ("weisungsrecht", "inhalt", "arbeitsleistung"),
    "schriftform": ("schriftform", "kündigung", "elektronische", "form"),
    "nebentätigkeit": ("arbeitszeit", "mehreren", "arbeitgebern"),
    "arbeitszeit": ("werktägliche", "acht", "stunden", "ruhepausen"),
    "pause": ("ruhepausen", "arbeitszeit"),
    "zeugnis": ("zeugnis", "beendigung"),
    "diskriminierung": ("benachteiligung", "gleichbehandlung"),
}

SYNONYMS_BY_CONTRACT_TYPE = {"employment": EMPLOYMENT_SYNONYMS}


def synonyms_for(contract_type: str) -> dict[str, tuple[str, ...]]:
    return SYNONYMS_BY_CONTRACT_TYPE.get(contract_type, LEGAL_SYNONYMS)


def expand_query(text: str, synonyms: dict[str, tuple[str, ...]] = LEGAL_SYNONYMS) -> str:
    """Append statutory synonyms for contract vocabulary found in the query."""
    extra: list[str] = []
    for tok in _TOKEN_RE.findall(text.lower().replace("%", " prozent ")):
        for syn in synonyms.get(tok, ()):
            if syn not in extra:
                extra.append(syn)
    return f"{text} {' '.join(extra)}" if extra else text


@dataclass(frozen=True)
class LexicalHit:
    chunk_id: str
    score: float


class BM25Index:
    """In-memory BM25 over chunk texts (a few hundred chunks: builds in milliseconds)."""

    def __init__(self, ids: list[str], texts: list[str], laws: list[str] | None = None):
        self._ids = ids
        self._laws = laws or [""] * len(ids)
        self._bm25 = BM25Okapi([tokenize(t) for t in texts])

    def query(self, text: str, top_k: int = 10, law: str | None = None) -> list[LexicalHit]:
        toks = tokenize(text)
        if not toks:
            return []
        scores = self._bm25.get_scores(toks)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out: list[LexicalHit] = []
        for i in order:
            if scores[i] <= 0:
                break
            if law and self._laws[i] != law:
                continue
            out.append(LexicalHit(self._ids[i], float(scores[i])))
            if len(out) >= top_k:
                break
        return out


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal-rank fusion of several ranked id lists -> id -> fused score."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return fused
