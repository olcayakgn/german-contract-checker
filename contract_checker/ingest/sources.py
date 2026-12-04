"""Registry of statutes to ingest, per contract type.

Source: the official XML export of gesetze-im-internet.de (Bundesministerium
der Justiz / juris). Each law is published as `https://www.gesetze-im-internet.de/<slug>/xml.zip`.

Whole statutes are indexed (`include=None`). The checker can only ever cite text that
came from these files. Because a complete BGB also holds family law, inheritance law and
much else, each source names a `focus`: the § ranges that matter for the contract type.
Search looks there by default; everything else stays reachable by exact reference
(`get_provision`) or by an explicit whole-law search.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

SectionRange = tuple[int, int]  # inclusive integer bounds, e.g. (535, 580) also keeps § 580a


@dataclass(frozen=True)
class LawSource:
    slug: str  # gesetze-im-internet.de path segment
    abbrev: str  # citation abbreviation, e.g. "BGB"
    title: str
    contract_types: tuple[str, ...]
    # § ranges to keep. None keeps the whole statute.
    include: tuple[SectionRange, ...] | None = None
    # § ranges the default search looks in. None means the whole statute.
    focus: tuple[SectionRange, ...] | None = None
    note: str = ""

    @property
    def xml_url(self) -> str:
        return f"https://www.gesetze-im-internet.de/{self.slug}/xml.zip"

    def in_scope(self, section: str) -> bool:
        """Is `section` (e.g. "535", "556a", "§ 307") part of what we ingest?"""
        if self.include is None:
            return True
        key = parse_section(section)
        if key is None:
            return False
        number, _suffix = key
        return any(lo <= number <= hi for lo, hi in self.include)

    def in_focus(self, section: str) -> bool:
        """Does the default search cover `section`? Annexes of a focused statute do not."""
        if self.focus is None:
            return True
        key = parse_section(section)
        return key is not None and any(lo <= key[0] <= hi for lo, hi in self.focus)


_SECTION_RE = re.compile(r"^\s*(?:§|Art\.?|Artikel)?\s*(\d+)\s*([a-z]{0,2})\s*$", re.IGNORECASE)


def parse_section(text: str) -> tuple[int, str] | None:
    """'§ 556a' -> (556, 'a'); '307' -> (307, ''); garbage -> None."""
    m = _SECTION_RE.match(text)
    if not m:
        return None
    return int(m.group(1)), m.group(2).lower()


# General rules of the BGB that a clause check of any contract type needs.
BGB_GENERAL: tuple[SectionRange, ...] = (
    (13, 14),  # Verbraucher / Unternehmer (needed for § 310 Abs. 3)
    (125, 127),  # Form (Schriftform, Textform)
    (134, 134),  # Gesetzliches Verbot
    (138, 139),  # Sittenwidrigkeit, Wucher; Teilnichtigkeit
    (157, 157),  # Auslegung von Verträgen
    (195, 199),  # Verjährung
    (241, 242),  # Pflichten aus dem Schuldverhältnis; Treu und Glauben
    (280, 281),  # Schadensersatz wegen Pflichtverletzung
    (286, 288),  # Verzug, Verzugszinsen
    (305, 310),  # AGB-Kontrolle — core of clause review
)

# ---------------------------------------------------------------------------
# Tenancy (Mietrecht) corpus
# ---------------------------------------------------------------------------
TENANCY_SOURCES: tuple[LawSource, ...] = (
    LawSource(
        slug="bgb",
        abbrev="BGB",
        title="Bürgerliches Gesetzbuch",
        contract_types=("tenancy",),
        # Mietrecht (Mietverhältnisse über Wohnraum etc.), incl. § 580a
        focus=(*BGB_GENERAL, (535, 580)),
        note="The whole BGB is indexed; search focuses on the listed § ranges.",
    ),
    LawSource(
        slug="betrkv",
        abbrev="BetrKV",
        title="Betriebskostenverordnung",
        contract_types=("tenancy",),
    ),
    LawSource(
        slug="heizkostenv",
        abbrev="HeizkostenV",
        title="Verordnung über Heizkostenabrechnung",
        contract_types=("tenancy",),
    ),
    LawSource(
        slug="woflv",
        abbrev="WoFlV",
        title="Wohnflächenverordnung",
        contract_types=("tenancy",),
    ),
    LawSource(
        slug="wistrg_1954",
        abbrev="WiStrG",
        title="Wirtschaftsstrafgesetz 1954",
        contract_types=("tenancy",),
        focus=((4, 5),),  # § 5 Mietpreisüberhöhung
    ),
    LawSource(
        slug="wovermrg",
        abbrev="WoVermRG",
        title="Gesetz zur Regelung der Wohnungsvermittlung",
        contract_types=("tenancy",),
        note="Bestellerprinzip for broker fees.",
    ),
)


# ---------------------------------------------------------------------------
# Employment (Arbeitsrecht) corpus. List confirmed by the owner, including AGG and GewO.
# ---------------------------------------------------------------------------
def _employment(slug: str, abbrev: str, title: str, **kw) -> LawSource:
    return LawSource(slug, abbrev, title, ("employment",), **kw)


EMPLOYMENT_SOURCES: tuple[LawSource, ...] = (
    LawSource(
        slug="bgb",
        abbrev="BGB",
        title="Bürgerliches Gesetzbuch",
        contract_types=("employment",),
        focus=(*BGB_GENERAL, (611, 630)),  # Dienstvertrag / Arbeitsvertrag, §§ 611–630
        note="The same file as for tenancy; only the search focus differs.",
    ),
    _employment("kschg", "KSchG", "Kündigungsschutzgesetz"),
    _employment("tzbfg", "TzBfG", "Teilzeit- und Befristungsgesetz"),
    _employment("arbzg", "ArbZG", "Arbeitszeitgesetz"),
    _employment("burlg", "BUrlG", "Bundesurlaubsgesetz"),
    _employment("milog", "MiLoG", "Mindestlohngesetz"),
    _employment(
        "milov4",
        "MiLoV4",
        "Vierte Mindestlohnanpassungsverordnung",
        note="Minimum wage for 2024 and 2025.",
    ),
    _employment(
        "milov5",
        "MiLoV5",
        "Fünfte Mindestlohnanpassungsverordnung",
        note="States the current minimum wage; the amount in § 1 MiLoG is the 2022 figure.",
    ),
    _employment("nachwg", "NachwG", "Nachweisgesetz"),
    _employment("entgfg", "EntgFG", "Entgeltfortzahlungsgesetz"),
    _employment("agg", "AGG", "Allgemeines Gleichbehandlungsgesetz"),
    _employment(
        "gewo",
        "GewO",
        "Gewerbeordnung",
        focus=((105, 110),),  # Arbeitnehmer: Weisungsrecht, Zeugnis, Entgeltabrechnung
    ),
)

# Provisions that must be present after a successful build; used as a sanity check.
EXPECTED_PROVISIONS: dict[str, tuple[str, ...]] = {
    "tenancy": (
        "BGB-307",
        "BGB-535",
        "BGB-551",
        "BGB-556d",
        "BGB-573c",
        "BGB-580a",
        "BetrKV-2",
        "HeizkostenV-7",
        "WoFlV-2",
        "WiStrG-5",
        "WoVermRG-2",
    ),
    "employment": (
        "BGB-307",
        "BGB-611a",
        "BGB-622",
        "KSchG-1",
        "TzBfG-14",
        "ArbZG-3",
        "BUrlG-3",
        "MiLoG-1",
        "MiLoV5-1",
        "NachwG-2",
        "EntgFG-3",
        "AGG-7",
        "GewO-106",
    ),
}

SOURCES_BY_CONTRACT_TYPE: dict[str, tuple[LawSource, ...]] = {
    "tenancy": TENANCY_SOURCES,
    "employment": EMPLOYMENT_SOURCES,
}


def sources_for(contract_type: str) -> tuple[LawSource, ...]:
    try:
        return SOURCES_BY_CONTRACT_TYPE[contract_type]
    except KeyError as exc:
        raise ValueError(
            f"Unknown contract type {contract_type!r}; known: {sorted(SOURCES_BY_CONTRACT_TYPE)}"
        ) from exc
