"""Record types shared by ingestion, retrieval and the tools."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Paragraph(BaseModel):
    """One Absatz of a provision. `num` is '1', '2a', … or '' when unnumbered."""

    num: str = ""
    text: str


class Provision(BaseModel):
    """One § (or Anlage) of a statute, as stored in the corpus and the index."""

    id: str = Field(description="Stable id used in citations, e.g. 'BGB-551'")
    law: str = Field(description="Citation abbreviation, e.g. 'BGB'")
    law_title: str
    section: str = Field(description="Section key without the § sign, e.g. '556a'")
    label: str = Field(description="As printed in the statute, e.g. '§ 556a'")
    title: str = ""
    path: list[str] = Field(default_factory=list, description="Buch/Abschnitt/Titel… headings")
    text: str = Field(description="Full provision text, Absätze separated by newlines")
    paragraphs: list[Paragraph] = Field(default_factory=list)
    footnotes: str = ""
    source: str = "gesetze-im-internet.de"
    source_url: str = ""
    doknr: str = ""
    version_note: str = Field(default="", description="'Zuletzt geändert durch …' of the statute")
    retrieved_at: str = ""
    corpus: str = Field(default="statute", description="'statute' or 'caselaw'")
    # Court decisions only (corpus == "caselaw"):
    decided: str = Field(default="", description="Date of the decision, YYYY-MM-DD")
    norms: str = Field(default="", description="Provisions the decision applies, as published")

    @property
    def citation(self) -> str:
        # a decision's label is already complete: "BGH, Urteil vom 18.03.2015 – VIII ZR 185/14"
        return self.label if self.corpus == "caselaw" else f"{self.label} {self.law}"

    def heading(self) -> str:
        return f"{self.citation} – {self.title}" if self.title else self.citation
