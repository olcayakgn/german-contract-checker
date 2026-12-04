"""The downloadable PDF report."""

import unicodedata

import pymupdf
from test_analysis import CLAUSES, QUOTE_551

from contract_checker.analysis.schemas import ClauseAnalysis, Finding
from contract_checker.ui.report_pdf import build_report_pdf


def test_report_pdf_holds_verdicts_sources_quotes_and_the_users_marks():
    finding = Finding(
        clause_id="§ 5",
        verdict="likely_invalid",
        provision_ids=["BGB-551"],
        quote=QUOTE_551,
        reasoning="Vier Monatsmieten übersteigen das Dreifache – „zu hoch“.",
    )
    wrong = finding.model_copy(update={"review": "rejected", "review_comment": "Später gesenkt."})
    unverified = Finding(clause_id="§ 3", verdict="no_basis", verified=False)
    results = [
        ClauseAnalysis(clause_id="§ 3", heading="Miete", findings=[unverified]),
        ClauseAnalysis(clause_id="§ 5", heading="Mietsicherheit", findings=[finding, wrong]),
    ]
    overall = ClauseAnalysis(clause_id="Whole contract", summary="Nothing interacts.")
    pdf = build_report_pdf(
        results, CLAUSES, {"BGB-551": "§ 551 BGB"}, overall, "vertrag.pdf", "tenancy"
    )
    raw = "".join(page.get_text() for page in pymupdf.open(stream=pdf))
    text = " ".join(unicodedata.normalize("NFKC", raw).split())  # undo the "fi" ligature
    assert "Contract check report" in text and "not legal advice" in text
    assert "§ 5 Mietsicherheit — Likely invalid" in text
    assert "Based on: § 551 BGB" in text and "höchstens das Dreifache" in text
    assert "marked as wrong by you: Später gesenkt." in text
    assert "no verified legal basis found" in text and "Nothing interacts." in text
    assert "übersteigen das Dreifache – „zu hoch“" in text  # umlauts, dash and German quotes
    assert "zwischen [PERSON_1]" not in text  # the preamble was not among the results
