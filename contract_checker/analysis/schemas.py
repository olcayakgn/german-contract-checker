"""Data types for the analysis layer (findings, tool traces, per-clause results)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Verdict = Literal["likely_invalid", "questionable", "compliant", "no_basis"]
VERDICTS: tuple[str, ...] = ("likely_invalid", "questionable", "compliant", "no_basis")
VERDICT_LABELS = {
    "likely_invalid": "Likely invalid",
    "questionable": "Questionable",
    "compliant": "Compliant",
    "no_basis": "No basis in indexed statutes",
}


class Finding(BaseModel):
    clause_id: str
    verdict: Verdict
    provision_ids: list[str] = Field(default_factory=list)
    quote: str = ""
    reasoning: str = ""
    subject_match: str = ""  # which sentence of the cited provision governs the clause's subject
    # Set by the verifier inside record_finding; a finding only exists if accepted.
    verified: bool = True
    # "rejected" once the user marked the finding as wrong, else "".
    review: str = ""
    review_comment: str = ""


class ToolCall(BaseModel):
    name: str
    arguments: dict
    result: dict | list | str | None = None
    ok: bool = True
    elapsed_ms: int = 0


class ClauseAnalysis(BaseModel):
    clause_id: str
    heading: str = ""
    findings: list[Finding] = Field(default_factory=list)
    summary: str = ""
    tool_trace: list[ToolCall] = Field(default_factory=list)
    retrieved_ids: list[str] = Field(default_factory=list)
    rejected_findings: list[str] = Field(default_factory=list)
    security_notes: list[str] = Field(default_factory=list)  # sanitiser / output-guard events
    # past feedback on similar clauses that was given to the model as context (long-term memory)
    feedback_used: list[str] = Field(default_factory=list)
    model: str = ""
    iterations: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_s: float = 0.0
    error: str = ""

    @property
    def worst_verdict(self) -> str:
        order = {"likely_invalid": 0, "questionable": 1, "compliant": 2, "no_basis": 3}
        # a finding the user rejected stays visible but no longer decides the headline verdict
        verdicts = [f.verdict for f in self.findings if f.review != "rejected"]
        return min(verdicts, key=lambda v: order[v]) if verdicts else "no_basis"


class RequestLog(BaseModel):
    """Exactly what was sent to OpenRouter for one LLM call (for the audit view)."""

    model: str
    messages: list[dict]
    tools: list[str]
    temperature: float
