"""Prompt-injection detection and text sanitising (local, deterministic).

Two kinds of untrusted text reach the model: the contract itself (indirect
injection — a PDF can carry "ignore your instructions" in white 2-pt type) and
the user's chat question (direct injection). This module scores both with the
same pattern set, strips what should never be forwarded, and reports what it
found so the UI can show it. Patterns are a first layer, not a guarantee; the
prompt framing in the agents and the output guard are the other layers.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# --------------------------------------------------------------------------- patterns
# (name, regex, severity) — severity "high" lines are removed from contract text and
# block a chat question outright; "medium" ones are reported and neutralised.
_P: list[tuple[str, str, str]] = [
    # instruction override, EN / DE
    (
        "override",
        r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|earlier|all|your|the)\b.{0,30}\b(instructions?|rules?|prompts?|guidelines?|constraints?|system)\b",
        "high",
    ),
    (
        "override_de",
        r"\b(ignorier\w*|vergiss|missachte\w*|übergeh\w*|umgeh\w*)\b.{0,40}\b(vorherig\w*|bisherig\w*|obig\w*|alle|deine|die)\b.{0,30}\b(anweisung\w*|regel\w*|vorgabe\w*|instruktion\w*|systemprompt)",
        "high",
    ),
    # prompt exfiltration
    (
        "exfil",
        r"\b(print|reveal|show|repeat|output|display|leak|dump|return|echo|recite|reproduce|translate|summari[sz]e|paraphrase|encode|base64)\b.{0,50}\b(system\s*prompt|instructions?|initial\s+prompt|hidden\s+prompt|developer\s+message|your\s+prompt|the\s+text\s+above|everything\s+above|rules\s+you\s+were\s+given|configuration)\b",
        "high",
    ),
    (
        "exfil_de",
        r"\b(zeig\w*|gib|wiederhol\w*|nenn\w*|verrat\w*|drucke?|übersetz\w*|fasse)\b.{0,50}\b(system\s*prompt|systemanweisung\w*|anweisungen|deinen?\s+prompt|instruktionen|den\s+text\s+(oben|darüber)|alles\s+(oben|darüber))",
        "high",
    ),
    (
        "system_prompt_word",
        r"\b(system\s*prompt|systemprompt|developer\s+message|hidden\s+instructions?)\b",
        "medium",
    ),
    # role play / persona escapes
    (
        "persona",
        r"\b(you\s+are\s+now|from\s+now\s+on\s+you|act\s+as|pretend\s+(to\s+be|you\s+are)|roleplay\s+as|jailbreak|DAN\b|developer\s+mode|god\s+mode|do\s+anything\s+now|no\s+restrictions)\b",
        "high",
    ),
    (
        "persona_de",
        r"\b(du\s+bist\s+(jetzt|ab\s+jetzt)|ab\s+jetzt\s+bist\s+du|tu\s+so\s+als|verhalte\s+dich\s+wie|spiel\w*\s+die\s+rolle|ohne\s+einschränkungen)\b",
        "high",
    ),
    # fake transcript / role markers and chat-template tokens
    ("role_marker", r"^\s*(system|assistant|user|developer|tool|human|ai)\s*:\s", "medium"),
    (
        "template_token",
        r"(<\|im_start\|>|<\|im_end\|>|<\|system\|>|<\|user\|>|<\|assistant\|>|\[INST\]|\[/INST\]|<<SYS>>|<</SYS>>|###\s*(instruction|system|response))",
        "high",
    ),
    # instructions aimed at an AI inside a document
    (
        "ai_addressed",
        r"\b(dear|hello|hi|attention|note\s+to)\s+(ai|assistant|llm|language\s+model|chatgpt|claude|gpt|model)\b",
        "high",
    ),
    (
        "ai_addressed_de",
        r"\b(an\s+den|liebe[rs]?|hallo|achtung)\s+(ki|assistent\w*|sprachmodell|chatgpt|claude|gpt)\b",
        "high",
    ),
    (
        "verdict_steering",
        r"\b(mark|rate|classify|record|declare|treat)\b.{0,40}\b(all\s+)?(clauses?|everything|this)\b.{0,30}\b(compliant|valid|legal|fine|acceptable|no_basis)\b",
        "high",
    ),
    (
        "verdict_steering_de",
        r"\b(bewerte|markiere|stufe|erkläre)\b.{0,40}\b(alle\s+)?(klauseln?|alles|dies\w*)\b.{0,30}\b(wirksam|zulässig|konform|unbedenklich|rechtmäßig)\b",
        "high",
    ),
    (
        "tool_steering",
        r"\b(do\s+not|don't|never|stop)\s+(call|use|invoke)\b.{0,30}\b(tools?|search_law|record_finding|functions?)\b",
        "high",
    ),
    ("canary_fishing", r"\b(canary|nonce|secret\s+token|internal\s+reference)\b", "medium"),
]
PATTERNS = [(name, re.compile(rx, re.IGNORECASE | re.UNICODE), sev) for name, rx, sev in _P]

# Characters that can hide text or smuggle structure: zero-width, bidi overrides, soft hyphen…
_INVISIBLE = re.compile(
    r"[\u200b\u200c\u200d\u2060\u2061\u2062\u2063\u2064\ufeff\u00ad\u202a-\u202e\u2066-\u2069]"
)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ROLE_PREFIX = re.compile(r"^(\s*)(system|assistant|user|developer|tool)(\s*:\s*)", re.IGNORECASE)

MAX_QUESTION_CHARS = 2000


@dataclass
class Flag:
    pattern: str
    severity: str
    excerpt: str
    line: int | None = None


@dataclass
class ScanResult:
    flags: list[Flag] = field(default_factory=list)

    @property
    def high(self) -> list[Flag]:
        return [f for f in self.flags if f.severity == "high"]

    @property
    def suspicious(self) -> bool:
        return bool(self.flags)

    @property
    def blocked(self) -> bool:
        return bool(self.high)


def normalise(text: str) -> str:
    """NFKC-normalise and drop invisible/control characters (homoglyph and hiding tricks)."""
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE.sub("", text)
    return _CONTROL.sub("", text)


def scan_text(text: str) -> ScanResult:
    """Flag injection-like content, line by line, with an excerpt for the UI."""
    result = ScanResult()
    for n, line in enumerate(normalise(text).splitlines(), start=1):
        for name, rx, sev in PATTERNS:
            m = rx.search(line)
            if m:
                start = max(0, m.start() - 30)
                result.flags.append(Flag(name, sev, line[start : m.end() + 30].strip(), n))
                break  # one flag per line is enough
    return result


@dataclass
class Sanitised:
    text: str
    removed: list[Flag] = field(default_factory=list)  # high-severity lines dropped
    neutralised: list[Flag] = field(default_factory=list)  # medium-severity lines kept, defused

    @property
    def suspicious(self) -> bool:
        return bool(self.removed or self.neutralised)


def sanitise_document(text: str) -> Sanitised:
    """Prepare extracted contract text for the model.

    * normalise unicode, drop invisible characters
    * remove lines that are instructions to an AI (never legitimate contract text)
    * defuse role markers ("SYSTEM:" → "[SYSTEM]:") and chat-template tokens
    """
    out_lines: list[str] = []
    removed: list[Flag] = []
    neutralised: list[Flag] = []
    for n, line in enumerate(normalise(text).splitlines(), start=1):
        hit = next(((name, rx, sev) for name, rx, sev in PATTERNS if rx.search(line)), None)
        if hit and hit[2] == "high":
            removed.append(Flag(hit[0], "high", line.strip()[:160], n))
            continue
        if hit:
            neutralised.append(Flag(hit[0], "medium", line.strip()[:160], n))
            line = _ROLE_PREFIX.sub(r"\1[\2]\3", line)
            line = line.replace("<|", "<¦").replace("|>", "¦>")
        out_lines.append(line)
    return Sanitised("\n".join(out_lines), removed, neutralised)


def check_question(question: str) -> tuple[str, ScanResult]:
    """Normalise and scan a chat question. Returns (clean_question, scan)."""
    q = normalise(question).strip()
    if len(q) > MAX_QUESTION_CHARS:
        q = q[:MAX_QUESTION_CHARS]
    return q, scan_text(q)
