"""Hard limits and a per-session budget, so adversarial or just huge inputs
cannot run up the bill or stall the machine."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

MAX_UPLOAD_MB = 25
MAX_PDF_PAGES = 60  # pages processed (OCR is ~2–4 s/page)
MAX_DOCUMENT_CHARS = 300_000
MAX_CLAUSES_PER_ANALYSIS = 60
MAX_CLAUSE_CHARS_TO_MODEL = 4_000
MAX_TOOL_ARG_CHARS = 500
MAX_CHAT_TURNS = 40
MAX_QUESTIONS_PER_CLAUSE = 2  # ask_user calls the agent may make for one clause
MAX_LLM_CALLS_PER_SESSION = 300
MAX_TOKENS_PER_SESSION = 2_000_000


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class SessionBudget:
    """Counts LLM calls and tokens across one UI session (or one CLI run)."""

    max_calls: int = MAX_LLM_CALLS_PER_SESSION
    max_tokens: int = MAX_TOKENS_PER_SESSION
    calls: int = 0
    tokens: int = 0
    cost: float = 0.0  # USD
    max_cost: float = 0.0  # USD; 0 means no spending cap
    blocked_events: list[str] = field(default_factory=list)
    # Clauses are analysed in parallel: calls that are under way count against the limit,
    # so several threads cannot pass the check together and overshoot it.
    in_flight: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def check(self) -> None:
        if self.calls + self.in_flight >= self.max_calls:
            raise BudgetExceeded(f"session limit of {self.max_calls} model calls reached")
        if self.tokens >= self.max_tokens:
            raise BudgetExceeded(f"session limit of {self.max_tokens:,} tokens reached")
        if self.max_cost and self.cost >= self.max_cost:
            raise BudgetExceeded(f"spending cap of {self.max_cost:.2f} USD reached")

    def start(self) -> None:
        """Check the budget and reserve one call. Follow with `record` or `abort`."""
        with self._lock:
            self.check()
            self.in_flight += 1

    def abort(self) -> None:
        with self._lock:
            self.in_flight = max(0, self.in_flight - 1)

    def record(self, prompt_tokens: int, completion_tokens: int, cost: float = 0.0) -> None:
        with self._lock:
            self.in_flight = max(0, self.in_flight - 1)
            self.calls += 1
            self.tokens += int(prompt_tokens or 0) + int(completion_tokens or 0)
            self.cost += cost or 0.0

    def note(self, event: str) -> None:
        self.blocked_events.append(event)

    def summary(self) -> str:
        return f"{self.calls}/{self.max_calls} calls · {self.tokens:,}/{self.max_tokens:,} tokens"


def clip_args(arguments: dict, max_chars: int = MAX_TOOL_ARG_CHARS) -> dict:
    """Bound string arguments the model passes to tools (queries, ids, quotes)."""
    out = {}
    for k, v in arguments.items():
        if (
            isinstance(v, str)
            and len(v) > max_chars
            and k not in ("quote", "reasoning", "subject_match")
        ):
            out[k] = v[:max_chars]
        elif isinstance(v, str) and len(v) > 8 * max_chars:
            out[k] = v[: 8 * max_chars]
        else:
            out[k] = v
    return out
