"""Optional tracing of agent runs with Langfuse. Off unless configured.

Set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` (and `LANGFUSE_HOST` for a self-hosted
server) in `.env`, and install the extra: `uv sync --extra tracing`. Then every graph run
(analysis, chat, letter) is sent as a trace: nodes, model calls, tool results, timings.

Privacy: a trace shows what flows through the graphs, and that is redacted text only
(original names never enter graph state). As a second safeguard, every value passes
`_mask` before export, which replaces any original the redaction knows by its placeholder.
"""

from __future__ import annotations

from functools import lru_cache

from .config import settings
from .redact.engine import replace_known

_known: dict[str, list[str]] = {}  # placeholder → original spellings of the open contract


def _mask(*, data, **_):
    """Langfuse calls this on everything before it leaves the process."""
    if isinstance(data, str):
        return replace_known(data, _known) if _known else data
    if isinstance(data, dict):
        return {k: _mask(data=v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [_mask(data=v) for v in data]
    return data


def enabled() -> bool:
    return bool(settings.langfuse_public_key and settings.langfuse_secret_key)


@lru_cache(maxsize=1)
def _client():
    from langfuse import Langfuse

    return Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host or None,
        mask=_mask,
    )


def callbacks(known_values: dict[str, list[str]] | None = None) -> list:
    """LangChain callbacks for a graph run: a Langfuse handler, or nothing if tracing is off."""
    if not enabled():
        return []
    try:
        from langfuse.langchain import CallbackHandler
    except ImportError:  # keys set but the extra is not installed: run untraced
        return []
    _known.clear()
    _known.update(known_values or {})
    _client()
    return [CallbackHandler(public_key=settings.langfuse_public_key)]


def flush() -> None:
    """Send what is buffered. Needed before a short script exits."""
    if enabled() and _client.cache_info().currsize:
        _client().flush()
