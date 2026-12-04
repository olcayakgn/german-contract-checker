"""OpenRouter chat client (LangChain `ChatOpenAI`) behind a small interface.

This is the only module in the project that talks to a remote service. It
receives exactly what the agent passes in: the system prompt, the redacted
clause, tool results (statute text and calculator output) and the tool schemas.

The agent keeps its transcript as OpenAI-style message dicts (that is what the
audit log shows); they are converted to LangChain messages per call, and the
reply is converted back.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Protocol

from ..config import settings


@dataclass
class ToolCallRequest:
    id: str
    name: str
    arguments_json: str


@dataclass
class LLMReply:
    content: str | None
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost: float = 0.0  # USD, as billed by OpenRouter
    raw_assistant_message: dict = field(default_factory=dict)  # appended to the transcript


class LLMClient(Protocol):
    model: str

    def chat(self, messages: list[dict], tools: list[dict], temperature: float) -> LLMReply: ...


class MissingAPIKey(RuntimeError):
    pass


# Offered in the UI's model picker: all support tool calling and read German well.
SUGGESTED_MODELS = (
    "openai/gpt-4.1-mini",
    "anthropic/claude-haiku-5.5",
    "google/gemini-3.8-flash",
    "mistralai/mistral-large-4-0",
    "anthropic/claude-sonnet-5.5",
)


def available_models(wanted: tuple[str, ...] = SUGGESTED_MODELS) -> dict[str, str]:
    """The suggested models OpenRouter currently serves with tool calling: id → label."""
    import httpx

    resp = httpx.get(f"{settings.openrouter_base_url}/models", timeout=15)
    resp.raise_for_status()
    return pick_models(resp.json()["data"], wanted)


def pick_models(data: list[dict], wanted: tuple[str, ...]) -> dict[str, str]:
    by_id = {m["id"]: m for m in data if "tools" in m.get("supported_parameters", [])}
    out = {}
    for mid in wanted:
        if m := by_id.get(mid):
            p = m["pricing"]
            price = f"${float(p['prompt']) * 1e6:.2f} / ${float(p['completion']) * 1e6:.2f}"
            out[mid] = f"{m['name']} · {price} per 1M tokens in/out"
    return out


class OpenRouterClient:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        max_tokens: int | None = None,
        timeout: float = 120.0,
    ):
        from langchain_openai import ChatOpenAI

        key = api_key or settings.openrouter_api_key
        if not key:
            raise MissingAPIKey("OPENROUTER_API_KEY is not set (see .env.example)")
        self.model = model or settings.openrouter_model
        self.max_tokens = max_tokens or settings.llm_max_tokens
        self._llm = ChatOpenAI(
            model=self.model,
            api_key=key,
            base_url=base_url or settings.openrouter_base_url,
            max_tokens=self.max_tokens,
            timeout=timeout,
            default_headers={"X-Title": settings.openrouter_app_name},
        )

    def chat(self, messages: list[dict], tools: list[dict], temperature: float) -> LLMReply:
        from langchain_core.messages import convert_to_messages

        # assistant turns that only call tools have no "content", which LangChain requires
        lc_messages = convert_to_messages(
            [{**m, "content": m.get("content") or ""} for m in messages]
        )
        runnable = self._llm.bind_tools(tools, tool_choice="auto") if tools else self._llm
        msg = runnable.invoke(lc_messages, temperature=temperature)
        return to_reply(msg)


def to_reply(msg) -> LLMReply:
    """LangChain AIMessage → LLMReply (+ the OpenAI-style dict for the transcript)."""
    # Calls with unparseable arguments land in invalid_tool_calls; keep them so the agent
    # can answer each one with an error (every call id needs a tool reply).
    calls = [
        ToolCallRequest(tc["id"], tc["name"], json.dumps(tc["args"], ensure_ascii=False))
        for tc in msg.tool_calls
    ] + [
        ToolCallRequest(tc["id"], tc["name"] or "", tc["args"] or "{}")
        for tc in msg.invalid_tool_calls
    ]
    content = msg.content if isinstance(msg.content, str) else msg.text
    raw: dict = {"role": "assistant", "content": content or None}
    if calls:
        raw["tool_calls"] = [
            {
                "id": c.id,
                "type": "function",
                "function": {"name": c.name, "arguments": c.arguments_json},
            }
            for c in calls
        ]
    usage = msg.usage_metadata or {}
    return LLMReply(
        content=content or None,
        tool_calls=calls,
        prompt_tokens=usage.get("input_tokens", 0) or 0,
        completion_tokens=usage.get("output_tokens", 0) or 0,
        cost=float(msg.response_metadata.get("token_usage", {}).get("cost") or 0),
        raw_assistant_message={k: v for k, v in raw.items() if v is not None},
    )
