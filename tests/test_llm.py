"""OpenRouter client (LangChain ChatOpenAI): message conversion both ways, no network."""

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI

from contract_checker.analysis.llm import MissingAPIKey, OpenRouterClient, pick_models, to_reply
from contract_checker.analysis.tools import OPENAI_TOOLS


class FakeModel:
    """Stands in for ChatOpenAI: records what LangChain would send, returns a fixed reply."""

    def __init__(self, reply: AIMessage):
        self.reply, self.tools, self.tool_choice, self.calls = reply, None, None, []

    def bind_tools(self, tools, tool_choice=None):
        self.tools, self.tool_choice = tools, tool_choice
        return self

    def invoke(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return self.reply


def test_client_is_langchain_chatopenai_on_openrouter():
    client = OpenRouterClient(api_key="sk-or-test", model="openai/gpt-4.1-mini")
    assert isinstance(client._llm, ChatOpenAI)
    assert client._llm.model_name == "openai/gpt-4.1-mini"
    assert "openrouter.ai" in str(client._llm.openai_api_base)


def test_missing_key(monkeypatch):
    monkeypatch.setattr("contract_checker.analysis.llm.settings.openrouter_api_key", "")
    with pytest.raises(MissingAPIKey):
        OpenRouterClient()


def test_chat_converts_transcript_and_binds_tools():
    client = OpenRouterClient(api_key="sk-or-test")
    fake = FakeModel(
        AIMessage(
            content="",
            tool_calls=[{"id": "c2", "name": "get_provision", "args": {"provision_id": "BGB-551"}}],
            usage_metadata={"input_tokens": 120, "output_tokens": 15, "total_tokens": 135},
        )
    )
    client._llm = fake
    transcript = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "§ 5 Kaution"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "search_law", "arguments": '{"query": "Kaution"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": '{"hits": []}'},
    ]
    reply = client.chat(transcript, OPENAI_TOOLS, 0.0)

    sent, kwargs = fake.calls[0]
    assert [type(m) for m in sent] == [SystemMessage, HumanMessage, AIMessage, ToolMessage]
    assert sent[2].tool_calls[0]["args"] == {"query": "Kaution"} and sent[3].tool_call_id == "c1"
    assert (
        fake.tools == OPENAI_TOOLS and fake.tool_choice == "auto" and kwargs["temperature"] == 0.0
    )

    assert reply.tool_calls[0].name == "get_provision"
    assert json.loads(reply.tool_calls[0].arguments_json) == {"provision_id": "BGB-551"}
    assert (reply.prompt_tokens, reply.completion_tokens) == (120, 15)
    assert reply.raw_assistant_message["tool_calls"][0]["id"] == "c2"


def test_reply_keeps_invalid_tool_calls_and_plain_text():
    msg = AIMessage(
        content="",
        invalid_tool_calls=[{"id": "c3", "name": "search_law", "args": "{bad", "error": None}],
    )
    reply = to_reply(msg)
    assert reply.tool_calls[0].id == "c3" and reply.tool_calls[0].arguments_json == "{bad"
    assert reply.raw_assistant_message["tool_calls"][0]["function"]["arguments"] == "{bad"

    text = to_reply(AIMessage(content="Keine Grundlage."))
    assert text.content == "Keine Grundlage." and not text.tool_calls
    assert text.raw_assistant_message == {"role": "assistant", "content": "Keine Grundlage."}


def test_reply_carries_openrouter_cost_into_budget():
    from contract_checker.safety.limits import SessionBudget

    msg = AIMessage(content="ok", response_metadata={"token_usage": {"cost": 0.0021}})
    reply = to_reply(msg)
    assert reply.cost == 0.0021 and to_reply(AIMessage(content="ok")).cost == 0.0
    budget = SessionBudget()
    budget.record(100, 10, reply.cost)
    budget.record(100, 10, reply.cost)
    assert budget.tokens == 220 and round(budget.cost, 6) == 0.0042


def test_pick_models_keeps_order_and_requires_tool_support():
    data = [
        {
            "id": "b/two",
            "name": "Two",
            "supported_parameters": ["tools"],
            "pricing": {"prompt": "0.000002", "completion": "0.00001"},
        },
        {
            "id": "a/one",
            "name": "One",
            "supported_parameters": ["tools"],
            "pricing": {"prompt": "0.0000001", "completion": "0.0000005"},
        },
        {
            "id": "c/notools",
            "name": "No tools",
            "supported_parameters": [],
            "pricing": {"prompt": "0", "completion": "0"},
        },
    ]
    picked = pick_models(data, ("a/one", "b/two", "c/notools", "d/gone"))
    assert list(picked) == ["a/one", "b/two"]
    assert picked["b/two"] == "Two · $2.00 / $10.00 per 1M tokens in/out"
