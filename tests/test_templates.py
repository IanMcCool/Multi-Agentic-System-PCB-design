"""Tests for prompt construction."""

from __future__ import annotations

from codeagents.graph.state import initial_state
from codeagents.knowledge.store import Chunk
from codeagents.prompts.templates import (
    MAX_CHAT_TURNS,
    build_chat_messages,
    build_coder_messages,
    build_retrieval_messages,
)


def test_chat_messages_map_roles_after_the_system_prompt():
    messages = build_chat_messages([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}])
    assert messages[0][0] == "system"
    assert messages[1:] == [("human", "hi"), ("ai", "hello")]


def test_chat_history_is_truncated_to_recent_turns():
    history = [{"role": "user", "content": str(i)} for i in range(MAX_CHAT_TURNS + 5)]
    messages = build_chat_messages(history)
    assert len(messages) == MAX_CHAT_TURNS + 1
    assert messages[-1] == ("human", str(MAX_CHAT_TURNS + 4))


def test_retrieval_messages_number_the_passages():
    prompt = build_retrieval_messages("q?", [Chunk("one", "a.py"), Chunk("two", "https://x.org")])[1][1]
    assert "[1] (source: a.py)\none" in prompt
    assert "[2] (source: https://x.org)\ntwo" in prompt
    assert prompt.endswith("Question: q?")


def test_coder_retry_prompt_includes_previous_code_and_errors():
    state = initial_state("write f")
    state["extracted_code"] = "def f(:"
    state["verification_errors"] = ["SyntaxError: invalid syntax (line 1)"]
    prompt = build_coder_messages(state)[1][1]
    assert "def f(:" in prompt
    assert "SyntaxError" in prompt
