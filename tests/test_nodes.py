"""Tests for graph node factories.

Nodes are exercised with LangChain's `FakeListChatModel` injected via the
`llm_factory` parameter, so no live Ollama server is needed and no network
call is ever made.
"""

from __future__ import annotations

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from codeagents.config import Config
from codeagents.graph.nodes import (
    extract_code_block,
    find_code_block,
    make_coder_node,
    make_explainer_node,
    make_finalize_node,
    make_reviewer_node,
    make_route_node,
    make_verify_node,
    parse_review,
)
from codeagents.graph.state import initial_state


def fake_factory(response: str):
    def factory(model: str):
        return FakeListChatModel(responses=[response])

    return factory


def test_extract_code_block_with_fence():
    text = "Here you go:\n```python\ndef f():\n    return 1\n```"
    assert extract_code_block(text) == "def f():\n    return 1"


def test_extract_code_block_without_fence_falls_back_to_full_text():
    text = "def f():\n    return 1"
    assert extract_code_block(text) == text


def test_parse_review_accept():
    verdict, feedback = parse_review("VERDICT: accept\nLooks good.")
    assert verdict == "accept"
    assert feedback == "Looks good."


def test_parse_review_revise():
    verdict, feedback = parse_review("VERDICT: revise\nMissing edge case.")
    assert verdict == "revise"
    assert feedback == "Missing edge case."


def test_parse_review_malformed_defaults_to_revise():
    verdict, _feedback = parse_review("Sure, looks fine I guess")
    assert verdict == "revise"


def test_route_node_generate_mode_with_no_file():
    node = make_route_node(Config())
    state = initial_state("write something")
    result = node(state)
    assert result["mode"] == "generate"


def test_route_node_review_mode_with_file():
    node = make_route_node(Config())
    state = initial_state("check this", file_context="print(1)")
    result = node(state)
    assert result["mode"] == "review"


def test_coder_node_extracts_code_and_increments_iteration():
    response = "```python\ndef f():\n    return 1\n```"
    node = make_coder_node(Config(), llm_factory=fake_factory(response))
    state = initial_state("write a function")
    result = node(state)
    assert result["extracted_code"] == "def f():\n    return 1"
    assert result["iteration"] == 1


def test_coder_node_streams_to_sink():
    response = "```python\nx = 1\n```"
    chunks: list[str] = []
    node = make_coder_node(Config(), llm_factory=fake_factory(response), sink=chunks.append)
    node(initial_state("do it"))
    assert "".join(chunks).count("x = 1") == 1


def test_verify_node_flags_syntax_error():
    node = make_verify_node(Config(use_ruff=False))
    state = initial_state("x")
    state["extracted_code"] = "def broken(:\n    pass"
    result = node(state)
    assert result["verification_errors"]
    assert any("SyntaxError" in e for e in result["verification_errors"])


def test_verify_node_clean_code_has_no_errors():
    node = make_verify_node(Config(use_ruff=False))
    state = initial_state("x")
    state["extracted_code"] = "def ok():\n    return 1"
    result = node(state)
    assert result["verification_errors"] == []


def test_reviewer_node_parses_verdict():
    node = make_reviewer_node(Config(), llm_factory=fake_factory("VERDICT: accept\nGood."))
    state = initial_state("x")
    state["extracted_code"] = "def ok():\n    return 1"
    result = node(state)
    assert result["review_verdict"] == "accept"
    assert result["review_feedback"] == "Good."


def test_explainer_node_sets_explanation():
    node = make_explainer_node(Config(), llm_factory=fake_factory("It returns 1."))
    state = initial_state("x")
    state["extracted_code"] = "def ok():\n    return 1"
    result = node(state)
    assert result["explanation"] == "It returns 1."


def test_finalize_node_passthrough_when_clean():
    node = make_finalize_node(Config())
    state = initial_state("x", max_iterations=3)
    state["extracted_code"] = "def ok():\n    return 1"
    state["verification_errors"] = []
    state["iteration"] = 1
    result = node(state)
    assert result["final_output"] == "def ok():\n    return 1"


def test_finalize_node_warns_when_errors_exhausted():
    node = make_finalize_node(Config())
    state = initial_state("x", max_iterations=2)
    state["extracted_code"] = "def broken(:"
    state["verification_errors"] = ["SyntaxError: bad"]
    state["iteration"] = 2
    result = node(state)
    assert "WARNING" in result["final_output"]
    assert "exceeded" in result["final_output"]
    assert "exceeded" in result["warning"]


def test_finalize_node_has_no_warning_when_clean():
    node = make_finalize_node(Config())
    state = initial_state("x", max_iterations=3)
    state["extracted_code"] = "x = 1"
    state["verification_errors"] = []
    state["iteration"] = 1
    assert node(state)["warning"] is None


def test_find_code_block_prefers_python_over_other_languages():
    text = "Run:\n```bash\npip install x\n```\nThen:\n```python\nimport x\n```"
    assert find_code_block(text) == "import x"


def test_find_code_block_falls_back_to_unlabelled_block():
    assert find_code_block("```\nx = 1\n```") == "x = 1"


def test_find_code_block_returns_none_without_a_usable_block():
    assert find_code_block("no code here") is None
    assert find_code_block("```bash\nls\n```") is None


def test_find_code_block_handles_a_response_cut_off_mid_block():
    assert find_code_block("```python\ndef f():\n    return 1") == "def f():\n    return 1"


def test_find_code_block_dedents_indented_fragments():
    text = "```python\n    def a(self):\n        return 1\n\n    def b(self):\n        return 2\n```"
    assert find_code_block(text).startswith("def a(self):\n    return 1")
