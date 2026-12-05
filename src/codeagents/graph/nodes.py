"""Node factories for the codeagents LangGraph pipeline.

Every node is produced by a `make_*_node(config, llm_factory=None, sink=None)`
function rather than being a bare module-level function. That indirection is
what makes the graph testable: tests pass a fake `llm_factory` instead of a
real `ChatOllama`, and `sink` (a callable that receives streamed text chunks)
instead of a real terminal, so no test depends on a live Ollama server.
"""

from __future__ import annotations

import re
import textwrap
from collections.abc import Callable
from typing import Literal

from codeagents.cloud import ChatModelLike, ModelSpec, Notice, make_llm_factory, running_model
from codeagents.config import Config
from codeagents.graph.state import CodeAgentState
from codeagents.prompts import templates
from codeagents.verify.gate import verify_python_code

StreamSink = Callable[[str], None]


LLMFactory = Callable[[ModelSpec | str], ChatModelLike]

# A fenced block: ```lang (+ optional info string), then everything up to the
# closing fence — or the end of the text, so a response cut off mid-block
# still yields its code.
_FENCE_RE = re.compile(r"```([\w+.-]*)[^\n]*\n(.*?)(?:```|\Z)", re.DOTALL)
_PYTHON_LANGS = {"python", "python3", "py", "py3"}


def ollama_llm_factory(
    base_url: str,
    temperature: float,
    *,
    on_notice: Notice | None = None,
) -> LLMFactory:
    """Ollama-backed factory. Cloud models fall back to their local counterpart
    (see `codeagents.cloud`); plain names behave exactly as before.
    """
    return make_llm_factory(base_url, temperature, on_notice=on_notice)


def default_llm_factory(config: Config, *, on_notice: Notice | None = None) -> LLMFactory:
    return ollama_llm_factory(config.ollama_base_url, config.temperature, on_notice=on_notice)


def find_code_block(text: str) -> str | None:
    """Contents of the first python-labelled fenced block, falling back to the
    first unlabelled one; None if there's no usable block. Blocks in other
    languages (```bash, ```text, …) are ignored, so an echoed traceback or
    shell command is never mistaken for the code.
    """
    blocks = [(lang.lower(), textwrap.dedent(body).strip()) for lang, body in _FENCE_RE.findall(text)]
    for lang, body in blocks:
        if lang in _PYTHON_LANGS:
            return body
    for lang, body in blocks:
        if not lang:
            return body
    return None


def extract_code_block(text: str) -> str:
    """Like find_code_block, but falls back to the whole response, so a model
    that forgets to fence its answer still produces something to verify.
    """
    block = find_code_block(text)
    return block if block is not None else text.strip()


def parse_review(output: str) -> tuple[Literal["accept", "revise"], str]:
    """Parse a Reviewer response of the form:

        VERDICT: accept|revise
        <feedback...>

    Defaults to "revise" if the first line isn't a recognizable verdict, so a
    malformed response from a small model fails safe (loops for another
    look) instead of silently being accepted.
    """
    lines = output.strip().splitlines()
    if lines and lines[0].strip().lower().startswith("verdict:"):
        value = lines[0].split(":", 1)[1].strip().lower()
        verdict: Literal["accept", "revise"] = "accept" if value.startswith("accept") else "revise"
        feedback = "\n".join(lines[1:]).strip()
        return verdict, feedback
    return "revise", output.strip()


def stream_chat(
    llm: ChatModelLike,
    messages: list[tuple[str, str]],
    sink: StreamSink | None,
    label: str | None = None,
) -> str:
    """Stream a chat completion, forwarding each text chunk to `sink`.

    If `label` is given the sink is told a new agent section is starting.
    Sinks with a `start_section(label)` method (the Streamlit UI) render the
    heading themselves; plain callables (the CLI, tests) get a text banner.
    """
    start_section = getattr(sink, "start_section", None)
    if sink is not None and label is not None:
        if start_section is not None:
            start_section(label)
        else:
            sink(f"\n--- {label} ---\n")
    pieces: list[str] = []
    for chunk in llm.stream(messages):
        text = getattr(chunk, "content", None) or ""
        if text:
            pieces.append(text)
            if sink is not None:
                sink(text)
    if sink is not None and label is not None and start_section is None:
        sink("\n")
    return "".join(pieces)


def make_route_node(config: Config):
    def route_node(state: CodeAgentState) -> CodeAgentState:
        # Heuristic router (no LLM call): reviewing an existing file is
        # cheaper and more reliable to detect from --file than to ask a
        # model to classify.
        mode: Literal["generate", "review"] = "review" if state.get("file_context") else "generate"
        return {**state, "mode": mode}

    return route_node


def make_coder_node(config: Config, llm_factory: LLMFactory | None = None, sink: StreamSink | None = None):
    factory = llm_factory or default_llm_factory(config)

    def coder_node(state: CodeAgentState) -> CodeAgentState:
        llm = factory(config.coder_model)
        messages = templates.build_coder_messages(state)
        model = running_model(llm, config.coder_model)
        label = f"Coding agent ({model}), attempt {state['iteration'] + 1}"
        output = stream_chat(llm, messages, sink, label=label)
        return {
            **state,
            "coder_output": output,
            "extracted_code": extract_code_block(output),
            "iteration": state["iteration"] + 1,
            # Clear stale signals from a prior loop so verify/review see this
            # attempt's output fresh, not last iteration's verdict.
            "verification_errors": None,
            "review_verdict": None,
        }

    return coder_node


def make_verify_node(config: Config):
    def verify_node(state: CodeAgentState) -> CodeAgentState:
        result = verify_python_code(state.get("extracted_code") or "", use_ruff=config.use_ruff)
        return {**state, "verification_errors": result.errors}

    return verify_node


def make_reviewer_node(config: Config, llm_factory: LLMFactory | None = None, sink: StreamSink | None = None):
    factory = llm_factory or default_llm_factory(config)

    def reviewer_node(state: CodeAgentState) -> CodeAgentState:
        llm = factory(config.reviewer_model)
        messages = templates.build_reviewer_messages(state)
        label = f"Reviewer ({running_model(llm, config.reviewer_model)})"
        output = stream_chat(llm, messages, sink, label=label)
        verdict, feedback = parse_review(output)
        return {**state, "review_verdict": verdict, "review_feedback": feedback}

    return reviewer_node


def make_explainer_node(config: Config, llm_factory: LLMFactory | None = None, sink: StreamSink | None = None):
    factory = llm_factory or default_llm_factory(config)

    def explainer_node(state: CodeAgentState) -> CodeAgentState:
        llm = factory(config.explainer_model)
        messages = templates.build_explainer_messages(state)
        label = f"Explainer ({running_model(llm, config.explainer_model)})"
        output = stream_chat(llm, messages, sink, label=label)
        return {**state, "explanation": output}

    return explainer_node


def make_finalize_node(config: Config):
    def finalize_node(state: CodeAgentState) -> CodeAgentState:
        code = state.get("extracted_code") or ""
        errors = state.get("verification_errors") or []
        exhausted = state["iteration"] >= state["max_iterations"]

        warning: str | None = None
        if errors and exhausted:
            warning = (
                f"unverified - exceeded {state['max_iterations']} revision attempts; "
                "remaining problems:\n" + "\n".join(f"  - {e}" for e in errors)
            )
        elif not errors and state.get("review_verdict") == "revise" and exhausted:
            warning = (
                f"unverified - reviewer still requested changes after {state['max_iterations']} attempts; "
                f"last feedback: {state.get('review_feedback')}"
            )

        pieces = []
        if warning:
            pieces.append(f"# WARNING: {warning}")
        pieces.append(code)
        if state.get("explanation"):
            pieces.append("\n# Explanation:\n# " + state["explanation"].replace("\n", "\n# "))

        return {**state, "final_output": "\n".join(pieces), "warning": warning}

    return finalize_node
