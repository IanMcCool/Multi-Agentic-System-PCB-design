"""LangGraph state schemas for the codeagents pipelines."""

from __future__ import annotations

from typing import Literal, TypedDict

from codeagents.knowledge.store import Chunk


class CodeAgentState(TypedDict):
    request: str
    file_context: str | None
    file_path: str | None
    mode: Literal["generate", "review", "explain"]
    coder_output: str | None
    extracted_code: str | None
    verification_errors: list[str] | None
    review_feedback: str | None
    review_verdict: Literal["accept", "revise"] | None
    iteration: int
    max_iterations: int
    final_output: str | None
    explanation: str | None
    warning: str | None


def initial_state(
    request: str,
    *,
    file_context: str | None = None,
    file_path: str | None = None,
    mode: Literal["generate", "review", "explain"] = "generate",
    max_iterations: int = 3,
) -> CodeAgentState:
    return CodeAgentState(
        request=request,
        file_context=file_context,
        file_path=file_path,
        mode=mode,
        coder_output=None,
        extracted_code=None,
        verification_errors=None,
        review_feedback=None,
        review_verdict=None,
        iteration=0,
        max_iterations=max_iterations,
        final_output=None,
        explanation=None,
        warning=None,
    )


class DebugState(TypedDict):
    error_text: str
    code_context: str | None
    notes: str | None
    debugger_output: str | None
    fix_code: str | None
    verification_errors: list[str]
    iteration: int
    max_iterations: int


def initial_debug_state(
    error_text: str,
    *,
    code_context: str | None = None,
    notes: str | None = None,
    max_iterations: int = 3,
) -> DebugState:
    return DebugState(
        error_text=error_text,
        code_context=code_context or None,
        notes=notes or None,
        debugger_output=None,
        fix_code=None,
        verification_errors=[],
        iteration=0,
        max_iterations=max_iterations,
    )


class ResearchState(TypedDict):
    question: str
    use_web: bool
    contexts: list[Chunk]
    notes: list[str]
    answer: str | None


def initial_research_state(question: str, *, use_web: bool = False) -> ResearchState:
    return ResearchState(question=question, use_web=use_web, contexts=[], notes=[], answer=None)
