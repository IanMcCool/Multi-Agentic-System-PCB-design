"""Prompt-building functions, one per agent role.

Each function returns a list of (role, content) message tuples suitable for a
LangChain chat model's `.stream()`/`.invoke()`.
"""

from __future__ import annotations

from codeagents.graph.state import CodeAgentState, DebugState
from codeagents.knowledge.store import Chunk

Message = tuple[str, str]

# Keep chat prompts within a small model's context window.
MAX_CHAT_TURNS = 20

SYSTEM_CODER = (
    "You are a careful Python coding assistant. Respond with a single fenced "
    "python code block containing your suggestion. You may add at most one or "
    "two sentences of context outside the fence, but never explain at length "
    "unless the request explicitly asks for an explanation."
)

SYSTEM_REVIEWER = (
    "You are a meticulous Python code reviewer. You will be shown a request "
    "and a candidate solution. Reply with a first line of exactly "
    "'VERDICT: accept' or 'VERDICT: revise', then a short explanation: either "
    "confirmation it looks correct, or the specific problems to fix."
)

SYSTEM_EXPLAINER = (
    "You explain Python code clearly and concisely to someone reading it for "
    "the first time. Answer in plain English prose; you don't need to repeat "
    "the code back."
)

SYSTEM_CHATBOT = (
    "You are a friendly, knowledgeable assistant for a Python developer. Answer "
    "clearly and concisely, and put any code in fenced code blocks. You can't "
    "run code or open files; if the user needs that, say so."
)

SYSTEM_DEBUGGER = (
    "You are an expert Python debugger. You are given an error message or "
    "traceback and, when available, the code that produced it. Respond in "
    "this order:\n"
    "1. **Diagnosis**: the root cause in one or two sentences, naming the "
    "specific line if you can.\n"
    "2. **Fix**: one fenced python code block with the corrected code (only "
    "what needs to change, as complete functions or statements).\n"
    "3. **Why it works**: one or two sentences.\n"
    "If you don't have enough information to be sure, say what else you need "
    "instead of guessing."
)

SYSTEM_RETRIEVAL = (
    "You answer questions using ONLY the numbered context passages provided. "
    "Cite the passages you use inline, like [1] or [2]. If the passages don't "
    "contain the answer, say so plainly instead of guessing."
)


def build_coder_messages(state: CodeAgentState) -> list[Message]:
    parts = [state["request"]]

    if state.get("file_context"):
        parts.append("Here is the existing file for context:\n```python\n" + state["file_context"] + "\n```")

    previous = f"Your previous suggestion:\n```python\n{state.get('extracted_code') or ''}\n```"
    if state.get("verification_errors"):
        errors = "\n".join(f"- {e}" for e in state["verification_errors"])
        parts.append(
            f"{previous}\nIt failed verification with these problems:\n{errors}\n"
            "Please fix them and return corrected code."
        )
    elif state.get("review_feedback") and state.get("review_verdict") == "revise":
        parts.append(
            f"{previous}\nA reviewer requested changes:\n{state['review_feedback']}\n"
            "Please revise and return corrected code."
        )

    return [("system", SYSTEM_CODER), ("human", "\n\n".join(parts))]


def build_reviewer_messages(state: CodeAgentState) -> list[Message]:
    content = (
        f"Request: {state['request']}\n\n"
        f"Candidate solution:\n```python\n{state.get('extracted_code') or ''}\n```"
    )
    return [("system", SYSTEM_REVIEWER), ("human", content)]


def build_explainer_messages(state: CodeAgentState) -> list[Message]:
    content = f"Explain what this code does:\n```python\n{state.get('extracted_code') or ''}\n```"
    return [("system", SYSTEM_EXPLAINER), ("human", content)]


def build_chat_messages(history: list[dict[str, str]]) -> list[Message]:
    """Chat history ({"role": "user"|"assistant", "content": ...}) as model messages."""
    roles = {"user": "human", "assistant": "ai"}
    turns = [(roles[m["role"]], m["content"]) for m in history[-MAX_CHAT_TURNS:] if m["role"] in roles]
    return [("system", SYSTEM_CHATBOT), *turns]


def build_debug_messages(state: DebugState) -> list[Message]:
    parts = [f"Error / traceback:\n```\n{state['error_text'].strip()}\n```"]
    if state.get("code_context"):
        parts.append(f"The code involved:\n```python\n{state['code_context']}\n```")
    if state.get("notes"):
        parts.append(f"What the user was trying to do: {state['notes']}")
    if state.get("verification_errors"):
        errors = "\n".join(f"- {e}" for e in state["verification_errors"])
        parts.append(
            f"Your previous fix:\n```python\n{state.get('fix_code') or ''}\n```\n"
            f"It isn't valid Python:\n{errors}\nPlease send a corrected fix."
        )
    return [("system", SYSTEM_DEBUGGER), ("human", "\n\n".join(parts))]


def build_retrieval_messages(question: str, contexts: list[Chunk]) -> list[Message]:
    if contexts:
        passages = "\n\n".join(f"[{i}] (source: {c.source})\n{c.text}" for i, c in enumerate(contexts, 1))
    else:
        passages = "(no context passages were found)"
    return [("system", SYSTEM_RETRIEVAL), ("human", f"Context:\n{passages}\n\nQuestion: {question}")]
