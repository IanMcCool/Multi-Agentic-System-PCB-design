"""Pure conditional-edge predicates for the codeagents graph.

Each function is a function of state alone (no I/O, no config) so it can be
table-tested trivially and reasoned about independently of LangGraph.
"""

from __future__ import annotations

from typing import Literal

from codeagents.graph.state import CodeAgentState


def route_after_verify(state: CodeAgentState) -> Literal["reviewer", "coder", "finalize"]:
    """Decide where to go after the deterministic verification gate.

    Clean code proceeds to the Reviewer. Code with errors goes back to the
    Coder for another attempt, unless the iteration cap has been reached, in
    which case we give up and finalize with a clear warning.
    """
    errors = state.get("verification_errors") or []
    if not errors:
        return "reviewer"
    if state["iteration"] < state["max_iterations"]:
        return "coder"
    return "finalize"


def route_after_review(state: CodeAgentState) -> Literal["accept", "coder", "finalize"]:
    """Decide where to go after the Reviewer's verdict.

    "accept" is resolved by the caller (build_graph) to either the Explainer
    node or straight to finalize, depending on whether --explain was passed —
    that's a build-time/config decision, not something this pure function
    needs to know about.
    """
    if state.get("review_verdict") == "accept":
        return "accept"
    if state["iteration"] < state["max_iterations"]:
        return "coder"
    return "finalize"
