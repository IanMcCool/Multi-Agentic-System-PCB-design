"""Table-driven tests for the pure routing predicates."""

from __future__ import annotations

from codeagents.graph.routing import route_after_review, route_after_verify
from codeagents.graph.state import initial_state


def _state(**overrides):
    state = initial_state("do something", max_iterations=3)
    state.update(overrides)
    return state


def test_route_after_verify_clean_goes_to_reviewer():
    state = _state(verification_errors=[], iteration=1)
    assert route_after_verify(state) == "reviewer"


def test_route_after_verify_errors_under_cap_goes_to_coder():
    state = _state(verification_errors=["SyntaxError: bad"], iteration=1, max_iterations=3)
    assert route_after_verify(state) == "coder"


def test_route_after_verify_errors_at_cap_goes_to_finalize():
    state = _state(verification_errors=["SyntaxError: bad"], iteration=3, max_iterations=3)
    assert route_after_verify(state) == "finalize"


def test_route_after_review_accept():
    state = _state(review_verdict="accept", iteration=1)
    assert route_after_review(state) == "accept"


def test_route_after_review_revise_under_cap_goes_to_coder():
    state = _state(review_verdict="revise", iteration=1, max_iterations=3)
    assert route_after_review(state) == "coder"


def test_route_after_review_revise_at_cap_goes_to_finalize():
    state = _state(review_verdict="revise", iteration=3, max_iterations=3)
    assert route_after_review(state) == "finalize"
