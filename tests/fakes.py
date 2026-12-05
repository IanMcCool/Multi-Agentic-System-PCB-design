"""Test doubles shared across test modules."""

from __future__ import annotations

from types import SimpleNamespace


class ScriptedModel:
    """Stands in for a chat model: returns canned responses in order (streamed
    in two pieces) and records every prompt and model name it was asked for.
    """

    def __init__(self, *responses: str) -> None:
        self.responses = list(responses)
        self.calls: list[list[tuple[str, str]]] = []
        self.models_requested: list[str] = []

    def factory(self, model: str) -> ScriptedModel:
        self.models_requested.append(model)
        return self

    def stream(self, messages):
        self.calls.append(messages)
        response = self.responses.pop(0)
        middle = len(response) // 2
        for piece in (response[:middle], response[middle:]):
            if piece:
                yield SimpleNamespace(content=piece)

    def last_prompt(self, call: int = -1) -> str:
        """The human message of the given call."""
        return self.calls[call][-1][1]
