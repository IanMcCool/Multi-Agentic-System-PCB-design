"""Ollama Cloud models, with automatic fallback to a local model.

Cloud models (their tag ends in `-cloud` or `:cloud`) run on Ollama's servers,
but you still reach them through the local daemon: it recognises the suffix,
attaches the credentials stored by `ollama signin`, and proxies the request.
That means no separate client and no API key in this app.

The free tier is capped per 5-hour session and per week, and the daemon reports
exhaustion as HTTP 429. When a cloud call fails, the agent re-runs on its local
model and the cloud model goes on a cooldown recorded in
~/.codeagents/cloud_state.json, so later requests go straight to the local model
instead of paying a failing round-trip every time.

Two failure modes seen in other tools are deliberately avoided here:

* A quota block is never permanent. Every cooldown has an expiry, and the
  Settings page can clear it outright.
* A "session usage limit" is treated as quota exhaustion rather than a
  transient burst, so it isn't retried blindly a second later.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Protocol

from codeagents.paths import CLOUD_STATE_PATH

_CLOUD_SUFFIXES = (":cloud", "-cloud")

# How long to stop trying the cloud after each kind of failure. The free tier's
# session limit resets every 5 hours; the weekly cap we re-probe once a day;
# anything else (a network blip, a 5xx) is retried almost immediately.
SESSION_COOLDOWN = timedelta(hours=5)
WEEKLY_COOLDOWN = timedelta(hours=24)
AUTH_COOLDOWN = timedelta(minutes=15)
TRANSIENT_COOLDOWN = timedelta(minutes=2)


class ChatModelLike(Protocol):
    def stream(self, messages: list[tuple[str, str]]): ...


# Builds a chat model for a model name.
Builder = Callable[[str], ChatModelLike]
# Receives a short human-readable note about a fallback having happened.
Notice = Callable[[str], None]


class CloudInterrupted(RuntimeError):
    """The cloud model failed part-way through a response."""


def is_cloud_model(model: str) -> bool:
    return bool(model) and model.endswith(_CLOUD_SUFFIXES)


@dataclass(frozen=True)
class ModelSpec:
    """A model to run, plus the local model to fall back to if it fails."""

    primary: str
    fallback: str | None = None

    @property
    def uses_cloud(self) -> bool:
        return is_cloud_model(self.primary)

    def __str__(self) -> str:
        return self.primary


def spec_of(model: ModelSpec | str) -> ModelSpec:
    return model if isinstance(model, ModelSpec) else ModelSpec(model)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def humanise_delta(delta: timedelta) -> str:
    # Rounded up, so a 90-minute cooldown reads "1h 30m" rather than "1h 29m".
    minutes = max(int(-(-delta.total_seconds() // 60)), 0)
    if minutes < 60:
        return f"{minutes} min"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes}m" if minutes else f"{hours}h"


@dataclass
class CloudBlock:
    """Why the cloud model is being skipped, and until when."""

    model: str
    kind: str  # "session" | "weekly" | "auth" | "error"
    message: str
    until: datetime

    def active(self, now: datetime | None = None) -> bool:
        return (now or _now()) < self.until

    def retry_in(self, now: datetime | None = None) -> timedelta:
        return max(self.until - (now or _now()), timedelta(0))

    def describe(self, now: datetime | None = None) -> str:
        return f"{self.message} (retrying the cloud in {humanise_delta(self.retry_in(now))})"


def load_cloud_block(path: Path = CLOUD_STATE_PATH) -> CloudBlock | None:
    """The active cooldown, or None if there isn't one or it has expired."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        until = datetime.fromisoformat(str(raw["until"]))
        block = CloudBlock(
            model=str(raw["model"]), kind=str(raw["kind"]), message=str(raw["message"]), until=until
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if block.until.tzinfo is None:  # tolerate a hand-edited timestamp
        block.until = block.until.replace(tzinfo=timezone.utc)
    return block if block.active() else None


def record_cloud_block(block: CloudBlock, path: Path = CLOUD_STATE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": block.model,
        "kind": block.kind,
        "message": block.message,
        "until": block.until.isoformat(),
    }
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".cloud-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def clear_cloud_block(path: Path = CLOUD_STATE_PATH) -> None:
    path.unlink(missing_ok=True)


def classify_cloud_error(exc: BaseException) -> tuple[str, timedelta, str]:
    """(kind, cooldown, human-readable reason) for a failed cloud call.

    `ollama.ResponseError` carries `.status_code` and `.error`, which is what
    reaches us through langchain-ollama.
    """
    status = getattr(exc, "status_code", None)
    detail = str(getattr(exc, "error", "") or exc).strip()
    lowered = detail.lower()

    if status == 429 or "usage limit" in lowered or "rate limit" in lowered:
        if "weekly" in lowered:
            return "weekly", WEEKLY_COOLDOWN, "Ollama Cloud weekly limit reached"
        return "session", SESSION_COOLDOWN, "Ollama Cloud session limit reached"
    if status in (401, 403) or "unauthorized" in lowered:
        return "auth", AUTH_COOLDOWN, "Ollama Cloud rejected the request - run `ollama signin`"
    return "error", TRANSIENT_COOLDOWN, f"Ollama Cloud call failed ({detail or type(exc).__name__})"


class FallbackChatModel:
    """Streams from a cloud model, falling back to a local one when it can't.

    A failure before any text has been produced is invisible to the caller: the
    local model simply answers instead. A failure part-way through raises
    `CloudInterrupted`, because resuming on a different model would splice two
    models' half-answers into one response.
    """

    def __init__(
        self,
        spec: ModelSpec,
        builder: Builder,
        *,
        state_path: Path = CLOUD_STATE_PATH,
        on_notice: Notice | None = None,
    ) -> None:
        self.spec = spec
        self.builder = builder
        self.state_path = state_path
        self.on_notice = on_notice

    def active_block(self) -> CloudBlock | None:
        if not self.spec.uses_cloud or self.spec.fallback is None:
            return None
        block = load_cloud_block(self.state_path)
        return block if block is not None and block.model == self.spec.primary else None

    @property
    def display_name(self) -> str:
        """What to show the user: the model that will actually run."""
        block = self.active_block()
        if block is None:
            return f"{self.spec.primary}, cloud" if self.spec.uses_cloud else self.spec.primary
        return f"{self.spec.fallback}, local - cloud back in {humanise_delta(block.retry_in())}"

    def _notify(self, message: str) -> None:
        if self.on_notice is not None:
            self.on_notice(message)

    def stream(self, messages: list[tuple[str, str]]):
        block = self.active_block()
        if block is not None:
            yield from self.builder(self.spec.fallback).stream(messages)
            return

        produced = False
        try:
            for chunk in self.builder(self.spec.primary).stream(messages):
                produced = produced or bool(getattr(chunk, "content", ""))
                yield chunk
            return
        except Exception as exc:
            kind, cooldown, reason = classify_cloud_error(exc)
            record_cloud_block(
                CloudBlock(self.spec.primary, kind, reason, _now() + cooldown), self.state_path
            )
            if produced:
                raise CloudInterrupted(
                    f"{reason}, part-way through the response. Ask again to run on {self.spec.fallback}."
                ) from exc
            self._notify(f"{reason}. Using {self.spec.fallback} instead.")

        yield from self.builder(self.spec.fallback).stream(messages)


def ollama_chat_builder(base_url: str, temperature: float) -> Builder:
    """Builds ChatOllama models. Imported lazily so tests never need a socket."""

    def build(model: str) -> ChatModelLike:
        from langchain_ollama import ChatOllama

        return ChatOllama(model=model, base_url=base_url, temperature=temperature)

    return build


def make_llm_factory(
    base_url: str,
    temperature: float,
    *,
    builder: Builder | None = None,
    state_path: Path = CLOUD_STATE_PATH,
    on_notice: Notice | None = None,
) -> Callable[[ModelSpec | str], ChatModelLike]:
    """A factory that takes a model name or ModelSpec and returns a chat model,
    wrapping cloud models so they fall back to their local counterpart.
    """
    build = builder or ollama_chat_builder(base_url, temperature)

    def factory(model: ModelSpec | str) -> ChatModelLike:
        spec = spec_of(model)
        if not spec.uses_cloud or not spec.fallback or spec.fallback == spec.primary:
            return build(spec.primary)
        return FallbackChatModel(spec, build, state_path=state_path, on_notice=on_notice)

    return factory


def running_model(llm: object, model: ModelSpec | str) -> str:
    """Label for the model actually answering, for agent transcript headings."""
    return getattr(llm, "display_name", None) or str(spec_of(model))
