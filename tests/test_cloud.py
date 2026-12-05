"""Tests for Ollama Cloud support and the automatic local fallback."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import ollama
import pytest

from codeagents.cloud import (
    AUTH_COOLDOWN,
    SESSION_COOLDOWN,
    WEEKLY_COOLDOWN,
    CloudBlock,
    CloudInterrupted,
    FallbackChatModel,
    ModelSpec,
    classify_cloud_error,
    clear_cloud_block,
    is_cloud_model,
    load_cloud_block,
    make_llm_factory,
    record_cloud_block,
    running_model,
)
from tests.fakes import ScriptedModel


def test_is_cloud_model():
    assert is_cloud_model("gpt-oss:120b-cloud")
    assert is_cloud_model("qwen3-coder:480b-cloud")
    assert is_cloud_model("something:cloud")
    assert not is_cloud_model("qwen2.5-coder:7b")
    assert not is_cloud_model("")


def test_model_spec_defaults_to_no_fallback():
    spec = ModelSpec("qwen2.5-coder:7b")
    assert spec.fallback is None
    assert not spec.uses_cloud
    assert str(spec) == "qwen2.5-coder:7b"


# Error classification. The real shape reaching us through langchain-ollama is
# ollama.ResponseError, which carries .status_code and .error.


def test_session_limit_is_quota_not_a_transient_burst():
    exc = ollama.ResponseError("you (ian) have reached your session usage limit, upgrade for higher limits", 429)
    kind, cooldown, message = classify_cloud_error(exc)
    assert kind == "session"
    assert cooldown == SESSION_COOLDOWN
    assert "session limit" in message


def test_weekly_limit_gets_the_longer_cooldown():
    exc = ollama.ResponseError("you have reached your weekly usage limit, upgrade: https://ollama.com/upgrade", 429)
    kind, cooldown, _ = classify_cloud_error(exc)
    assert kind == "weekly"
    assert cooldown == WEEKLY_COOLDOWN


def test_unauthorized_asks_the_user_to_sign_in():
    kind, cooldown, message = classify_cloud_error(ollama.ResponseError("Unauthorized", 401))
    assert kind == "auth"
    assert cooldown == AUTH_COOLDOWN
    assert "signin" in message


def test_unknown_errors_are_treated_as_transient():
    kind, cooldown, _ = classify_cloud_error(ConnectionError("connection reset"))
    assert kind == "error"
    assert cooldown < SESSION_COOLDOWN


# Cooldown state


def _block(minutes: float, model: str = "cloud:70b-cloud") -> CloudBlock:
    until = datetime.now(timezone.utc) + timedelta(minutes=minutes)
    return CloudBlock(model=model, kind="session", message="limit reached", until=until)


def test_block_round_trips(tmp_path):
    path = tmp_path / "cloud_state.json"
    record_cloud_block(_block(60), path)
    loaded = load_cloud_block(path)
    assert loaded is not None
    assert loaded.model == "cloud:70b-cloud"
    assert 55 <= loaded.retry_in().total_seconds() / 60 <= 60


def test_expired_block_is_ignored_so_it_never_becomes_permanent(tmp_path):
    path = tmp_path / "cloud_state.json"
    record_cloud_block(_block(-1), path)
    assert load_cloud_block(path) is None


def test_missing_and_corrupt_state_load_as_no_block(tmp_path):
    path = tmp_path / "cloud_state.json"
    assert load_cloud_block(path) is None
    path.write_text("{not json", encoding="utf-8")
    assert load_cloud_block(path) is None
    path.write_text(json.dumps({"model": "m"}), encoding="utf-8")
    assert load_cloud_block(path) is None


def test_clear_block(tmp_path):
    path = tmp_path / "cloud_state.json"
    record_cloud_block(_block(60), path)
    clear_cloud_block(path)
    assert load_cloud_block(path) is None
    clear_cloud_block(path)  # clearing twice is not an error


# Fallback streaming


CLOUD = "gpt-oss:120b-cloud"
LOCAL = "qwen2.5-coder:7b"


def _builder(models: dict[str, object]):
    calls: list[str] = []

    def build(name: str):
        calls.append(name)
        model = models[name]
        if isinstance(model, BaseException):
            raise model
        return model

    return build, calls


class FailingModel:
    """Raises when streamed, either immediately or after some chunks."""

    def __init__(self, exc: BaseException, chunks_first: int = 0) -> None:
        self.exc = exc
        self.chunks_first = chunks_first

    def stream(self, messages):
        for _ in range(self.chunks_first):
            yield type("Chunk", (), {"content": "partial "})()
        raise self.exc


def test_cloud_failure_before_any_output_falls_back_silently(tmp_path):
    state = tmp_path / "cloud_state.json"
    local = ScriptedModel("local answer")
    quota = ollama.ResponseError("you have reached your session usage limit", 429)
    build, calls = _builder({CLOUD: FailingModel(quota), LOCAL: local})
    notices: list[str] = []
    model = FallbackChatModel(
        ModelSpec(CLOUD, LOCAL), build, state_path=state, on_notice=notices.append
    )

    text = "".join(chunk.content for chunk in model.stream([("human", "hi")]))

    assert text == "local answer"
    assert calls == [CLOUD, LOCAL]
    assert "session limit" in notices[0]
    assert LOCAL in notices[0]
    block = load_cloud_block(state)
    assert block is not None and block.model == CLOUD


def test_while_blocked_the_cloud_is_not_called_again(tmp_path):
    state = tmp_path / "cloud_state.json"
    record_cloud_block(_block(60, CLOUD), state)
    build, calls = _builder({LOCAL: ScriptedModel("local answer")})
    model = FallbackChatModel(ModelSpec(CLOUD, LOCAL), build, state_path=state)

    text = "".join(chunk.content for chunk in model.stream([("human", "hi")]))

    assert text == "local answer"
    assert calls == [LOCAL]  # no wasted round-trip to the cloud


def test_once_the_cooldown_expires_the_cloud_is_tried_again(tmp_path):
    state = tmp_path / "cloud_state.json"
    record_cloud_block(_block(-1, CLOUD), state)
    build, calls = _builder({CLOUD: ScriptedModel("cloud answer"), LOCAL: ScriptedModel("local answer")})
    model = FallbackChatModel(ModelSpec(CLOUD, LOCAL), build, state_path=state)

    text = "".join(chunk.content for chunk in model.stream([("human", "hi")]))

    assert text == "cloud answer"
    assert calls == [CLOUD]


def test_a_block_for_another_model_is_ignored(tmp_path):
    state = tmp_path / "cloud_state.json"
    record_cloud_block(_block(60, "other:8b-cloud"), state)
    build, _calls = _builder({CLOUD: ScriptedModel("cloud answer")})
    model = FallbackChatModel(ModelSpec(CLOUD, LOCAL), build, state_path=state)
    assert "".join(c.content for c in model.stream([("human", "hi")])) == "cloud answer"


def test_success_records_no_block(tmp_path):
    state = tmp_path / "cloud_state.json"
    build, _ = _builder({CLOUD: ScriptedModel("cloud answer")})
    model = FallbackChatModel(ModelSpec(CLOUD, LOCAL), build, state_path=state)
    list(model.stream([("human", "hi")]))
    assert load_cloud_block(state) is None


def test_failure_mid_response_raises_instead_of_splicing_two_models(tmp_path):
    state = tmp_path / "cloud_state.json"
    quota = ollama.ResponseError("you have reached your session usage limit", 429)
    build, _ = _builder({CLOUD: FailingModel(quota, chunks_first=2), LOCAL: ScriptedModel("local")})
    model = FallbackChatModel(ModelSpec(CLOUD, LOCAL), build, state_path=state)

    with pytest.raises(CloudInterrupted) as excinfo:
        list(model.stream([("human", "hi")]))

    assert LOCAL in str(excinfo.value)
    # The cooldown is still recorded, so the next request goes local right away.
    assert load_cloud_block(state) is not None


def test_display_name_shows_which_model_will_answer(tmp_path):
    state = tmp_path / "cloud_state.json"
    build, _ = _builder({})
    model = FallbackChatModel(ModelSpec(CLOUD, LOCAL), build, state_path=state)
    assert model.display_name == f"{CLOUD}, cloud"

    record_cloud_block(_block(90, CLOUD), state)
    assert LOCAL in model.display_name
    assert "1h 30m" in model.display_name


# Factory wiring


def test_factory_only_wraps_cloud_specs_with_a_fallback():
    plain = ScriptedModel("x")
    build, _ = _builder({LOCAL: plain, CLOUD: plain})
    factory = make_llm_factory("http://localhost:11434", 0.2, builder=build)

    assert factory(LOCAL) is plain  # a local model needs no wrapper
    assert factory(ModelSpec(LOCAL, LOCAL)) is plain
    assert isinstance(factory(ModelSpec(CLOUD, LOCAL)), FallbackChatModel)


def test_running_model_prefers_the_wrappers_display_name(tmp_path):
    build, _ = _builder({})
    wrapped = FallbackChatModel(ModelSpec(CLOUD, LOCAL), build, state_path=tmp_path / "s.json")
    assert running_model(wrapped, ModelSpec(CLOUD, LOCAL)) == f"{CLOUD}, cloud"
    assert running_model(ScriptedModel("x"), LOCAL) == LOCAL
