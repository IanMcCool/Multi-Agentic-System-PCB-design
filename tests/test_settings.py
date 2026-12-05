"""Tests for persisted settings."""

from __future__ import annotations

import json
from pathlib import Path

from codeagents.paths import DEFAULT_DESIGNS_DIR
from codeagents.settings import AGENT_ROLES, CLOUD_CAPABLE_ROLES, Settings, load_settings, save_settings


def test_missing_file_gives_defaults(tmp_path):
    assert load_settings(tmp_path / "nope.json") == Settings()


def test_save_then_load_round_trips(tmp_path):
    path = tmp_path / "settings.json"
    settings = Settings(
        planner_model="mistral:latest",
        coder_model="qwen2.5-coder:7b",
        fixer_model="deepseek-r1:7b",
        temperature=0.7,
        output_dir=r"C:\boards",
        run_timeout=150.0,
        design_review_enabled=False,
        cloud_enabled=True,
        cloud_model="gpt-oss:120b-cloud",
        cloud_roles=["coder_model", "fixer_model"],
    )
    save_settings(settings, path)
    assert load_settings(path) == settings


def test_save_creates_parent_directory(tmp_path):
    path = tmp_path / "nested" / "dir" / "settings.json"
    save_settings(Settings(), path)
    assert path.exists()


def test_unknown_keys_and_wrong_types_fall_back_to_defaults(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({
        "planner_model": "mistral:latest",
        "temperature": "hot",
        "max_iterations": True,
        "design_review_enabled": "yes",
        "cloud_roles": "coder_model",
        "from_a_future_version": 1,
    }), encoding="utf-8")
    loaded = load_settings(path)
    defaults = Settings()
    assert loaded.planner_model == "mistral:latest"
    assert loaded.temperature == defaults.temperature
    assert loaded.max_iterations == defaults.max_iterations
    assert loaded.design_review_enabled == defaults.design_review_enabled
    assert loaded.cloud_roles == defaults.cloud_roles


def test_integer_values_are_accepted_for_float_fields(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"temperature": 1, "run_timeout": 60}), encoding="utf-8")
    loaded = load_settings(path)
    assert loaded.temperature == 1.0
    assert loaded.run_timeout == 60.0


def test_corrupt_file_gives_defaults(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text("{not json", encoding="utf-8")
    assert load_settings(path) == Settings()


def test_every_agent_role_is_a_settings_field():
    fields = Settings.__dataclass_fields__
    assert [label for _, label, _ in AGENT_ROLES] == [
        "Design planner", "Circuit builder", "Fixer", "Librarian"
    ]
    assert all(field in fields for field, _, _ in AGENT_ROLES)


def test_designs_dir_defaults_and_overrides():
    assert Settings().designs_dir() == DEFAULT_DESIGNS_DIR
    assert Settings(output_dir=r"C:\boards").designs_dir() == Path(r"C:\boards")
    assert Settings(output_dir="   ").designs_dir() == DEFAULT_DESIGNS_DIR


# Cloud model resolution


def _cloud_settings(**overrides) -> Settings:
    base = dict(cloud_enabled=True, cloud_model="gpt-oss:120b-cloud", cloud_roles=["coder_model"])
    return Settings(**{**base, **overrides})


def test_spec_for_a_cloud_role_falls_back_to_the_local_model():
    spec = _cloud_settings(coder_model="qwen2.5-coder:7b").spec_for("coder_model")
    assert spec.primary == "gpt-oss:120b-cloud"
    assert spec.fallback == "qwen2.5-coder:7b"
    assert spec.uses_cloud


def test_roles_not_selected_for_cloud_stay_local():
    spec = _cloud_settings(planner_model="qwen2.5:7b").spec_for("planner_model")
    assert spec.primary == "qwen2.5:7b"
    assert spec.fallback is None


def test_cloud_disabled_or_unset_keeps_every_role_local():
    assert not _cloud_settings(cloud_enabled=False).uses_cloud("coder_model")
    assert not _cloud_settings(cloud_model="").uses_cloud("coder_model")


def test_reviewer_is_never_a_cloud_role():
    assert "reviewer_model" not in CLOUD_CAPABLE_ROLES
    settings = _cloud_settings(cloud_roles=CLOUD_CAPABLE_ROLES, reviewer_model="qwen2.5:7b")
    assert not settings.spec_for("reviewer_model").uses_cloud


def test_to_config_maps_the_python_helper_pipeline():
    config = Settings(coder_model="c", reviewer_model="r", librarian_model="lib").to_config(explain=True)
    assert (str(config.coder_model), str(config.reviewer_model), str(config.explainer_model)) == ("c", "r", "lib")
    assert config.explain
