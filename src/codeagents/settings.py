"""Persisted application settings.

The Streamlit Settings page is the normal way to change these. They're saved
as JSON under ~/.codeagents/ — the app's own state directory — so your model
choices survive restarts. Generated KiCad projects go somewhere else entirely:
the output folder chosen below.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from codeagents.cloud import ModelSpec
from codeagents.config import Config
from codeagents.paths import DEFAULT_DESIGNS_DIR, SETTINGS_PATH

# The user-selectable agent roles, in display order:
# (Settings field, label, what the agent does).
AGENT_ROLES: list[tuple[str, str, str]] = [
    ("planner_model", "Design planner", "Turns your description into a parts list and a net-by-net plan."),
    ("coder_model", "Circuit builder", "Writes the SKiDL script that generates the KiCad schematic."),
    ("fixer_model", "Fixer", "Repairs scripts that fail the safety checks, SKiDL, or KiCad's ERC."),
    ("librarian_model", "Librarian", "Answers part and library questions on the Library and Chat pages."),
]

# Roles that may run on a cloud model. The reviewer stays local on purpose (a
# cheap second opinion isn't worth the quota) and embeddings are local-only.
CLOUD_CAPABLE_ROLES = [field_name for field_name, _, _ in AGENT_ROLES]
ROLE_LABELS = {field_name: label for field_name, label, _ in AGENT_ROLES}


@dataclass
class Settings:
    planner_model: str = "qwen2.5:7b"
    coder_model: str = "qwen2.5-coder:7b"
    fixer_model: str = "qwen2.5-coder:7b"
    librarian_model: str = "qwen2.5:7b"
    reviewer_model: str = "qwen2.5:7b"
    embedding_model: str = "nomic-embed-text:latest"
    ollama_base_url: str = "http://localhost:11434"
    temperature: float = 0.2
    max_iterations: int = 4
    # KiCad and design output
    kicad_cli_path: str = ""  # blank = find it automatically
    symbol_dir_override: str = ""
    output_dir: str = ""  # blank = DEFAULT_DESIGNS_DIR
    run_timeout: float = 90.0
    # Off by default: KiCad's ERC is the reliable check, while a 7B reviewer
    # tends to ask for things the board doesn't need and spend an attempt.
    design_review_enabled: bool = False
    # Ollama Cloud: an optional bigger model for some agents, with the local
    # model above as the automatic fallback when the free quota runs out.
    cloud_enabled: bool = False
    cloud_model: str = ""
    cloud_roles: list[str] = field(default_factory=list)
    # Used by the Python-code pipeline that still ships in the package (and by
    # the `codeagents` CLI), not by the PCB pages.
    use_ruff: bool = True

    def spec_for(self, role: str) -> ModelSpec:
        """The model for `role`, with its local model as the fallback when the
        cloud model is in play.
        """
        local = getattr(self, role)
        if self.cloud_enabled and self.cloud_model and role in self.cloud_roles:
            return ModelSpec(primary=self.cloud_model, fallback=local)
        return ModelSpec(primary=local)

    def uses_cloud(self, role: str) -> bool:
        return self.spec_for(role).uses_cloud

    def designs_dir(self) -> Path:
        return Path(self.output_dir).expanduser() if self.output_dir.strip() else DEFAULT_DESIGNS_DIR

    def to_config(self, *, explain: bool = False) -> Config:
        """Config for the Python-code pipeline that still ships in the package."""
        return Config(
            coder_model=self.spec_for("coder_model"),
            reviewer_model=ModelSpec(self.reviewer_model),
            explainer_model=self.spec_for("librarian_model"),
            ollama_base_url=self.ollama_base_url,
            temperature=self.temperature,
            max_iterations=self.max_iterations,
            use_ruff=self.use_ruff,
            explain=explain,
        )


def _coerce(value: object, default: object) -> object:
    """Keep a loaded value only if it has the same type as the default."""
    if isinstance(default, bool):
        return value if isinstance(value, bool) else default
    if isinstance(value, bool):  # bool is an int subclass; never accept it for numbers
        return default
    if isinstance(default, float):
        return float(value) if isinstance(value, (int, float)) else default
    if isinstance(default, int):
        return value if isinstance(value, int) else default
    if isinstance(default, str):
        return value if isinstance(value, str) else default
    if isinstance(default, list):
        return [str(item) for item in value] if isinstance(value, list) else default
    return default


def load_settings(path: Path = SETTINGS_PATH) -> Settings:
    """Load saved settings, falling back to defaults for anything missing.

    Unknown keys (e.g. from another version) are ignored, values of the wrong
    type fall back to their default, and a missing or corrupt file yields
    defaults rather than crashing the app.
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return Settings()
    if not isinstance(raw, dict):
        return Settings()

    defaults = Settings()
    loaded = {
        f.name: _coerce(raw[f.name], getattr(defaults, f.name)) for f in fields(Settings) if f.name in raw
    }
    return Settings(**loaded)


def save_settings(settings: Settings, path: Path = SETTINGS_PATH) -> None:
    """Write settings atomically, so a crash mid-save can't leave a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".settings-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(asdict(settings), fh, indent=2)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
