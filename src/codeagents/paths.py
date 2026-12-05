"""Where codeagents keeps its own state.

Everything the app writes about itself lives under one directory in the user's
home folder. Generated KiCad projects are the exception: those go to the
output folder chosen in Settings, because they're the deliverable.
"""

from __future__ import annotations

from pathlib import Path

APP_DIR = Path.home() / ".codeagents"
SETTINGS_PATH = APP_DIR / "settings.json"
KNOWLEDGE_DIR = APP_DIR / "knowledge"
CLOUD_STATE_PATH = APP_DIR / "cloud_state.json"
SESSIONS_DIR = APP_DIR / "sessions"
CATALOG_PATH = APP_DIR / "kicad_catalog.json"

# Default home for generated KiCad projects, overridable in Settings.
DEFAULT_DESIGNS_DIR = Path.home() / "Documents" / "kicad-designs"
