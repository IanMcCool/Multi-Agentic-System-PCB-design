"""Settings page: choose which Ollama model powers each agent, and where output goes."""

from __future__ import annotations

from dataclasses import replace

import streamlit as st

from codeagents.cloud import clear_cloud_block, is_cloud_model, load_cloud_block
from codeagents.paths import DEFAULT_DESIGNS_DIR, SETTINGS_PATH
from codeagents.settings import AGENT_ROLES, CLOUD_CAPABLE_ROLES, ROLE_LABELS, save_settings
from codeagents.ui.widgets import (
    get_catalog,
    get_install,
    get_settings,
    installed_models,
    rebuild_catalog,
    try_installed_models,
)

PULL_HINT = (
    "Cloud models run on Ollama's servers and are reached through your local Ollama, so there's no API key "
    "here. Run `ollama signin`, then `ollama pull gpt-oss:120b-cloud` (or another `-cloud` model) and it will "
    "appear in this list."
)


def _model_select(label: str, current: str, models: list[str], help_text: str, key: str) -> str:
    """A dropdown of installed models, or a free-text box if the list couldn't be fetched."""
    if not models:
        return st.text_input(label, current, help=help_text, key=key)
    options = models if current in models else [current, *models]
    return st.selectbox(
        label,
        options,
        index=options.index(current),
        help=help_text,
        key=key,
        format_func=lambda m: m if m in models else f"{m} (not installed)",
    )


def _cloud_status_panel(settings) -> None:
    """Current cloud state, plus a way to lift a cooldown early."""
    if not (settings.cloud_enabled and settings.cloud_model):
        return
    block = load_cloud_block()
    if block is None or block.model != settings.cloud_model:
        st.success(f"Cloud model `{settings.cloud_model}` is in use.", icon=":material/cloud:")
        return
    message, button = st.columns([4, 1], vertical_alignment="center")
    message.warning(f"{block.describe()}. Agents are running on their local models.", icon=":material/cloud_off:")
    if button.button("Try cloud now"):
        clear_cloud_block()
        st.rerun()


def _kicad_status(settings) -> None:
    install = get_install(settings)
    if install is None:
        st.error(
            "KiCad wasn't found. Set the path to `kicad-cli` below - without it the agents' schematics can't "
            "be checked or exported.",
            icon=":material/error:",
        )
        return
    catalog = get_catalog(settings)
    status, rebuild = st.columns([4, 1], vertical_alignment="bottom")
    symbols = f"{len(catalog)} symbols indexed" if catalog else "no symbol index yet"
    status.success(f"KiCad {install.major} at `{install.cli}` - {symbols}.", icon=":material/check_circle:")
    if rebuild.button("Reindex symbols"):
        rebuild_catalog(settings)
        st.rerun()


def render() -> None:
    settings = get_settings()
    st.title("Settings")
    st.caption(f"Choose which local Ollama model powers each agent. Saved to `{SETTINGS_PATH}`.")
    if flash := st.session_state.pop("settings_flash", None):
        st.success(flash)

    _kicad_status(settings)

    url_col, refresh_col = st.columns([4, 1], vertical_alignment="bottom")
    base_url = url_col.text_input("Ollama server URL", settings.ollama_base_url)
    if refresh_col.button("Refresh models"):
        installed_models.clear()
    models, error = try_installed_models(base_url)
    if error:
        st.error(f"Couldn't list models from {base_url}: {error}. You can still type model names below.")
    else:
        st.caption(f"{len(models)} models installed on this machine.")
    local_models = [m for m in models if not is_cloud_model(m)]
    cloud_models = [m for m in models if is_cloud_model(m)]

    _cloud_status_panel(settings)

    with st.form("settings_form"):
        st.subheader("Agents")
        picks = {
            field: _model_select(label, getattr(settings, field), local_models, help_text, key=f"pick_{field}")
            for field, label, help_text in AGENT_ROLES
        }

        st.subheader("KiCad and output")
        kicad_cli_path = st.text_input(
            "Path to kicad-cli (optional)",
            settings.kicad_cli_path,
            placeholder=r"C:\Program Files\KiCad\9.0\bin\kicad-cli.exe",
            help="Leave blank to find it automatically.",
        )
        symbol_dir_override = st.text_input(
            "Symbol library folder (optional)",
            settings.symbol_dir_override,
            placeholder=r"C:\Program Files\KiCad\9.0\share\kicad\symbols",
            help="Leave blank to use the one that ships with the KiCad above. Changing it means reindexing.",
        )
        output_dir = st.text_input(
            "Where to save generated projects",
            settings.output_dir,
            placeholder=str(DEFAULT_DESIGNS_DIR),
            help="Each design gets its own dated subfolder. This is the only place the app writes your files.",
        )
        timeout_col, review_col = st.columns(2)
        run_timeout = timeout_col.number_input(
            "Script timeout (seconds)",
            min_value=10.0,
            max_value=600.0,
            value=float(settings.run_timeout),
            step=10.0,
            help="How long a generated SKiDL script may run before it's killed.",
        )
        design_review = review_col.checkbox(
            "Review circuits by default",
            settings.design_review_enabled,
            help="An extra reviewer pass before the script runs. Can be toggled per design.",
        )

        st.subheader("Ollama Cloud (optional)")
        st.caption(
            "Run some agents on a bigger model hosted by Ollama. When its free quota runs out, or it can't be "
            "reached, that agent automatically falls back to its local model above."
        )
        cloud_enabled = st.checkbox("Use a cloud model", settings.cloud_enabled)
        cloud_model = _model_select(
            "Cloud model", settings.cloud_model, cloud_models, PULL_HINT, key="pick_cloud_model"
        )
        cloud_roles = st.multiselect(
            "Agents that should use it",
            CLOUD_CAPABLE_ROLES,
            default=[r for r in settings.cloud_roles if r in CLOUD_CAPABLE_ROLES],
            format_func=lambda field: ROLE_LABELS[field],
            help="The reviewer always stays local.",
        )

        with st.expander("Advanced"):
            reviewer = _model_select(
                "Design reviewer",
                settings.reviewer_model,
                local_models,
                "Critiques the circuit before it's built: missing decoupling, unlimited LEDs, floating inputs.",
                key="pick_reviewer_model",
            )
            embedding = _model_select(
                "Embedding model",
                settings.embedding_model,
                local_models,
                "Used by the document-search helpers that ship in the package.",
                key="pick_embedding_model",
            )
            temperature = st.slider(
                "Temperature", 0.0, 1.0, float(settings.temperature), 0.05, help="Lower is more predictable."
            )
            max_iterations = st.number_input(
                "Max attempts per design",
                min_value=1,
                max_value=6,
                value=settings.max_iterations,
                help="How many times the fixer may retry after failed checks, a failed run, or ERC violations.",
            )

        saved = st.form_submit_button("Save settings", type="primary")

    if not saved:
        return
    new = replace(
        settings,
        **picks,
        ollama_base_url=base_url.strip() or settings.ollama_base_url,
        kicad_cli_path=kicad_cli_path.strip(),
        symbol_dir_override=symbol_dir_override.strip(),
        output_dir=output_dir.strip(),
        run_timeout=float(run_timeout),
        design_review_enabled=design_review,
        reviewer_model=reviewer,
        embedding_model=embedding,
        temperature=float(temperature),
        max_iterations=int(max_iterations),
        cloud_enabled=cloud_enabled,
        cloud_model=cloud_model.strip(),
        cloud_roles=list(cloud_roles),
    )
    try:
        save_settings(new)
    except OSError as exc:
        st.error(f"Couldn't save settings: {exc}")
        return
    st.session_state.settings = new
    message = "Settings saved."
    if new.cloud_enabled and new.cloud_model and not is_cloud_model(new.cloud_model):
        message += f" Note: `{new.cloud_model}` doesn't look like a cloud model (those end in `-cloud`)."
    if new.symbol_dir_override != settings.symbol_dir_override:
        message += " The symbol folder changed, so the index will be rebuilt."
        st.session_state.pop("catalog", None)
    st.session_state.settings_flash = message
    st.rerun()  # so the sidebar picks up the new models
