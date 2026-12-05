"""Helpers shared by the Streamlit pages."""

from __future__ import annotations

import time
from collections.abc import Callable

import streamlit as st

from codeagents.cloud import humanise_delta, is_cloud_model, load_cloud_block
from codeagents.kicad.catalog import Catalog, build_catalog, load_catalog, save_catalog
from codeagents.kicad.install import KicadInstall, find_kicad
from codeagents.knowledge.store import VectorStore
from codeagents.ollama_client import list_installed_models
from codeagents.settings import AGENT_ROLES, Settings, load_settings


def get_settings() -> Settings:
    if "settings" not in st.session_state:
        st.session_state.settings = load_settings()
    return st.session_state.settings


def get_store() -> VectorStore:
    if "store" not in st.session_state:
        st.session_state.store = VectorStore.load()
    return st.session_state.store


def get_install(settings: Settings) -> KicadInstall | None:
    """The detected KiCad installation, cached for the session."""
    key = (settings.kicad_cli_path, settings.symbol_dir_override)
    if st.session_state.get("install_key") != key:
        st.session_state.install = find_kicad(settings.kicad_cli_path, settings.symbol_dir_override)
        st.session_state.install_key = key
    return st.session_state.install


def require_install(settings: Settings) -> KicadInstall | None:
    """Like get_install, but explains itself on the page when KiCad is missing."""
    install = get_install(settings)
    if install is None:
        st.error(
            "Couldn't find KiCad. Install KiCad 7 or newer, or set the path to `kicad-cli` in Settings. "
            "It's needed to validate schematics and export the netlist, BOM and preview.",
            icon=":material/error:",
        )
    return install


def get_catalog(settings: Settings) -> Catalog | None:
    """The symbol catalog, built on first use and cached on disk afterwards."""
    install = get_install(settings)
    if install is None:
        return None
    if st.session_state.get("catalog_dir") != str(install.symbol_dir):
        st.session_state.pop("catalog", None)
    if "catalog" not in st.session_state:
        catalog = load_catalog(symbol_dir=install.symbol_dir)
        if catalog is None:
            with st.spinner("Indexing the KiCad symbol libraries (one time, about 10 seconds)..."):
                catalog = build_catalog(install.symbol_dir)
                try:
                    save_catalog(catalog)
                except OSError:
                    pass  # an unwritable cache just means rebuilding next time
        st.session_state.catalog = catalog
        st.session_state.catalog_dir = str(install.symbol_dir)
    return st.session_state.catalog


def rebuild_catalog(settings: Settings) -> Catalog | None:
    install = get_install(settings)
    if install is None:
        return None
    bar = st.progress(0.0, text="Indexing libraries...")
    try:
        catalog = build_catalog(install.symbol_dir, progress=lambda f, text: bar.progress(f, text=text))
        save_catalog(catalog)
    except OSError as exc:
        st.error(f"Couldn't rebuild the index: {exc}")
        return st.session_state.get("catalog")
    finally:
        bar.empty()
    st.session_state.catalog = catalog
    st.session_state.catalog_dir = str(install.symbol_dir)
    return catalog


@st.cache_data(ttl=60, show_spinner=False)
def installed_models(base_url: str) -> list[str]:
    return list_installed_models(base_url)


def try_installed_models(base_url: str) -> tuple[list[str], str | None]:
    """(models, None) on success, ([], error message) if Ollama can't be reached."""
    try:
        return installed_models(base_url), None
    except Exception as exc:
        return [], str(exc)


def check_models(*models: str) -> bool:
    """Show an error/warning and return False if Ollama is unreachable or any
    of `models` isn't installed; return True if it's safe to run.

    Cloud models are skipped: they don't need to be present locally.
    """
    settings = get_settings()
    available, error = try_installed_models(settings.ollama_base_url)
    if error:
        st.error(f"Can't reach Ollama at {settings.ollama_base_url}. Is `ollama serve` running? ({error})")
        return False
    missing = sorted({m for m in models if m and not is_cloud_model(m) and m not in available})
    if missing:
        names = ", ".join(f"`{m}`" for m in missing)
        st.warning(f"Not installed on this machine: {names}. Pick another model in Settings, or `ollama pull` it.")
        return False
    return True


def describe_role_model(settings: Settings, role: str) -> str:
    """Model description for a page caption, e.g.
    "`gpt-oss:120b-cloud` (cloud, falls back to `qwen2.5-coder:7b`)".
    """
    spec = settings.spec_for(role)
    if not spec.uses_cloud:
        return f"`{spec.primary}`"
    block = load_cloud_block()
    if block is not None and block.model == spec.primary:
        return f"`{spec.fallback}` (cloud quota used up, {block.describe()})"
    return f"`{spec.primary}` (cloud, falls back to `{spec.fallback}`)"


def notice_collector() -> tuple[list[str], Callable[[str], None]]:
    """A list plus its append, for collecting cloud-fallback notices during a run."""
    notices: list[str] = []
    return notices, notices.append


def show_notices(notices: list[str]) -> None:
    for notice in notices:
        st.info(notice, icon=":material/cloud_off:")


def render_sidebar() -> None:
    settings = get_settings()
    models, error = try_installed_models(settings.ollama_base_url)
    block = load_cloud_block()
    with st.sidebar:
        if error:
            st.error("Ollama isn't reachable", icon=":material/cloud_off:")
        else:
            st.caption(f":material/check_circle: Ollama connected, {len(models)} models")
        if settings.cloud_enabled and settings.cloud_model:
            if block is not None and block.model == settings.cloud_model:
                st.caption(f":material/cloud_off: Cloud paused, retry in {humanise_delta(block.retry_in())}")
            else:
                st.caption(f":material/cloud: Cloud: `{settings.cloud_model}`")
        st.markdown("**Active agents**")
        for field, label, _ in AGENT_ROLES:
            model = getattr(settings, field)
            cloud = " :material/cloud:" if settings.uses_cloud(field) else ""
            flag = " :material/warning:" if not error and model not in models else ""
            st.caption(f"{label}: `{model}`{cloud}{flag}")


class StreamBuffer:
    """A stream sink that renders agent output live into a Streamlit container.

    Implements `start_section(label)`, which graph nodes call when a new agent
    takes over, so each agent's output gets its own heading.
    """

    def __init__(self, container, min_interval: float = 0.05) -> None:
        self._container = container
        self._placeholder = container.empty()
        self._text = ""
        self._last_render = 0.0
        self._min_interval = min_interval

    def start_section(self, label: str) -> None:
        self.flush()
        self._container.markdown(f"**{label}**")
        self._placeholder = self._container.empty()
        self._text = ""

    def __call__(self, chunk: str) -> None:
        self._text += chunk
        now = time.monotonic()
        if now - self._last_render >= self._min_interval:  # throttle re-renders while tokens stream in
            self._placeholder.markdown(self._text + " ▌")
            self._last_render = now

    def flush(self) -> None:
        """Render the final text without the cursor."""
        if self._text:
            self._placeholder.markdown(self._text)
