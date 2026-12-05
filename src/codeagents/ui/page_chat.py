"""Chat page: a general electronics assistant, grounded in the local libraries."""

from __future__ import annotations

import streamlit as st

from codeagents.graph.nodes import ollama_llm_factory
from codeagents.prompts.pcb import build_librarian_messages, describe_symbols
from codeagents.ui.widgets import (
    check_models,
    describe_role_model,
    get_catalog,
    get_settings,
    notice_collector,
    show_notices,
)


def render() -> None:
    settings = get_settings()
    history: list[dict[str, str]] = st.session_state.setdefault("chat_history", [])

    title, action = st.columns([5, 1], vertical_alignment="bottom")
    title.title("Chat")
    if action.button("New chat", disabled=not history):
        history.clear()
        st.rerun()
    st.caption(
        f"Electronics assistant: {describe_role_model(settings, 'librarian_model')}. Questions about parts are "
        "answered with real symbols from your KiCad libraries where they match."
    )

    for message in history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Ask about a circuit, a part, or KiCad")
    if not prompt:
        return
    with st.chat_message("user"):
        st.markdown(prompt)
    if not check_models(settings.librarian_model):
        return

    catalog = get_catalog(settings)
    matches = catalog.search(prompt, limit=5) if catalog else []
    history.append({"role": "user", "content": prompt})

    notices, on_notice = notice_collector()
    factory = ollama_llm_factory(settings.ollama_base_url, settings.temperature, on_notice=on_notice)
    llm = factory(settings.spec_for("librarian_model"))
    messages = build_librarian_messages(prompt, describe_symbols(matches), history[:-1])
    with st.chat_message("assistant"):
        try:
            reply = st.write_stream(chunk.content for chunk in llm.stream(messages) if chunk.content)
        except Exception as exc:  # noqa: BLE001
            history.pop()
            st.error(f"The assistant failed: {exc}")
            return
        if matches:
            with st.expander(f"Symbols it was shown ({len(matches)})"):
                for symbol in matches:
                    st.caption(f"{symbol.ref} - pins: {symbol.pin_summary(20)}")
        show_notices(notices)
    history.append({"role": "assistant", "content": reply if isinstance(reply, str) else str(reply)})
