"""Streamlit entry point. Run with `codeagents-ui` or `streamlit run src/codeagents/ui/app.py`.

Streamlit puts this file's folder on sys.path, which is why the page modules
beside it have `page_`-prefixed names: a module called `code` or `debug`
here would shadow the standard-library module of the same name.
"""

import streamlit as st

from codeagents.ui import page_chat, page_design, page_library, page_review, page_settings
from codeagents.ui.widgets import render_sidebar

st.set_page_config(page_title="PCB agents", page_icon="🔌", layout="wide")

navigation = st.navigation(
    [
        st.Page(page_design.render, title="Design", icon=":material/developer_board:", url_path="design", default=True),
        st.Page(page_review.render, title="Review", icon=":material/rule:", url_path="review"),
        st.Page(page_library.render, title="Library", icon=":material/category:", url_path="library"),
        st.Page(page_chat.render, title="Chat", icon=":material/chat:", url_path="chat"),
        st.Page(page_settings.render, title="Settings", icon=":material/settings:", url_path="settings"),
    ]
)
render_sidebar()
navigation.run()
