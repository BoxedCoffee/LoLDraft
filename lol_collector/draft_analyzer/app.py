#!/usr/bin/env python3
"""LoL Draft Studio launcher.

Recommended (one process, opens in any browser):
    python app.py                 # http://localhost:8765
    python app.py --port 9000

Streamlit wrapper (for people used to `streamlit run`):
    streamlit run app.py

The Streamlit wrapper starts the same server in the background and embeds it.
It only works when the browser runs on the same machine as the server; to host
the studio for others, deploy `server.py` directly (see README.md).
"""

from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


def _running_under_streamlit() -> bool:
    if "streamlit" not in sys.modules:  # `streamlit run` imports it before executing us
        return False
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
    except ImportError:
        return False
    return get_script_run_ctx() is not None


def streamlit_main() -> None:
    import streamlit as st

    import server

    st.set_page_config(page_title="LoL Draft Studio", layout="wide", initial_sidebar_state="collapsed")
    st.markdown(
        "<style>#MainMenu, header, footer {visibility:hidden;height:0;}"
        ".block-container {padding:0 !important;max-width:100% !important;}</style>",
        unsafe_allow_html=True,
    )

    @st.cache_resource(show_spinner="Loading match data…")
    def studio_server():
        return server.start_in_background(port=0)

    port = studio_server().server_address[1]
    url = f"http://localhost:{port}/"
    st.caption(f"[Open Draft Studio in its own tab]({url})")
    if hasattr(st, "iframe"):
        st.iframe(url, height=1400)
    else:  # Streamlit < 1.50
        import streamlit.components.v1 as components

        components.iframe(url, height=1400, scrolling=True)


if __name__ == "__main__":
    if _running_under_streamlit():
        streamlit_main()
    else:
        import server

        server.main()
