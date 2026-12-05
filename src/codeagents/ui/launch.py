"""`codeagents-ui` console script: starts the Streamlit app.

Streamlit apps have to be launched through Streamlit's own runner, so this
hands off to `python -m streamlit run app.py`, passing through any extra
arguments (e.g. `codeagents-ui --server.port 8600`).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

# The app can read any folder you point it at, so by default it only listens
# on this machine, and Streamlit's usage telemetry is off so nothing leaves it.
# Later arguments win, so e.g. `codeagents-ui --server.address 0.0.0.0` overrides.
DEFAULT_ARGS = [
    "--server.address",
    "localhost",
    "--browser.gatherUsageStats",
    "false",
    "--client.toolbarMode",
    "minimal",
]


def main() -> None:
    app_path = Path(__file__).with_name("app.py")
    command = [sys.executable, "-m", "streamlit", "run", str(app_path), *DEFAULT_ARGS, *sys.argv[1:]]
    sys.exit(subprocess.call(command))


if __name__ == "__main__":
    main()
