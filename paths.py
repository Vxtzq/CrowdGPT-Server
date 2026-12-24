"""Where the server keeps its state.

Checkpoints, users.json, logs, the orchestrator database and the public log live in one directory:
``CROWDGPT_HOME`` when set, otherwise the directory the server is started from (Docker WORKDIR /app,
systemd WorkingDirectory=/opt/crowdgpt). Never beside the source files, which move when the package
is installed.
"""
import os
from pathlib import Path


def home() -> Path:
    value = (os.environ.get("CROWDGPT_HOME") or "").strip()
    return Path(value).expanduser().resolve() if value else Path.cwd()
