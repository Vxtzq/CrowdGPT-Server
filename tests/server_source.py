"""Where the server's source files are, found without importing them.

Some tests lift single functions out of server.py with ``ast`` because importing the module starts
the server's state (SQLite store, checkpoint directories). They read the file from the installed
package, located here without executing it.
"""
import importlib.util
from pathlib import Path

PACKAGE_DIR = Path(importlib.util.find_spec("crowdgpt_server").submodule_search_locations[0])
SERVER_PY = PACKAGE_DIR / "server.py"
