"""Where the server's source files are, found without importing them.

Some tests lift single functions out of server.py with ``ast`` because importing the module starts
the server's state (SQLite store, checkpoint directories). They read the file from the installed
package, located here without executing it.
"""
import ast
import copy
import functools
import importlib.util
from pathlib import Path

PACKAGE_DIR = Path(importlib.util.find_spec("crowdgpt_server").submodule_search_locations[0])
SERVER_PY = PACKAGE_DIR / "server.py"


@functools.lru_cache(maxsize=1)
def server_source_text() -> str:
    """Return the cached UTF-8 source text of ``server.py``."""
    return SERVER_PY.read_text(encoding="utf-8")


@functools.lru_cache(maxsize=1)
def server_ast() -> ast.Module:
    """Return a cached, read-only AST for ``server.py`` (do not mutate nodes in place)."""
    return ast.parse(server_source_text(), filename=str(SERVER_PY))


@functools.lru_cache(maxsize=1)
def _top_level_functions() -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    return {
        node.name: node
        for node in server_ast().body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def server_function(name: str, *, strip_decorators: bool = False) -> ast.FunctionDef | ast.AsyncFunctionDef:
    """Return an isolated copy of a top-level function AST node from ``server.py``."""
    node = _top_level_functions().get(name)
    if node is None:
        raise AssertionError(f"{name} not found in server.py")
    cloned = copy.deepcopy(node)
    if strip_decorators:
        cloned.decorator_list = []
    return cloned
