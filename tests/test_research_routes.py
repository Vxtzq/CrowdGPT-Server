"""Research routes in server.py: admin routes check the secret, unit routes need a login.

Read with ``ast`` because importing server.py starts the whole coordinator.
"""
import ast
from pathlib import Path

SERVER_PY = Path(__file__).resolve().parent.parent / "server.py"


def _routes():
    tree = ast.parse(SERVER_PY.read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for d in node.decorator_list:
            if isinstance(d, ast.Call) and getattr(d.func, "attr", "") in ("get", "post"):
                if not d.args or not isinstance(d.args[0], ast.Constant):
                    continue
                path = d.args[0].value
                if "research" in path:
                    calls = {c.func.id for c in ast.walk(node)
                             if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}
                    out[(d.func.attr, path)] = calls
    return out


def test_admin_research_routes_check_the_secret():
    routes = _routes()
    admin = [k for k in routes if k[1].startswith("/api/research")]
    assert len(admin) >= 5
    for p in admin:
        assert "_research_admin" in routes[p], p


def test_unit_routes_require_login():
    routes = _routes()
    for p in (("get", "/research/unit"), ("post", "/research/result/{unit_id}")):
        assert "_research_node" in routes[p], p


def test_no_research_route_ships_code_or_pickles():
    src = SERVER_PY.read_text(encoding="utf-8")
    start = src.index("# ============ CROWD RESEARCH ============")
    block = src[start:src.index('@app.get("/api/leaderboard/verified")')]
    for banned in ("torch.load", "pickle", "exec(", "eval(", "importlib"):
        assert banned not in block
