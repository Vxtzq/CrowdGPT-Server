#!/usr/bin/env python3
"""Local mirror of CI checks (see .github/workflows/checks.yml job 1).

Stdlib only. Missing tools SKIP locally; CI remains authoritative.
Usage: python scripts/check.py [--fast] [--fix] [--install-hooks] [--list] [--tests]
No args = full tier; --fast = pre-commit tier.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

COMPOSE_INVOCATIONS = [
    ["docker", "compose", "-f", "docker-compose.yml", "config", "-q"],
]
_ROOT = Path(__file__).resolve().parent.parent
_SHELL_SCRIPTS = sorted(p.name for p in _ROOT.glob("*.sh"))
SHELLCHECK_ABSENT = not _SHELL_SCRIPTS

# argv is either a single command list, or a list of command lists (run in order).
CHECKS = [
    {"name": "py_compile", "tier": "fast", "tool": None, "required": True,
     "argv": [sys.executable, "-m", "py_compile", "src/crowdgpt_server/server.py"], "hint": "run with the project interpreter (python3.11 in CI)"},
    {"name": "yaml_parse", "tier": "fast", "tool": None, "required": False,
     "argv": [sys.executable, "-c", "import yaml"], "hint": "pip install pyyaml"},
    {"name": "secret_literals", "tier": "fast", "tool": None, "required": True,
     "argv": [sys.executable, "-m", "unittest", "-q", "tests/test_secret_literals.py"],
     "hint": "HF_TOKEN / ADMIN_SECRET / CROWDGPT_SMTP_PASSWORD must be empty in what you commit; set them in the environment"},
]
if not SHELLCHECK_ABSENT:
    CHECKS.append(
        {"name": "shellcheck", "tier": "fast", "tool": "shellcheck", "required": False,
         "argv": ["shellcheck"] + _SHELL_SCRIPTS,
         "hint": "brew install shellcheck (macOS) / apt install shellcheck (Linux) / scoop install shellcheck (Windows)"}
    )
CHECKS += [
    {"name": "pip_audit", "tier": "full", "tool": "pip-audit", "required": False,
     "argv": ["pip-audit", "-r", "requirements.txt"],
     "hint": "pip install pip-audit==2.10.1"},
    {"name": "docker_compose_config", "tier": "full", "tool": "docker", "required": False,
     "argv": COMPOSE_INVOCATIONS,
     "hint": "install Docker Desktop (Windows/macOS) or docker-ce (Linux)"},
    {"name": "hadolint", "tier": "full", "tool": "hadolint", "required": False,
     "argv": ["hadolint", "Dockerfile"],
     "hint": "brew install hadolint (macOS) / see https://github.com/hadolint/hadolint (Linux/Windows)"},
    {"name": "trivy_fs", "tier": "full", "tool": "trivy", "required": False,
     "argv": ["trivy", "fs", "--severity", "HIGH,CRITICAL", "--exit-code", "1", "."],
     "hint": "see https://aquasecurity.github.io/trivy/ — CI is authoritative for this check"},
    {"name": "unittest", "tier": "opt-in", "tool": None, "required": False,
     "argv": [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
     "hint": "server suite excluded by default (red baseline); pass --tests to run anyway"},
]


def _py_files(root):
    try:
        out = subprocess.run(
            ["git", "ls-files", "*.py"], cwd=root, capture_output=True, text=True, timeout=60,
        )
        if out.returncode == 0 and out.stdout.strip():
            return [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
    except Exception:
        pass
    return [str(p.relative_to(root)) for p in sorted(root.rglob("*.py"))
            if ".git" not in p.parts]


def _run_one(argv, root):
    proc = subprocess.run(argv, cwd=root, capture_output=True, text=True, timeout=1800)
    output = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode, output.strip()


def run_check(check, root=None, fix=False):
    """Run one CHECKS entry; return (status, output). Missing tool -> SKIP."""
    root = Path(root) if root else Path(__file__).resolve().parent.parent
    name = check["name"]
    tool = check.get("tool")
    required = bool(check.get("required"))
    argv = check["argv"]
    hint = check.get("hint", "")

    if tool and not shutil.which(tool):
        return "SKIP", f"{tool} not found — install hint: {hint}"

    if name == "yaml_parse":
        try:
            import yaml  # noqa: F401
        except Exception:
            return "SKIP", f"pyyaml not importable — install hint: {hint}"
        files = sorted(root.glob(".github/workflows/*.yml"))
        renovate = root / "renovate.json"
        if renovate.exists():
            import json
            try:
                json.loads(renovate.read_text(encoding="utf-8"))
            except Exception as exc:
                return "FAIL", f"{renovate}: {exc}\nfix hint: {hint}"
        for f in files:
            try:
                yaml.safe_load(f.read_text(encoding="utf-8"))
            except Exception as exc:
                return "FAIL", f"{f}: {exc}\nfix hint: {hint}"
        return "PASS", f"parsed {len(files)} YAML file(s)"

    commands = argv if (argv and isinstance(argv[0], list)) else [argv]
    if name == "shell_syntax":
        commands = [c for c in commands if (root / c[2]).exists()]
        if not commands:
            return "SKIP", "no shell scripts present"
    # pip_audit: only audit requirement files that are present.
    if name == "pip_audit":
        commands = [c for c in commands if (root / c[2]).exists()]
    outputs = []
    for cmd in commands:
        code, out = _run_one(cmd, root)
        if code != 0:
            if name == "sign_verify" and sys.platform == "win32":
                warn = ("WARN sign_verify (Windows CRLF checkout can false-fail this "
                        "— CI on Linux is authoritative)")
                return "SKIP", f"{warn}\n{out}"
            return "FAIL", f"command: {' '.join(cmd)}\n{out}\nfix hint: {hint}"
        if out:
            outputs.append(out)
    return "PASS", "\n".join(outputs)


def _install_hooks(root):
    root = Path(root)
    try:
        proc = subprocess.run(
            ["git", "config", "core.hooksPath", ".githooks"],
            cwd=root, capture_output=True, text=True, timeout=60,
        )
    except Exception as exc:
        print(str(exc))
        return 1
    if proc.returncode != 0:
        print(((proc.stdout or "") + (proc.stderr or "")).strip())
        return 1
    if sys.platform != "win32":
        for hook in ("pre-commit", "pre-push"):
            p = root / ".githooks" / hook
            if p.exists():
                os.chmod(p, 0o755)
    shown = subprocess.run(
        ["git", "config", "core.hooksPath"], cwd=root, capture_output=True, text=True, timeout=60,
    )
    print((shown.stdout or ".githooks").strip())
    return 0


def _ruff_fix(root):
    pyproject = root / "pyproject.toml"
    has_config = pyproject.exists() and "[tool.ruff]" in pyproject.read_text(encoding="utf-8", errors="ignore")
    if not shutil.which("ruff") or not has_config:
        print("SKIP ruff_fix (ruff or [tool.ruff] config absent — tracked by PR #260)")
        return
    files = _py_files(root)
    for cmd in (["ruff", "check", "--fix"] + files, ["ruff", "format"] + files):
        print(f"run: {' '.join(cmd[:3])} <{len(files)} files>")
        try:
            subprocess.run(cmd, cwd=root, timeout=600)
        except Exception as exc:
            print(f"ruff_fix: {exc}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Local mirror of CI checks (CI is authoritative).")
    parser.add_argument("--fast", action="store_true", help="pre-commit tier only")
    parser.add_argument("--fix", action="store_true", help="run safe ruff autofixes (if configured), then checks")
    parser.add_argument("--install-hooks", action="store_true", help="git config core.hooksPath .githooks, then exit")
    parser.add_argument("--list", action="store_true", help="list checks and exit without running them")
    parser.add_argument("--tests", action="store_true", help="server suite excluded by default (red baseline); pass --tests to run anyway")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parent.parent

    if args.install_hooks:
        return _install_hooks(root)

    if args.list:
        for c in CHECKS:
            tool = c.get("tool") or ("required" if c.get("required") else "-")
            print(f"{c['name']}\t{c['tier']}\t{tool}\t")
        if SHELLCHECK_ABSENT:
            print("shellcheck\tabsent\t-\t")
        print("server suite excluded by default (red baseline); pass --tests to run anyway")
        return 0

    if args.fix:
        _ruff_fix(root)

    selected = [c for c in CHECKS if c["tier"] == "fast"] if args.fast else [c for c in CHECKS if c["tier"] != "opt-in"]
    if args.tests:
        selected = selected + [c for c in CHECKS if c["tier"] == "opt-in"]
    # --fix applies to the fast tier pre-checks; a full run fixes then runs everything.
    failed = False
    for check in selected:
        status, output = run_check(check, root, args.fix)
        print(f"{status} {check['name']}")
        if output:
            if status == "FAIL":
                print(output)
            elif status == "SKIP":
                print(output)
            elif "WARN" in output:
                print(output)
        if status == "FAIL":
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
