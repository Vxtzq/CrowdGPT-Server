"""Turns the notes in changes/next/ into the next server version, see changes/README.md.

    python scripts/release_notes.py check     # are the notes in the right form
    python scripts/release_notes.py release   # bump SERVER_VERSION, add the CHANGELOG.md entry, drop the notes
"""
from __future__ import annotations

import re
import sys
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADINGS = {"new": "New", "changed": "Changed", "fixed": "Fixed", "removed": "Removed", "security": "Security"}
NOTE_NAME = re.compile(r"^([a-z0-9]+(?:-[a-z0-9]+)*)\.(%s)\.md$" % "|".join(HEADINGS))
VERSION_LINE = re.compile(r'^SERVER_VERSION = "(\d+)\.(\d+)"$', re.M)
ENTRY = re.compile(r"^## (\d+)\.(\d+) - (\S+)$", re.M)


def read_notes(root: Path) -> list:
    """(file, kind, changelog line) for every note. Raises ValueError listing all the problems."""
    notes, problems = [], []
    for f in sorted((root / "changes" / "next").glob("*")):
        if f.name == ".gitkeep":
            continue
        m = NOTE_NAME.match(f.name)
        if not m:
            problems.append(f"{f.name}: name it <pull request>.<kind>.md, kinds are {', '.join(HEADINGS)}")
            continue
        text = " ".join(f.read_text(encoding="utf-8").split())
        if not text.endswith("."):
            problems.append(f"{f.name}: write one to three sentences ending with a full stop")
        elif text.startswith(("#", "- ")):
            problems.append(f"{f.name}: plain sentences only, no heading or list")
        elif re.search(r"\(#\d", text):
            problems.append(f"{f.name}: leave out the pull request number, it comes from the file name")
        numbers = [n for n in m[1].split("-") if n.isdigit()]
        tail = f" ({', '.join('#' + n for n in numbers)})" if numbers else ""
        notes.append((f, m[2], f"- {text[:-1]}{tail}."))
    if problems:
        raise ValueError("\n".join(problems))
    return notes


def release(root: Path, today: date):
    """Write the next version from the notes and return it, or None when there are no notes."""
    notes = read_notes(root)
    if not notes:
        return None
    server, log = root / "src" / "crowdgpt_server" / "server.py", root / "CHANGELOG.md"
    source, text = server.read_text(encoding="utf-8"), log.read_text(encoding="utf-8")
    versions, newest = VERSION_LINE.findall(source), ENTRY.search(text)
    if len(versions) != 1 or not newest or newest.groups()[:2] != versions[0]:
        raise ValueError("SERVER_VERSION and the newest entry in CHANGELOG.md don't match")
    number = f"{versions[0][0]}.{int(versions[0][1]) + 1}"
    day = max(today.isoformat(), newest[3])
    entry = [f"## {number} - {day}"]
    for kind, heading in HEADINGS.items():
        lines = [line for _, k, line in notes if k == kind]
        if lines:
            entry += ["", f"### {heading}", *lines]
    source = VERSION_LINE.sub(f'SERVER_VERSION = "{number}"', source)
    text = text[:newest.start()] + "\n".join(entry) + "\n\n" + text[newest.start():]
    for path, new in ((server, source), (log, text)):
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(new)
    for f, _, _ in notes:
        f.unlink()
    return number


def main(argv) -> int:
    try:
        if argv == ["check"]:
            print(f"OK: {len(read_notes(ROOT))} notes")
        elif argv == ["release"]:
            print(release(ROOT, datetime.now(timezone.utc).date()) or "no notes")
        else:
            print(__doc__, file=sys.stderr)
            return 2
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
