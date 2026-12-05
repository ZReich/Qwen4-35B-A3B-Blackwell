#!/usr/bin/env python3
"""Enforce zero CRLF line endings and zero privacy leaks across repository files."""
from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "zig-cache", ".zig-cache", "zig-out"}
TEXT_EXTS = {
    ".md", ".json", ".jsonl", ".html", ".py", ".sh", ".yml", ".yaml",
    ".zig", ".cu", ".cuh", ".patch", ".txt", ".csv",
    ".toml", ".ps1", ".bat", ".ini", ".cfg", ".conf", ".zon",
}
EXACT_NAMES = {".gitattributes", ".gitignore", "LICENSE", "Dockerfile"}

# Build patterns without embedding literal forbidden tokens in source.
_HOME_LIN = "/" + "home" + "/" + "z" + "reich"
_WIN_SEP = r"(?:\\{1,2}|/)"
_HOME_WIN = "C:" + _WIN_SEP + "Users" + _WIN_SEP + "Z" + "ach"
_USER_LC = r"\b" + "z" + "reich" + r"\b"
_PORT_8890 = ":" + "8890" + r"\b"
_PORT_8888 = ":" + "8888" + r"\b"
_IP_100 = r"\b100\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"
_IP_192 = r"\b192\.168\.\d{1,3}\.\d{1,3}\b"
_IP_10 = r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"
_IP_172 = r"\b172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b"
_PERSONAL_MAIL = r"[A-Za-z0-9._%+-]+@(?:gmail|yahoo|outlook|hotmail|icloud|proton)\.[A-Za-z]{2,}"

PRIVATE_RE = re.compile(
    "|".join([
        re.escape(_HOME_LIN),
        _HOME_WIN,
        _PORT_8890,
        _PORT_8888,
        _IP_100,
        _IP_192,
        _IP_10,
        _IP_172,
        _PERSONAL_MAIL,
    ]),
    re.I,
)
PRIVATE_CS_RE = re.compile(_USER_LC)


def check_repo(root: pathlib.Path = ROOT) -> list[str]:
    errors: list[str] = []
    checked = 0
    for path in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS for part in path.parts) or not path.is_file():
            continue
        if (
            path.suffix.lower() not in TEXT_EXTS
            and path.name not in EXACT_NAMES
            and not path.name.startswith("Dockerfile.")
        ):
            continue
        checked += 1
        rel = path.relative_to(root).as_posix()
        raw = path.read_bytes()
        if b"\r\n" in raw or b"\r" in raw:
            errors.append(f"CRLF/CR detected in {rel}")
        text = raw.decode("utf-8", errors="replace")
        m = PRIVATE_RE.search(text) or PRIVATE_CS_RE.search(text)
        if m:
            errors.append(f"Privacy leak in {rel}: matched {m.group(0)!r}")
    if checked == 0:
        errors.append("No text files checked")
    return errors


def main() -> int:
    errors = check_repo(ROOT)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print("OK: 0 CRLF files, 0 privacy leaks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
