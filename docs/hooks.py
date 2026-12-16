"""MkDocs hook: the command-line reference (docs/cli.md) shows the help of every onecat command as the installed onecat
prints it, so the page cannot drift from the code."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMANDS = ("aperpy", "noise-qa", "bench", "noise-maps", "noise-check", "strategy", "region-map", "aperpy-sync")


def _help(args: list[str]) -> str:
    env = os.environ | {"COLUMNS": "110", "PYTHONPATH": f"{ROOT / 'src'}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"}
    out = subprocess.run([sys.executable, "-m", "onecat.cli", *args, "--help"], capture_output=True, text=True, env=env,
                         check=False)
    return out.stdout if out.returncode == 0 else f"(onecat {' '.join(args)} --help failed: {out.stderr.strip()[-300:]})"


def on_page_markdown(markdown: str, page, **_) -> str:
    if page.file.src_uri != "cli.md" or "<!-- cli-help -->" not in markdown:
        return markdown
    parts = [f"## onecat\n\n```text\n{_help([])}```\n"]
    for cmd in COMMANDS:
        parts.append(f"## onecat {cmd}\n\n```text\n{_help([cmd])}```\n")
    return markdown.replace("<!-- cli-help -->", "\n".join(parts))
