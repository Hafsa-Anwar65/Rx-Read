"""Loads backend/.env (KEY=value lines) into the environment for local runs.

Vercel doesn't need this: there the key is set under Project > Settings >
Environment Variables. Values already in the environment always win.
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
LOADED_FROM_FILE: set[str] = set()


def describe_key(name: str = "GEMINI_API_KEY") -> str:
    """'AIza...x7Qk (39 chars, from backend/.env)' - safe to print, never shows the whole key."""
    value = os.environ.get(name, "")
    if not value:
        return "not set"
    source = "backend/.env" if name in LOADED_FROM_FILE else "this terminal's environment variable"
    shown = f"{value[:4]}...{value[-4:]}" if len(value) > 10 else "(too short to be a real key)"
    warn = ""
    if value != value.strip() or " " in value or value.startswith(('"', "'")):
        warn = "  <-- has spaces or quotes"
    elif name.startswith("GEMINI") and not value.startswith("AIza"):
        warn = "  <-- Gemini keys usually start with AIza"
    elif name.startswith("GROQ") and not value.startswith("gsk_"):
        warn = "  <-- GroqCloud keys usually start with gsk_"
    elif name.startswith("XAI") and not value.startswith("xai-"):
        warn = "  <-- xAI keys usually start with xai-"
    return f"{shown} ({len(value)} chars, from {source}){warn}"


def load_env(path: Path = ENV_FILE) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value and not value.startswith(("paste-", "your-")) and key not in os.environ:
            os.environ[key] = value
            LOADED_FROM_FILE.add(key)
