"""Access to the prompt files shipped inside the package.

Prompts live as plain Markdown so anyone can read and edit them without
touching Python. `load()` reads a bundled prompt; `read()` reads any file
the user points at with --prompt.
"""

from importlib.resources import files
from pathlib import Path

PROMPT_PACKAGE = "pdftomd"
PROMPT_DIR = "prompts"

BUILT_IN = ("describe", "transcribe", "extract")


def load(name):
    """Return the text of a bundled prompt (name without the .md suffix)."""
    if name not in BUILT_IN:
        raise KeyError(f"unknown built-in prompt '{name}'. Available: {', '.join(BUILT_IN)}")
    resource = files(PROMPT_PACKAGE).joinpath(PROMPT_DIR, f"{name}.md")
    return resource.read_text(encoding="utf-8").strip()


def read(path):
    """Return the text of a user-supplied prompt file."""
    text = Path(path).expanduser().read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"prompt file is empty: {path}")
    return text


def describe():
    return load("describe")


def transcribe():
    return load("transcribe")


def extract():
    return load("extract")
