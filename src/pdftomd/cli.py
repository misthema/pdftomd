"""The `pdftomd` command.

One dispatcher, six commands. Each command owns its own options and prints its
own help, so `pdftomd convert --help` reads exactly as it should.
"""

import sys

from pdftomd import __version__

USAGE = """\
pdftomd — convert documents to Markdown, with a local language model
describing the images.

usage: pdftomd <command> [options]

commands:
  convert     Convert a PDF, EPUB or MOBI file to Markdown  (start here)
  transcribe  Read a scanned, image-only PDF page by page
  index       Build a page map for a converted file
  extract     Pull the substance out of a converted file with an LLM
  batch       Run convert or extract over a whole folder
  sanitize    Tidy up filenames before converting

options:
  -h, --help      Show this message
  -V, --version   Show the version

Running `pdftomd <command> --help` lists that command's options.

A model server is optional throughout. With none running, `convert` still
extracts text and images; it just cannot describe the images.

  PDFTOMD_API_BASE   model server, default http://127.0.0.1:1234
  PDFTOMD_API_KEY    API key, default "not-needed"
  PDFTOMD_MODEL      model name, default: ask the server

examples:
  pdftomd convert report.pdf
  pdftomd convert book.epub --no-llm
  pdftomd batch convert ~/Documents/books
  pdftomd extract report.md --resume
"""

COMMANDS = ("convert", "transcribe", "index", "extract", "batch", "sanitize")


def _load(name):
    """Import a command module only when it is used."""
    if name == "convert":
        from pdftomd import convert as module
    elif name == "transcribe":
        from pdftomd import transcribe as module
    elif name == "index":
        from pdftomd import index as module
    elif name == "extract":
        from pdftomd import extract as module
    elif name == "batch":
        from pdftomd import batch as module
    elif name == "sanitize":
        from pdftomd import sanitize as module
    else:
        raise ValueError(f"unknown command '{name}'")
    return module


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)

    if not argv:
        print(USAGE, end="")
        return 1

    first = argv[0]
    if first in ("-h", "--help", "help"):
        print(USAGE, end="")
        return 0
    if first in ("-V", "--version", "version"):
        print(f"pdftomd {__version__}")
        return 0

    if first not in COMMANDS:
        print(f"pdftomd: unknown command '{first}'\n", file=sys.stderr)
        print(USAGE, end="", file=sys.stderr)
        return 1

    return _load(first).run(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
