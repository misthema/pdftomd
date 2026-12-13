"""Run conversion or extraction over a whole folder.

Both subcommands skip work that is already done, so they are safe to re-run:
``batch convert`` ignores any document whose ``.md`` already exists, and
``batch extract`` ignores any document whose ``-extraction.md`` already exists.

Files are processed one at a time, with the model workers busy inside each
file. That keeps the GPU fed without piling several documents' requests on top
of each other.
"""

import argparse
import sys
from pathlib import Path

from pdftomd import convert, extract, llm

SUPPORTED_EXTENSIONS = {".pdf", ".epub", ".mobi"}
DEFAULT_TOKEN_LIMIT = 120000   # ~420 KB of text
TOKEN_CHARS_RATIO = 3.5


def find_unconverted(root, recursive=True):
    """Documents in root that have no .md beside them yet."""
    walker = root.rglob("*") if recursive else root.glob("*")
    pending = []
    for path in sorted(walker):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        if path.with_suffix(".md").exists():
            continue
        pending.append(path)
    return pending


def find_unextracted(root, recursive=True):
    """Markdown files in root that have no -extraction.md beside them yet."""
    walker = root.rglob("*") if recursive else root.glob("*")
    pending = []
    for path in sorted(walker):
        if not path.is_file() or path.suffix.lower() != ".md":
            continue
        if path.stem.endswith("-extraction"):
            continue
        if path.with_name(f"{path.stem}-extraction.md").exists():
            continue
        pending.append(path)
    return pending


def estimate_tokens(path):
    """Rough token estimate from file size."""
    return max(1, int((path.stat().st_size / 1.1) / TOKEN_CHARS_RATIO))


# ---------------------------------------------------------------------------
# batch convert
# ---------------------------------------------------------------------------

def convert_parser():
    p = argparse.ArgumentParser(
        prog="pdftomd batch convert",
        description="Convert every unconverted PDF, EPUB and MOBI in a folder.",
    )
    p.add_argument("root", nargs="?", default=".",
                   help="Folder to scan (default: the current directory)")
    p.add_argument("--no-llm", action="store_true",
                   help="Skip image descriptions")
    p.add_argument("--workers", type=int, default=convert.DEFAULT_WORKERS,
                   help=f"Parallel model requests per file "
                        f"(default: {convert.DEFAULT_WORKERS})")
    p.add_argument("--no-recursive", action="store_true",
                   help="Only look at the top level of the folder")
    p.add_argument("--dry-run", action="store_true",
                   help="List what would be converted and stop")
    p.add_argument("--api-base", help="Model server base URL")
    p.add_argument("--api-key", help="API key, if the server wants one")
    p.add_argument("--model", help="Model name (default: ask the server)")
    return p


def run_convert(argv):
    args = convert_parser().parse_args(argv)

    root = Path(args.root).expanduser().resolve()
    if not root.is_dir():
        print(f"Error: not a directory: {root}", file=sys.stderr)
        return 1

    pending = find_unconverted(root, recursive=not args.no_recursive)
    if not pending:
        print(f"Nothing to convert in {root} — every supported document "
              f"already has a .md beside it.")
        return 0

    print(f"Found {len(pending)} document(s) to convert in {root}:\n")
    for i, path in enumerate(pending, 1):
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"  {i:3d}. [{path.suffix.lower().strip('.')}] "
              f"{size_mb:6.1f} MB  {path.relative_to(root)}")

    if args.dry_run:
        print(f"\nDry run — {len(pending)} file(s) would be converted.")
        return 0

    succeeded, failed = [], []
    print(f"\nConverting {len(pending)} file(s)...\n{'=' * 70}")

    for i, path in enumerate(pending, 1):
        print(f"\n[{i}/{len(pending)}] {path.name}\n{'-' * 70}")
        forwarded = [str(path), "--workers", str(args.workers)]
        if args.no_llm:
            forwarded.append("--no-llm")
        for flag, value in (("--api-base", args.api_base),
                            ("--api-key", args.api_key),
                            ("--model", args.model)):
            if value:
                forwarded += [flag, value]

        code = convert.run(forwarded)
        (succeeded if code == 0 else failed).append(path)

    print(f"\n{'=' * 70}")
    print(f"Done. {len(succeeded)} converted, {len(failed)} failed.")
    for path in failed:
        print(f"  failed: {path.name}")
    return 1 if failed else 0


# ---------------------------------------------------------------------------
# batch extract
# ---------------------------------------------------------------------------

def extract_parser():
    p = argparse.ArgumentParser(
        prog="pdftomd batch extract",
        description="Run extraction over every Markdown file that has not "
                    "been extracted yet.",
    )
    p.add_argument("root", nargs="?", default=".",
                   help="Folder to scan (default: the current directory)")
    p.add_argument("--all", action="store_true",
                   help="Extract small documents too (they are skipped by default)")
    p.add_argument("--token-limit", type=int, default=DEFAULT_TOKEN_LIMIT,
                   help=f"Skip documents below this many estimated tokens unless "
                        f"--all is given (default: {DEFAULT_TOKEN_LIMIT:,})")
    p.add_argument("--workers", type=int, default=4,
                   help="Parallel chunk requests per document (default: 4)")
    p.add_argument("--chunk-pages", type=int, default=extract.DEFAULT_CHUNK_PAGES,
                   help=f"Pages per chunk (default: {extract.DEFAULT_CHUNK_PAGES})")
    p.add_argument("--context-window", type=int, default=extract.CONTEXT_WINDOW,
                   help=f"Model context window (default: {extract.CONTEXT_WINDOW})")
    p.add_argument("--strip-images", action="store_true",
                   help="Drop image blocks before chunking")
    p.add_argument("--resume", action="store_true",
                   help="Continue interrupted extractions")
    p.add_argument("--no-recursive", action="store_true",
                   help="Only look at the top level of the folder")
    p.add_argument("--dry-run", action="store_true",
                   help="List what would be extracted and stop")
    p.add_argument("--api-base", help="Model server base URL")
    p.add_argument("--api-key", help="API key, if the server wants one")
    p.add_argument("--model", help="Model name (default: ask the server)")
    return p


def run_extract(argv):
    args = extract_parser().parse_args(argv)

    root = Path(args.root).expanduser().resolve()
    if not root.is_dir():
        print(f"Error: not a directory: {root}", file=sys.stderr)
        return 1

    pending = find_unextracted(root, recursive=not args.no_recursive)
    if not pending:
        print(f"Nothing to extract in {root} — every .md file already has an "
              f"-extraction.md beside it.")
        return 0

    if not args.all:
        kept = []
        for path in pending:
            tokens = estimate_tokens(path)
            if tokens >= args.token_limit:
                kept.append(path)
            else:
                print(f"  skipping (small): {path.name}  ~{tokens:,} tokens")
        if not kept:
            print(f"\nNo document reaches {args.token_limit:,} estimated tokens. "
                  f"Use --all to extract them anyway.")
            return 0
        pending = kept

    print(f"\nFound {len(pending)} document(s) to extract in {root}:\n")
    for i, path in enumerate(pending, 1):
        print(f"  {i:3d}. {estimate_tokens(path):>9,} tokens  "
              f"{path.relative_to(root)}")

    if args.dry_run:
        print(f"\nDry run — {len(pending)} file(s) would be extracted.")
        return 0

    succeeded, failed = [], []
    print(f"\nExtracting {len(pending)} document(s)...\n{'=' * 70}")

    for i, path in enumerate(pending, 1):
        print(f"\n[{i}/{len(pending)}] {path.name}\n{'-' * 70}")
        forwarded = [str(path),
                     "--workers", str(args.workers),
                     "--chunk-pages", str(args.chunk_pages),
                     "--context-window", str(args.context_window)]
        if args.strip_images:
            forwarded.append("--strip-images")
        if args.resume:
            forwarded.append("--resume")
        for flag, value in (("--api-base", args.api_base),
                            ("--api-key", args.api_key),
                            ("--model", args.model)):
            if value:
                forwarded += [flag, value]

        code = extract.run(forwarded)
        (succeeded if code == 0 else failed).append(path)

    print(f"\n{'=' * 70}")
    print(f"Done. {len(succeeded)} extracted, {len(failed)} failed.")
    for path in failed:
        print(f"  failed: {path.name}")
    return 1 if failed else 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(
        prog="pdftomd batch",
        description="Convert or extract a whole folder at once.",
    )
    p.add_argument("action", choices=["convert", "extract"],
                   help="convert: documents to Markdown; extract: Markdown to "
                        "condensed content")
    return p


def run(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        build_parser().print_help()
        return 0 if argv else 1
    action, rest = argv[0], argv[1:]
    if action == "convert":
        return run_convert(rest)
    if action == "extract":
        return run_extract(rest)
    print(f"Error: unknown batch action '{action}'. "
          f"Choose 'convert' or 'extract'.", file=sys.stderr)
    return 1


def main(argv=None):
    return run(argv)


if __name__ == "__main__":
    sys.exit(main())
