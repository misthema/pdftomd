"""Clean up filenames before converting them.

Files that come off the web carry spaces, brackets, curly quotes, em dashes
and worse. Those characters break shell commands, Markdown links and the
generated image paths. This command turns them into underscores.

It is a dry run unless you pass ``--apply``.

By default only document files are renamed: the images extracted by
``pdftomd convert`` are referenced by name from your Markdown, so renaming
them would break those links. Pass ``--all`` if you really want everything.
"""

import argparse
import os
import re
import sys
from pathlib import Path

DEFAULT_SUFFIXES = {
    ".pdf", ".epub", ".mobi", ".azw", ".azw3", ".djvu",
    ".md", ".txt", ".html", ".htm", ".docx", ".odt", ".rtf",
}

BAD_CHARS = re.compile(
    "["
    " ;()&$!#|<>*?"        # ASCII specials
    r"\[\]{}"              # brackets
    r"\'\"\\,"             # quotes, backslash, comma
    "\u2018\u2019"         # curly single quotes
    "\u201c\u201d"         # curly double quotes
    "\u2013\u2014"         # en dash, em dash
    "]"
)


def sanitize_name(name):
    """Replace bad characters with underscores and tidy the result."""
    new_name = re.sub(r"_+", "_", BAD_CHARS.sub("_", name))
    stem, ext = os.path.splitext(new_name)
    return stem.strip("_") + ext


def find_files(roots, suffixes, include_all):
    """Collect candidate files, skipping hidden paths and generated asset folders."""
    files = []
    for root in roots:
        if root.is_file():
            files.append(root)
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if any(part.startswith(".") for part in path.relative_to(root).parts):
                continue
            if not include_all:
                # <name>_assets/ holds images linked from the Markdown
                if any(part.endswith("_assets") for part in path.relative_to(root).parts):
                    continue
                if path.suffix.lower() not in suffixes:
                    continue
            files.append(path)
    return files


def build_parser():
    p = argparse.ArgumentParser(
        prog="pdftomd sanitize",
        description="Replace spaces and awkward characters in filenames. "
                    "Does nothing without --apply.",
    )
    p.add_argument("roots", nargs="+", help="Files or directories to scan")
    p.add_argument("--apply", action="store_true",
                   help="Actually rename. Without this you only see the plan.")
    p.add_argument("--dry-run", action="store_true",
                   help="Preview only (the default; kept for habit)")
    p.add_argument("--all", action="store_true",
                   help="Rename every file, including extracted images")
    p.add_argument("--recursive", action="store_true", default=True,
                   help="Scan directories recursively (always on)")
    return p


def run(argv=None):
    args = build_parser().parse_args(argv)
    apply_changes = args.apply and not args.dry_run

    roots = []
    for raw in args.roots:
        path = Path(raw).expanduser().resolve()
        if not path.exists():
            print(f"Not found: {path}", file=sys.stderr)
            return 1
        roots.append(path)

    files = find_files(roots, DEFAULT_SUFFIXES, args.all)
    if not files:
        print("No files found to check.")
        return 0

    if not apply_changes:
        print("Dry run — nothing will be renamed. Add --apply to do it.\n")

    by_dir = {}
    for f in files:
        by_dir.setdefault(f.parent, []).append(f)

    renamed = skipped = conflicts = 0

    for directory, dir_files in sorted(by_dir.items()):
        planned = []
        for f in dir_files:
            new_name = sanitize_name(f.name)
            if new_name == f.name:
                skipped += 1
            else:
                planned.append((f, f.name, new_name))

        # Every name already in this directory — including files that are
        # clean and will not move. A rename onto any of these would overwrite
        # it, so those renames are refused rather than performed.
        existing = {f.name for f in dir_files}
        taken = {}
        for f, old_name, new_name in planned:
            if new_name in existing or new_name in taken:
                clash = taken.get(new_name, new_name)
                print(f"  CONFLICT: {directory.name}/{old_name}")
                print(f"            -> {new_name} (already used by {clash})")
                conflicts += 1
                continue
            taken[new_name] = old_name

        for f, old_name, new_name in planned:
            if taken.get(new_name) != old_name:
                continue  # conflicting rename, skipped above
            print(f"  {old_name}")
            print(f"    -> {new_name}")
            if apply_changes:
                try:
                    f.rename(f.parent / new_name)
                except OSError as exc:
                    print(f"    FAILED: {exc}", file=sys.stderr)
                    continue
            renamed += 1

    print(f"\n{'Would rename' if not apply_changes else 'Renamed'}: {renamed}")
    print(f"Already clean: {skipped}")
    if conflicts:
        print(f"Conflicts: {conflicts} (fix these by hand)")
    return 0


def main(argv=None):
    return run(argv)


if __name__ == "__main__":
    sys.exit(main())
