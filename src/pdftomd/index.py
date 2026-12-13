"""Build a page map for a converted Markdown file.

``convert`` writes a ``PAGE n`` marker before the text of each page. This
command reads those markers and records which line numbers and byte offsets
belong to each page, so ``pdftomd extract`` can chunk on real page boundaries
instead of guessing by line count — and so you can jump straight to the page
you want with an ordinary text tool.

Output is a plain text file, one tab-separated row per page. Nothing depends
on it except ``extract``, and that falls back to line chunking without it.
"""

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path


def find_pages(lines):
    """Find page boundaries in a converted Markdown file.

    Strategy, in priority order:
    1. explicit "PAGE N" markers, written by the converter
    2. bare numbers preceded by --- (files from older versions)

    Returns a list of (page_number, start_line_1_indexed, preview).
    """
    pages = []
    seen_page_markers = False

    for i, line in enumerate(lines):
        m = re.match(r"^PAGE\s+(\d+)$", line.strip())
        if m:
            seen_page_markers = True
            preview = ""
            for j in range(i + 1, min(i + 4, len(lines))):
                if lines[j].strip():
                    preview = lines[j].strip()[:80]
                    break
            pages.append((m.group(1), i + 1, preview))

    if seen_page_markers:
        return pages

    for i, line in enumerate(lines):
        stripped = line.strip()
        if not re.match(r"^\d+$", stripped):
            continue
        for j in range(i - 1, max(0, i - 5), -1):
            if lines[j].strip() == "---":
                preview = ""
                for k in range(i + 1, min(i + 4, len(lines))):
                    if lines[k].strip():
                        preview = lines[k].strip()[:80]
                        break
                pages.append((stripped, i + 1, preview))
                break
            if lines[j].strip() != "":
                break

    return pages


def build_index(md_path, index_path):
    """Build a page index for one file. Returns True if anything was written."""
    print(f"Indexing: {md_path.name}")

    text = md_path.read_text(encoding="utf-8")
    lines = text.split("\n")
    pages = find_pages(lines)
    if not pages:
        print("  No page markers found — run `pdftomd convert` first, or "
              "transcribe the scan. Skipping.")
        return False

    byte_offsets = []
    pos = 0
    for line in lines:
        byte_offsets.append(pos)
        pos += len(line) + 1

    total_lines = len(lines)
    entries = []
    for idx, (page_num, start_line, preview) in enumerate(pages):
        end_line = pages[idx + 1][1] - 2 if idx + 1 < len(pages) else total_lines
        byte_start = byte_offsets[start_line - 1] if start_line - 1 < len(byte_offsets) else 0
        byte_end = byte_offsets[end_line - 1] if end_line - 1 < len(byte_offsets) else len(text)
        entries.append({
            "page": page_num,
            "start_line": start_line,
            "end_line": end_line,
            "byte_offset": byte_start,
            "byte_length": max(0, byte_end - byte_start),
            "preview": preview,
        })

    index_path.parent.mkdir(parents=True, exist_ok=True)
    with open(index_path, "w", encoding="utf-8") as f:
        f.write(f"# Page Index: {md_path.name}\n")
        f.write(f"# Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
        f.write(f"# Source: {md_path}\n")
        f.write(f"# Total pages: {len(entries)}\n")
        f.write("# Format: page  start_line  end_line  byte_offset  byte_length  preview\n")
        f.write("#\n")
        for e in entries:
            f.write(f"{e['page']}\t{e['start_line']}\t{e['end_line']}\t"
                    f"{e['byte_offset']}\t{e['byte_length']}\t{e['preview']}\n")

    print(f"  {len(entries)} pages indexed -> {index_path}")
    return True


def build_parser():
    p = argparse.ArgumentParser(
        prog="pdftomd index",
        description="Build a page map for converted Markdown files.",
    )
    p.add_argument("inputs", nargs="+",
                   help="Converted .md file(s) or a directory to scan")
    p.add_argument("-o", "--output-dir",
                   help="Where to write .pages files (default: beside each input)")
    p.add_argument("--reindex", action="store_true",
                   help="Rebuild even if a .pages file already exists")
    return p


def run(argv=None):
    args = build_parser().parse_args(argv)

    inputs = []
    for pattern in args.inputs:
        path = Path(pattern).expanduser()
        if path.is_dir():
            inputs.extend(sorted(path.glob("*.md")))
        else:
            inputs.append(path)

    out_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    indexed = skipped = 0
    for md_path in inputs:
        if not md_path.exists():
            print(f"Not found: {md_path}", file=sys.stderr)
            continue
        if md_path.suffix != ".md":
            continue

        index_path = (out_dir or md_path.parent) / f"{md_path.stem}.pages"
        if index_path.exists() and not args.reindex:
            print(f"Already indexed: {md_path.name} (--reindex to rebuild)")
            skipped += 1
            continue
        if build_index(md_path, index_path):
            indexed += 1

    print(f"\nDone: {indexed} indexed, {skipped} skipped")
    return 0


def main(argv=None):
    return run(argv)


if __name__ == "__main__":
    sys.exit(main())
