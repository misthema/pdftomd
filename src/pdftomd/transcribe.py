"""Transcribe scanned PDFs whose pages are images rather than text.

Each page is rendered to a PNG at a chosen resolution and sent to a
vision-capable model for full transcription. This is the fallback for
documents that plain text extraction returns nothing from: old scans,
photocopies, image-only exports.

It is slower than normal conversion by design — one model call per page, each
carrying a full page image — so it is worth running ``convert`` first and only
reaching for this when the Markdown comes out empty.
"""

import argparse
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from pdftomd import llm, resources

RENDER_DPI = 200        # higher = better OCR on small print, and slower
MAX_TOKENS = 3000       # a dense page holds roughly 800 words
DEFAULT_WORKERS = 2     # full pages are large; don't saturate the GPU

_print_lock = threading.Lock()


def _fitz():
    """Import PyMuPDF under whichever name this version ships (pymupdf >= 1.24)."""
    try:
        import pymupdf as fitz
    except ImportError:  # older PyMuPDF only knows the legacy name
        import fitz
    return fitz


def transcribe_page(endpoint, image_path, page_num):
    """Send one page image to the model and return the transcribed text."""
    try:
        return llm.describe_image(endpoint, image_path, resources.transcribe(),
                                  max_tokens=MAX_TOKENS, timeout=180)
    except llm.LLMError as exc:
        return f"[transcription error on page {page_num}: {exc}]"


def render_page(pdf_path, page_idx, dpi=RENDER_DPI):
    """Render one PDF page to a temporary PNG. Returns a Path, or None."""
    fitz = _fitz()
    doc = fitz.open(pdf_path)
    try:
        if page_idx >= len(doc):
            return None
        zoom = dpi / 72.0
        pix = doc[page_idx].get_pixmap(matrix=fitz.Matrix(zoom, zoom))
        tmp_path = Path(tempfile.mkdtemp()) / f"page-{page_idx + 1}.png"
        pix.save(str(tmp_path))
        return tmp_path
    finally:
        doc.close()


def make_title(path):
    """Derive a human-readable title from a filename."""
    return path.stem.replace("-", " ").replace("_", " ").title()


def build_parser():
    p = argparse.ArgumentParser(
        prog="pdftomd transcribe",
        description="Transcribe a scanned PDF page by page using a vision model.",
    )
    p.add_argument("input", help="Input PDF file (scanned, image-only)")
    p.add_argument("-o", "--output-dir",
                   help="Where to write the .md file (default: beside the input)")
    p.add_argument("--start", type=int, default=1,
                   help="First page, counting from 1 (default: 1)")
    p.add_argument("--end", type=int, default=None,
                   help="Last page (default: the end of the document)")
    p.add_argument("--dpi", type=int, default=RENDER_DPI,
                   help=f"Page render resolution (default: {RENDER_DPI})")
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                   help=f"Parallel model requests (default: {DEFAULT_WORKERS})")
    p.add_argument("--dry-run", action="store_true",
                   help="Show the plan without calling the model")
    p.add_argument("--model", help="Model name (default: ask the server)")
    p.add_argument("--api-base", help="Model server base URL "
                                      "(default: $PDFTOMD_API_BASE or "
                                      "http://127.0.0.1:1234)")
    p.add_argument("--api-key", help="API key, if the server wants one")
    return p


def run(argv=None):
    args = build_parser().parse_args(argv)

    input_path = Path(args.input).expanduser().resolve()
    if not input_path.exists():
        print(f"Error: file not found: {input_path}", file=sys.stderr)
        return 1
    if input_path.suffix.lower() != ".pdf":
        print("Error: transcribe only accepts PDF files.", file=sys.stderr)
        return 1

    fitz = _fitz()
    doc = fitz.open(input_path)
    total_pages = len(doc)
    doc.close()

    start_page = max(1, args.start)
    end_page = min(total_pages, args.end) if args.end else total_pages
    if start_page > end_page:
        print(f"Error: empty page range {start_page}-{end_page} "
              f"(document has {total_pages} pages)", file=sys.stderr)
        return 1
    page_range = range(start_page, end_page + 1)

    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir \
        else input_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{input_path.stem}.md"

    print(f"File:    {input_path.name}")
    print(f"Pages:   {total_pages} total, transcribing {start_page}-{end_page} "
          f"({len(page_range)} pages)")
    print(f"DPI:     {args.dpi}")
    print(f"Output:  {output_path}")

    if args.dry_run:
        print("\nDry run — nothing transcribed.")
        return 0

    endpoint = llm.configure(args.api_base, args.model, args.api_key)
    model = llm.detect_model(endpoint)
    if not model:
        print(f"Error: no model available at {endpoint.base}. Start your model "
              f"server, or point at one with --api-base.\n"
              f"Transcription needs a vision-capable model, so there is no "
              f"text-only fallback for this command.", file=sys.stderr)
        return 1
    print(f"Model:   {model}")
    print(f"Workers: {args.workers}\n")

    # --- Phase 1: render pages ---
    print("Rendering pages...")
    rendered = {}
    for page_num in page_range:
        tmp = render_page(input_path, page_num - 1, dpi=args.dpi)
        if tmp:
            rendered[page_num] = tmp
    print(f"  Rendered {len(rendered)} pages")

    # --- Phase 2: transcribe in parallel ---
    print("Transcribing...")
    transcriptions = {}
    failed = []

    def _worker(page_num):
        return page_num, transcribe_page(endpoint, rendered[page_num], page_num)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_worker, pn) for pn in rendered]
        for future in as_completed(futures):
            page_num, text = future.result()
            with _print_lock:
                if text == "[BLANK]":
                    print(f"  Page {page_num:>4d}/{end_page} — blank")
                elif text.startswith("[transcription error"):
                    print(f"  Page {page_num:>4d}/{end_page} — FAILED")
                    failed.append(page_num)
                else:
                    print(f"  Page {page_num:>4d}/{end_page} — "
                          f"{len(text.split())} words")
            transcriptions[page_num] = text
            try:
                rendered[page_num].unlink()
                rendered[page_num].parent.rmdir()
            except Exception:
                pass

    # --- Phase 3: assemble Markdown ---
    parts = []
    for page_num, text in sorted(transcriptions.items()):
        if text == "[BLANK]":
            continue
        if text.startswith("[transcription error"):
            parts.append(f"<!-- Page {page_num}: transcription failed -->")
            continue
        # PAGE markers so `pdftomd index` can map content back to page numbers
        parts.append(f"PAGE {page_num}\n{text}")

    blank_count = sum(1 for t in transcriptions.values() if t == "[BLANK]")
    header = (
        "---\n"
        f'source_file: "{input_path.name}"\n'
        "format: scanned-pdf\n"
        f'title: "{make_title(input_path)}"\n'
        f"pages: {total_pages}\n"
        f"pages_transcribed: {len(page_range) - blank_count}\n"
        f"pages_blank: {blank_count}\n"
        f"pages_failed: {len(failed)}\n"
        f'vlm_model: "{model}"\n'
        f'converted: "{datetime.now().isoformat()}"\n'
        "---\n\n"
        f"# {make_title(input_path)}\n\n"
    )
    full_text = "\n\n---\n\n".join(parts)
    output_path.write_text(header + full_text, encoding="utf-8")

    print(f"\nDone. {len(full_text.split())} words from "
          f"{len(page_range) - blank_count} pages.")
    if failed:
        print(f"Failed pages: {failed}")
    print(f"Written to {output_path}")
    return 1 if failed else 0


def main(argv=None):
    return run(argv)


if __name__ == "__main__":
    sys.exit(main())
