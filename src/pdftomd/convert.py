"""Convert PDF, EPUB and MOBI documents into Markdown.

Text is extracted with PyMuPDF (PDF) or EbookLib and html2text (EPUB, and MOBI
after Calibre converts it). Images are pulled out into an assets folder beside
the Markdown file and, if a model server is reachable, described in place so
the figure still means something to a reader — or to a search engine.

Without a model server the conversion still works: pass ``--no-llm`` or simply
leave the server off, and images are extracted but not described.
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from pdftomd import llm, resources

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MIN_IMAGE_DIM = 50          # skip images smaller than this (pixels, either side)
MIN_IMAGE_BYTES = 1024      # skip near-empty images (see ImageLimits below)
MAX_ASPECT_RATIO = 4        # skip images where one side is >4x the other (dividers)
PAGE_SCAN_MIN_DIM = 1200    # both sides above this = a scanned page, transcribe it
DEFAULT_WORKERS = 4         # parallel model requests

_print_lock = threading.Lock()

CONVERTERS = {}  # filled after the converter functions are defined


@dataclass
class ImageLimits:
    """What counts as an image worth spending a model call on."""

    min_dim: int = MIN_IMAGE_DIM
    min_bytes: int = MIN_IMAGE_BYTES
    max_aspect: float = MAX_ASPECT_RATIO


# Replaced by run() when the command line overrides a limit.
LIMITS = ImageLimits()


def _fitz():
    """Import PyMuPDF under whichever name this version ships (pymupdf >= 1.24)."""
    try:
        import pymupdf as fitz
    except ImportError:  # older PyMuPDF only knows the legacy name
        import fitz
    return fitz


# ---------------------------------------------------------------------------
# Image description
# ---------------------------------------------------------------------------

def describe_image(endpoint, image_path, prompt, context=""):
    """Ask the model to describe one image. Returns text, never raises."""
    try:
        return llm.describe_image(endpoint, image_path, prompt,
                                  context=context, max_tokens=300, timeout=90)
    except llm.LLMError as exc:
        return f"[description unavailable: {exc}]"


def describe_images_batch(endpoint, prompt, tasks, max_workers=DEFAULT_WORKERS):
    """Describe many images in parallel.

    Args:
        endpoint: llm.Endpoint to send requests to
        prompt: the description prompt
        tasks: list of (image_path, context_string) tuples

    Returns:
        dict mapping image_path (Path) -> description (str)
    """
    results = {}
    total = len(tasks)
    if total == 0:
        return results

    count = [0]

    def _worker(path, context):
        desc = describe_image(endpoint, path, prompt, context)
        with _print_lock:
            count[0] += 1
            print(f"\r    Describing images: {count[0]}/{total}",
                  end="", flush=True)
        return path, desc

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_worker, path, ctx) for path, ctx in tasks]
        for future in as_completed(futures):
            path, desc = future.result()
            results[path] = desc

    print()
    return results


def transcribe_page_image(endpoint, image_path, prompt, context=""):
    """Ask the model to transcribe one scanned page image."""
    try:
        return llm.describe_image(endpoint, image_path, prompt,
                                  context=context, max_tokens=8192, timeout=120)
    except llm.LLMError as exc:
        return f"[transcription unavailable: {exc}]"


def transcribe_pages_batch(endpoint, prompt, tasks, max_workers=DEFAULT_WORKERS):
    """Transcribe many page images in parallel. Returns {path: text}."""
    results = {}
    total = len(tasks)
    if total == 0:
        return results

    count = [0]

    def _worker(path, context):
        text = transcribe_page_image(endpoint, path, prompt, context)
        with _print_lock:
            count[0] += 1
            print(f"\r    Transcribing pages: {count[0]}/{total}",
                  end="", flush=True)
        return path, text

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_worker, path, ctx) for path, ctx in tasks]
        for future in as_completed(futures):
            path, text = future.result()
            results[path] = text

    print()
    return results


# ---------------------------------------------------------------------------
# Image utilities
# ---------------------------------------------------------------------------

def image_is_worth_processing(image_path, limits=None):
    """Return False for tiny, near-empty or wildly elongated images.

    Judged on dimensions and aspect ratio first, because a clean line drawing
    of a technical diagram can compress to under 2 KB while still being the
    point of the page. The byte floor exists only to drop near-empty images.
    """
    limits = limits or LIMITS
    if image_path.stat().st_size < limits.min_bytes:
        return False
    try:
        from PIL import Image as PILImage
        with PILImage.open(image_path) as img:
            w, h = img.size
            if w < limits.min_dim or h < limits.min_dim:
                return False
            if max(w, h) / min(w, h) > limits.max_aspect:
                return False
            return True
    except Exception:
        return True


def _save_via_pillow(pix, dest_path):
    """Save a Pixmap using Pillow as a fallback.

    Works for any format where we can extract raw pixel samples.
    Handles grayscale (n=1), grayscale+alpha (n=2), RGB (n=3), RGBA (n=4).
    """
    from PIL import Image as PILImage

    mode_map = {1: "L", 2: "LA", 3: "RGB", 4: "RGBA", 5: "RGBX"}
    mode = mode_map.get(pix.n, "RGB")
    img = PILImage.frombytes(mode, (pix.width, pix.height), pix.samples)
    if mode != "RGB":
        img = img.convert("RGB")
    img.save(str(dest_path))


def save_pixmap(pix, dest_path):
    """Save a PyMuPDF Pixmap as PNG, handling all colorspace/alpha combos.

    PDFs carry images in formats PyMuPDF's .save() cannot always write as PNG:
      - DeviceGray / ICCBased Gray          (n=1, no alpha) → convert to RGB
      - Separation(DeviceCMYK, Black)       (n=1, no alpha) → convert to RGB
      - Stencil/alpha masks                 (n=1, alpha, no cs) → Pillow
      - DeviceRGB / CalRGB / ICCBased RGB   (n=3, no alpha) → save directly
      - DeviceCMYK                          (n=4, no alpha) → convert to RGB
      - Any format with an alpha channel    → strip alpha first
    """
    fitz = _fitz()
    try:
        # Case 1: alpha mask / stencil (colorspace is None, has alpha).
        # These are transparency masks where the alpha channel is the image data.
        if pix.alpha and pix.colorspace is None:
            _save_via_pillow(pix, dest_path)
            return

        # Case 2: strip alpha channel if present (e.g. RGBA → RGB)
        if pix.alpha:
            pix = fitz.Pixmap(pix, 0)

        # Case 3: standard RGB (DeviceRGB, CalRGB, ICCBased RGB) → save directly
        if pix.colorspace is not None and pix.colorspace.n == 3:
            pix.save(str(dest_path))
            return

        # Case 4: anything else (Gray, Separation, CMYK) → convert to RGB
        if pix.colorspace is not None:
            fitz.Pixmap(fitz.csRGB, pix).save(str(dest_path))
            return

        # Case 5: no colorspace, no alpha — should not normally happen
        _save_via_pillow(pix, dest_path)

    except Exception as exc:
        try:
            _save_via_pillow(pix, dest_path)
        except Exception as exc2:
            print(f"\n  [WARN] Could not save image ({pix.width}x{pix.height} "
                  f"n={pix.n} alpha={pix.alpha}): {exc}; {exc2}")


def build_image_block(img_filename, assets_rel, description=None):
    """Build the Markdown block for one image."""
    block = f"\n\n![Image: {img_filename}]({assets_rel}/{img_filename})\n"
    if description:
        block += f"\n> **Image Description:** {description}\n"
    return block + "\n"


def clean_pdf_text(raw):
    """Turn raw PDF text extraction into reasonable Markdown."""
    result = []
    prev_blank = True

    for line in raw.split("\n"):
        stripped = line.strip()
        if not stripped:
            if not prev_blank:
                result.append("")
                prev_blank = True
            continue

        is_header = (
            len(stripped) < 80
            and (stripped.upper() == stripped or stripped.istitle())
            and not stripped.startswith(("-", "*", ">", "\u2022", "\u00b7"))
            and not stripped[0].isdigit()
        )
        result.append(f"## {stripped}" if (is_header and prev_blank) else stripped)
        prev_blank = False

    return "\n".join(result)


def make_title(path):
    """Derive a human-readable title from a filename."""
    return path.stem.replace("-", " ").replace("_", " ").title()


def safe_stem(path):
    """A filename stem safe to use in generated paths and Markdown links.

    Documents are often called "annual report (final).pdf". A raw space or
    bracket inside a Markdown link destination breaks strict parsers, and
    quoted paths annoy every shell, so generated asset and image names use
    underscores instead. The Markdown file itself keeps the name you gave it.
    """
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", path.stem).strip("_")
    return stem or "document"


def relative_assets(output_path, assets_dir):
    """Path from the Markdown file to the assets folder, for use in links."""
    try:
        rel = os.path.relpath(assets_dir, output_path.parent)
    except ValueError:  # different drives on Windows
        rel = str(assets_dir)
    return Path(rel).as_posix()


def frontmatter(input_path, fmt, title, extra=None):
    """Build the YAML frontmatter block."""
    lines = [
        "---",
        f'source_file: "{input_path.name}"',
        f"format: {fmt}",
        f'title: "{title}"',
    ]
    for key, value in (extra or {}).items():
        lines.append(f"{key}: {value}")
    lines.append(f'converted: "{datetime.now().isoformat()}"')
    lines.append("---")
    return "\n".join(lines) + "\n\n"


# ---------------------------------------------------------------------------
# PDF converter
# ---------------------------------------------------------------------------

def convert_pdf(input_path, output_path, assets_dir, endpoint=None,
                workers=DEFAULT_WORKERS):
    """Convert a PDF. endpoint=None disables image descriptions."""
    fitz = _fitz()
    use_llm = endpoint is not None
    assets_rel = relative_assets(output_path, assets_dir)

    doc = fitz.open(input_path)
    total_pages = len(doc)
    print(f"  PDF: {total_pages} pages")

    # --- Phase 1: extract all text and save all images ---
    page_texts = []
    image_tasks = []       # (img_path, context, page_idx, img_idx, img_filename)
    page_scan_tasks = []   # (img_path, context, page_idx, img_filename)
    images_skipped = 0
    pages_scanned = 0

    for page_idx in range(total_pages):
        page = doc[page_idx]
        md = clean_pdf_text(page.get_text("text") or "")
        page_texts.append(md)

        for img_idx, img_info in enumerate(page.get_images(full=True)):
            try:
                pix = fitz.Pixmap(doc, img_info[0])
            except Exception:
                continue

            img_filename = f"{safe_stem(input_path)}_p{page_idx + 1}_img{img_idx + 1}.png"
            img_path = assets_dir / img_filename
            save_pixmap(pix, img_path)

            if not image_is_worth_processing(img_path):
                img_path.unlink(missing_ok=True)
                images_skipped += 1
                continue

            context = md[:400] if md else ""
            # Both dimensions large means a scanned page, not a figure.
            if pix.width > PAGE_SCAN_MIN_DIM and pix.height > PAGE_SCAN_MIN_DIM:
                page_scan_tasks.append((img_path, context, page_idx, img_filename))
                pages_scanned += 1
            else:
                image_tasks.append((img_path, context, page_idx, img_idx, img_filename))

    doc.close()

    print(f"  Extracted {len(image_tasks)} images, {pages_scanned} page scans, "
          f"({images_skipped} skipped as too small)")

    # --- Phase 2: describe figures and transcribe scanned pages ---
    descriptions = {}
    transcriptions = {}
    if use_llm and image_tasks:
        descriptions = describe_images_batch(
            endpoint, resources.describe(),
            [(p, c) for p, c, _, _, _ in image_tasks],
            max_workers=workers,
        )
    if use_llm and page_scan_tasks:
        transcriptions = transcribe_pages_batch(
            endpoint, resources.transcribe(),
            [(p, c) for p, c, _, _ in page_scan_tasks],
            max_workers=workers,
        )

    # --- Phase 3: assemble the Markdown ---
    page_extras = {i: [] for i in range(total_pages)}
    for img_path, ctx, page_idx, img_idx, img_filename in image_tasks:
        page_extras[page_idx].append(
            build_image_block(img_filename, assets_rel, descriptions.get(img_path))
        )
    for page_idx in range(total_pages):
        if page_extras[page_idx]:
            page_texts[page_idx] += "".join(page_extras[page_idx])

    # A transcribed page replaces the (empty) extracted text
    for img_path, ctx, page_idx, img_filename in page_scan_tasks:
        text = transcriptions.get(img_path, "")
        if text and text != "[BLANK]":
            page_texts[page_idx] = (
                page_texts[page_idx] + "\n\n" + text
                if page_texts[page_idx].strip() else text
            )
        img_path.unlink(missing_ok=True)  # now redundant on disk

    # PAGE markers let index.py map content back to real page numbers
    for page_idx in range(total_pages):
        if page_texts[page_idx].strip():
            page_texts[page_idx] = f"PAGE {page_idx + 1}\n" + page_texts[page_idx]

    images_described = len(descriptions)
    pages_transcribed = len(
        [t for t in transcriptions.values() if t and t != "[BLANK]"]
    )

    header = frontmatter(input_path, "pdf", make_title(input_path), {
        "pages": total_pages,
        "images_described": images_described,
        "images_skipped": images_skipped,
        "pages_transcribed": pages_transcribed,
    })

    output_path.write_text(
        header + f"# {make_title(input_path)}\n\n" + "\n\n---\n\n".join(page_texts),
        encoding="utf-8",
    )
    print(f"  Images: {images_described} described, {pages_transcribed} pages "
          f"transcribed, {images_skipped} skipped")


# ---------------------------------------------------------------------------
# EPUB converter
# ---------------------------------------------------------------------------

def convert_epub(input_path, output_path, assets_dir, endpoint=None,
                 workers=DEFAULT_WORKERS):
    """Convert an EPUB. endpoint=None disables image descriptions."""
    try:
        import ebooklib
        from ebooklib import epub
        import html2text
    except ImportError as exc:
        raise RuntimeError(
            "EPUB support needs two extra packages: "
            "pip install 'pdftomd[epub]'"
        ) from exc

    use_llm = endpoint is not None
    assets_rel = relative_assets(output_path, assets_dir)

    book = epub.read_epub(str(input_path), options={"ignore_ncx": True})

    # --- Phase 1: extract and save all images ---
    epub_images = {}
    for item in book.get_items_of_type(ebooklib.ITEM_IMAGE):
        name = item.get_name()
        filename = f"{safe_stem(input_path)}_{Path(name).name}"
        img_path = assets_dir / filename
        img_path.write_bytes(item.get_content())
        epub_images[name] = (filename, img_path)

    print(f"  Extracted {len(epub_images)} images")

    # --- Phase 2: describe images in parallel ---
    descriptions = {}
    if use_llm and epub_images:
        tasks = [(p, "") for _, p in epub_images.values() if image_is_worth_processing(p)]
        print(f"  Describing {len(tasks)} images "
              f"({len(epub_images) - len(tasks)} too small)")
        raw_descs = describe_images_batch(endpoint, resources.describe(), tasks,
                                          max_workers=workers)
        for name, (filename, img_path) in epub_images.items():
            if img_path in raw_descs:
                descriptions[name] = raw_descs[img_path]

    # --- Phase 3: HTML → Markdown ---
    converter = html2text.HTML2Text()
    converter.ignore_links = False
    converter.ignore_images = False
    converter.ignore_emphasis = False
    converter.body_width = 0

    chapters = []
    seen_ids = set()
    for item_id, linear in book.spine:
        item = book.get_item_with_id(item_id)
        if item is None or item.get_type() != ebooklib.ITEM_DOCUMENT:
            continue
        if item_id in seen_ids:
            continue
        seen_ids.add(item_id)
        md = converter.handle(item.get_content().decode("utf-8", errors="replace")).strip()
        if md:
            chapters.append(md)

    full_text = "\n\n---\n\n".join(chapters)

    # --- Replace image references with descriptions ---
    def replace_image_ref(match):
        alt, src = match.group(1), match.group(2)
        src_basename = Path(src).name
        for epub_name, (filename, img_path) in epub_images.items():
            if src_basename in epub_name or src_basename == Path(epub_name).name:
                desc = descriptions.get(epub_name)
                if desc:
                    return build_image_block(filename, assets_rel, desc).strip()
                return f"![{alt}]({assets_rel}/{filename})"
        return match.group(0)

    full_text = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", replace_image_ref, full_text)

    header = frontmatter(input_path, "epub", make_title(input_path), {
        "images_total": len(epub_images),
        "images_described": len(descriptions),
    })
    output_path.write_text(
        header + f"# {make_title(input_path)}\n\n" + full_text, encoding="utf-8"
    )
    print(f"  Images: {len(descriptions)} described, "
          f"{len(epub_images) - len(descriptions)} skipped")


# ---------------------------------------------------------------------------
# MOBI converter
# ---------------------------------------------------------------------------

def convert_mobi(input_path, output_path, assets_dir, endpoint=None,
                 workers=DEFAULT_WORKERS):
    """Convert MOBI by letting Calibre turn it into EPUB first."""
    if subprocess.run(["which", "ebook-convert"], capture_output=True).returncode != 0:
        raise RuntimeError(
            "MOBI conversion needs Calibre's ebook-convert on your PATH. "
            "Install it from https://calibre-ebook.com/, or convert the file "
            "to EPUB yourself and run pdftomd on that."
        )

    print("  Converting MOBI -> EPUB via calibre...")
    with tempfile.TemporaryDirectory() as tmpdir:
        epub_path = Path(tmpdir) / f"{input_path.stem}.epub"
        result = subprocess.run(
            ["ebook-convert", str(input_path), str(epub_path)],
            capture_output=True, text=True, timeout=180,
        )
        if result.returncode != 0:
            print(f"  ebook-convert stderr: {result.stderr[:500]}", file=sys.stderr)
            raise RuntimeError(f"ebook-convert failed (exit {result.returncode})")
        if not epub_path.exists():
            raise RuntimeError("ebook-convert produced no output file")
        print("  MOBI -> EPUB done")
        convert_epub(epub_path, output_path, assets_dir, endpoint=endpoint,
                     workers=workers)

    # The EPUB pass wrote its temporary name into the frontmatter — correct it.
    text = output_path.read_text(encoding="utf-8")
    text = text.replace(f'source_file: "{epub_path.name}"',
                        f'source_file: "{input_path.name}"')
    text = text.replace(f'title: "{make_title(epub_path)}"',
                        f'title: "{make_title(input_path)}"')
    text = text.replace(f"# {make_title(epub_path)}", f"# {make_title(input_path)}")
    output_path.write_text(text, encoding="utf-8")


CONVERTERS.update({".pdf": convert_pdf, ".epub": convert_epub, ".mobi": convert_mobi})


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(
        prog="pdftomd convert",
        description="Convert a PDF, EPUB or MOBI file to Markdown.",
    )
    p.add_argument("input", help="Input file (.pdf, .epub or .mobi)")
    p.add_argument("-o", "--output-dir",
                   help="Where to write the .md file (default: beside the input)")
    p.add_argument("--assets-dir",
                   help="Where to write extracted images "
                        "(default: <output-dir>/<name>_assets)")
    p.add_argument("--no-llm", action="store_true",
                   help="Do not describe images — extract text and images only")
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                   help=f"Parallel model requests (default: {DEFAULT_WORKERS})")
    p.add_argument("--min-image-dim", type=int, default=MIN_IMAGE_DIM,
                   help=f"Skip images narrower or shorter than this in pixels "
                        f"(default: {MIN_IMAGE_DIM})")
    p.add_argument("--min-image-bytes", type=int, default=MIN_IMAGE_BYTES,
                   help=f"Skip images smaller than this on disk "
                        f"(default: {MIN_IMAGE_BYTES})")
    p.add_argument("--max-aspect", type=float, default=MAX_ASPECT_RATIO,
                   help=f"Skip images whose sides differ by more than this "
                        f"ratio, e.g. rules and borders "
                        f"(default: {MAX_ASPECT_RATIO})")
    p.add_argument("--api-base", help="Model server base URL "
                                      "(default: $PDFTOMD_API_BASE or "
                                      "http://127.0.0.1:1234)")
    p.add_argument("--api-key", help="API key, if the server wants one")
    p.add_argument("--model", help="Model name (default: ask the server)")
    return p


def run(argv=None):
    args = build_parser().parse_args(argv)

    global LIMITS
    LIMITS = ImageLimits(min_dim=args.min_image_dim,
                         min_bytes=args.min_image_bytes,
                         max_aspect=args.max_aspect)

    input_path = Path(args.input).expanduser().resolve()
    if not input_path.exists():
        print(f"Error: file not found: {input_path}", file=sys.stderr)
        return 1

    ext = input_path.suffix.lower()
    if ext not in CONVERTERS:
        print(f"Error: unsupported format '{ext or '(none)'}'. "
              f"Supported: {', '.join(sorted(CONVERTERS))}", file=sys.stderr)
        return 1

    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir \
        else input_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{input_path.stem}.md"

    assets_dir = Path(args.assets_dir).expanduser().resolve() if args.assets_dir \
        else output_dir / f"{safe_stem(input_path)}_assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    endpoint = None
    if not args.no_llm:
        endpoint = llm.configure(args.api_base, args.model, args.api_key)
        model = llm.detect_model(endpoint)
        if model:
            print(f"Model:  {model} at {endpoint.base}")
        else:
            print(f"Note: no model at {endpoint.base} — extracting without "
                  f"image descriptions.")
            endpoint = None

    print(f"Input:  {input_path.name}")
    print(f"Output: {output_path}")
    print(f"Images: {assets_dir}")

    try:
        CONVERTERS[ext](input_path, output_path, assets_dir,
                        endpoint=endpoint, workers=args.workers)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    size_kb = output_path.stat().st_size / 1024
    print(f"\nDone. {size_kb:.0f} KB written to {output_path}")
    return 0


def main(argv=None):
    return run(argv)


if __name__ == "__main__":
    sys.exit(main())
