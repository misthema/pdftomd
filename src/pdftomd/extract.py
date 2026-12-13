"""Extract the substance of a converted Markdown document with a language model.

The converter gives you the document's words in order. This command gives you
its content: the claims, definitions, numbers, formulas, conditions and
caveats, with the padding removed.

The text is split into chunks that fit the model's context window — by page
when a page map exists, by line count otherwise — and each chunk is sent
through the extraction prompt. Results are concatenated in order, and progress
is saved after every chunk so an interrupted run can be resumed.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from threading import Lock

import requests

from pdftomd import llm, resources

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_CHUNK_PAGES = 15         # pages per chunk when a page map exists
DEFAULT_CHUNK_LINES = 2000       # lines per chunk otherwise
DEFAULT_MAX_TOKENS = 16384       # max output tokens per chunk
DEFAULT_TEMPERATURE = 0.1
TOKEN_CHARS_RATIO = 3.5          # rough characters per token
CONTEXT_WINDOW = 32768           # model context window
CONTEXT_SAFETY_MARGIN = 0.15     # reserve this much for overhead

_ctx_window = [CONTEXT_WINDOW]

SYSTEM_PROMPT = (
    "You are a technical extraction engine. Extract all substantive content "
    "from the section you are given, following the extraction instructions "
    "precisely. Produce structured Markdown, and output nothing else."
)


# ---------------------------------------------------------------------------
# Page map parsing
# ---------------------------------------------------------------------------

def load_page_map(md_path, index_dir=None):
    """Load a .pages file for a document. Returns a list of dicts, or None."""
    search_dir = Path(index_dir) if index_dir else md_path.parent
    index_path = search_dir / f"{md_path.stem}.pages"
    if not index_path.exists():
        return None

    entries = []
    with open(index_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 6:
                continue
            entries.append({
                "page": parts[0],
                "start_line": int(parts[1]),
                "end_line": int(parts[2]),
                "byte_offset": int(parts[3]),
                "byte_length": int(parts[4]),
                "preview": parts[5],
            })
    return entries or None


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def estimate_tokens(text):
    """Rough token estimate for natural-language text."""
    return max(1, len(text) // TOKEN_CHARS_RATIO)


def available_input_tokens():
    """How many tokens remain for input after prompt and output allowance."""
    overhead = 2000  # system prompt, extraction prompt, formatting
    return int(_ctx_window[0] * (1 - CONTEXT_SAFETY_MARGIN)) - DEFAULT_MAX_TOKENS - overhead


def chunks_from_page_map(doc_lines, page_entries, chunk_pages):
    """Split on page boundaries, then subdivide any chunk that is too large."""
    chunks = []
    i = 0
    total_lines = len(doc_lines)
    budget = available_input_tokens()

    while i < len(page_entries):
        group_start = i
        group_end = min(i + chunk_pages, len(page_entries))
        start_line = max(1, page_entries[group_start]["start_line"])
        end_line = min(total_lines, page_entries[group_end - 1]["end_line"])

        chunk_text = "\n".join(doc_lines[start_line - 1:end_line])
        est_tokens = estimate_tokens(chunk_text)

        # Too big: halve the page range and retry
        if est_tokens > budget and (group_end - group_start) > 1:
            mid = (group_start + group_end) // 2
            chunks.extend(chunks_from_page_map(
                doc_lines, page_entries[group_start:mid], mid - group_start))
            chunks.extend(chunks_from_page_map(
                doc_lines, page_entries[mid:group_end], group_end - mid))
            i += chunk_pages
            continue

        # A single page that still does not fit: fall back to lines
        if est_tokens > budget:
            sub_lines = doc_lines[start_line - 1:end_line]
            line_chunks = chunks_from_lines(sub_lines, 2000)
            for lc in line_chunks:
                lc["label"] = (
                    f"Pages {page_entries[group_start]['page']}"
                    f"–{page_entries[group_end - 1]['page']} ({lc['label']})"
                )
                lc["start_line"] = start_line - 1 + lc["start_line"]
                lc["end_line"] = start_line - 1 + lc["end_line"]
            chunks.extend(line_chunks)
            i += chunk_pages
            continue

        label = (f"Pages {page_entries[group_start]['page']}"
                 f"–{page_entries[group_end - 1]['page']}")
        if page_entries[group_start].get("preview"):
            label += f" ({page_entries[group_start]['preview'][:60]})"

        chunks.append({
            "label": label,
            "text": chunk_text,
            "start_line": start_line,
            "end_line": end_line,
            "est_tokens": est_tokens,
        })
        i += chunk_pages

    return chunks


def chunks_from_lines(doc_lines, chunk_lines):
    """Split into fixed-size line chunks, shrinking any that will not fit."""
    chunks = []
    total = len(doc_lines)
    i = 0
    budget = available_input_tokens()

    while i < total:
        end = min(i + chunk_lines, total)
        chunk_text = "\n".join(doc_lines[i:end])
        while estimate_tokens(chunk_text) > budget and end - i > 100:
            end = i + (end - i) // 2
            chunk_text = "\n".join(doc_lines[i:end])

        chunks.append({
            "label": f"Lines {i + 1}–{end}",
            "text": chunk_text,
            "start_line": i + 1,
            "end_line": end,
            "est_tokens": estimate_tokens(chunk_text),
        })
        i = end

    return chunks


def strip_image_descriptions(text):
    """Remove image blocks and their descriptions before chunking, saving tokens."""
    result = []
    in_image_block = False
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("!["):
            in_image_block = True
            continue
        if stripped.startswith("> **Image Description:"):
            in_image_block = True
            continue
        if in_image_block:
            if stripped == "":
                in_image_block = False
                continue
            if stripped.startswith(">") or stripped.startswith("*"):
                continue
            in_image_block = False
        result.append(line)
    return "\n".join(result)


# ---------------------------------------------------------------------------
# Model calls
# ---------------------------------------------------------------------------

def extract_chunk(endpoint, chunk_text, chunk_label, extraction_prompt,
                  max_tokens, temperature, max_retries=3):
    """Send one chunk to the model with retries. Returns (text, prompt_tok, completion_tok)."""
    model = llm.detect_model(endpoint)
    if not model:
        raise llm.LLMError(f"no model available at {endpoint.base}")

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": (
                f"{extraction_prompt}\n\n---\n"
                f"## Section: {chunk_label}\n---\n\n{chunk_text}"
            )},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    last_error = None
    for attempt in range(max_retries):
        try:
            resp = requests.post(endpoint.chat_url, json=payload,
                                 headers=endpoint.headers, timeout=86400)
            if resp.status_code == 400:
                raise RuntimeError(f"400 Bad Request: {resp.text[:500]}")
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"].strip()
            usage = data.get("usage", {})
            return (content,
                    usage.get("prompt_tokens", 0),
                    usage.get("completion_tokens", 0))
        except (requests.exceptions.ConnectionError,
                requests.exceptions.ReadTimeout) as exc:
            last_error = exc
            if attempt < max_retries - 1:
                wait = 30 * (attempt + 1)
                print(f"    Retry {attempt + 1}/{max_retries} in {wait}s ({exc})")
                time.sleep(wait)

    raise last_error


# ---------------------------------------------------------------------------
# Resume support
# ---------------------------------------------------------------------------

def load_progress(progress_path):
    if not progress_path.exists():
        return {}
    try:
        with open(progress_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_progress(progress_path, progress):
    with open(progress_path, "w", encoding="utf-8") as f:
        json.dump(progress, f, indent=2)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(
        prog="pdftomd extract",
        description="Pull the substantive content out of a converted Markdown "
                    "file using a language model.",
    )
    p.add_argument("document", help="Converted .md file")
    p.add_argument("-o", "--output-dir",
                   help="Where to write the extraction (default: beside the input)")
    p.add_argument("--prompt", help="Custom extraction prompt file "
                                    "(default: the general prompt built in)")
    p.add_argument("--chunk-pages", type=int, default=DEFAULT_CHUNK_PAGES,
                   help=f"Pages per chunk when a page map exists "
                        f"(default: {DEFAULT_CHUNK_PAGES})")
    p.add_argument("--chunk-lines", type=int, default=DEFAULT_CHUNK_LINES,
                   help=f"Lines per chunk otherwise (default: {DEFAULT_CHUNK_LINES})")
    p.add_argument("--context-window", type=int, default=CONTEXT_WINDOW,
                   help=f"Model context window (default: {CONTEXT_WINDOW})")
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
                   help=f"Max output tokens per chunk (default: {DEFAULT_MAX_TOKENS})")
    p.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE,
                   help=f"Sampling temperature (default: {DEFAULT_TEMPERATURE})")
    p.add_argument("--workers", type=int, default=1,
                   help="Parallel chunk requests (default: 1; raise it if the "
                        "GPU has room)")
    p.add_argument("--resume", action="store_true",
                   help="Continue an interrupted run, skipping finished chunks")
    p.add_argument("--strip-images", action="store_true",
                   help="Drop image blocks and descriptions before chunking")
    p.add_argument("--dry-run", action="store_true",
                   help="Show the chunk plan without calling the model")
    p.add_argument("--api-base", help="Model server base URL "
                                      "(default: $PDFTOMD_API_BASE or "
                                      "http://127.0.0.1:1234)")
    p.add_argument("--api-key", help="API key, if the server wants one")
    p.add_argument("--model", help="Model name (default: ask the server)")
    return p


def run(argv=None):
    args = build_parser().parse_args(argv)

    doc_path = Path(args.document).expanduser().resolve()
    if not doc_path.exists():
        print(f"Error: file not found: {doc_path}", file=sys.stderr)
        return 1
    if doc_path.suffix != ".md":
        print(f"Error: expected a .md file, got '{doc_path.suffix}'",
              file=sys.stderr)
        return 1

    if args.prompt:
        try:
            extraction_prompt = resources.read(args.prompt)
        except (OSError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    else:
        extraction_prompt = resources.extract()

    print(f"Reading: {doc_path.name}")
    doc_text = doc_path.read_text(encoding="utf-8")

    if args.strip_images:
        before = len(doc_text)
        doc_text = strip_image_descriptions(doc_text)
        print(f"  Stripped image blocks: {before:,} -> {len(doc_text):,} chars "
              f"({100 - len(doc_text) / before * 100:.1f}% smaller)")

    doc_lines = doc_text.split("\n")
    print(f"  {len(doc_lines):,} lines, {len(doc_text):,} characters")

    _ctx_window[0] = args.context_window

    page_entries = load_page_map(doc_path)
    if page_entries:
        print(f"  Page map found: {len(page_entries)} pages")
        chunks = chunks_from_page_map(doc_lines, page_entries, args.chunk_pages)
    else:
        print(f"  No page map — chunking by lines ({args.chunk_lines})")
        chunks = chunks_from_lines(doc_lines, args.chunk_lines)
    print(f"  Split into {len(chunks)} chunk{'s' if len(chunks) != 1 else ''}")

    if args.dry_run:
        print("\n=== Chunk plan ===")
        total_est = 0
        for i, chunk in enumerate(chunks):
            print(f"  [{i + 1}/{len(chunks)}] {chunk['label']}  "
                  f"~{chunk['est_tokens']:,.0f} tokens  "
                  f"lines {chunk['start_line']}–{chunk['end_line']}")
            total_est += chunk["est_tokens"]
        print(f"\n  Total input: ~{total_est:,.0f} tokens across {len(chunks)} chunks")
        print(f"  Budget per chunk: ~{available_input_tokens():,.0f} tokens")
        return 0

    out_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir \
        else doc_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / f"{doc_path.stem}-extraction.md"
    progress_path = out_dir / f"{doc_path.stem}-extraction.progress.json"

    endpoint = llm.configure(args.api_base, args.model, args.api_key)
    print(f"\nConnecting to {endpoint.base} ...")
    model_name = llm.detect_model(endpoint)
    if not model_name:
        print(f"Error: no model available at {endpoint.base}. Start your model "
              f"server, or point at one with --api-base.", file=sys.stderr)
        return 1
    print(f"  Model: {model_name}")

    progress = load_progress(progress_path) if args.resume else {}
    if args.resume:
        done = sum(1 for v in progress.values() if v.get("status") == "done")
        print(f"  Resuming: {done}/{len(chunks)} chunks already done")

    chunk_results = [None] * len(chunks)
    for i in range(len(chunks)):
        if progress.get(str(i), {}).get("status") == "done":
            chunk_results[i] = progress[str(i)]["content"]

    todo = [i for i in range(len(chunks)) if chunk_results[i] is None]
    if todo:
        plural = "s" if args.workers != 1 else ""
        print(f"\nProcessing {len(todo)} chunk{plural} "
              f"({args.workers} worker{plural})...")
    else:
        print("\nAll chunks already complete.")

    total_prompt_tokens = 0
    total_completion_tokens = 0
    start_time = time.time()
    progress_lock = Lock()
    lost_connection = [False]

    def process_one(i):
        chunk = chunks[i]
        began = time.time()
        content, ptokens, ctokens = extract_chunk(
            endpoint, chunk["text"], chunk["label"], extraction_prompt,
            args.max_tokens, args.temperature)
        return i, content, ptokens, ctokens, time.time() - began

    def record(idx, content, ptokens, ctokens, elapsed=None):
        nonlocal total_prompt_tokens, total_completion_tokens
        chunk_results[idx] = content
        total_prompt_tokens += ptokens
        total_completion_tokens += ctokens
        entry = {
            "status": "done",
            "label": chunks[idx]["label"],
            "prompt_tokens": ptokens,
            "completion_tokens": ctokens,
            "content": content,
        }
        if elapsed is not None:
            entry["elapsed_s"] = round(elapsed, 1)
        progress[str(idx)] = entry
        save_progress(progress_path, progress)

    if args.workers <= 1:
        for i in todo:
            chunk = chunks[i]
            print(f"\n[{i + 1}/{len(chunks)}] {chunk['label']} "
                  f"(~{chunk['est_tokens']:,.0f} input tokens)")
            try:
                idx, content, ptokens, ctokens, elapsed = process_one(i)
            except requests.exceptions.ConnectionError:
                print(f"\n  ERROR: lost connection to {endpoint.base}")
                print("  Progress saved. Re-run with --resume to continue.")
                return 1
            except Exception as exc:
                print(f"\n  ERROR: {exc}")
                progress[str(i)] = {"status": "error",
                                    "label": chunk["label"], "error": str(exc)}
                save_progress(progress_path, progress)
                print("  Progress saved. Re-run with --resume to continue.")
                return 1
            record(idx, content, ptokens, ctokens, elapsed)
            print(f"  Done in {elapsed:.1f}s — {ptokens:,} prompt + "
                  f"{ctokens:,} completion tokens")
    else:
        done_count = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(process_one, i): i for i in todo}
            for future in as_completed(futures):
                i = futures[future]
                try:
                    idx, content, ptokens, ctokens, elapsed = future.result()
                except requests.exceptions.ConnectionError:
                    print(f"\n  ERROR: lost connection to {endpoint.base}")
                    for f in futures:
                        f.cancel()
                    lost_connection[0] = True
                    break
                except Exception as exc:
                    print(f"\n  ERROR on chunk {i + 1}: {exc}")
                    with progress_lock:
                        progress[str(i)] = {"status": "error",
                                            "label": chunks[i]["label"],
                                            "error": str(exc)}
                        save_progress(progress_path, progress)
                    continue
                done_count += 1
                with progress_lock:
                    record(idx, content, ptokens, ctokens, elapsed)
                print(f"  [{done_count}/{len(todo)}] {chunks[idx]['label']} — "
                      f"{elapsed:.1f}s, {ptokens:,}+{ctokens:,} tokens")

        if lost_connection[0]:
            print("  Progress saved. Re-run with --resume to continue.")
            return 1

    total_elapsed = time.time() - start_time
    header = [
        f"# Extraction: {doc_path.name}",
        f"# Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"# Source: {doc_path}",
        f"# Model: {model_name}",
        f"# Chunks: {len(chunks)}",
        f"# Prompt tokens: {total_prompt_tokens:,}",
        f"# Completion tokens: {total_completion_tokens:,}",
        f"# Time: {total_elapsed:.0f}s",
        "",
    ]
    body = []
    for i, result in enumerate(chunk_results):
        if result is None:
            continue
        body.append(f"\n{'=' * 70}\n")
        body.append(f"## SECTION: {chunks[i]['label']}\n")
        body.append(result)
        body.append("")

    final_output = "\n".join(header + body)
    output_path.write_text(final_output, encoding="utf-8")
    if progress_path.exists():
        progress_path.unlink()

    source_size = len(doc_text)
    ratio = len(final_output) / source_size * 100 if source_size else 0
    print(f"\n{'=' * 50}")
    print("Extraction complete.")
    print(f"  Source:     {source_size:>10,} chars ({len(doc_lines):,} lines)")
    print(f"  Extraction: {len(final_output):>10,} chars ({ratio:.1f}% of source)")
    print(f"  Time:       {total_elapsed:.0f}s")
    print(f"  Tokens:     {total_prompt_tokens:,} prompt + "
          f"{total_completion_tokens:,} completion")
    print(f"  Output:     {output_path}")
    return 0


def main(argv=None):
    return run(argv)


if __name__ == "__main__":
    sys.exit(main())
