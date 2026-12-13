"""Extraction: chunking, the prompt, resuming, and the output file."""

import json

import pytest

from pdftomd import extract, index


def build_map(md_path):
    index.build_index(md_path, md_path.with_suffix(".pages"))
    return extract.load_page_map(md_path)


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def test_line_chunking_splits_evenly():
    lines = [f"line {i}" for i in range(500)]
    chunks = extract.chunks_from_lines(lines, 100)
    assert len(chunks) == 5
    assert chunks[0]["start_line"] == 1
    assert chunks[0]["end_line"] == 100
    assert chunks[-1]["end_line"] == 500


def test_line_chunking_shrinks_an_oversized_half():
    # One enormous line forces the budget check to halve the range
    lines = ["x" * 400_000] + [f"line {i}" for i in range(300)]
    chunks = extract.chunks_from_lines(lines, 200)
    assert len(chunks) > 1
    assert all(c["text"] for c in chunks)


def test_page_chunking_labels_by_page(converted_md):
    entries = build_map(converted_md)
    lines = converted_md.read_text(encoding="utf-8").split("\n")
    chunks = extract.chunks_from_page_map(lines, entries, chunk_pages=15)
    assert len(chunks) == 1
    assert chunks[0]["label"].startswith("Pages 1–2")
    assert "The first page argues" in chunks[0]["text"]
    assert chunks[0]["est_tokens"] > 0


def test_page_chunking_splits_by_page_count(converted_md):
    entries = build_map(converted_md)
    lines = converted_md.read_text(encoding="utf-8").split("\n")
    chunks = extract.chunks_from_page_map(lines, entries, chunk_pages=1)
    assert len(chunks) == 2
    assert "Pages 1–1" in chunks[0]["label"]
    assert "Pages 2–2" in chunks[1]["label"]


def test_load_page_map_returns_none_without_file(converted_md):
    assert extract.load_page_map(converted_md) is None


def test_image_blocks_can_be_stripped():
    text = (
        "# Doc\n\nText before.\n\n"
        "![Image: a.png](assets/a.png)\n\n"
        "> **Image Description:** A chart.\n\n"
        "Text after.\n"
    )
    stripped = extract.strip_image_descriptions(text)
    assert "Image Description" not in stripped
    assert "![Image" not in stripped
    assert "Text before." in stripped and "Text after." in stripped


# ---------------------------------------------------------------------------
# Running it
# ---------------------------------------------------------------------------

def test_dry_run_calls_no_model(converted_md, fake_model, capsys):
    assert extract.run([str(converted_md), "--api-base", fake_model.url,
                        "--dry-run"]) == 0
    assert fake_model.chats() == []
    out = capsys.readouterr().out
    assert "Chunk plan" in out
    assert "Budget per chunk" in out


def test_extraction_writes_sections(converted_md, fake_model):
    fake_model.set_reply("## Extracted content\n\n- A claim.")
    assert extract.run([str(converted_md), "--api-base", fake_model.url,
                        "--workers", "1"]) == 0

    out = converted_md.with_name("book-extraction.md")
    assert out.exists()
    text = out.read_text(encoding="utf-8")
    assert "## SECTION:" in text
    assert "## Extracted content" in text
    assert "Model: fake-vlm" in text
    # progress file is removed after success
    assert not converted_md.with_name("book-extraction.progress.json").exists()


def test_prompt_is_sent_and_can_be_replaced(converted_md, fake_model, tmp_path):
    custom = tmp_path / "my-prompt.md"
    custom.write_text("EXTRACT ONLY NUMBERS.", encoding="utf-8")

    assert extract.run([str(converted_md), "--api-base", fake_model.url,
                        "--prompt", str(custom)]) == 0

    payload = fake_model.chats()[0]["payload"]
    user_text = payload["messages"][1]["content"]
    assert "EXTRACT ONLY NUMBERS." in user_text
    assert "Section:" in user_text


def test_built_in_prompt_is_subject_neutral(converted_md, fake_model):
    import re

    from pdftomd import resources
    prompt = resources.extract()
    for word in ("trading", "trader", "finance", "market", "investing"):
        assert not re.search(rf"\b{word}\b", prompt.lower()), \
            f"built-in prompt still says '{word}'"

    assert extract.run([str(converted_md), "--api-base", fake_model.url]) == 0
    assert fake_model.chats()


def test_resume_skips_completed_chunks(converted_md, fake_model):
    progress = converted_md.with_name("book-extraction.progress.json")
    progress.write_text(json.dumps({
        "0": {"status": "done", "label": "Pages 1–2",
              "content": "ALREADY DONE TEXT"}
    }), encoding="utf-8")

    assert extract.run([str(converted_md), "--api-base", fake_model.url,
                        "--resume"]) == 0

    out = converted_md.with_name("book-extraction.md").read_text(encoding="utf-8")
    assert "ALREADY DONE TEXT" in out
    assert fake_model.chats() == [], "nothing should be re-sent"


def test_workers_run_in_parallel(converted_md, fake_model):
    entries = build_map(converted_md)
    assert entries
    assert extract.run([str(converted_md), "--api-base", fake_model.url,
                        "--workers", "2", "--chunk-pages", "1"]) == 0
    assert len(fake_model.chats()) == 2


def test_chunk_count_reported(converted_md, fake_model, capsys):
    assert extract.run([str(converted_md), "--api-base", fake_model.url]) == 0
    out = capsys.readouterr().out
    assert "Extraction complete" in out
    assert "Output:" in out


def test_no_model_is_a_clear_error(converted_md, dead_endpoint, capsys):
    assert extract.run([str(converted_md), "--api-base", dead_endpoint]) == 1
    err = capsys.readouterr().err
    assert "no model available" in err.lower()


def test_wrong_file_type_is_reported(converted_md, fake_model, tmp_path, capsys):
    other = tmp_path / "notes.txt"
    other.write_text("x")
    assert extract.run([str(other)]) == 1
    assert "expected a .md file" in capsys.readouterr().err.lower()


def test_output_directory_option(converted_md, fake_model, tmp_path):
    out = tmp_path / "summaries"
    assert extract.run([str(converted_md), "--api-base", fake_model.url,
                        "-o", str(out)]) == 0
    assert (out / "book-extraction.md").exists()


def test_strip_images_shrinks_the_input(converted_md, fake_model, capsys):
    assert extract.run([str(converted_md), "--api-base", fake_model.url,
                        "--strip-images"]) == 0
    assert "Stripped image blocks" in capsys.readouterr().out
