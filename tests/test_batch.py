"""Folder-wide conversion and extraction, and the skip-already-done rules."""

import pymupdf
import pytest

from pdftomd import batch


def make_pdf(path, pages=1):
    doc = pymupdf.open()
    for n in range(pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"Body text number {n + 1}.", fontsize=12)
    doc.save(str(path))
    doc.close()
    return path


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

def test_unconverted_ignores_documents_that_have_markdown(tmp_path):
    make_pdf(tmp_path / "done.pdf").with_suffix(".md").write_text("x")
    make_pdf(tmp_path / "pending.pdf")
    (tmp_path / "notes.txt").write_text("not a document")
    (tmp_path / "nested").mkdir()
    make_pdf(tmp_path / "nested" / "inner.epub")

    found = batch.find_unconverted(tmp_path)
    names = sorted(p.name for p in found)
    assert names == ["inner.epub", "pending.pdf"]


def test_unconverted_can_stay_on_one_level(tmp_path):
    make_pdf(tmp_path / "top.pdf")
    (tmp_path / "sub").mkdir()
    make_pdf(tmp_path / "sub" / "inner.pdf")
    found = batch.find_unconverted(tmp_path, recursive=False)
    assert [p.name for p in found] == ["top.pdf"]


def test_unextracted_ignores_finished_and_generated(tmp_path):
    (tmp_path / "a.md").write_text("text")
    (tmp_path / "b.md").write_text("text")
    (tmp_path / "b-extraction.md").write_text("done")
    (tmp_path / "c-extraction.md").write_text("generated output")

    found = batch.find_unextracted(tmp_path)
    assert [p.name for p in found] == ["a.md"]


def test_token_estimate_scales_with_size(tmp_path):
    small = tmp_path / "small.md"
    small.write_text("x" * 1000)
    large = tmp_path / "large.md"
    large.write_text("x" * 100_000)
    assert batch.estimate_tokens(large) > batch.estimate_tokens(small)


# ---------------------------------------------------------------------------
# batch convert
# ---------------------------------------------------------------------------

def test_convert_dry_run_lists_and_does_nothing(tmp_path, capsys):
    make_pdf(tmp_path / "one.pdf")
    make_pdf(tmp_path / "two.pdf")

    assert batch.run(["convert", str(tmp_path), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "one.pdf" in out and "two.pdf" in out
    assert "would be converted" in out
    assert not (tmp_path / "one.md").exists()


def test_convert_converts_everything(tmp_path, capsys):
    make_pdf(tmp_path / "one.pdf")
    make_pdf(tmp_path / "two.pdf")

    assert batch.run(["convert", str(tmp_path), "--no-llm"]) == 0
    assert (tmp_path / "one.md").exists()
    assert (tmp_path / "two.md").exists()
    assert "2 converted, 0 failed" in capsys.readouterr().out


def test_convert_second_run_has_nothing_to_do(tmp_path, capsys):
    make_pdf(tmp_path / "one.pdf")
    assert batch.run(["convert", str(tmp_path), "--no-llm"]) == 0
    capsys.readouterr()

    assert batch.run(["convert", str(tmp_path), "--no-llm"]) == 0
    assert "Nothing to convert" in capsys.readouterr().out


def test_convert_reports_an_empty_folder(tmp_path, capsys):
    assert batch.run(["convert", str(tmp_path)]) == 0
    assert "Nothing to convert" in capsys.readouterr().out


def test_convert_rejects_a_file_argument(tmp_path, capsys):
    path = make_pdf(tmp_path / "one.pdf")
    assert batch.run(["convert", str(path)]) == 1
    assert "not a directory" in capsys.readouterr().err.lower()


def test_convert_uses_the_model_when_available(tmp_path, fake_model):
    make_pdf(tmp_path / "one.pdf")
    assert batch.run(["convert", str(tmp_path),
                      "--api-base", fake_model.url]) == 0
    text = (tmp_path / "one.md").read_text(encoding="utf-8")
    assert "format: pdf" in text


# ---------------------------------------------------------------------------
# batch extract
# ---------------------------------------------------------------------------

def test_extract_dry_run_and_small_file_guard(tmp_path, capsys):
    (tmp_path / "tiny.md").write_text("short text")

    assert batch.run(["extract", str(tmp_path), "--dry-run"]) == 0
    assert "No document reaches" in capsys.readouterr().out

    assert batch.run(["extract", str(tmp_path), "--dry-run", "--all"]) == 0
    assert "tiny.md" in capsys.readouterr().out


def test_extract_runs_with_all(tmp_path, fake_model, capsys):
    (tmp_path / "doc.md").write_text(
        "# Title\n\nPAGE 1\n\nA paragraph making a claim.\n", encoding="utf-8")

    assert batch.run(["extract", str(tmp_path), "--all",
                      "--api-base", fake_model.url]) == 0
    assert (tmp_path / "doc-extraction.md").exists()
    assert "1 extracted, 0 failed" in capsys.readouterr().out
    assert fake_model.chats(), "the model should have been called"


def test_extract_second_run_has_nothing_to_do(tmp_path, fake_model, capsys):
    (tmp_path / "doc.md").write_text("text", encoding="utf-8")
    assert batch.run(["extract", str(tmp_path), "--all",
                      "--api-base", fake_model.url]) == 0
    capsys.readouterr()

    assert batch.run(["extract", str(tmp_path), "--all",
                      "--api-base", fake_model.url]) == 0
    assert "Nothing to extract" in capsys.readouterr().out
