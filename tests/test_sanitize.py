"""Filename sanitising: the dry-run default, renames, and clashes."""

from pdftomd import sanitize


def test_bad_characters_become_underscores():
    assert sanitize.sanitize_name("my book (2nd ed).pdf") == "my_book_2nd_ed.pdf"
    assert sanitize.sanitize_name("a  b c.md") == "a_b_c.md"
    # hyphens are legitimate filename characters and are kept
    assert sanitize.sanitize_name("a  b---c.md") == "a_b---c.md"


def test_quotes_and_dashes_are_handled():
    assert sanitize.sanitize_name("it\u2019s \u201cfine\u201d.pdf") == "it_s_fine.pdf"
    assert sanitize.sanitize_name("range\u2013of\u2014values.pdf") == "range_of_values.pdf"


def test_clean_names_are_left_alone():
    assert sanitize.sanitize_name("clean_name.pdf") == "clean_name.pdf"
    assert sanitize.sanitize_name("UPPER_case-1.epub") == "UPPER_case-1.epub"


def test_leading_and_trailing_underscores_are_stripped():
    assert sanitize.sanitize_name("(bracketed).pdf") == "bracketed.pdf"
    assert sanitize.sanitize_name(" spaced .pdf") == "spaced.pdf"


def test_extension_is_preserved():
    assert sanitize.sanitize_name("x y.epub").endswith(".epub")


def test_dry_run_renames_nothing(tmp_path):
    bad = tmp_path / "a bad name.pdf"
    bad.write_text("x")
    assert sanitize.run([str(tmp_path)]) == 0
    assert bad.exists()
    assert not (tmp_path / "a_bad_name.pdf").exists()


def test_apply_renames(tmp_path):
    bad = tmp_path / "a bad name.pdf"
    bad.write_text("x")
    assert sanitize.run([str(tmp_path), "--apply"]) == 0
    assert not bad.exists()
    assert (tmp_path / "a_bad_name.pdf").exists()


def test_generated_asset_folders_are_left_alone(tmp_path):
    assets = tmp_path / "doc_assets"
    assets.mkdir()
    image = assets / "doc p1 img1.png"
    image.write_text("x")
    assert sanitize.run([str(tmp_path), "--apply"]) == 0
    assert image.exists(), "renaming linked images would break the Markdown"


def test_all_includes_assets(tmp_path):
    assets = tmp_path / "doc_assets"
    assets.mkdir()
    image = assets / "doc p1 img1.png"
    image.write_text("x")
    assert sanitize.run([str(tmp_path), "--apply", "--all"]) == 0
    assert not image.exists()
    assert (assets / "doc_p1_img1.png").exists()


def test_hidden_files_are_ignored(tmp_path):
    hidden = tmp_path / ".hidden file.pdf"
    hidden.write_text("x")
    assert sanitize.run([str(tmp_path), "--apply"]) == 0
    assert hidden.exists()


def test_unsupported_suffixes_are_ignored(tmp_path):
    keep = tmp_path / "a log file.log"
    keep.write_text("x")
    assert sanitize.run([str(tmp_path), "--apply"]) == 0
    assert keep.exists()


def test_clash_is_reported_and_skipped(tmp_path, capsys):
    (tmp_path / "a b.pdf").write_text("one")
    (tmp_path / "a_b.pdf").write_text("two")
    assert sanitize.run([str(tmp_path), "--apply"]) == 0
    out = capsys.readouterr().out.lower()
    assert "conflict" in out
    # the already-clean file keeps its name; nothing is overwritten
    assert (tmp_path / "a_b.pdf").read_text() == "two"


def test_single_file_argument(tmp_path):
    bad = tmp_path / "one bad.pdf"
    bad.write_text("x")
    assert sanitize.run([str(bad), "--apply"]) == 0
    assert (tmp_path / "one_bad.pdf").exists()


def test_missing_root_is_reported(tmp_path, capsys):
    assert sanitize.run([str(tmp_path / "nope")]) == 1
    assert "not found" in capsys.readouterr().err.lower()
