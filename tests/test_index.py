"""Page maps: reading PAGE markers, offsets, and skip behaviour."""

from pdftomd import index


def parse_rows(path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        rows.append(line.split("\t"))
    return rows


def test_index_is_built_from_markers(converted_md):
    target = converted_md.with_suffix(".pages")
    assert index.build_index(converted_md, target) is True

    rows = parse_rows(target)
    assert len(rows) == 2
    assert rows[0][0] == "1"
    assert rows[1][0] == "2"
    assert "Chapter One" in rows[0][5]


def test_offsets_cover_each_pages_content(converted_md):
    target = converted_md.with_suffix(".pages")
    index.build_index(converted_md, target)
    text = converted_md.read_text(encoding="utf-8")

    for page, start_line, end_line, offset, length, preview in parse_rows(target):
        start = int(offset)
        span = text[start:start + int(length)]
        assert span.startswith(f"PAGE {page}"), "offset should point at the marker"
        assert preview in span, "the preview should lie inside the page span"


def test_line_ranges_are_ordered_and_cover_the_file(converted_md):
    target = converted_md.with_suffix(".pages")
    index.build_index(converted_md, target)
    rows = parse_rows(target)
    starts = [int(r[1]) for r in rows]
    assert starts == sorted(starts)
    total_lines = len(converted_md.read_text(encoding="utf-8").split("\n"))
    assert int(rows[-1][2]) == total_lines


def test_legacy_bare_page_numbers_still_work(tmp_path):
    legacy = tmp_path / "legacy.md"
    legacy.write_text(
        "# Old Export\n\n---\n\n1\n\nOld style page one.\n\n---\n\n2\n\nOld style page two.\n",
        encoding="utf-8",
    )
    target = legacy.with_suffix(".pages")
    assert index.build_index(legacy, target) is True
    assert len(parse_rows(target)) == 2


def test_no_markers_means_no_index(tmp_path, capsys):
    plain = tmp_path / "plain.md"
    plain.write_text("# Nothing marked here\n\nJust prose.\n", encoding="utf-8")
    target = plain.with_suffix(".pages")
    assert index.build_index(plain, target) is False
    assert not target.exists()
    assert "no page markers" in capsys.readouterr().out.lower()


def test_run_skips_existing_index_without_reindex(converted_md):
    assert index.run([str(converted_md)]) == 0
    target = converted_md.with_suffix(".pages")
    first = target.read_text(encoding="utf-8")

    assert index.run([str(converted_md)]) == 0
    assert target.read_text(encoding="utf-8") == first

    assert index.run([str(converted_md), "--reindex"]) == 0
    assert target.read_text(encoding="utf-8") != ""


def test_output_directory_option(converted_md, tmp_path):
    out = tmp_path / "maps"
    assert index.run([str(converted_md), "-o", str(out)]) == 0
    assert (out / "book.pages").exists()


def test_directory_argument_is_expanded(tmp_path, converted_md):
    assert index.run([str(converted_md.parent)]) == 0
    assert converted_md.with_suffix(".pages").exists()


def test_missing_file_is_reported(tmp_path, capsys):
    assert index.run([str(tmp_path / "nope.md")]) == 0
    assert "not found" in capsys.readouterr().err.lower()
