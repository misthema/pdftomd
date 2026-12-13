"""PDF, EPUB and scanned-page conversion."""

import pymupdf
import pytest
from PIL import Image

from pdftomd import convert


def run(*argv):
    return convert.run([str(a) for a in argv])


# ---------------------------------------------------------------------------
# PDF, without a model
# ---------------------------------------------------------------------------

def test_text_and_images_are_extracted(sample_pdf, tmp_path):
    assert run(sample_pdf, "--no-llm") == 0

    md = sample_pdf.with_suffix(".md")
    assert md.exists()
    text = md.read_text(encoding="utf-8")

    assert "This is the body of page 1." in text
    assert "This is the body of page 2." in text
    assert "PAGE 1" in text and "PAGE 2" in text
    assert "format: pdf" in text and "pages: 2" in text

    assets = tmp_path / "sample-doc_assets"
    assert assets.is_dir()
    # three images per page, two pages
    assert len(list(assets.glob("*.png"))) == 6
    assert f"({assets.name}/" in text


def test_cmyk_and_grayscale_become_rgb_png(sample_pdf, tmp_path):
    assert run(sample_pdf, "--no-llm") == 0
    assets = tmp_path / "sample-doc_assets"
    for png in assets.glob("*.png"):
        with Image.open(png) as img:
            assert img.mode == "RGB", f"{png.name} is {img.mode}"
            assert img.size == (600, 400)


def test_tiny_images_are_skipped(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "A page with one decoration.", fontsize=12)
    tiny = tmp_path / "tiny.png"
    Image.new("RGB", (20, 20), "red").save(tiny)
    page.insert_image(pymupdf.Rect(72, 100, 92, 120), filename=str(tiny))
    pdf = tmp_path / "tiny-doc.pdf"
    doc.save(str(pdf))
    doc.close()

    assert run(pdf, "--no-llm") == 0
    assets = tmp_path / "tiny-doc_assets"
    assert not list(assets.glob("*.png"))
    assert "images_skipped: 1" in pdf.with_suffix(".md").read_text(encoding="utf-8")


def test_output_directory_and_assets_override(sample_pdf, tmp_path):
    out = tmp_path / "out"
    assets = tmp_path / "pictures"
    assert run(sample_pdf, "--no-llm", "-o", out, "--assets-dir", assets) == 0

    md = out / "sample-doc.md"
    assert md.exists()
    assert assets.is_dir() and list(assets.glob("*.png"))
    text = md.read_text(encoding="utf-8")
    # link must be relative to the Markdown file, not to the assets folder
    assert "../pictures/" in text


# ---------------------------------------------------------------------------
# PDF, with a model
# ---------------------------------------------------------------------------

def test_images_are_described(sample_pdf, fake_model):
    assert run(sample_pdf, "--api-base", fake_model.url) == 0

    text = sample_pdf.with_suffix(".md").read_text(encoding="utf-8")
    assert "> **Image Description:** A bar chart rising to the right." in text
    assert "images_described: 6" in text
    assert len(fake_model.chats()) == 6

    sent = fake_model.chats()[0]["payload"]
    assert sent["model"] == "fake-vlm"
    content = sent["messages"][0]["content"]
    assert any(part["type"] == "image_url" for part in content)


def test_no_server_falls_back_to_text_only(sample_pdf, dead_endpoint, capsys):
    assert run(sample_pdf, "--api-base", dead_endpoint) == 0
    out = capsys.readouterr().out
    assert "no model" in out.lower()
    text = sample_pdf.with_suffix(".md").read_text(encoding="utf-8")
    assert "Image Description" not in text
    assert "This is the body of page 1." in text


def test_model_can_be_named(sample_pdf, fake_model):
    assert run(sample_pdf, "--api-base", fake_model.url, "--model", "chosen") == 0
    assert fake_model.chats()[0]["payload"]["model"] == "chosen"


def test_scanned_page_is_transcribed(scanned_pdf, tmp_path, fake_model):
    fake_model.set_reply("PAGE TEXT FROM THE MODEL")
    assert run(scanned_pdf, "--api-base", fake_model.url) == 0

    text = scanned_pdf.with_suffix(".md").read_text(encoding="utf-8")
    assert "PAGE TEXT FROM THE MODEL" in text
    assert "pages_transcribed: 1" in text
    # the scan image is removed once transcribed
    assets = tmp_path / "scanned_assets"
    assert not list(assets.glob("*.png"))


def test_blank_scan_is_dropped(scanned_pdf, fake_model):
    fake_model.set_reply("[BLANK]")
    assert run(scanned_pdf, "--api-base", fake_model.url) == 0
    text = scanned_pdf.with_suffix(".md").read_text(encoding="utf-8")
    assert "pages_transcribed: 0" in text


# ---------------------------------------------------------------------------
# Bad input
# ---------------------------------------------------------------------------

def test_missing_file_is_reported(tmp_path, capsys):
    assert run(tmp_path / "nope.pdf") == 1
    assert "not found" in capsys.readouterr().err.lower()


def test_unsupported_format_is_reported(tmp_path, capsys):
    path = tmp_path / "notes.txt"
    path.write_text("hello")
    assert run(path) == 1
    assert "unsupported format" in capsys.readouterr().err.lower()


# ---------------------------------------------------------------------------
# EPUB
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_epub(tmp_path, figure_png):
    pytest.importorskip("ebooklib.epub")
    from ebooklib import epub as _epub

    book = _epub.EpubBook()
    book.set_identifier("test-id")
    book.set_title("Test Book")
    book.set_language("en")

    chapter = _epub.EpubHtml(title="Chapter One", file_name="ch1.xhtml", lang="en")
    chapter.content = ("<h1>Chapter One</h1>"
                       "<p>A paragraph that makes a claim.</p>"
                       "<p><img src='figure.png' alt='plate'/></p>")
    book.add_item(chapter)

    image_item = _epub.EpubItem(uid="figure", file_name="figure.png",
                                media_type="image/png",
                                content=figure_png.read_bytes())
    book.add_item(image_item)
    book.toc = (chapter,)
    book.spine = ["nav", chapter]
    book.add_item(_epub.EpubNcx())
    book.add_item(_epub.EpubNav())

    path = tmp_path / "book.epub"
    _epub.write_epub(str(path), book)
    return path


def test_epub_is_converted(sample_epub, tmp_path):
    assert run(sample_epub, "--no-llm") == 0
    text = sample_epub.with_suffix(".md").read_text(encoding="utf-8")
    assert "A paragraph that makes a claim." in text
    assert "format: epub" in text
    assert list((tmp_path / "book_assets").glob("*.png"))


def test_epub_images_are_described(sample_epub, fake_model):
    assert run(sample_epub, "--api-base", fake_model.url) == 0
    text = sample_epub.with_suffix(".md").read_text(encoding="utf-8")
    assert "> **Image Description:** A bar chart rising to the right." in text


def test_names_with_spaces_produce_link_safe_assets(tmp_path):
    """A space inside a Markdown link destination breaks strict parsers."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Report body.", fontsize=12)
    figure = tmp_path / "figure.png"
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (600, 400), "white")
    draw = ImageDraw.Draw(img)
    for i, height in enumerate([80, 140, 200, 260]):
        draw.rectangle([90 + i * 110, 350 - height, 160 + i * 110, 350],
                       fill="#4488cc")
    img.save(figure)
    page.insert_image(pymupdf.Rect(72, 140, 472, 340), filename=str(figure))
    pdf = tmp_path / "annual report (final).pdf"
    doc.save(str(pdf))
    doc.close()

    assert run(pdf, "--no-llm") == 0

    assets = tmp_path / "annual_report_final_assets"
    assert assets.is_dir(), "asset folder name must not contain spaces or brackets"
    assert list(assets.glob("*.png"))
    text = pdf.with_suffix(".md").read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.startswith("!["):
            target = line.split("](")[1].rstrip(")")
            assert " " not in target, f"space in link target: {target}"
            assert (tmp_path / target).exists(), f"broken link: {target}"
    # the Markdown file keeps the name the user gave it
    assert pdf.with_suffix(".md").name == "annual report (final).md"
