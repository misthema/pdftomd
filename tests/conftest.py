"""Shared fixtures: a fake OpenAI-compatible server and sample PDFs.

The fake server is the important one. It lets the tests prove the model paths
actually work — image description, page transcription, chunk extraction —
without needing a GPU, a model, or a network.
"""

import json
import threading
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass  # keep pytest output clean

    # -- helpers ---------------------------------------------------------
    def _send(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _record(self, payload=None):
        state = self.server.state
        state["requests"].append({
            "method": self.command,
            "path": self.path,
            "headers": dict(self.headers),
            "payload": payload,
        })

    # -- routes ----------------------------------------------------------
    def do_GET(self):
        self._record()
        state = self.server.state
        if state["status"] != 200:
            self._send(state["status"], {"error": {"message": "nope"}})
            return
        if self.path.endswith("/models"):
            self._send(200, {"data": [{"id": m} for m in state["models"]]})
            return
        self._send(404, {"error": {"message": "not found"}})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")
        self._record(payload)
        state = self.server.state
        if state["status"] != 200:
            self._send(state["status"], {"error": {"message": "server said no"}})
            return
        reply = state["reply"]
        if callable(reply):
            reply = reply(payload)
        self._send(200, {
            "choices": [{"message": {"role": "assistant", "content": reply}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7},
        })


class FakeModel:
    """A model server you can inspect afterwards."""

    def __init__(self):
        self.state = {"requests": [], "models": ["fake-vlm"], "status": 200,
                      "reply": "A bar chart rising to the right."}
        self._server = ThreadingHTTPServer(
            ("127.0.0.1", 0), partial(_Handler)
        )
        self._server.state = self.state
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        daemon=True)

    # -- lifecycle -------------------------------------------------------
    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._server.shutdown()
        self._server.server_close()

    # -- what the server answers -----------------------------------------
    @property
    def url(self):
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    @property
    def requests(self):
        return self.state["requests"]

    def chats(self):
        return [r for r in self.requests if r["method"] == "POST"]

    def set_reply(self, reply):
        self.state["reply"] = reply

    def set_models(self, models):
        self.state["models"] = models

    def set_status(self, status):
        self.state["status"] = status


@pytest.fixture
def fake_model():
    server = FakeModel().start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture
def dead_endpoint():
    """A URL where nothing is listening."""
    return "http://127.0.0.1:9"


# ---------------------------------------------------------------------------
# Sample documents
# ---------------------------------------------------------------------------

def _make_figure(path, gray=False):
    from PIL import Image, ImageDraw
    mode = "L" if gray else "RGB"
    img = Image.new(mode, (600, 400), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([50, 50, 550, 350], outline="black", width=3)
    fill = 120 if gray else "#4488cc"
    for i, height in enumerate([80, 140, 200, 260]):
        draw.rectangle([90 + i * 110, 350 - height, 160 + i * 110, 350],
                       fill=fill)
    img.save(path)


@pytest.fixture
def figure_png(tmp_path):
    """A 600x400 bar chart, detailed enough to survive the size filter."""
    path = tmp_path / "figure.png"
    _make_figure(path)
    return path


@pytest.fixture
def sample_pdf(tmp_path):
    """A two-page PDF with text plus RGB, CMYK and grayscale images."""
    pymupdf = pytest.importorskip("pymupdf")
    from PIL import Image

    rgb = tmp_path / "figure.png"
    _make_figure(rgb)
    cmyk = tmp_path / "figure_cmyk.jpg"
    Image.open(rgb).convert("CMYK").save(cmyk, quality=95)
    gray = tmp_path / "figure_gray.png"
    _make_figure(gray, gray=True)

    pdf_path = tmp_path / "sample-doc.pdf"
    doc = pymupdf.open()
    for page_no in (1, 2):
        page = doc.new_page()
        page.insert_text((72, 72), f"Page {page_no} heading", fontsize=18)
        page.insert_text((72, 110), f"This is the body of page {page_no}.",
                         fontsize=12)
        page.insert_image(pymupdf.Rect(72, 140, 472, 340), filename=str(rgb))
        page.insert_image(pymupdf.Rect(72, 360, 472, 560), filename=str(cmyk))
        page.insert_image(pymupdf.Rect(72, 580, 472, 780), filename=str(gray))
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


@pytest.fixture
def scanned_pdf(tmp_path):
    """A PDF whose pages are single full-page images — nothing to extract."""
    pymupdf = pytest.importorskip("pymupdf")
    from PIL import Image, ImageDraw

    page_image = tmp_path / "scan.png"
    img = Image.new("RGB", (1400, 1800), "white")
    draw = ImageDraw.Draw(img)
    draw.text((120, 200), "SCANNED PAGE", fill="black")
    img.save(page_image)

    pdf_path = tmp_path / "scanned.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_image(pymupdf.Rect(0, 0, 595, 842), filename=str(page_image))
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


@pytest.fixture
def converted_md(tmp_path):
    """A converted-looking Markdown file with PAGE markers and image blocks."""
    path = tmp_path / "book.md"
    path.write_text(
        "---\nsource_file: \"book.pdf\"\nformat: pdf\n---\n\n"
        "# Book\n\n"
        "PAGE 1\n## Chapter One\n\nThe first page argues that prices trend.\n\n"
        "![Image: book_p1_img1.png](book_assets/book_p1_img1.png)\n\n"
        "> **Image Description:** A chart rising to the right.\n\n"
        "---\n\n"
        "PAGE 2\n## Chapter Two\n\nThe second page defines a threshold of 30.\n",
        encoding="utf-8",
    )
    return path
