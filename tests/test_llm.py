"""The shared model layer: endpoint resolution, detection, chat, errors."""

import pytest

from pdftomd import llm


def test_configure_defaults(monkeypatch):
    for var in ("PDFTOMD_API_BASE", "PDFTOMD_API_KEY", "PDFTOMD_MODEL"):
        monkeypatch.delenv(var, raising=False)
    endpoint = llm.configure()
    assert endpoint.base == llm.DEFAULT_API_BASE
    assert endpoint.model is None
    assert endpoint.api_key == llm.DEFAULT_API_KEY
    assert endpoint.chat_url.endswith("/v1/chat/completions")


def test_configure_reads_environment(monkeypatch):
    monkeypatch.setenv("PDFTOMD_API_BASE", "http://box:8080")
    monkeypatch.setenv("PDFTOMD_API_KEY", "secret")
    monkeypatch.setenv("PDFTOMD_MODEL", "env-model")
    endpoint = llm.configure()
    assert endpoint.base == "http://box:8080"
    assert endpoint.api_key == "secret"
    assert endpoint.model == "env-model"


def test_flags_beat_environment(monkeypatch):
    monkeypatch.setenv("PDFTOMD_API_BASE", "http://env:1")
    monkeypatch.setenv("PDFTOMD_MODEL", "env-model")
    endpoint = llm.configure("http://flag:2", "flag-model", "key")
    assert endpoint.base == "http://flag:2"
    assert endpoint.model == "flag-model"


@pytest.mark.parametrize("given,expected", [
    ("http://host:1234", "http://host:1234"),
    ("http://host:1234/", "http://host:1234"),
    ("http://host:1234/v1", "http://host:1234"),
    ("http://host:1234/v1/", "http://host:1234"),
    ("https://api.openai.com", "https://api.openai.com"),
])
def test_base_normalisation(given, expected):
    assert llm._normalize_base(given) == expected


def test_base_normalisation_handles_slash_v1_only():
    # A path containing /v1 elsewhere must not be mangled
    assert llm._normalize_base("http://h/v1proxy") == "http://h/v1proxy"


def test_detect_model_asks_server(fake_model):
    endpoint = llm.configure(fake_model.url)
    assert llm.detect_model(endpoint) == "fake-vlm"
    assert llm.is_available(endpoint) is True


def test_detect_model_prefers_explicit_name(fake_model):
    endpoint = llm.configure(fake_model.url)
    assert llm.detect_model(endpoint, preferred="chosen") == "chosen"
    assert llm.detect_model(llm.configure(fake_model.url, "flagged")) == "flagged"


def test_detect_model_returns_none_when_unreachable(dead_endpoint):
    assert llm.detect_model(llm.configure(dead_endpoint), timeout=1) is None
    assert llm.is_available(llm.configure(dead_endpoint)) is False


def test_detect_model_returns_none_on_empty_model_list(fake_model):
    fake_model.set_models([])
    assert llm.detect_model(llm.configure(fake_model.url)) is None


def test_chat_returns_content_and_sends_auth(fake_model):
    endpoint = llm.configure(fake_model.url, api_key="tok")
    reply = llm.chat(endpoint, [{"role": "user", "content": "hello"}],
                     max_tokens=42)
    assert reply == "A bar chart rising to the right."
    sent = fake_model.chats()[0]
    assert sent["payload"]["model"] == "fake-vlm"
    assert sent["payload"]["max_tokens"] == 42
    assert sent["headers"]["Authorization"] == "Bearer tok"


def test_chat_raises_on_bad_status(fake_model):
    fake_model.set_status(401)
    endpoint = llm.configure(fake_model.url, api_key="bad")
    with pytest.raises(llm.LLMError) as excinfo:
        llm.chat(endpoint, [{"role": "user", "content": "hi"}])
    assert "401" in str(excinfo.value)
    assert "api-key" in str(excinfo.value)


def test_chat_raises_when_nothing_listens(dead_endpoint):
    with pytest.raises(llm.LLMError):
        llm.chat(llm.configure(dead_endpoint), [{"role": "user", "content": "x"}],
                 timeout=1)


def test_describe_image_sends_data_uri(fake_model, sample_pdf):
    endpoint = llm.configure(fake_model.url)
    import pymupdf
    doc = pymupdf.open(sample_pdf)
    pix = pymupdf.Pixmap(doc, doc[0].get_images(full=True)[0][0])
    tmp = sample_pdf.parent / "one.png"
    pix.save(str(tmp))
    doc.close()

    text = llm.describe_image(endpoint, tmp, "Describe this image.", context="ctx")
    assert text
    content = fake_model.chats()[0]["payload"]["messages"][0]["content"]
    assert content[0]["type"] == "text"
    assert "ctx" in content[0]["text"]
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_encode_image_rejects_missing_file(tmp_path):
    with pytest.raises(OSError):
        llm.encode_image(tmp_path / "nope.png")
