"""Endpoint configuration and chat calls for an OpenAI-compatible model server.

One place decides *which* server and *which* model are used, so every command
behaves the same way. Nothing here assumes a particular vendor: LM Studio,
Ollama, llama.cpp, vLLM and the OpenAI API all speak this protocol.

Resolution order for each setting is: command-line flag, then environment
variable, then built-in default.

    PDFTOMD_API_BASE   default http://127.0.0.1:1234
    PDFTOMD_API_KEY    default "not-needed"  (most local servers ignore it)
    PDFTOMD_MODEL      default: ask the server which model is loaded
"""

import base64
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import requests

DEFAULT_API_BASE = "http://127.0.0.1:1234"
DEFAULT_API_KEY = "not-needed"

# Model names discovered per endpoint, so repeat runs cost one request.
_model_cache = {}


class LLMError(RuntimeError):
    """Raised when the model server cannot be reached or answers badly."""


def _normalize_base(base):
    """Strip a trailing /v1 so both 'host' and 'host/v1' work as input."""
    clean = (base or DEFAULT_API_BASE).strip().rstrip("/")
    if clean.endswith("/v1"):
        clean = clean[:-3]
    return clean or DEFAULT_API_BASE


@dataclass(frozen=True)
class Endpoint:
    """Where to send chat requests."""

    base: str = DEFAULT_API_BASE
    model: Optional[str] = None
    api_key: str = DEFAULT_API_KEY

    @property
    def chat_url(self):
        return f"{self.base}/v1/chat/completions"

    @property
    def models_url(self):
        return f"{self.base}/v1/models"

    @property
    def headers(self):
        return {"Authorization": f"Bearer {self.api_key}"}

    def __str__(self):
        return f"{self.base} (model: {self.model or 'auto'})"


def configure(api_base=None, model=None, api_key=None):
    """Build an Endpoint from flags, falling back to the environment."""
    return Endpoint(
        base=_normalize_base(api_base or os.environ.get("PDFTOMD_API_BASE")),
        model=model or os.environ.get("PDFTOMD_MODEL") or None,
        api_key=api_key or os.environ.get("PDFTOMD_API_KEY") or DEFAULT_API_KEY,
    )


def detect_model(endpoint, preferred=None, timeout=5, raise_on_error=False):
    """Return the model to use, asking the server when none was named.

    Returns None when the server cannot be reached, or lists no models, which
    callers treat as "run without the language model" rather than as a fatal
    error. Pass raise_on_error=True when the caller needs to know *why* — an
    authentication failure must not be reported as "no model available".
    """
    if preferred:
        return preferred
    if endpoint.model:
        return endpoint.model

    cache_key = (endpoint.base, endpoint.api_key)
    if cache_key in _model_cache:
        return _model_cache[cache_key]

    try:
        resp = requests.get(endpoint.models_url, headers=endpoint.headers,
                            timeout=timeout)
    except requests.RequestException as exc:
        if raise_on_error:
            raise LLMError(f"cannot reach {endpoint.base}: {exc}") from exc
        return None

    if resp.status_code >= 400:
        if raise_on_error:
            _raise_for_status(resp, "listing models")
        return None

    try:
        models = resp.json().get("data") or []
    except ValueError:
        if raise_on_error:
            raise LLMError(f"{endpoint.base} did not return JSON") from None
        return None

    if not models:
        return None

    name = models[0]["id"]
    _model_cache[cache_key] = name
    return name


def is_available(endpoint):
    """True when a model can be reached and named."""
    return detect_model(endpoint) is not None


def _raise_for_status(resp, action):
    """Turn an HTTP error into a message a human can act on."""
    if resp.status_code < 400:
        return
    detail = ""
    try:
        body = resp.json()
        detail = body.get("error", {}).get("message") or body.get("detail") or ""
    except Exception:
        detail = (resp.text or "")[:300]
    hint = ""
    if resp.status_code == 401:
        hint = " — check --api-key / PDFTOMD_API_KEY"
    elif resp.status_code == 404:
        hint = " — the model name may be wrong; try without --model to auto-detect"
    raise LLMError(f"{action} failed (HTTP {resp.status_code}){hint}: {detail}".strip())


def chat(endpoint, messages, max_tokens=1024, temperature=0.0,
         timeout=120, response_format=None):
    """Send a chat request and return the assistant's text."""
    model = detect_model(endpoint, raise_on_error=True)
    if not model:
        raise LLMError(f"no model available at {endpoint.base} — the server is "
                       f"running but reports no loaded model")

    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if response_format:
        payload["response_format"] = response_format

    try:
        resp = requests.post(endpoint.chat_url, json=payload,
                             headers=endpoint.headers, timeout=timeout)
    except requests.RequestException as exc:
        raise LLMError(f"cannot reach {endpoint.base}: {exc}") from exc

    _raise_for_status(resp, "chat request")
    try:
        return resp.json()["choices"][0]["message"]["content"]
    except (KeyError, IndexError, ValueError) as exc:
        raise LLMError(f"unreadable response from {endpoint.base}: {exc}") from exc


def encode_image(path):
    """Return (mime_type, base64_data) for an image file."""
    data = Path(path).read_bytes()
    suffix = Path(path).suffix.lower()
    mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
        ".tif": "image/tiff",
        ".tiff": "image/tiff",
    }.get(suffix, "image/png")
    return mime, base64.b64encode(data).decode("utf-8")


def vision_message(prompt, image_path):
    """Build a chat payload asking the model to look at one image."""
    mime, b64 = encode_image(image_path)
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url",
                 "image_url": {"url": f"data:{mime};base64,{b64}"}},
            ],
        }
    ]


def describe_image(endpoint, image_path, prompt, context="", max_tokens=300,
                   timeout=90):
    """Ask the model to describe one image. Returns the text, or raises LLMError."""
    full_prompt = prompt
    if context:
        full_prompt += f"\n\nNearby text for context:\n{context[:400]}"
    return chat(
        endpoint,
        vision_message(full_prompt, image_path),
        max_tokens=max_tokens,
        temperature=0.0,
        timeout=timeout,
    ).strip()
