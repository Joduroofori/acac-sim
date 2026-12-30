"""Thin, failure-tolerant wrapper around the official Anthropic Python SDK.

* The API key is read from the ANTHROPIC_API_KEY environment variable or from
  Streamlit secrets (``.streamlit/secrets.toml``). It is never displayed, logged
  or written to reports.
* The model ID is configuration, not code: ACACSIM_CLAUDE_MODEL (env / secrets)
  or the selection in the AI page, which can list models available to the key
  through the Models API.
* Every call returns an ``AIResponse``; failures are captured and reported, so
  the numerical engine is never interrupted.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_MODEL = "claude-sonnet-5-5"   # override with ACACSIM_CLAUDE_MODEL


@dataclass
class AIResponse:
    ok: bool
    text: str
    model: str = ""
    error: str = ""


def _secret(name):
    v = os.environ.get(name)
    if v:
        return v
    try:
        import streamlit as st
        return st.secrets.get(name)  # type: ignore[attr-defined]
    except Exception:
        return None


def configured_model() -> str:
    return _secret("ACACSIM_CLAUDE_MODEL") or DEFAULT_MODEL


def is_configured() -> bool:
    return bool(_secret("ANTHROPIC_API_KEY"))


def sdk_available() -> bool:
    try:
        import anthropic  # noqa: F401
        return True
    except ImportError:
        return False


def _client():
    import anthropic
    return anthropic.Anthropic(api_key=_secret("ANTHROPIC_API_KEY"), max_retries=2, timeout=90.0)


def list_models() -> list[str]:
    """Model IDs available to this API key (empty list on failure)."""
    if not (sdk_available() and is_configured()):
        return []
    try:
        return [m.id for m in _client().models.list(limit=50).data]
    except Exception:
        return []


def ask(system: str, user: str, model: str | None = None, max_tokens: int = 1500) -> AIResponse:
    if not sdk_available():
        return AIResponse(False, "", error="The 'anthropic' package is not installed.")
    if not is_configured():
        return AIResponse(False, "", error="ANTHROPIC_API_KEY is not configured.")
    model = model or configured_model()
    try:
        msg = _client().messages.create(model=model, max_tokens=max_tokens, system=system,
                                        messages=[{"role": "user", "content": user}])
        text = "".join(getattr(b, "text", "") for b in msg.content)
        return AIResponse(True, text, model=model)
    except Exception as e:  # network, auth, rate-limit, invalid model ...
        name = type(e).__name__
        detail = str(e)
        key = _secret("ANTHROPIC_API_KEY")
        if key:
            detail = detail.replace(key, "***")
        return AIResponse(False, "", model=model, error=f"{name}: {detail[:300]}")
