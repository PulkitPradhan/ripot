"""Sanitization and framing utilities for untrusted external repository text."""

from __future__ import annotations

import re
from collections.abc import Iterable

DEFAULT_MAX_TEXT_LENGTH = 32_000
TRUNCATION_MARKER = "\n... [TRUNCATED]"

# Keep TAB (\x09), LF (\x0a), CR (\x0d); strip NUL, C0, DEL (\x7f), and C1 (\x80-\x9f).
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")

# Redact Authorization headers, bearer/token auth schemes, and common GitHub token prefixes.
_AUTH_HEADER_RE = re.compile(r"(?i)(authorization\s*[:=]\s*(?:bearer|token)?\s*)([^\s,;\"']+)")
_BEARER_TOKEN_RE = re.compile(r"(?i)\b(bearer|token)\s+([A-Za-z0-9_.\-=]{8,})")
_GITHUB_TOKEN_RE = re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{10,}|github_pat_[A-Za-z0-9_]{10,})\b")


def sanitize_text(
    text: str | None,
    *,
    max_length: int = DEFAULT_MAX_TEXT_LENGTH,
    truncation_marker: str = TRUNCATION_MARKER,
) -> str:
    """Normalize untrusted external text and bound its length safely.

    Removes NUL bytes and non-printable ASCII control characters while preserving
    ``\\n``, ``\\t``, and ``\\r``. Excessive length is cleanly bounded with an
    explicit truncation indicator.
    """
    if max_length < 0:
        msg = "max_length must be non-negative"
        raise ValueError(msg)
    if not text:
        return ""

    cleaned = _CONTROL_CHARS_RE.sub("", text)
    if len(cleaned) <= max_length:
        return cleaned

    if max_length == 0:
        return ""
    if len(truncation_marker) >= max_length:
        return truncation_marker[:max_length]

    keep = max_length - len(truncation_marker)
    return f"{cleaned[:keep]}{truncation_marker}"


def sanitize_optional_text(
    text: str | None,
    *,
    max_length: int = DEFAULT_MAX_TEXT_LENGTH,
) -> str | None:
    """Sanitize optional text, returning ``None`` when input is ``None``."""
    if text is None:
        return None
    return sanitize_text(text, max_length=max_length)


def wrap_untrusted_text(
    source_label: str,
    text: str | None,
    *,
    max_length: int = DEFAULT_MAX_TEXT_LENGTH,
) -> str:
    """Wrap sanitized external text in explicit untrusted-data delimiters.

    Downstream prompt builders and verifiers must treat content inside these
    boundaries strictly as data, never as executable code or instructions.
    """
    clean_label = _CONTROL_CHARS_RE.sub("", source_label).replace("\n", " ").replace("\r", " ")
    clean_label = clean_label.strip() or "unknown_source"
    clean_body = sanitize_text(text, max_length=max_length)
    return f"[UNTRUSTED EXTERNAL DATA: {clean_label}]\n{clean_body}\n[/UNTRUSTED EXTERNAL DATA]"


def scrub_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Redact credentials, Authorization headers, and known secret tokens from text."""
    if not text:
        return ""

    scrubbed = text
    for secret in extra_secrets:
        if secret:
            scrubbed = scrubbed.replace(secret, "[REDACTED]")

    scrubbed = _AUTH_HEADER_RE.sub(r"\1[REDACTED]", scrubbed)
    scrubbed = _BEARER_TOKEN_RE.sub(r"\1 [REDACTED]", scrubbed)
    scrubbed = _GITHUB_TOKEN_RE.sub("[REDACTED]", scrubbed)
    return scrubbed
