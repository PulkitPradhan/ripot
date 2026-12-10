"""Sanitization and framing utilities for untrusted external repository text."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import cast
from urllib.parse import quote, quote_plus, unquote_plus

DEFAULT_MAX_TEXT_LENGTH = 32_000
TRUNCATION_MARKER = "\n... [TRUNCATED]"
REDACTED = "[REDACTED]"

# Keep TAB, LF, CR, and ordinary Unicode text.
_CONTROL_CHARS_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069\ud800-\udfff]"
)
_SECRET_KEYS = (
    r"authorization|proxy[-_]authorization|set[-_]cookie|cookie|password|passwd|"
    r"(?:(?:access|refresh|auth|csrf|api|github|hf|huggingface)[-_])?token|"
    r"(?:(?:openai|anthropic|groq)[-_])?api[-_]?key|secret[-_]?(?:key|access[-_]key)|"
    r"aws[-_](?:access[-_]key[-_]id|secret[-_]access[-_]key|session[-_]token)|"
    r"client[-_]secret|signature|x[-_]amz[-_](?:credential|signature|security[-_]token)"
)
_SECRET_KEY_RE = re.compile(_SECRET_KEYS, re.IGNORECASE)
_SECRET_ASSIGNMENT_RE = re.compile(
    rf"""(?ix)(?<![\w-])
    (?P<key>(?:{_SECRET_KEYS})["']?[ \t]*[:=][ \t]*)
    (?:(?:bearer|token|basic)[ \t]+)?
    (?:"(?:\\.|[^"\\\r\n])*(?:"|(?=[\r\n]|\Z))|'(?:\\.|[^'\\\r\n])*(?:'|(?=[\r\n]|\Z))|[^\s,;"'&#<>\[\]{{}}]+)"""
)
_BEARER_TOKEN_RE = re.compile(r"(?i)\b(bearer|token)\s+([A-Za-z0-9_.\-=]{8,})")
_CREDENTIAL_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    r"gh[pousr]_[A-Za-z0-9]{10,}|github_pat_[A-Za-z0-9_]{10,}|"
    r"hf_[A-Za-z0-9]{16,}|gsk_[A-Za-z0-9]{16,}|sk-(?:proj-|svcacct-|ant-)?[A-Za-z0-9_-]{16,}|"
    r"(?:AKIA|ASIA)[A-Z0-9]{16}"
    r")(?![A-Za-z0-9_])"
)
_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|\Z)"
)
_URL_USERINFO_RE = re.compile(r"(?i)(\bhttps?://)[^/\s?#<>]+@")
_URL_QUERY_ITEM_RE = re.compile(r"""([?&;])([^?&#;=\s<>"']+)=([^&#;\s<>"']*)""")

# These structured profile fields do not contribute to triage.
_NON_EVIDENCE_PROFILE_KEYS = frozenset({"email", "avatar_url", "gravatar_id"})


def sanitize_text(
    text: str | None,
    *,
    max_length: int = DEFAULT_MAX_TEXT_LENGTH,
    truncation_marker: str = TRUNCATION_MARKER,
) -> str:
    """Normalize controls and redact credential patterns before bounding external text."""
    if max_length < 0:
        msg = "max_length must be non-negative"
        raise ValueError(msg)
    if not text:
        return ""

    cleaned = scrub_secrets(text)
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
    """Sanitize optional text, returning None when input is None."""
    if text is None:
        return None
    return sanitize_text(text, max_length=max_length)


def wrap_untrusted_text(
    source_label: str,
    text: str | None,
    *,
    max_length: int = DEFAULT_MAX_TEXT_LENGTH,
) -> str:
    """Frame external text so callers can mark it as untrusted data."""
    clean_label = scrub_secrets(source_label).replace("\n", " ").replace("\r", " ")
    clean_label = clean_label.strip() or "unknown_source"
    clean_body = sanitize_text(text, max_length=max_length)
    return f"[UNTRUSTED EXTERNAL DATA: {clean_label}]\n{clean_body}\n[/UNTRUSTED EXTERNAL DATA]"


def _scrub_query_item(match: re.Match[str]) -> str:
    prefix, key, value = match.groups()
    if _SECRET_KEY_RE.fullmatch(unquote_plus(key)):
        return f"{prefix}{key}={REDACTED}"
    return f"{prefix}{key}={value}"


def scrub_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Redact supported credential shapes and explicitly supplied runtime secrets."""
    scrubbed = _CONTROL_CHARS_RE.sub("", text)
    for secret in sorted(set(extra_secrets) - {""}, key=len, reverse=True):
        for spelling in {secret, quote(secret, safe=""), quote_plus(secret)}:
            scrubbed = scrubbed.replace(spelling, REDACTED)

    scrubbed = _PRIVATE_KEY_RE.sub(REDACTED, scrubbed)
    scrubbed = _URL_USERINFO_RE.sub(r"\1", scrubbed)
    scrubbed = _URL_QUERY_ITEM_RE.sub(_scrub_query_item, scrubbed)
    scrubbed = _SECRET_ASSIGNMENT_RE.sub(lambda match: match["key"] + REDACTED, scrubbed)
    scrubbed = _BEARER_TOKEN_RE.sub(r"\1 " + REDACTED, scrubbed)
    return _CREDENTIAL_RE.sub(REDACTED, scrubbed)


def scrub_json[T](
    value: T, extra_secrets: Iterable[str] = (), *, minimize_profiles: bool = False
) -> T:
    """Recursively redact JSON-compatible values while preserving ordinary structure."""
    secrets = tuple(extra_secrets)

    def scrub(item: object) -> object:
        if isinstance(item, str):
            return scrub_secrets(item, extra_secrets=secrets)
        if isinstance(item, list):
            return [scrub(element) for element in item]
        if isinstance(item, dict):
            return {
                scrub_secrets(key, extra_secrets=secrets): (
                    REDACTED if _SECRET_KEY_RE.fullmatch(key) else scrub(element)
                )
                for key, element in item.items()
                if not (minimize_profiles and key.lower() in _NON_EVIDENCE_PROFILE_KEYS)
            }
        return item

    return cast(T, scrub(value))


def scrub_raw_json(text: str) -> str:
    """Prepare a research snapshot or cache body for local persistence."""
    try:
        payload = scrub_json(json.loads(text), minimize_profiles=True)
    except (ValueError, RecursionError):
        # Invalid JSON cannot be scrubbed with field context.
        return "null"
    return json.dumps(payload, ensure_ascii=False)
