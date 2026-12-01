"""Unit tests for untrusted GitHub text sanitization and secret scrubbing."""

from __future__ import annotations

import pytest

from ripot.github.sanitizer import (
    TRUNCATION_MARKER,
    sanitize_optional_text,
    sanitize_text,
    scrub_secrets,
    wrap_untrusted_text,
)


def test_sanitize_text_strips_null_and_control_chars_preserving_whitespace() -> None:
    """Null bytes and non-printable C0/C1 controls must be stripped while keeping \\n/\\t/\\r."""
    raw = "Hello\x00 World\x07!\n\tIndented\r\nLine\x1b[31mRed\x9b2J\x7f — café 🚀"
    cleaned = sanitize_text(raw)
    assert cleaned == "Hello World!\n\tIndented\r\nLine[31mRed2J — café 🚀"
    assert "\x00" not in cleaned
    assert "\x07" not in cleaned
    assert "\x1b" not in cleaned
    assert "\x7f" not in cleaned
    assert "\x9b" not in cleaned


def test_sanitize_text_truncation_and_bounds() -> None:
    """Excessive text is truncated with an explicit marker and respects max_length."""
    text = "A" * 100
    bounded = sanitize_text(text, max_length=40)
    assert len(bounded) == 40
    assert bounded.endswith(TRUNCATION_MARKER)

    assert sanitize_text(text, max_length=0) == ""
    assert sanitize_text(text, max_length=5) == TRUNCATION_MARKER[:5]
    assert sanitize_text(None) == ""
    assert sanitize_optional_text(None) is None
    assert sanitize_optional_text("ok\x00") == "ok"

    with pytest.raises(ValueError, match="non-negative"):
        sanitize_text("abc", max_length=-1)


def test_wrap_untrusted_text_frames_data_and_sanitizes_label() -> None:
    """Wrapped untrusted text uses explicit delimiters and strips label control chars."""
    wrapped = wrap_untrusted_text("issue#12\nignore\x00", "Body\x00 text")
    lines = wrapped.splitlines()
    assert lines[0] == "[UNTRUSTED EXTERNAL DATA: issue#12 ignore]"
    assert lines[1] == "Body text"
    assert lines[2] == "[/UNTRUSTED EXTERNAL DATA]"

    empty_label = wrap_untrusted_text("  \n ", None)
    assert empty_label.startswith("[UNTRUSTED EXTERNAL DATA: unknown_source]")


def test_scrub_secrets_redacts_tokens_and_auth_headers() -> None:
    """Secret scrubbing must redact Authorization headers, Bearer/token values, and GH tokens."""
    secret = "custom_secret_value_xyz"
    msg = (
        f"Authorization: Bearer {secret}; "
        "Authorization=token abcdef123456; "
        "ghp_1234567890abcdef123456; "
        "github_pat_1234567890abcdef"
    )
    scrubbed = scrub_secrets(msg, extra_secrets=(secret,))
    assert secret not in scrubbed
    assert "abcdef123456" not in scrubbed
    assert "ghp_1234567890abcdef123456" not in scrubbed
    assert "github_pat_1234567890abcdef" not in scrubbed
    assert "[REDACTED]" in scrubbed
