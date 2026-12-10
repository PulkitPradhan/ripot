"""Unit tests for untrusted GitHub text sanitization and secret scrubbing."""

from __future__ import annotations

import pytest

from ripot.github.sanitizer import (
    TRUNCATION_MARKER,
    sanitize_optional_text,
    sanitize_text,
    scrub_json,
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


@pytest.mark.parametrize(
    ("message", "value"),
    [
        ('Authorization: Basic "fictional-demo-value"', "fictional-demo-value"),
        ('{"Password": "fictional credential"}', "fictional credential"),
        ('Password: "unfinished value\nnext line', "unfinished value"),
        ("https://example.com/task?report=7&access%5Ftoken=fakepass#context", "fakepass"),
        ("https://person:password@example.com/task", "person:password"),
        ("debug: hf_" + "FictionalPlaceholder12345", "FictionalPlaceholder12345"),
    ],
)
def test_sanitize_text_redacts_credentials(message: str, value: str) -> None:
    assert value not in sanitize_text(message)


def test_sanitize_text_redacts_before_truncating() -> None:
    secret = "ghp_" + "FictionalPlaceholder123456789"
    raw = f"issue report: {secret} " + "x" * 100
    bounded = sanitize_text(raw, max_length=34)
    assert "ghp_" not in bounded
    assert bounded.startswith("issue report:")


def test_sanitize_text_strips_directional_controls_preserving_unicode() -> None:
    arabic = "\u0645\u0631\u062d\u0628\u0627"
    assert sanitize_text(f"café \u202eabc\u202c \u2067{arabic}\u2069") == f"café abc {arabic}"


def test_recursive_redaction_handles_known_credential_spellings() -> None:
    secret = "fictional runtime key/1"
    source = "https://example.invalid/issues/1?page=2"
    result = scrub_json(
        {"events": [{"text": secret}, {"url": source}, {"headers": {"AuthorIZation": 42}}]},
        extra_secrets=iter([secret]),
    )
    assert result == {
        "events": [
            {"text": "[REDACTED]"},
            {"url": source},
            {"headers": {"AuthorIZation": "[REDACTED]"}},
        ]
    }
    assert "fictional%20runtime%20key%2F1" not in scrub_secrets(
        "...fictional%20runtime%20key%2F1", extra_secrets=[secret]
    )
