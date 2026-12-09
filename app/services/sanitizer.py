"""Text sanitization and prompt-injection defense utilities."""

import re

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_WHITESPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_INJECTION_TAG_RE = re.compile(
    r"</?\s*(system|assistant|user|instruction|prompt|untrusted_data)\s*>",
    re.IGNORECASE,
)


def sanitize_text(text: str, max_length: int = 2000) -> str:
    """Strip unsafe control characters, HTML tags, and excessive whitespace."""
    if not text:
        return ""
    cleaned = _CONTROL_CHARS_RE.sub("", text)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _MULTI_WHITESPACE_RE.sub(" ", cleaned)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    cleaned = cleaned.strip()
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip()
    return cleaned


def wrap_untrusted_text(label: str, value: str, max_length: int = 2000) -> str:
    """Wrap sanitized user text inside explicit XML-style data delimiters.

    Neutralizes embedded delimiter tags so user input cannot break out of the
    untrusted data block inside LLM prompts.
    """
    neutralized = _INJECTION_TAG_RE.sub("[redacted-tag]", value or "")
    sanitized = sanitize_text(neutralized, max_length=max_length)
    safe_label = re.sub(r"[^a-zA-Z0-9_-]", "_", label)
    return f'<untrusted_data field="{safe_label}">\n{sanitized}\n</untrusted_data>'
