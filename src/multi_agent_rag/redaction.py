"""Redaction for logs/traces: secrets and PII never leave the process by default."""
from __future__ import annotations

import hashlib
import re

_PATTERNS = [
    (re.compile(r"sk-[A-Za-z0-9_\-]{8,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"Bearer\s+[A-Za-z0-9._\-]+", re.I), "Bearer [REDACTED]"),
    (re.compile(r"eyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+"), "[REDACTED_JWT]"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    (re.compile(r"\b(?:\d[ -]?){13,16}\b"), "[REDACTED_CARD]"),
    (re.compile(r"(?i)(password|api[_-]?key|secret|token)\s*[:=]\s*\S+"), r"\1=[REDACTED]"),
]


def redact(text: str) -> str:
    for pat, repl in _PATTERNS:
        text = pat.sub(repl, text)
    return text


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def content_attrs(prefix: str, text: str, capture: bool) -> dict:
    """Trace attributes for content: hash+length by default, redacted text only if opted in."""
    attrs = {f"{prefix}.hash": hash_text(text), f"{prefix}.length": len(text)}
    if capture:
        attrs[f"{prefix}.content"] = redact(text)[:2000]
    return attrs
