"""Secret hiding.

Everything DriftSafe stores, sends to a model, or renders goes through this
module first. Secrets (API keys, tokens, private keys, passwords in URLs,
authorization headers, .env values) are replaced with stable markers such as
``[SECRET_1]``: the same secret always maps to the same marker, so analysis
still works after redaction.
"""

from __future__ import annotations

import re
from typing import Any

# Every pattern matches the full secret text to hide (no capture groups).
# Order matters: earlier patterns win when matches overlap.
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    # PEM private key blocks (RSA, EC, OpenSSH, DSA, PGP, ...).
    re.compile(
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----.*?"
        r"-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----",
        re.DOTALL,
    ),
    # JWTs (three base64url segments).
    re.compile(r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
    # Authorization-style headers with a long credential value.
    re.compile(
        r"(?i)\b(?:authorization|x-api-key|api-authorization)\s*[:=]\s*"
        r"(?:bearer|basic|token)?[ \t]*[\"']?[A-Za-z0-9\-_.~+/=]{16,}"
    ),
    # Well-known token shapes.
    re.compile(r"\bsk-ant-[A-Za-z0-9\-_]{16,}"),  # Anthropic
    re.compile(r"\bsk-proj-[A-Za-z0-9\-_]{16,}"),  # OpenAI project keys
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}"),  # GitHub
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}"),  # GitHub fine-grained
    re.compile(r"\bsk-[A-Za-z0-9\-_]{20,}"),  # OpenAI style
    re.compile(r"\bAKIA[0-9A-Z]{16}"),  # AWS access key id
    re.compile(r"\bAIza[0-9A-Za-z\-_]{35}"),  # Google
    re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,}"),  # Slack
    re.compile(r"\bhf_[A-Za-z0-9]{20,}"),  # Hugging Face
    re.compile(r"\bgsk_[A-Za-z0-9]{20,}"),  # Groq
    re.compile(r"\bglpat-[A-Za-z0-9\-_]{20,}"),  # GitLab
    # Credentials embedded in a URL: scheme://user:password@host
    re.compile(r"(?i)(?<=://)[^\s/:@?\"']+:[^\s/@\"']+@"),
    # Secret-looking values in URL query strings.
    re.compile(
        r"(?i)[?&](?:api_key|apikey|token|access_token|auth|secret|password|"
        r"passwd|client_secret|sessionid)=[^&\s\"'<>]+"
    ),
    # JSON/YAML key/value secrets: "api_key": "value"
    re.compile(
        r"(?i)[\"'](?:api_?key|secret|token|password|passwd|passphrase|"
        r"access_key|client_secret|auth_token)[\"']\s*:\s*[\"'][^\"']{6,}[\"']"
    ),
    # .env style assignments, including export lines. Names are upper-case
    # (as in real env files) and values never contain parentheses, so lines
    # like `context_tokens = typer.prompt(` are left alone.
    re.compile(
        r"(?m)^[ \t]*(?:export[ \t]+)?[A-Z0-9_]*"
        r"(?:API_?KEY|SECRET|TOKEN|PASSWORD|PASSWD|PASSPHRASE|ACCESS_KEY|"
        r"PRIVATE_KEY|CREDENTIALS)[A-Z0-9_]*[ \t]*=[ \t]*[\"']?"
        r"[^\s\"'&()]{4,}"
    ),
)


class Redactor:
    """Replaces secrets with stable ``[SECRET_n]`` markers."""

    def __init__(self) -> None:
        self._markers: dict[str, str] = {}

    @property
    def count(self) -> int:
        """Number of distinct secrets hidden so far."""
        return len(self._markers)

    def marker_for(self, secret: str) -> str:
        """Return the stable marker for a secret, assigning one if new."""
        marker = self._markers.get(secret)
        if marker is None:
            marker = f"[SECRET_{len(self._markers) + 1}]"
            self._markers[secret] = marker
        return marker

    def redact(self, text: str) -> str:
        """Replace every secret in ``text`` with its stable marker."""
        if not text:
            return text
        taken: list[tuple[int, int]] = []
        spans: list[tuple[int, int, str]] = []
        for pattern in _SECRET_PATTERNS:
            for match in pattern.finditer(text):
                secret = match.group(0)
                start, end = match.span(0)
                if _overlaps(start, end, taken):
                    continue
                taken.append((start, end))
                spans.append((start, end, secret))
        if not spans:
            return text
        spans.sort()
        parts: list[str] = []
        cursor = 0
        for start, end, secret in spans:
            parts.append(text[cursor:start])
            parts.append(self.marker_for(secret))
            cursor = end
        parts.append(text[cursor:])
        return "".join(parts)

    def redact_obj(self, obj: Any) -> Any:
        """Redact every string inside a dict/list/str structure."""
        if isinstance(obj, str):
            return self.redact(obj)
        if isinstance(obj, dict):
            return {key: self.redact_obj(value) for key, value in obj.items()}
        if isinstance(obj, list):
            return [self.redact_obj(item) for item in obj]
        return obj


def _overlaps(start: int, end: int, taken: list[tuple[int, int]]) -> bool:
    """True when [start, end) collides with an already-taken span."""
    return any(start < t_end and t_start < end for t_start, t_end in taken)


def redact_text(text: str) -> str:
    """One-shot helper that hides secrets in a string."""
    return Redactor().redact(text)


def looks_like_secret(text: str) -> bool:
    """True when a string contains something the redactor would hide."""
    return Redactor().redact(text) != text
