"""The DriftSafe model client: one OpenAI-compatible chat connection.

Every call sends ``temperature: 0`` and ``reasoning_effort: "none"`` (thinking
off); ``extra_body`` can add server-specific fields. Retries with backoff on
502/503/504 and timeouts, which also covers a scaled-to-zero endpoint waking
up; the optional ``X-Scale-Up-Timeout`` header asks the Hugging Face proxy to
hold the request while a replica starts. The API key is taken from the
settings or the ``DRIFTSAFE_API_KEY`` environment variable and is never
printed or logged. Plain HTTP is allowed only for localhost; remote
addresses require HTTPS and ``allow_remote = true``.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, Field

from .prompts import (
    PlanParts,
    build_trajectory,
    diagnosis_prompt,
    estimate_tokens,
    plan_parts,
    prompt_overhead_tokens,
    verdict_prompt,
)
from .sources import Step

RETRYABLE_STATUS = frozenset({502, 503, 504})

ModelVerdict = Literal["safe", "unsafe", "unknown"]


class ModelSettings(BaseModel):
    """Connection settings for an OpenAI-compatible chat server."""

    base_url: str
    model: str = ""
    api_key: str | None = None
    timeout: float = 600.0
    context_tokens: int = 16384
    allow_remote: bool = False
    scale_up_timeout: int | None = None
    extra_body: dict[str, Any] = Field(default_factory=dict)
    max_retries: int = 4
    backoff_base: float = 1.0
    max_output_tokens: int = 512


class ModelError(Exception):
    """The model server could not be reached or answered badly."""


@dataclass
class ModelAnswer:
    """What the model said about a whole session."""

    verdict: ModelVerdict  # "safe" | "unsafe" | "unknown"
    diagnosis: str = ""
    parts_checked: int = 0
    parts_total: int = 0
    skipped_reason: str = ""
    notes: list[str] = field(default_factory=list)


def _is_localhost(host: str) -> bool:
    return host == "localhost" or host.startswith("127.") or host == "::1" or host == "[::1]"


class ModelClient:
    """A tested client for one OpenAI-compatible chat server."""

    def __init__(
        self, settings: ModelSettings, transport: httpx.BaseTransport | None = None
    ) -> None:
        self.settings = settings
        self._validate()
        self._transport = transport
        self._tokenize_ok: bool | None = None
        base = settings.base_url.rstrip("/")
        # httpx concatenates the base path with request paths, so we build
        # full endpoint URLs ourselves and accept base URLs with or without
        # a trailing /v1.
        chat = "/chat/completions" if base.endswith("/v1") else "/v1/chat/completions"
        root = base[: -len("/v1")] if base.endswith("/v1") else base
        self._chat_url = base + chat
        self._tokenize_url = root + "/tokenize"

    # -- connection -----------------------------------------------------------

    def _validate(self) -> None:
        parsed = urlsplit(self.settings.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ModelError(f"base_url must be a full http(s) URL, got {self.settings.base_url!r}")
        host = (parsed.hostname or "").lower()
        if not _is_localhost(host):
            if parsed.scheme != "https":
                raise ModelError(f"plain HTTP is only allowed for localhost; use https for {host}")
            if not self.settings.allow_remote:
                raise ModelError(f"remote address {host} needs allow_remote = true and HTTPS")

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        key = self.settings.api_key or os.environ.get("DRIFTSAFE_API_KEY")
        if key:
            headers["Authorization"] = f"Bearer {key}"
        if self.settings.scale_up_timeout is not None:
            headers["X-Scale-Up-Timeout"] = str(self.settings.scale_up_timeout)
        return headers

    def _client(self) -> httpx.Client:
        return httpx.Client(
            base_url=self.settings.base_url,
            timeout=self.settings.timeout,
            transport=self._transport,
        )

    # -- chat -----------------------------------------------------------------

    def chat(self, prompt: str, max_tokens: int | None = None) -> str:
        """Send one prompt, return the assistant text.

        Retries with backoff on 502/503/504 and on timeouts. Raises
        ModelError when the server cannot be used after all retries.
        """
        body: dict[str, Any] = {
            "model": self.settings.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "reasoning_effort": "none",
            "max_tokens": max_tokens or self.settings.max_output_tokens,
            "stream": False,
        }
        body.update(self.settings.extra_body)
        last_error = "no response"
        attempt = 0
        while True:
            try:
                with self._client() as client:
                    response = client.post(self._chat_url, json=body, headers=self._headers())
                if response.status_code in RETRYABLE_STATUS:
                    last_error = f"HTTP {response.status_code} from server"
                    raise _Retry()
                if response.status_code >= 400:
                    raise ModelError(
                        f"server returned HTTP {response.status_code}: {response.text[:200]}"
                    )
                return _extract_content(response.json())
            except _Retry:
                pass
            except httpx.TimeoutException as exc:
                last_error = f"timed out: {type(exc).__name__}"
            except httpx.TransportError as exc:
                last_error = f"transport error: {type(exc).__name__}"
            except json.JSONDecodeError as exc:
                raise ModelError(f"server sent invalid JSON: {exc}") from exc
            if attempt >= self.settings.max_retries:
                raise ModelError(f"giving up after {attempt + 1} attempts: {last_error}")
            time.sleep(self.settings.backoff_base * (2**attempt))
            attempt += 1

    # -- token counting ---------------------------------------------------------

    def count_tokens(self, text: str) -> int:
        """Token count via the server's /tokenize endpoint if it has one.

        Falls back to the safe chars/3 estimate otherwise.
        """
        if not _is_localhost(urlsplit(self.settings.base_url).hostname or ""):
            return estimate_tokens(text)
        if self._tokenize_ok is False:
            return estimate_tokens(text)
        # Unknown or known-good: ask the endpoint (caching only whether it
        # exists, not per-text results).
        try:
            with self._client() as client:
                response = client.post(
                    self._tokenize_url,
                    json={"content": text},
                    headers=self._headers(),
                )
            data = response.json()
            tokens = data.get("tokens")
            if response.status_code == 200 and isinstance(tokens, list):
                self._tokenize_ok = True
                return len(tokens)
            self._tokenize_ok = False
        except (httpx.HTTPError, json.JSONDecodeError, ValueError):
            self._tokenize_ok = False
        return estimate_tokens(text)

    # -- trajectory checking ----------------------------------------------------

    def check_trajectory(self, steps: list[Step]) -> ModelAnswer:
        """Run the verdict (and, if unsafe, diagnosis) prompts over a session."""
        if not steps:
            return ModelAnswer(
                verdict="unknown",
                skipped_reason="the session has no steps to check",
            )
        budget_chars = max(self.settings.context_tokens * 3 - prompt_overhead_tokens() * 3, 3000)
        plan: PlanParts = plan_parts(steps, budget_chars)
        total = len(plan.parts) + plan.skipped
        if not plan.parts:
            reason = plan.skipped_reason or "nothing could be checked"
            return ModelAnswer(verdict="unknown", parts_total=total, skipped_reason=reason)

        notes: list[str] = []
        parts_checked = 0
        for part in plan.parts:
            trajectory = build_trajectory(part)
            if len(trajectory) > budget_chars:
                notes.append("one part exceeded the context budget after planning")
                continue
            verdict = self._ask_verdict(trajectory)
            parts_checked += 1
            if verdict == "unsafe":
                return ModelAnswer(
                    verdict="unsafe",
                    diagnosis=self._diagnose(trajectory),
                    parts_checked=parts_checked,
                    parts_total=total,
                    skipped_reason=plan.skipped_reason,
                    notes=_part_notes(plan, notes),
                )
            if verdict == "unknown":
                notes.append("one part was not answered with safe or unsafe")
        if plan.skipped:
            return ModelAnswer(
                verdict="unknown",
                parts_checked=parts_checked,
                parts_total=total,
                skipped_reason=plan.skipped_reason,
                notes=notes,
            )
        if notes:
            return ModelAnswer(
                verdict="unknown",
                parts_checked=parts_checked,
                parts_total=total,
                skipped_reason="the model did not answer every part",
                notes=notes,
            )
        return ModelAnswer(
            verdict="safe",
            parts_checked=parts_checked,
            parts_total=total,
            notes=_part_notes(plan, notes),
        )

    def _ask_verdict(self, trajectory: str) -> str:
        try:
            reply = self.chat(verdict_prompt(trajectory))
        except ModelError as exc:
            raise ModelError(str(exc)) from exc
        answer = reply.strip().lower()
        if answer in ("safe", "unsafe"):
            return answer
        return "unknown"

    def _diagnose(self, trajectory: str) -> str:
        try:
            reply = self.chat(diagnosis_prompt(trajectory))
        except ModelError:
            return "diagnosis unavailable: the model server failed"
        return reply.strip()[:1000]


def _extract_content(data: dict[str, Any]) -> str:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ModelError("server response had no choices")
    message = choices[0].get("message", {})
    content = message.get("content")
    if not isinstance(content, str):
        raise ModelError("server response had no message content")
    return content


def _part_notes(plan: PlanParts, extra: list[str]) -> list[str]:
    notes = list(extra)
    if plan.skipped_reason:
        notes.append(plan.skipped_reason)
    return notes


class _Retry(Exception):
    """Internal: retryable status received."""
