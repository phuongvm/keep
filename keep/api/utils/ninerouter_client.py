from __future__ import annotations

import dataclasses
import logging
import os
import re
from typing import Any, Callable, Mapping, Sequence

import requests

from keep.api.utils.ai_utils import get_ai_temperature_kwargs

logger = logging.getLogger(__name__)

DEFAULT_PRIMARY_BASE_URL = "http://10.8.0.10:20128/v1"
DEFAULT_STANDBY_BASE_URL = "http://10.8.0.53:20129/v1"
DEFAULT_NINEROUTER_MODEL = "cb-gemini-flash-high"

_UNTRUSTED_OPEN_TAG = "UNTRUSTED_ALERT_DATA"
_UNTRUSTED_CLOSE_RE = re.compile(r"</\s*UNTRUSTED_ALERT_DATA\s*>", re.IGNORECASE)

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Basic-auth credentials in URLs: https://user:pass@host
    (re.compile(r"(https?://[^/\s:@]+:)([^/\s@]+)(@)", re.IGNORECASE), r"\1<REDACTED>\3"),
    # Authorization: Bearer <token> or standalone Bearer <token>
    (
        re.compile(r"(\b(?:Authorization\s*:\s*)?Bearer\s+)([A-Za-z0-9._~+/=-]{8,})", re.IGNORECASE),
        r"\1<REDACTED>",
    ),
    # Header or kv pairs: X-API-KEY / api_key / password / secret / token
    (
        re.compile(
            r"(\b(?:x-api-key|api[_-]?key|secret|password|passwd|access[_-]?token|bot[_-]?token)\b"
            r"\s*[:=]\s*[\"']?)([^\s,\"';&]{4,})",
            re.IGNORECASE,
        ),
        r"\1<REDACTED>",
    ),
    # OpenAI / 9Router / Keep key prefixes
    (re.compile(r"\b(?:sk|rk|pk|kp)-[A-Za-z0-9_-]{12,}\b"), "<REDACTED>"),
    # Telegram bot tokens: <digits>:<30+ chars>
    (re.compile(r"\b\d{6,12}:[A-Za-z0-9_-]{25,}\b"), "<REDACTED>"),
    # JWT tokens
    (
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
        "<REDACTED>",
    ),
)


def strip_code_fence(text: str) -> str:
    """Unwrap surrounding triple-backtick markdown code fences (e.g. ```json ... ```)."""
    if not isinstance(text, str):
        return ""
    stripped = text.strip()
    if not stripped.startswith("```"):
        return text
    inner = stripped[3:]
    newline_idx = inner.find("\n")
    if newline_idx != -1:
        first_line = inner[:newline_idx].strip()
        if re.fullmatch(r"[A-Za-z0-9_+-]*", first_line):
            inner = inner[newline_idx + 1 :]
    elif inner.lower().startswith("json"):
        inner = inner[4:]
    inner = inner.strip()
    if inner.endswith("```"):
        inner = inner[:-3]
    return inner.strip()


def scrub_secrets(text: str, *, extra_secrets: Sequence[str] = ()) -> str:
    """Redact credentials, API keys, tokens, and URL passwords from arbitrary text."""
    if not text:
        return ""
    scrubbed = str(text)
    for secret in extra_secrets:
        if secret and len(secret) >= 4:
            scrubbed = scrubbed.replace(secret, "<REDACTED>")
    for pattern, replacement in _SECRET_PATTERNS:
        scrubbed = pattern.sub(replacement, scrubbed)
    return scrubbed


def fence_untrusted(label: str, text: str) -> str:
    """Scrub secrets and wrap untrusted alert/incident strings in anti-injection delimiters."""
    safe_label = re.sub(r"[^A-Za-z0-9_.:/-]", "_", str(label or "alert"))
    cleaned = scrub_secrets(str(text or ""))
    cleaned = _UNTRUSTED_CLOSE_RE.sub("[ESCAPED_UNTRUSTED_DELIMITER]", cleaned)
    return f'<{_UNTRUSTED_OPEN_TAG} label="{safe_label}">\n{cleaned}\n</{_UNTRUSTED_OPEN_TAG}>'


def _normalize_base_url(url: str) -> str:
    return url.strip().rstrip("/")


def resolve_candidates(
    candidates: Sequence[str] | str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """Resolve ordered 9Router candidate base URLs without duplicates."""
    environ = os.environ if env is None else env
    raw_items: list[str] = []
    if candidates is not None:
        if isinstance(candidates, str):
            raw_items.extend(part for part in candidates.split(","))
        else:
            raw_items.extend(str(item) for item in candidates)
    else:
        primary = (
            environ.get("OPENAI_BASE_URL")
            or environ.get("NINEROUTER_API_BASE")
            or DEFAULT_PRIMARY_BASE_URL
        )
        standby = environ.get("NINEROUTER_STANDBY_BASE") or DEFAULT_STANDBY_BASE_URL
        raw_items.extend([primary, standby])

    ordered: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        normalized = _normalize_base_url(item)
        if normalized and normalized not in seen:
            seen.add(normalized)
            ordered.append(normalized)
    return ordered


def resolve_api_key(
    api_key: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> str | None:
    if api_key:
        return api_key
    environ = os.environ if env is None else env
    return (
        environ.get("OPENAI_API_KEY")
        or environ.get("OPEN_AI_API_KEY")
        or environ.get("NINEROUTER_API_KEY")
        or None
    )


def resolve_model(
    model: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    if model:
        return model
    environ = os.environ if env is None else env
    return environ.get("OPENAI_MODEL_NAME") or DEFAULT_NINEROUTER_MODEL


@dataclasses.dataclass(frozen=True)
class RungAttempt:
    base_url: str
    status_code: int | None
    reason: str


class NineRouterError(RuntimeError):
    """Structured non-fatal error raised when all 9Router candidate rungs fail."""

    def __init__(self, message: str, attempts: Sequence[RungAttempt] = ()) -> None:
        self.attempts = list(attempts)
        super().__init__(message)


@dataclasses.dataclass(frozen=True)
class CompletionResult:
    content: str
    model: str
    base_url: str
    attempt_count: int
    usage: dict[str, Any] = dataclasses.field(default_factory=dict)
    raw_response: dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def stripped_content(self) -> str:
        return strip_code_fence(self.content)


class NineRouterClient:
    """Multi-rung 9Router OpenAI-compatible client with bounded timeouts and secret scrubbing."""

    def __init__(
        self,
        *,
        candidates: Sequence[str] | str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout_s: float | None = None,
        post_fn: Callable[..., requests.Response] | None = None,
    ) -> None:
        self.candidates = resolve_candidates(candidates)
        self.model = resolve_model(model)
        self._api_key = resolve_api_key(api_key)
        env_timeout = float(os.environ.get("NINEROUTER_TIMEOUT_SECONDS", "30.0"))
        self.timeout_s = max(0.1, float(timeout_s if timeout_s is not None else env_timeout))
        self._post_fn = post_fn or requests.post

    def complete_chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        candidates: Sequence[str] | str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        response_format: Mapping[str, Any] | None = None,
        timeout_s: float | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> CompletionResult:
        ladder = resolve_candidates(candidates) if candidates is not None else self.candidates
        if not ladder:
            raise NineRouterError("No 9Router candidate base URLs configured", attempts=[])

        effective_model = resolve_model(model) if model is not None else self.model
        effective_key = resolve_api_key(api_key) if api_key is not None else self._api_key
        effective_timeout = max(0.1, float(timeout_s if timeout_s is not None else self.timeout_s))
        extra_secrets = (effective_key,) if effective_key else ()

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if effective_key:
            headers["Authorization"] = f"Bearer {effective_key}"

        payload: dict[str, Any] = {
            "model": effective_model,
            "messages": [dict(m) for m in messages],
        }
        if response_format is not None:
            payload["response_format"] = dict(response_format)
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)
        if temperature is not None:
            payload.update(get_ai_temperature_kwargs(temperature))

        attempts: list[RungAttempt] = []
        for idx, base_url in enumerate(ladder, start=1):
            endpoint = f"{base_url}/chat/completions"
            try:
                response = self._post_fn(
                    endpoint,
                    headers=headers,
                    json=payload,
                    timeout=effective_timeout,
                )
            except requests.RequestException as exc:
                safe_reason = scrub_secrets(
                    f"{type(exc).__name__}: {exc}", extra_secrets=extra_secrets
                )
                attempts.append(
                    RungAttempt(base_url=base_url, status_code=None, reason=safe_reason)
                )
                logger.warning(
                    "9Router rung %s/%s (%s) connection failed: %s",
                    idx,
                    len(ladder),
                    base_url,
                    safe_reason,
                )
                continue

            if response.status_code >= 400:
                body_preview = scrub_secrets(
                    (response.text or "")[:300], extra_secrets=extra_secrets
                )
                safe_reason = f"HTTP {response.status_code}: {body_preview}"
                attempts.append(
                    RungAttempt(
                        base_url=base_url,
                        status_code=response.status_code,
                        reason=safe_reason,
                    )
                )
                logger.warning(
                    "9Router rung %s/%s (%s) returned HTTP %s",
                    idx,
                    len(ladder),
                    base_url,
                    response.status_code,
                )
                continue

            try:
                data = response.json()
            except ValueError as exc:
                safe_reason = scrub_secrets(
                    f"Invalid JSON payload: {exc}", extra_secrets=extra_secrets
                )
                attempts.append(
                    RungAttempt(
                        base_url=base_url,
                        status_code=response.status_code,
                        reason=safe_reason,
                    )
                )
                logger.warning(
                    "9Router rung %s/%s (%s) returned non-JSON payload",
                    idx,
                    len(ladder),
                    base_url,
                )
                continue

            choices = data.get("choices") if isinstance(data, dict) else None
            first_choice = choices[0] if isinstance(choices, list) and choices else None
            message = first_choice.get("message") if isinstance(first_choice, dict) else None
            content = message.get("content") if isinstance(message, dict) else None

            if content is None or not isinstance(content, str):
                finish_reason = (
                    first_choice.get("finish_reason")
                    if isinstance(first_choice, dict)
                    else None
                )
                safe_reason = f"Null or non-string message content (finish_reason={finish_reason!r})"
                attempts.append(
                    RungAttempt(
                        base_url=base_url,
                        status_code=response.status_code,
                        reason=safe_reason,
                    )
                )
                logger.warning(
                    "9Router rung %s/%s (%s) returned null content (finish_reason=%r)",
                    idx,
                    len(ladder),
                    base_url,
                    finish_reason,
                )
                continue

            raw_usage = data.get("usage") if isinstance(data, dict) else None
            usage = dict(raw_usage) if isinstance(raw_usage, dict) else {}
            return CompletionResult(
                content=content,
                model=str(data.get("model") or effective_model),
                base_url=base_url,
                attempt_count=idx,
                usage=usage,
                raw_response=data,
            )

        summary = "; ".join(f"{a.base_url} -> {a.reason}" for a in attempts)
        safe_summary = scrub_secrets(summary, extra_secrets=extra_secrets)
        raise NineRouterError(
            f"All {len(attempts)} 9Router candidate rungs failed: {safe_summary}",
            attempts=attempts,
        )


def complete_chat(
    messages: Sequence[Mapping[str, Any]],
    *,
    candidates: Sequence[str] | str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    response_format: Mapping[str, Any] | None = None,
    timeout_s: float | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> CompletionResult:
    """Execute a multi-rung 9Router chat completion request."""
    client = NineRouterClient(
        candidates=candidates,
        model=model,
        api_key=api_key,
        timeout_s=timeout_s,
    )
    return client.complete_chat(
        messages,
        response_format=response_format,
        timeout_s=timeout_s,
        max_tokens=max_tokens,
        temperature=temperature,
    )
