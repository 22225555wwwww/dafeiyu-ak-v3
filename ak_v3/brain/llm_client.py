"""Single-model OpenCode LLM client pinned to opencode-go/deepseek-v4.1-flash.

HARD INVARIANTS:
- Strictly single-model: NEVER switches to ``deepseek-v4-pro`` or any secondary
  paid provider. On stall/deep-think, escalates ONLY via ``reasoning_effort="high"``
  on the exact same primary client & model.
- Discovers credentials from AstrBot ``cmd_config.json`` (preferred when present),
  filtering out disabled providers and non-chat providers (ASR/STT/TTS/embed/rerank),
  ranking ``preferred_provider_id`` > ``opencode.ai`` > other chat providers
  (NEVER preferring paid ``api.deepseek.com`` over ``opencode.ai``).
- Injects ``x-opencode-session: <uuid4>`` header whenever host is ``opencode.ai``
  or ``*.opencode.ai``.
- Redacts all API keys, Bearer tokens, and ``sk-*`` secrets before any logging or
  event emission.
"""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import threading
from typing import Any, Callable
from urllib.parse import urlsplit
import uuid

DEFAULT_PREFERRED_PROVIDER_ID = "opencode-go/deepseek-v4.1-flash"
DEFAULT_MODEL = "deepseek-v4.1-flash"
DEFAULT_ASTRBOT_PATHS = (
    Path("/astrbot-config/cmd_config.json"),
    Path("data/cmd_config.json"),
    Path("cmd_config.json"),
)

_NON_CHAT_PROVIDER_RE = re.compile(
    r"(?<![a-z0-9])(?:speech[\W_]*to[\W_]*text|text[\W_]*to[\W_]*speech"
    r"|(?:stt|tts|asr|embed)\d*(?![a-z0-9])|embedding|rerank)",
    re.IGNORECASE,
)

_CREDENTIAL_PATTERN_RE = re.compile(
    r"(\bbearer\s+|\b(?:x[-_])?api[-_ ]?key(?:\s+provided)?['\"]?\s*[:=]\s*['\"]?|"
    r"\bauthorization['\"]?\s*[:=]\s*['\"]?(?:bearer\s+)?)"
    r"(?!\[REDACTED\])[^\s'\",;\]}]+|\bsk-[A-Za-z0-9._*-]+",
    re.IGNORECASE,
)

_ENV_SECRET_NAMES = (
    "OPENAI_API_KEY",
    "DEEPSEEK_API_KEY",
    "OPENCODE_API_KEY",
    "ASTRBOT_API_KEY",
)


def redact_credentials(text: str, secrets: Iterable[str] = ()) -> str:
    """Redact explicit secrets, env API keys, Bearer tokens, and ``sk-*`` keys."""
    result = str(text or "")
    if not result:
        return ""

    known: set[str] = set()
    for secret in secrets:
        if isinstance(secret, str) and len(secret.strip()) >= 4:
            known.add(secret.strip())
    for env_name in _ENV_SECRET_NAMES:
        val = os.environ.get(env_name)
        if isinstance(val, str) and len(val.strip()) >= 4:
            known.add(val.strip())

    for token in sorted(known, key=len, reverse=True):
        result = result.replace(token, "[REDACTED]")

    result = _CREDENTIAL_PATTERN_RE.sub(
        lambda m: (m.group(1) or "") + "[REDACTED]",
        result,
    )
    return result


def _is_opencode_host(base_url: str | None) -> bool:
    if not base_url:
        return False
    try:
        host = (urlsplit(base_url).hostname or "").casefold()
    except ValueError:
        return False
    return host == "opencode.ai" or host.endswith(".opencode.ai")


def _extract_host(base_url: str | None) -> str:
    if not base_url:
        return ""
    try:
        return (urlsplit(base_url).hostname or "").casefold()
    except ValueError:
        return ""


@dataclass(frozen=True)
class DiscoveredProvider:
    provider_id: str
    api_key: str
    base_url: str | None
    model: str
    custom_extra_body: dict[str, Any] = field(default_factory=dict)
    default_headers: dict[str, str] = field(default_factory=dict)


def _extract_nonempty_key(*candidates: Any) -> str:
    for raw in candidates:
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, str) and item.strip():
                    return item.strip()
    return ""


def discover_astrbot_provider(
    *,
    config_path: Path | str | None = None,
    preferred_provider_id: str = DEFAULT_PREFERRED_PROVIDER_ID,
) -> DiscoveredProvider | None:
    """Discover the best chat provider from AstrBot ``cmd_config.json``."""
    explicit_env = os.environ.get("ASTRBOT_CONFIG_PATH", "").strip()
    if config_path is not None:
        candidates: tuple[Path, ...] = (Path(config_path),)
    elif explicit_env:
        candidates = (Path(explicit_env),)
    else:
        candidates = DEFAULT_ASTRBOT_PATHS

    config: dict[str, Any] | None = None
    for path in candidates:
        if path.is_file():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8-sig"))
                if isinstance(loaded, dict):
                    config = loaded
                    break
            except (OSError, json.JSONDecodeError):
                continue

    if not config:
        return None

    preferred = (
        os.environ.get("ASTRBOT_PROVIDER_ID", "").strip()
        or preferred_provider_id.strip()
        or DEFAULT_PREFERRED_PROVIDER_ID
    )

    sources = {
        row.get("id"): row
        for row in (config.get("provider_sources") or [])
        if isinstance(row, dict) and row.get("id")
    }

    choices: list[tuple[tuple[int, int, int, int], DiscoveredProvider]] = []
    for provider in (config.get("provider") or []):
        if not isinstance(provider, dict):
            continue
        if not provider.get("enable", True):
            continue

        provider_type = str(provider.get("provider_type") or "").strip().lower()
        if provider_type not in ("", "chat_completion"):
            continue

        if any(
            _NON_CHAT_PROVIDER_RE.search(str(provider.get(field, "") or ""))
            for field in ("type", "id", "model", "provider_source_id")
        ):
            continue

        source = sources.get(provider.get("provider_source_id"), provider)
        key = _extract_nonempty_key(
            source.get("key"),
            source.get("api_key"),
            provider.get("key"),
            provider.get("api_key"),
        )

        raw_model = provider.get("model")
        model = raw_model.strip() if isinstance(raw_model, str) else ""
        if not key or not model:
            continue

        base_url = source.get("api_base") or source.get("base_url") or provider.get("api_base") or provider.get("base_url")
        if base_url is not None and not isinstance(base_url, str):
            continue
        base_url_str = base_url.strip() if isinstance(base_url, str) and base_url.strip() else None

        host = _extract_host(base_url_str)
        pid = str(provider.get("id") or model).strip()

        exact_preferred = pid == preferred
        is_opencode = _is_opencode_host(base_url_str)
        is_paid_deepseek = host == "api.deepseek.com"
        is_flash = "flash" in model.lower()

        # Strict ranking:
        # 1. Exact preferred_provider_id match (e.g. opencode-go/deepseek-v4.1-flash)
        # 2. Any opencode.ai chat provider
        # 3. Non-paid-deepseek other chat providers (NEVER rank api.deepseek.com above opencode.ai)
        # 4. Flash model preference as tie-breaker
        rank = (
            0 if exact_preferred else 1,
            0 if is_opencode else 1,
            1 if is_paid_deepseek else 0,
            0 if is_flash else 1,
        )

        custom_extra = provider.get("custom_extra_body")
        extra_body = deepcopy(custom_extra) if isinstance(custom_extra, dict) else {}
        headers: dict[str, str] = {}
        if is_opencode:
            headers["x-opencode-session"] = str(uuid.uuid4())

        choices.append(
            (
                rank,
                DiscoveredProvider(
                    provider_id=pid,
                    api_key=key,
                    base_url=base_url_str,
                    model=model,
                    custom_extra_body=extra_body,
                    default_headers=headers,
                ),
            )
        )

    if not choices:
        return None

    choices.sort(key=lambda item: item[0])
    return choices[0][1]


class OpenCodeLLMClient:
    """Single-model OpenAI-compatible client pinned to opencode-go/deepseek-v4.1-flash."""

    def __init__(
        self,
        *,
        preferred_provider_id: str | None = None,
        config_path: Path | str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        custom_extra_body: dict[str, Any] | None = None,
        timeout_s: float = 90.0,
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.preferred_provider_id = (
            (preferred_provider_id or os.environ.get("ASTRBOT_PROVIDER_ID") or DEFAULT_PREFERRED_PROVIDER_ID).strip()
        )
        self._config_path = config_path
        self._explicit_api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
        self._explicit_base_url = base_url.strip() if isinstance(base_url, str) and base_url.strip() else None
        self._explicit_model = model.strip() if isinstance(model, str) and model.strip() else None
        self._explicit_extra_body = deepcopy(custom_extra_body) if isinstance(custom_extra_body, dict) else {}
        self.timeout_s = float(timeout_s)
        self._client_factory = client_factory

        self._client: Any = None
        self._client_lock = threading.Lock()
        self._api_key: str = ""
        self.provider_id: str = self.preferred_provider_id
        self.base_url: str | None = self._explicit_base_url
        self.model: str = self._explicit_model or DEFAULT_MODEL
        self.default_headers: dict[str, str] = {}
        self._custom_extra_body: dict[str, Any] = deepcopy(self._explicit_extra_body)

    def reconfigure(
        self,
        *,
        preferred_provider_id: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        """Reset cached OpenAI client so updated credentials/model take effect cleanly."""
        with self._client_lock:
            if preferred_provider_id is not None:
                self.preferred_provider_id = preferred_provider_id.strip() or DEFAULT_PREFERRED_PROVIDER_ID
            if api_key is not None:
                self._explicit_api_key = api_key.strip() or None
            if base_url is not None:
                self._explicit_base_url = base_url.strip() or None
            if model is not None:
                self._explicit_model = model.strip() or None
            self._client = None

    def _resolve_provider(self) -> DiscoveredProvider:
        if self._explicit_api_key:
            headers = {"x-opencode-session": str(uuid.uuid4())} if _is_opencode_host(self._explicit_base_url) else {}
            return DiscoveredProvider(
                provider_id=self.preferred_provider_id,
                api_key=self._explicit_api_key,
                base_url=self._explicit_base_url,
                model=self._explicit_model or DEFAULT_MODEL,
                custom_extra_body=deepcopy(self._explicit_extra_body),
                default_headers=headers,
            )

        # Prefer AstrBot config whenever present!
        astrbot_provider = discover_astrbot_provider(
            config_path=self._config_path,
            preferred_provider_id=self.preferred_provider_id,
        )
        if astrbot_provider is not None:
            return astrbot_provider

        # Fallback ONLY if explicitly configured via OPENAI_API_KEY + OPENAI_BASE_URL.
        env_key = os.environ.get("OPENAI_API_KEY", "").strip()
        env_base = (os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_API_BASE") or "").strip()
        if env_key and env_base:
            env_model = (os.environ.get("OPENAI_MODEL") or self._explicit_model or DEFAULT_MODEL).strip()
            headers = {"x-opencode-session": str(uuid.uuid4())} if _is_opencode_host(env_base) else {}
            return DiscoveredProvider(
                provider_id=self.preferred_provider_id,
                api_key=env_key,
                base_url=env_base,
                model=env_model,
                custom_extra_body=deepcopy(self._explicit_extra_body),
                default_headers=headers,
            )

        raise RuntimeError(
            "未找到可用的 OpenCode / AstrBot 对话模型配置（请检查 ASTRBOT_CONFIG_PATH 或 OPENAI_API_KEY + OPENAI_BASE_URL）"
        )

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        with self._client_lock:
            if self._client is not None:
                return self._client

            resolved = self._resolve_provider()
            self._api_key = resolved.api_key
            self.provider_id = resolved.provider_id
            self.base_url = resolved.base_url
            self.model = resolved.model
            self.default_headers = dict(resolved.default_headers)
            self._custom_extra_body = deepcopy(resolved.custom_extra_body)

            factory = self._client_factory
            if factory is None:
                from openai import OpenAI

                factory = OpenAI

            kwargs: dict[str, Any] = {
                "api_key": resolved.api_key,
                "base_url": resolved.base_url,
                "timeout": self.timeout_s,
                "max_retries": 0,
            }
            if self.default_headers:
                kwargs["default_headers"] = dict(self.default_headers)

            self._client = factory(**kwargs)
            return self._client

    def secrets_for_redaction(self) -> tuple[str, ...]:
        return (self._api_key,) if self._api_key else ()

    def redact(self, text: str) -> str:
        return redact_credentials(text, secrets=self.secrets_for_redaction())

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        deep_think: bool = False,
        max_tokens: int = 4096,
    ) -> Any:
        """Invoke the single primary chat model.

        When ``deep_think=True``, NEVER switches models — merges
        ``{"reasoning_effort": "high"}`` into ``extra_body`` on the exact same
        primary client and model.
        """
        client = self._ensure_client()

        request_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": int(max_tokens),
        }
        if tools:
            request_kwargs["tools"] = tools

        extra_body = deepcopy(self._custom_extra_body)
        if deep_think:
            extra_body["reasoning_effort"] = "high"
        if extra_body:
            request_kwargs["extra_body"] = extra_body

        try:
            return client.chat.completions.create(**request_kwargs)
        except Exception as exc:
            # Never leak raw API key / Bearer tokens in error messages.
            safe_msg = self.redact(str(exc))
            if deep_think and "reasoning_effort" in safe_msg.lower():
                fallback_kwargs = dict(request_kwargs)
                clean_extra = deepcopy(self._custom_extra_body)
                clean_extra.pop("reasoning_effort", None)
                if clean_extra:
                    fallback_kwargs["extra_body"] = clean_extra
                else:
                    fallback_kwargs.pop("extra_body", None)
                try:
                    return client.chat.completions.create(**fallback_kwargs)
                except Exception as fallback_exc:
                    safe_fb = self.redact(str(fallback_exc))
                    raise RuntimeError(
                        f"LLM 请求失败（{self.provider_id}/{self.model}）：{safe_fb}"
                    ) from None
            raise RuntimeError(f"LLM 请求失败（{self.provider_id}/{self.model}）：{safe_msg}") from None
