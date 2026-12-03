# SPDX-License-Identifier: GPL-3.0-or-later
"""LLM provider adapters for OpenAI, Anthropic, Google Gemini and
OpenAI-compatible endpoints.

The adapters deliberately avoid hard-coded model or effort lists:

* Model IDs are listed live from each provider's models endpoint. Users may
  also type any model ID by hand.
* Effort levels come from the provider when it reports them per model
  (Anthropic's Models API). Otherwise they are read from the installed SDK's
  type definitions (OpenAI ``ReasoningEffort``, Gemini ``ThinkingLevel``), so
  new levels appear when the SDK is upgraded.

SDKs are imported lazily so this module can be imported without them.
"""

from __future__ import annotations

import os
import typing
from dataclasses import dataclass, field
from importlib import metadata
from typing import Any, Dict, List, Optional

#: Effort value meaning "send no effort setting; use the provider's default".
EFFORT_DEFAULT = ""

# Only used to *order* levels for display. Availability always comes from the
# provider or the SDK; unknown levels are appended after the known ones.
_EFFORT_DISPLAY_ORDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

# Substrings of OpenAI model IDs that are not text-generation models. Listing
# is best-effort; any model ID can still be typed by hand.
_OPENAI_NON_TEXT_MARKERS = (
    "embedding",
    "moderation",
    "whisper",
    "tts",
    "transcribe",
    "dall-e",
    "image",
    "audio",
    "realtime",
    "sora",
    "babbage",
    "davinci",
)

DEFAULT_TIMEOUT_SECONDS = 300.0
DEFAULT_MAX_OUTPUT_TOKENS = 16000

#: Environment variable read when no Anthropic workspace ID is entered.
ANTHROPIC_WORKSPACE_ENV_VAR = "ANTHROPIC_WORKSPACE_ID"

# HTTP statuses google-genai retries (it does not retry unless asked to).
# 429 is left to the caller, which can honour the server's requested delay
# (google-genai's own backoff ignores it).
_GEMINI_RETRY_STATUS_CODES = (408, 500, 502, 503, 504)
_GEMINI_RETRY_ATTEMPTS = 5
# v1beta lists more models than v1 and supports thinking settings.
_GEMINI_API_VERSION = "v1beta"
# Phrases in a Gemini 400 meaning the model does not accept a system prompt.
_GEMINI_NO_SYSTEM_PROMPT_MARKERS = ("developer instruction is not enabled", "system instruction is not")


@dataclass(frozen=True)
class ProviderSpec:
    key: str
    label: str
    package: str
    env_vars: tuple
    api_key_required: bool = True
    uses_base_url: bool = False
    api_key_hint: str = ""
    uses_workspace_id: bool = False


#: Supported providers, keyed by the name passed to :func:`create_provider`.
PROVIDERS: Dict[str, ProviderSpec] = {
    "openai": ProviderSpec(
        key="openai",
        label="OpenAI",
        package="openai",
        env_vars=("OPENAI_API_KEY",),
        api_key_hint="sk-...",
    ),
    "anthropic": ProviderSpec(
        key="anthropic",
        label="Anthropic (Claude)",
        package="anthropic",
        env_vars=("ANTHROPIC_API_KEY",),
        api_key_hint="sk-ant-...",
        uses_workspace_id=True,
    ),
    "gemini": ProviderSpec(
        key="gemini",
        label="Google Gemini",
        package="google-genai",
        env_vars=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        api_key_hint="AIza...",
    ),
    "openai_compatible": ProviderSpec(
        key="openai_compatible",
        label="OpenAI-compatible endpoint (custom base URL)",
        package="openai",
        env_vars=("OPENAI_COMPATIBLE_API_KEY",),
        api_key_required=False,
        uses_base_url=True,
        api_key_hint="optional",
    ),
}


@dataclass
class ModelInfo:
    id: str
    display_name: str = ""
    #: Effort levels the provider reports for this model. ``None`` means the
    #: provider does not report them (see ``supports_effort``).
    effort_levels: Optional[List[str]] = None
    #: True/False when the provider reports effort/thinking support, else None.
    supports_effort: Optional[bool] = None
    details: Dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        if self.display_name and self.display_name != self.id:
            return f"{self.id}  ({self.display_name})"
        return self.id


@dataclass
class LLMRequest:
    model: str
    system_prompt: str
    user_prompt: str
    effort: str = EFFORT_DEFAULT
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS


@dataclass
class LLMResponse:
    text: str
    provider: str
    model_requested: str
    model_reported: str = ""
    response_id: str = ""
    stop_reason: str = ""
    usage: Dict[str, Any] = field(default_factory=dict)
    #: Generation settings actually sent (token limit, effort, thinking,
    #: temperature), for provenance.
    request_settings: Dict[str, Any] = field(default_factory=dict)


class LLMProviderError(Exception):
    """A provider call failed. ``category`` is one of: auth, rate_limit,
    connection, model, refusal, incomplete, dependency, other."""

    def __init__(self, message: str, category: str = "other", retryable: bool = False,
                 retry_after: Optional[float] = None):
        super().__init__(message)
        self.category = category
        self.retryable = retryable
        #: Seconds the provider asked the client to wait before retrying.
        self.retry_after = retry_after


def _parse_duration(value: Any) -> Optional[float]:
    """Parse "23s", "1.5", "23.4s" or a number into seconds."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if text.endswith("ms"):
        try:
            return float(text[:-2]) / 1000.0
        except ValueError:
            return None
    if text.endswith("s"):
        text = text[:-1]
    try:
        seconds = float(text)
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


def _retry_after_from_headers(exc: Exception) -> Optional[float]:
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if not headers:
        return None
    try:
        ms = headers.get("retry-after-ms")
        if ms is not None:
            return _parse_duration(f"{ms}ms")
        return _parse_duration(headers.get("retry-after"))
    except Exception:
        return None


def _retry_after_from_gemini(exc: Exception) -> Optional[float]:
    """Read google.rpc.RetryInfo.retryDelay from a Gemini error body."""
    details = getattr(exc, "details", None)
    if isinstance(details, dict):
        details = (details.get("error") or details).get("details")
    if not isinstance(details, list):
        return None
    for item in details:
        if isinstance(item, dict) and "retryDelay" in item:
            return _parse_duration(item["retryDelay"])
    return None


def sort_effort_levels(levels) -> List[str]:
    order = {name: i for i, name in enumerate(_EFFORT_DISPLAY_ORDER)}
    unique = list(dict.fromkeys(str(level) for level in levels if level))
    return sorted(unique, key=lambda name: (order.get(name, len(order)), unique.index(name)))


def sdk_version(package: str) -> str:
    """Installed version of a distribution, or an empty string."""
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return ""


def _import_error(spec: ProviderSpec, exc: Exception) -> LLMProviderError:
    return LLMProviderError(
        f"The '{spec.package}' Python package is required for {spec.label}. "
        f"Install it with: pip install {spec.package}  ({exc})",
        category="dependency",
    )


def _usage_dict(usage: Any) -> Dict[str, Any]:
    if usage is None:
        return {}
    for attr in ("model_dump", "to_dict"):
        fn = getattr(usage, attr, None)
        if callable(fn):
            try:
                data = fn()
                return {k: v for k, v in data.items() if isinstance(v, (int, float)) and v is not None}
            except Exception:
                pass
    return {}


class BaseProvider:
    """Common interface for all providers. Create instances with
    :func:`create_provider`."""

    spec: ProviderSpec

    def __init__(self, api_key: str = "", base_url: str = "", timeout: float = DEFAULT_TIMEOUT_SECONDS,
                 workspace_id: str = ""):
        self.api_key = (api_key or "").strip()
        self.base_url = (base_url or "").strip()
        self.workspace_id = (workspace_id or "").strip()
        self.timeout = timeout
        self._client = None
        self._model_cache: Dict[str, ModelInfo] = {}

    @property
    def key(self) -> str:
        return self.spec.key

    def list_models(self) -> List[ModelInfo]:
        """List the models available to this API key, sorted by ID."""
        models = self._list_models()
        self._model_cache.update({m.id: m for m in models})
        return sorted(models, key=lambda m: m.id)

    def fallback_effort_levels(self) -> List[str]:
        """Effort levels known to the installed SDK, for models whose provider
        does not report them."""
        return []

    def effort_levels_for(self, model_id: str) -> List[str]:
        """Effort levels to offer for ``model_id``: the provider-reported
        levels when known, otherwise :meth:`fallback_effort_levels`."""
        info = self._model_cache.get(model_id)
        if info is not None and info.effort_levels is not None:
            return list(info.effort_levels)
        if info is not None and info.supports_effort is False:
            return []
        return self.fallback_effort_levels()

    def effort_levels_reported(self, model_id: str) -> bool:
        """True when the provider reported this model's effort levels."""
        info = self._model_cache.get(model_id)
        return info is not None and info.effort_levels is not None

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Send one request. Raises :class:`LLMProviderError` on failure."""
        raise NotImplementedError

    def _list_models(self) -> List[ModelInfo]:
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# OpenAI (Responses API) and OpenAI-compatible endpoints (Chat Completions)
# --------------------------------------------------------------------------- #


def _translate_openai_error(exc: Exception, label: str) -> LLMProviderError:
    import openai

    if isinstance(exc, openai.AuthenticationError):
        return LLMProviderError(f"{label} authentication failed: {exc}. Check the API key.", "auth")
    if isinstance(exc, openai.PermissionDeniedError):
        return LLMProviderError(f"{label} denied access: {exc}", "auth")
    if isinstance(exc, openai.NotFoundError):
        return LLMProviderError(f"{label} model or endpoint not found: {exc}", "model")
    if isinstance(exc, openai.RateLimitError):
        return LLMProviderError(f"{label} rate limit or quota exceeded: {exc}", "rate_limit", retryable=True,
                                retry_after=_retry_after_from_headers(exc))
    if isinstance(exc, openai.BadRequestError):
        return LLMProviderError(f"{label} rejected the request: {exc}", "model")
    if isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError)):
        return LLMProviderError(f"Could not reach {label}: {exc}", "connection", retryable=True)
    if isinstance(exc, openai.APIStatusError):
        return LLMProviderError(f"{label} error ({exc.status_code}): {exc}", "other", retryable=exc.status_code >= 500,
                                retry_after=_retry_after_from_headers(exc))
    return LLMProviderError(f"{label} error: {exc}")


class OpenAIProvider(BaseProvider):
    spec = PROVIDERS["openai"]

    def _get_client(self):
        if self._client is None:
            try:
                import openai
            except ImportError as exc:  # pragma: no cover - dependency is required
                raise _import_error(self.spec, exc)
            kwargs: Dict[str, Any] = {"timeout": self.timeout}
            if self.api_key:
                kwargs["api_key"] = self.api_key
            if self.base_url:
                kwargs["base_url"] = self.base_url
            try:
                self._client = openai.OpenAI(**kwargs)
            except openai.OpenAIError as exc:
                raise LLMProviderError(f"{self.spec.label}: {exc}", "auth")
        return self._client

    def fallback_effort_levels(self) -> List[str]:
        try:
            from openai.types.shared import ReasoningEffort
        except Exception:
            return []
        values: List[str] = []
        for arg in typing.get_args(ReasoningEffort):
            values.extend(a for a in typing.get_args(arg) if isinstance(a, str))
            if isinstance(arg, str):
                values.append(arg)
        return sort_effort_levels(values)

    def _filter_model(self, model_id: str) -> bool:
        lowered = model_id.lower()
        return not any(marker in lowered for marker in _OPENAI_NON_TEXT_MARKERS)

    def _list_models(self) -> List[ModelInfo]:
        client = self._get_client()
        try:
            models = list(client.models.list())
        except Exception as exc:
            raise _translate_openai_error(exc, self.spec.label)
        result = []
        for m in models:
            model_id = getattr(m, "id", "")
            if model_id and self._filter_model(model_id):
                result.append(ModelInfo(id=model_id, details={"owned_by": getattr(m, "owned_by", "")}))
        return result

    def generate(self, request: LLMRequest) -> LLMResponse:
        client = self._get_client()
        kwargs: Dict[str, Any] = {
            "model": request.model,
            "instructions": request.system_prompt,
            "input": request.user_prompt,
            "max_output_tokens": request.max_output_tokens,
        }
        if request.effort:
            kwargs["reasoning"] = {"effort": request.effort}
        try:
            resp = client.responses.create(**kwargs)
        except Exception as exc:
            raise _translate_openai_error(exc, self.spec.label)
        status = getattr(resp, "status", "") or ""
        text = getattr(resp, "output_text", "") or ""
        if status == "incomplete" and not text:
            reason = getattr(getattr(resp, "incomplete_details", None), "reason", "") or "unknown"
            raise LLMProviderError(
                f"{self.spec.label} returned an incomplete response ({reason}). "
                "Try a lower effort level.",
                "incomplete",
            )
        return LLMResponse(
            text=text,
            provider=self.key,
            model_requested=request.model,
            model_reported=getattr(resp, "model", "") or "",
            response_id=getattr(resp, "id", "") or "",
            stop_reason=status,
            usage=_usage_dict(getattr(resp, "usage", None)),
            request_settings={
                "api": "responses",
                "max_output_tokens": kwargs["max_output_tokens"],
                "reasoning": kwargs.get("reasoning"),
                "temperature": None,
            },
        )


class OpenAICompatibleProvider(OpenAIProvider):
    """Any server that implements the OpenAI Chat Completions API (institutional
    gateways, vLLM, Ollama, LM Studio, LiteLLM, OpenRouter, ...)."""

    spec = PROVIDERS["openai_compatible"]

    def _get_client(self):
        if not self.base_url:
            raise LLMProviderError("Enter the base URL of the OpenAI-compatible endpoint.", "model")
        if self._client is None:
            try:
                import openai
            except ImportError as exc:  # pragma: no cover
                raise _import_error(self.spec, exc)
            # Local servers often need no key, but the SDK requires a value.
            api_key = self.api_key or next(
                (os.environ[v] for v in self.spec.env_vars if os.environ.get(v)), ""
            )
            self._client = openai.OpenAI(
                api_key=api_key or "not-needed",
                base_url=self.base_url,
                timeout=self.timeout,
            )
        return self._client

    def _filter_model(self, model_id: str) -> bool:
        return True

    def generate(self, request: LLMRequest) -> LLMResponse:
        client = self._get_client()
        kwargs: Dict[str, Any] = {
            "model": request.model,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
            "max_tokens": request.max_output_tokens,
        }
        if request.effort:
            kwargs["reasoning_effort"] = request.effort
        try:
            resp = client.chat.completions.create(**kwargs)
        except Exception as exc:
            raise _translate_openai_error(exc, self.spec.label)
        choices = getattr(resp, "choices", None) or []
        if not choices:
            raise LLMProviderError(f"{self.spec.label} returned no choices.", "other")
        choice = choices[0]
        text = getattr(getattr(choice, "message", None), "content", "") or ""
        return LLMResponse(
            text=text,
            provider=self.key,
            model_requested=request.model,
            model_reported=getattr(resp, "model", "") or "",
            response_id=getattr(resp, "id", "") or "",
            stop_reason=getattr(choice, "finish_reason", "") or "",
            usage=_usage_dict(getattr(resp, "usage", None)),
            request_settings={
                "api": "chat.completions",
                "max_tokens": kwargs["max_tokens"],
                "reasoning_effort": kwargs.get("reasoning_effort"),
                "temperature": None,
            },
        )


# --------------------------------------------------------------------------- #
# Anthropic (Claude)
# --------------------------------------------------------------------------- #


def _capability_supported(node: Any) -> bool:
    if node is None:
        return False
    if isinstance(node, dict):
        return bool(node.get("supported"))
    return bool(getattr(node, "supported", False))


def _as_dict(obj: Any) -> Dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    for attr in ("model_dump", "to_dict"):
        fn = getattr(obj, attr, None)
        if callable(fn):
            try:
                return fn()
            except Exception:
                pass
    return {}


def _anthropic_model_info(m: Any) -> ModelInfo:
    caps = _as_dict(getattr(m, "capabilities", None))
    effort_levels: Optional[List[str]] = None
    supports_effort: Optional[bool] = None
    adaptive = False
    if caps:
        effort = caps.get("effort") or {}
        supports_effort = bool(effort.get("supported"))
        effort_levels = sort_effort_levels(
            name for name, node in effort.items() if name != "supported" and _capability_supported(node)
        ) if supports_effort else []
        thinking = caps.get("thinking") or {}
        adaptive = _capability_supported((thinking.get("types") or {}).get("adaptive"))
    return ModelInfo(
        id=getattr(m, "id", ""),
        display_name=getattr(m, "display_name", "") or "",
        effort_levels=effort_levels,
        supports_effort=supports_effort,
        details={
            "adaptive_thinking": adaptive,
            "lifecycle": getattr(m, "lifecycle", None),
            "max_tokens": getattr(m, "max_tokens", None),
        },
    )


def _translate_anthropic_error(exc: Exception, label: str) -> LLMProviderError:
    import anthropic

    if isinstance(exc, anthropic.AuthenticationError):
        return LLMProviderError(f"{label} authentication failed: {exc}. Check the API key.", "auth")
    if isinstance(exc, anthropic.PermissionDeniedError):
        return LLMProviderError(f"{label} denied access: {exc}", "auth")
    if isinstance(exc, anthropic.NotFoundError):
        return LLMProviderError(f"{label} model not found: {exc}", "model")
    if isinstance(exc, anthropic.RateLimitError):
        return LLMProviderError(f"{label} rate limit exceeded: {exc}", "rate_limit", retryable=True,
                                retry_after=_retry_after_from_headers(exc))
    if isinstance(exc, anthropic.BadRequestError):
        return LLMProviderError(f"{label} rejected the request: {exc}", "model")
    if isinstance(exc, (anthropic.APIConnectionError, anthropic.APITimeoutError)):
        return LLMProviderError(f"Could not reach {label}: {exc}", "connection", retryable=True)
    if isinstance(exc, anthropic.APIStatusError):
        return LLMProviderError(f"{label} error ({exc.status_code}): {exc}", "other", retryable=exc.status_code >= 500,
                                retry_after=_retry_after_from_headers(exc))
    return LLMProviderError(f"{label} error: {exc}")


class AnthropicProvider(BaseProvider):
    spec = PROVIDERS["anthropic"]

    def _get_client(self):
        if self._client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise _import_error(self.spec, exc)
            kwargs: Dict[str, Any] = {"timeout": self.timeout}
            if self.api_key:
                kwargs["api_key"] = self.api_key
            # Keys created at the organization level (not inside a workspace)
            # must name the workspace on every request.
            workspace_id = self.workspace_id or os.environ.get(ANTHROPIC_WORKSPACE_ENV_VAR, "").strip()
            if workspace_id:
                kwargs["default_headers"] = {"anthropic-workspace-id": workspace_id}
            try:
                self._client = anthropic.Anthropic(**kwargs)
            except anthropic.AnthropicError as exc:
                raise LLMProviderError(f"{self.spec.label}: {exc}", "auth")
        return self._client

    def _list_models(self) -> List[ModelInfo]:
        client = self._get_client()
        try:
            models = list(client.models.list())
        except Exception as exc:
            raise _translate_anthropic_error(exc, self.spec.label)
        return [
            info for info in (_anthropic_model_info(m) for m in models)
            if info.id and info.details.get("lifecycle") != "retired"
        ]

    def _model_info(self, model_id: str) -> Optional[ModelInfo]:
        info = self._model_cache.get(model_id)
        if info is None:
            try:
                info = _anthropic_model_info(self._get_client().models.retrieve(model_id))
                self._model_cache[model_id] = info
            except Exception:
                return None
        return info

    def generate(self, request: LLMRequest) -> LLMResponse:
        client = self._get_client()
        kwargs: Dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_output_tokens,
            "system": request.system_prompt,
            "messages": [{"role": "user", "content": request.user_prompt}],
        }
        info = self._model_info(request.model)
        if info is not None and info.details.get("max_tokens"):
            kwargs["max_tokens"] = min(request.max_output_tokens, int(info.details["max_tokens"]))
        if request.effort:
            kwargs["output_config"] = {"effort": request.effort}
            # Some models run without thinking unless it is requested; adaptive
            # thinking lets the effort level govern reasoning depth.
            if info is not None and info.details.get("adaptive_thinking"):
                kwargs["thinking"] = {"type": "adaptive"}
        try:
            resp = client.messages.create(**kwargs)
        except Exception as exc:
            raise _translate_anthropic_error(exc, self.spec.label)
        stop_reason = getattr(resp, "stop_reason", "") or ""
        if stop_reason == "refusal":
            details = getattr(resp, "stop_details", None)
            category = getattr(details, "category", None) if details is not None else None
            raise LLMProviderError(
                f"{self.spec.label} declined the request"
                + (f" (category: {category})" if category else "")
                + ". Try a different model.",
                "refusal",
            )
        text = "".join(
            getattr(block, "text", "") for block in (getattr(resp, "content", None) or [])
            if getattr(block, "type", "") == "text"
        )
        if stop_reason == "max_tokens" and not text:
            raise LLMProviderError(
                f"{self.spec.label} ran out of output tokens before answering. Try a lower effort level.",
                "incomplete",
            )
        return LLMResponse(
            text=text,
            provider=self.key,
            model_requested=request.model,
            model_reported=getattr(resp, "model", "") or "",
            response_id=getattr(resp, "id", "") or "",
            stop_reason=stop_reason,
            usage=_usage_dict(getattr(resp, "usage", None)),
            request_settings={
                "api": "messages",
                "max_tokens": kwargs["max_tokens"],
                "output_config": kwargs.get("output_config"),
                "thinking": kwargs.get("thinking"),
                "temperature": None,
            },
        )


# --------------------------------------------------------------------------- #
# Google Gemini
# --------------------------------------------------------------------------- #


def _translate_gemini_error(exc: Exception, label: str) -> LLMProviderError:
    try:
        from google.genai import errors
    except ImportError:  # pragma: no cover
        errors = None
    code = getattr(exc, "code", None)
    if errors is not None and isinstance(exc, errors.APIError) and isinstance(code, int):
        if code in (401, 403):
            return LLMProviderError(f"{label} authentication failed: {exc}. Check the API key.", "auth")
        if code == 404:
            return LLMProviderError(f"{label} model not found: {exc}", "model")
        if code == 429:
            return LLMProviderError(f"{label} rate limit or quota exceeded: {exc}", "rate_limit", retryable=True,
                                    retry_after=_retry_after_from_gemini(exc))
        if code == 400:
            return LLMProviderError(f"{label} rejected the request: {exc}", "model")
        return LLMProviderError(f"{label} error ({code}): {exc}", "other", retryable=code >= 500)
    text = str(exc).lower()
    if "timed out" in text or "timeout" in text or "connect" in text:
        return LLMProviderError(f"Could not reach {label}: {exc}", "connection", retryable=True)
    return LLMProviderError(f"{label} error: {exc}")


class GeminiProvider(BaseProvider):
    spec = PROVIDERS["gemini"]

    def _get_client(self):
        if self._client is None:
            try:
                from google import genai
                from google.genai import types
            except ImportError as exc:
                raise _import_error(self.spec, exc)
            kwargs: Dict[str, Any] = {
                "http_options": types.HttpOptions(
                    api_version=_GEMINI_API_VERSION,
                    timeout=int(self.timeout * 1000),
                    retry_options=types.HttpRetryOptions(
                        attempts=_GEMINI_RETRY_ATTEMPTS,
                        http_status_codes=list(_GEMINI_RETRY_STATUS_CODES),
                    ),
                ),
            }
            if self.api_key:
                kwargs["api_key"] = self.api_key
            try:
                self._client = genai.Client(**kwargs)
            except Exception as exc:
                raise LLMProviderError(f"{self.spec.label}: {exc}", "auth")
        return self._client

    def fallback_effort_levels(self) -> List[str]:
        try:
            from google.genai import types
        except ImportError:
            return []
        return sort_effort_levels(
            member.value.lower()
            for member in types.ThinkingLevel
            if member.name != "THINKING_LEVEL_UNSPECIFIED"
        )

    def _list_models(self) -> List[ModelInfo]:
        client = self._get_client()
        try:
            models = list(client.models.list())
        except Exception as exc:
            raise _translate_gemini_error(exc, self.spec.label)
        result = []
        for m in models:
            actions = getattr(m, "supported_actions", None) or []
            if actions and "generateContent" not in actions:
                continue
            name = getattr(m, "name", "") or ""
            model_id = name[len("models/"):] if name.startswith("models/") else name
            if not model_id:
                continue
            thinking = getattr(m, "thinking", None)
            result.append(ModelInfo(
                id=model_id,
                display_name=getattr(m, "display_name", "") or "",
                effort_levels=None,
                supports_effort=thinking if isinstance(thinking, bool) else None,
            ))
        return result

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Models found to reject a system prompt; their instructions are sent
        # at the start of the user message instead.
        self._no_system_prompt_models: set = set()

    def generate(self, request: LLMRequest) -> LLMResponse:
        from google.genai import types

        client = self._get_client()
        config_kwargs: Dict[str, Any] = {
            "max_output_tokens": request.max_output_tokens,
            "response_mime_type": "application/json",
        }
        if request.effort:
            config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=request.effort)

        def call(inline_system: bool):
            kwargs = dict(config_kwargs)
            contents = request.user_prompt
            if inline_system:
                contents = f"{request.system_prompt}\n\n{request.user_prompt}"
            else:
                kwargs["system_instruction"] = request.system_prompt
            return client.models.generate_content(
                model=request.model, contents=contents, config=types.GenerateContentConfig(**kwargs),
            )

        inline_system = request.model in self._no_system_prompt_models
        try:
            try:
                resp = call(inline_system)
            except Exception as exc:
                message = str(exc).lower()
                if inline_system or not any(m in message for m in _GEMINI_NO_SYSTEM_PROMPT_MARKERS):
                    raise
                # Some models (e.g. Gemma and some previews) reject system
                # instructions; resend them as part of the user message.
                self._no_system_prompt_models.add(request.model)
                inline_system = True
                resp = call(inline_system)
        except Exception as exc:
            raise _translate_gemini_error(exc, self.spec.label)
        feedback = getattr(resp, "prompt_feedback", None)
        block_reason = getattr(feedback, "block_reason", None) if feedback is not None else None
        if block_reason:
            raise LLMProviderError(f"{self.spec.label} blocked the request ({block_reason}).", "refusal")
        candidates = getattr(resp, "candidates", None) or []
        finish = getattr(candidates[0], "finish_reason", "") if candidates else ""
        finish = str(getattr(finish, "value", finish) or "")
        try:
            text = resp.text or ""
        except Exception:
            text = ""
        if not text and finish == "MAX_TOKENS":
            raise LLMProviderError(
                f"{self.spec.label} ran out of output tokens before answering. Try a lower thinking level.",
                "incomplete",
            )
        return LLMResponse(
            text=text,
            provider=self.key,
            model_requested=request.model,
            model_reported=getattr(resp, "model_version", "") or "",
            response_id=getattr(resp, "response_id", "") or "",
            stop_reason=finish,
            usage=_usage_dict(getattr(resp, "usage_metadata", None)),
            request_settings={
                "api": "generate_content",
                "max_output_tokens": request.max_output_tokens,
                "response_mime_type": "application/json",
                "thinking_level": request.effort or None,
                "system_prompt_in_user_message": inline_system,
                "api_version": _GEMINI_API_VERSION,
                "temperature": None,
            },
        )


_PROVIDER_CLASSES = {
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
    "gemini": GeminiProvider,
    "openai_compatible": OpenAICompatibleProvider,
}


def create_provider(key: str, api_key: str = "", base_url: str = "",
                    timeout: float = DEFAULT_TIMEOUT_SECONDS, workspace_id: str = "") -> BaseProvider:
    """Create a provider by key (see :data:`PROVIDERS`). An empty ``api_key``
    lets the provider SDK read its environment variable. ``workspace_id`` is
    used by Anthropic only, for API keys not scoped to a workspace (falls back
    to the ``ANTHROPIC_WORKSPACE_ID`` environment variable)."""
    try:
        cls = _PROVIDER_CLASSES[key]
    except KeyError:
        raise LLMProviderError(f"Unknown LLM provider: {key!r}", "model")
    return cls(api_key=api_key, base_url=base_url, timeout=timeout, workspace_id=workspace_id)
