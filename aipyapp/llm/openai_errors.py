#! /usr/bin/env python3
# -*- coding: utf-8 -*-

import json
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx
import openai

from ..i18n import T


INTERESTING_HEADERS = {
    'content-type',
    'retry-after',
    'x-request-id',
    'request-id',
    'x-acs-request-id',
    'traceparent',
}

FINISH_REASON_MAP = {
    'content_filter': ('content_filter', True, 'content_filter'),
    'sensitive': ('sensitive_content', True, 'sensitive_content'),
    'length': ('response_truncated', True, 'response_truncated'),
    'model_context_window_exceeded': (
        'context_overflow',
        False,
        'context_overflow',
    ),
    'network_error': ('provider_network_error', True, 'provider_network_error'),
}

AUTH_HINTS = ('unauthorized', 'authentication', 'invalid api key', 'api key')
BILLING_HINTS = (
    'insufficient quota',
    'insufficient balance',
    'billing',
    'credit balance',
    'insufficient credits',
    'quota exceeded',
)
# provider_error_code 精确匹配集合：无论 body 文本是否包含 hints，均视为不可重试
AUTH_ERROR_CODES = frozenset({
    'invalid_api_key',
    'account_deactivated',
    'permission_error',
})
BILLING_ERROR_CODES = frozenset({
    'billing_not_active',
    'insufficient_quota',
    'insufficient_user_quota',
})
RATE_LIMIT_HINTS = (
    'rate limit',
    'too many requests',
    'requests per minute',
    'tokens per minute',
    'requests per day',
    'throttl',
    '429',
)
OVERLOADED_HINTS = ('overloaded', 'server is busy', 'temporarily unavailable')
TIMEOUT_HINTS = ('timeout', 'timed out', 'deadline exceeded')
CONTEXT_HINTS = (
    'context window',
    'context length',
    'maximum context length',
    'maximum prompt length',  # e.g. Grok: "maximum prompt length is N but ... contains M tokens"
    'request_too_large',
    'prompt is too long',
    'context_window_exceeded',
    'model_context_window_exceeded',
    'context_length_exceeded',
    'input length exceeds',  # not the bare 'input length' -- too broad, would also
    # match e.g. "invalid input length for tools[0].name" (a schema error,
    # not an overflow)
    '上下文过长',
    '上下文超出',
    '上下文长度超',
    '超出最大上下文',
    '请压缩上下文',
)
RESPONSE_TRUNCATED_HINTS = (
    'finish_reason": "length"',
    "'finish_reason': 'length'",
    '"finish_reason":"length"',
    "'finish_reason':'length'",
    'reaching the length limit',
    'response was truncated',
    '达到长度上限被截断',
    '响应因达到长度上限被截断',
    '回复被截断',
    '输出长度上限',
)
INVALID_PARAMETER_HINTS = (
    'invalid parameter',
    'invalid_request_error',
    'invalid_parameter_error',
    'the content field is required',
    'required in messages',
)
NETWORK_HINTS = (
    'network error',
    'connection reset',
    'connection aborted',
    'connection error',
)
RETURNED_ERROR_RESPONSE_MESSAGES = frozenset({
    'Model service returned an error response',
    '模型服务返回异常响应',
    'モデルサービスが異常な応答を返しました',
})


@dataclass(slots=True)
class OpenAIErrorInfo:
    category: str
    message: str
    retryable: bool = False
    hint_key: str | None = None
    http_status: int | None = None
    provider_error_type: str | None = None
    provider_error_code: str | None = None
    finish_reason: str | None = None
    raw_message: str | None = None
    raw_body: str | None = None
    raw_headers: dict[str, str] = field(default_factory=dict)
    retry_after: float | None = None
    source: str | None = None

    def to_metadata(self) -> dict[str, Any]:
        metadata = asdict(self)
        return {key: value for key, value in metadata.items() if value not in (None, {}, '')}

    @classmethod
    def from_metadata(
        cls,
        metadata: dict[str, Any] | None,
        fallback_message: str = '',
        fallback_status: int | None = None,
    ) -> 'OpenAIErrorInfo':
        metadata = metadata or {}
        return cls(
            category=metadata.get('category', 'unknown_provider_error'),
            message=metadata.get('message', fallback_message),
            retryable=bool(metadata.get('retryable', False)),
            hint_key=metadata.get('hint_key'),
            http_status=metadata.get('http_status', fallback_status),
            provider_error_type=metadata.get('provider_error_type'),
            provider_error_code=metadata.get('provider_error_code'),
            finish_reason=metadata.get('finish_reason'),
            raw_message=metadata.get('raw_message', fallback_message),
            raw_body=metadata.get('raw_body'),
            raw_headers=metadata.get('raw_headers') or {},
            retry_after=metadata.get('retry_after'),
            source=metadata.get('source'),
        )


def classify_openai_exception(exc: Exception) -> OpenAIErrorInfo:
    response = getattr(exc, 'response', None)
    status_code = getattr(exc, 'status_code', None)
    headers = extract_headers(response or exc)
    error_payload = _extract_error_payload_from_response(response)
    raw_body = _extract_response_body_text(response)
    raw_message = _coalesce_message(error_payload, raw_body, str(exc))
    provider_error_type = _string_or_none(error_payload.get('type')) if error_payload else None
    provider_error_code = _string_or_none(error_payload.get('code')) if error_payload else None

    # Transport exception types take precedence over message-based fallbacks.
    if isinstance(exc, (openai.APITimeoutError, httpx.ReadTimeout, httpx.ConnectTimeout)):
        return OpenAIErrorInfo(
            category='timeout',
            message=_format_message('Model service request timed out', raw_message),
            retryable=True,
            hint_key='timeout',
            http_status=status_code,
            raw_message=raw_message,
            raw_body=raw_body,
            raw_headers=headers,
            retry_after=_parse_retry_after(headers),
            source='exception',
        )

    if isinstance(
        exc,
        (
            openai.APIConnectionError,
            httpx.ConnectError,
            httpx.RemoteProtocolError,
            httpx.ReadError,
        ),
    ):
        return OpenAIErrorInfo(
            category='provider_network_error',
            message=_format_message('Model service network error', raw_message),
            retryable=True,
            hint_key='provider_network_error',
            http_status=status_code,
            raw_message=raw_message,
            raw_body=raw_body,
            raw_headers=headers,
            retry_after=_parse_retry_after(headers),
            source='exception',
        )

    info = classify_openai_error(
        status_code=status_code,
        body_text=raw_message,
        headers=headers,
        error_payload=error_payload,
        source='exception',
    )
    if info is not None:
        info.raw_body = raw_body or info.raw_body
        return info

    return OpenAIErrorInfo(
        category='unknown_provider_error',
        message=_format_message('Model service request failed', raw_message),
        retryable=False,
        hint_key='unknown_provider_error',
        http_status=status_code,
        provider_error_type=provider_error_type,
        provider_error_code=provider_error_code,
        raw_message=raw_message,
        raw_body=raw_body,
        raw_headers=headers,
        retry_after=_parse_retry_after(headers),
        source='exception',
    )


def classify_openai_response(
    response: Any = None,
    *,
    finish_reason: str | None = None,
    error_payload: dict[str, Any] | None = None,
    body_text: str | None = None,
    choices_empty: bool = False,
    source: str = 'response',
) -> OpenAIErrorInfo | None:
    payload = _model_dump(response)
    headers = extract_headers(response)
    finish_reason = finish_reason or _extract_finish_reason(payload)
    error_payload = error_payload or _extract_error_payload(payload)

    status_code = None
    if payload and isinstance(payload.get('status_code'), int):
        status_code = payload.get('status_code')
    has_error_status = status_code is not None and status_code >= 400

    if (
        error_payload is None
        and finish_reason not in FINISH_REASON_MAP
        and not has_error_status
        and not choices_empty
    ):
        return None

    if body_text is None:
        body_text = _extract_body_text(payload)

    info = classify_openai_error(
        status_code=status_code,
        body_text=body_text,
        headers=headers,
        error_payload=error_payload,
        finish_reason=finish_reason,
        source=source,
    )
    if info is not None:
        return info

    if payload is None and not choices_empty:
        return None

    if choices_empty:
        raw_message = _coalesce_message(error_payload, body_text, 'OpenAI response has no choices')
        return OpenAIErrorInfo(
            category='unknown_provider_error',
            message=_format_message('Model service returned an empty response', raw_message),
            retryable=False,
            hint_key='unknown_provider_error',
            finish_reason=finish_reason,
            raw_message=raw_message,
            raw_body=body_text,
            raw_headers=headers,
            retry_after=_parse_retry_after(headers),
            source=source,
        )

    return None


def classify_openai_error(
    *,
    status_code: int | None = None,
    body_text: str | None = None,
    headers: dict[str, str] | None = None,
    error_payload: dict[str, Any] | None = None,
    finish_reason: str | None = None,
    source: str | None = None,
) -> OpenAIErrorInfo | None:
    headers = normalize_headers(headers)
    retry_after = _parse_retry_after(headers)
    provider_error_type = _string_or_none(error_payload.get('type')) if error_payload else None
    provider_error_code = _string_or_none(error_payload.get('code')) if error_payload else None
    raw_message = _coalesce_message(error_payload, body_text)
    lower = raw_message.lower()

    if finish_reason in FINISH_REASON_MAP:
        category, retryable, hint_key = FINISH_REASON_MAP[finish_reason]
        default_messages = {
            'content_filter': 'Model response was stopped by content filtering',
            'sensitive_content': 'Model response was stopped due to sensitive content',
            'response_truncated': 'Model response was truncated after reaching the length limit',
            'context_overflow': 'Request context exceeds the model context window',
            'provider_network_error': 'Network error occurred while streaming the model response',
        }
        return OpenAIErrorInfo(
            category=category,
            message=_format_message(default_messages[category], raw_message),
            retryable=retryable,
            hint_key=hint_key,
            http_status=status_code,
            provider_error_type=provider_error_type,
            provider_error_code=provider_error_code,
            finish_reason=finish_reason,
            raw_message=raw_message,
            raw_body=body_text,
            raw_headers=headers,
            retry_after=retry_after,
            source=source,
        )

    if status_code == 401 or (
        status_code == 403
        and (_contains_any(lower, AUTH_HINTS) or provider_error_code in AUTH_ERROR_CODES)
    ):
        return _build_error_info(
            category='auth_error',
            default_message='Model service authentication failed',
            retryable=False,
            hint_key='auth_error',
            status_code=status_code,
            raw_message=raw_message,
            raw_body=body_text,
            headers=headers,
            retry_after=retry_after,
            provider_error_type=provider_error_type,
            provider_error_code=provider_error_code,
            finish_reason=finish_reason,
            source=source,
        )

    if status_code == 402 or _contains_any(lower, BILLING_HINTS) or provider_error_code in BILLING_ERROR_CODES:
        return _build_error_info(
            category='billing_error',
            default_message='Model service billing or quota issue',
            retryable=False,
            hint_key='billing_error',
            status_code=status_code,
            raw_message=raw_message,
            raw_body=body_text,
            headers=headers,
            retry_after=retry_after,
            provider_error_type=provider_error_type,
            provider_error_code=provider_error_code,
            finish_reason=finish_reason,
            source=source,
        )

    if status_code == 429 or _contains_any(lower, RATE_LIMIT_HINTS):
        return _build_error_info(
            category='rate_limit',
            default_message='Model service rate limit exceeded',
            retryable=True,
            hint_key='rate_limit',
            status_code=status_code,
            raw_message=raw_message,
            raw_body=body_text,
            headers=headers,
            retry_after=retry_after,
            provider_error_type=provider_error_type,
            provider_error_code=provider_error_code,
            finish_reason=finish_reason,
            source=source,
        )

    if _contains_any(lower, OVERLOADED_HINTS):
        return _build_error_info(
            category='overloaded',
            default_message='Model service is temporarily overloaded',
            retryable=True,
            hint_key='overloaded',
            status_code=status_code,
            raw_message=raw_message,
            raw_body=body_text,
            headers=headers,
            retry_after=retry_after,
            provider_error_type=provider_error_type,
            provider_error_code=provider_error_code,
            finish_reason=finish_reason,
            source=source,
        )

    if _contains_any(lower, TIMEOUT_HINTS):
        return _build_error_info(
            category='timeout',
            default_message='Model service request timed out',
            retryable=True,
            hint_key='timeout',
            status_code=status_code,
            raw_message=raw_message,
            raw_body=body_text,
            headers=headers,
            retry_after=retry_after,
            provider_error_type=provider_error_type,
            provider_error_code=provider_error_code,
            finish_reason=finish_reason,
            source=source,
        )

    if _contains_any(lower, RESPONSE_TRUNCATED_HINTS):
        return _build_error_info(
            category='response_truncated',
            default_message='Model response was truncated after reaching the length limit',
            retryable=True,
            hint_key='response_truncated',
            status_code=status_code,
            raw_message=raw_message,
            raw_body=body_text,
            headers=headers,
            retry_after=retry_after,
            provider_error_type=provider_error_type,
            provider_error_code=provider_error_code,
            finish_reason='length',
            source=source,
        )

    if status_code == 413 or _contains_any(lower, CONTEXT_HINTS):
        return _build_error_info(
            category='context_overflow',
            default_message='Request context exceeds the model context window',
            retryable=False,
            hint_key='context_overflow',
            status_code=status_code,
            raw_message=raw_message,
            raw_body=body_text,
            headers=headers,
            retry_after=retry_after,
            provider_error_type=provider_error_type,
            provider_error_code=provider_error_code,
            finish_reason=finish_reason,
            source=source,
        )

    if (
        provider_error_code in {'invalid_parameter_error', 'invalid_request_error'}
        or provider_error_type == 'invalid_request_error'
        or _contains_any(lower, INVALID_PARAMETER_HINTS)
    ):
        return _build_error_info(
            category='provider_invalid_parameter',
            default_message='Model service parameter validation failed',
            retryable=False,
            hint_key='provider_invalid_parameter',
            status_code=status_code,
            raw_message=raw_message,
            raw_body=body_text,
            headers=headers,
            retry_after=retry_after,
            provider_error_type=provider_error_type,
            provider_error_code=provider_error_code,
            finish_reason=finish_reason,
            source=source,
        )

    if _contains_any(lower, NETWORK_HINTS):
        return _build_error_info(
            category='provider_network_error',
            default_message='Model service network error',
            retryable=True,
            hint_key='provider_network_error',
            status_code=status_code,
            raw_message=raw_message,
            raw_body=body_text,
            headers=headers,
            retry_after=retry_after,
            provider_error_type=provider_error_type,
            provider_error_code=provider_error_code,
            finish_reason=finish_reason,
            source=source,
        )

    if status_code is not None and status_code >= 500:
        return _build_error_info(
            category='server_error',
            default_message='Model service internal error',
            retryable=True,
            hint_key='server_error',
            status_code=status_code,
            raw_message=raw_message,
            raw_body=body_text,
            headers=headers,
            retry_after=retry_after,
            provider_error_type=provider_error_type,
            provider_error_code=provider_error_code,
            finish_reason=finish_reason,
            source=source,
        )

    if status_code is not None and status_code >= 400:
        return _build_error_info(
            category='provider_error',
            default_message='Model service request failed',
            retryable=False,
            hint_key='provider_error',
            status_code=status_code,
            raw_message=raw_message,
            raw_body=body_text,
            headers=headers,
            retry_after=retry_after,
            provider_error_type=provider_error_type,
            provider_error_code=provider_error_code,
            finish_reason=finish_reason,
            source=source,
        )

    if not error_payload and not raw_message and finish_reason:
        return _build_error_info(
            category='provider_error',
            default_message='Model service returned an error response',
            retryable=True,
            hint_key='provider_error',
            status_code=status_code,
            raw_message=raw_message,
            raw_body=body_text,
            headers=headers,
            retry_after=retry_after,
            provider_error_type=provider_error_type,
            provider_error_code=provider_error_code,
            finish_reason=finish_reason,
            source=source,
        )

    if error_payload or raw_message or finish_reason:
        return _build_error_info(
            category='unknown_provider_error',
            default_message='Model service returned an error response',
            retryable=_is_returned_error_response_message(raw_message),
            hint_key='unknown_provider_error',
            status_code=status_code,
            raw_message=raw_message,
            raw_body=body_text,
            headers=headers,
            retry_after=retry_after,
            provider_error_type=provider_error_type,
            provider_error_code=provider_error_code,
            finish_reason=finish_reason,
            source=source,
        )

    return None


def extract_headers(source: Any) -> dict[str, str]:
    headers = getattr(source, 'headers', None)
    if headers is None and hasattr(source, 'response'):
        headers = getattr(source.response, 'headers', None)
    if headers is None:
        return {}
    try:
        return {
            str(key).lower(): str(value)
            for key, value in headers.items()
            if str(key).lower() in INTERESTING_HEADERS
        }
    except (AttributeError, TypeError):
        return {}


def _extract_error_payload(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    if not payload:
        return None
    error = payload.get('error')
    return error if isinstance(error, dict) else None


def _extract_error_payload_from_response(response: Any) -> dict[str, Any] | None:
    payload = _model_dump(response)
    if payload:
        error = payload.get('error')
        if isinstance(error, dict):
            return error

    raw_body = _extract_response_body_text(response)
    if not raw_body:
        return None

    try:
        decoded = json.loads(raw_body)
    except (TypeError, ValueError):
        return None

    error = decoded.get('error')
    return error if isinstance(error, dict) else None


def _extract_finish_reason(payload: dict[str, Any] | None) -> str | None:
    if not payload:
        return None
    choices = payload.get('choices')
    if not isinstance(choices, list):
        return None
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        finish_reason = choice.get('finish_reason')
        if finish_reason:
            return str(finish_reason)
    return None


def _extract_body_text(payload: dict[str, Any] | None) -> str | None:
    if not payload:
        return None
    try:
        return json.dumps(payload, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(payload)


def _extract_response_body_text(response: Any) -> str | None:
    if response is None:
        return None
    text = getattr(response, 'text', None)
    if text:
        return str(text)
    payload = _model_dump(response)
    return _extract_body_text(payload)


def _model_dump(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    model_dump = getattr(value, 'model_dump', None)
    if callable(model_dump):
        try:
            dumped = model_dump(exclude_none=True)
            return dumped if isinstance(dumped, dict) else None
        except TypeError:
            dumped = model_dump()
            return dumped if isinstance(dumped, dict) else None
    return None


def normalize_headers(headers: dict[str, str] | None) -> dict[str, str]:
    if not headers:
        return {}
    return {str(key).lower(): str(value) for key, value in headers.items()}


def _parse_retry_after(headers: dict[str, str] | None) -> float | None:
    headers = normalize_headers(headers)
    retry_after = headers.get('retry-after')
    if retry_after is None:
        return None
    try:
        return float(retry_after)
    except (TypeError, ValueError):
        return None


def _string_or_none(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _coalesce_message(*values: Any) -> str:
    for value in values:
        if value is None:
            continue
        if isinstance(value, dict):
            message = value.get('message')
            if message:
                return str(message)
            try:
                return json.dumps(value, ensure_ascii=False)
            except (TypeError, ValueError):
                continue
        text = str(value).strip()
        if text:
            return text
    return ''


def _contains_any(text: str, hints: tuple[str, ...]) -> bool:
    return any(hint in text for hint in hints)


def _is_returned_error_response_message(message: str | None) -> bool:
    return bool(message and message.strip() in RETURNED_ERROR_RESPONSE_MESSAGES)


def _format_message(default_message: str, raw_message: str | None) -> str:
    localized_default_message = T(default_message)
    if not raw_message:
        return localized_default_message
    if raw_message == default_message:
        return localized_default_message
    if raw_message == localized_default_message:
        return raw_message
    return T('{}: {}', localized_default_message, raw_message)


def _build_error_info(
    *,
    category: str,
    default_message: str,
    retryable: bool,
    hint_key: str,
    status_code: int | None,
    raw_message: str | None,
    raw_body: str | None,
    headers: dict[str, str],
    retry_after: float | None,
    provider_error_type: str | None,
    provider_error_code: str | None,
    finish_reason: str | None,
    source: str | None,
) -> OpenAIErrorInfo:
    return OpenAIErrorInfo(
        category=category,
        message=_format_message(default_message, raw_message),
        retryable=retryable,
        hint_key=hint_key,
        http_status=status_code,
        provider_error_type=provider_error_type,
        provider_error_code=provider_error_code,
        finish_reason=finish_reason,
        raw_message=raw_message,
        raw_body=raw_body,
        raw_headers=headers,
        retry_after=retry_after,
        source=source,
    )
