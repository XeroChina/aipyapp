#! /usr/bin/env python3
# -*- coding: utf-8 -*-

import ssl
import time
from typing import Any, Dict, cast
from collections import Counter

import httpx
import openai

from .base import (
    merge_headers,
    AIMessage,
    BaseClient,
    ErrorMessage,
    MessageRole,
    SteerPreemptController,
    StreamInterruptedMessage,
    ToolCall,
    ToolFunction,
)
from .openai_errors import classify_openai_response, classify_openai_exception, OpenAIErrorInfo
from .usage import normalize_usage


# https://platform.openai.com/docs/api-reference/chat/create
# https://api-docs.deepseek.com/api/create-chat-completion
class OpenAIBaseClient(BaseClient):
    """OpenAI compatible client"""

    DEFAULT_MAX_TOKENS_LIMIT = 65536
    MAX_TOKENS_LIMIT_MULTIPLIER = 8

    def effective_max_tokens_limit(self) -> int | None:
        """The most generation tokens a single attempt could ever ask for.

        Used both as the ceiling the truncation-retry doubling below climbs
        toward, and by callers (e.g. context compaction) that want to ask
        for this much up front in one request instead of relying on that
        doubling loop at all.
        """
        base = self.config.max_tokens
        if not base:
            return None
        configured_limit = self.config.max_tokens_limit
        if configured_limit is not None:
            return max(configured_limit, base)
        return min(base * self.MAX_TOKENS_LIMIT_MULTIPLIER, self.DEFAULT_MAX_TOKENS_LIMIT)

    def _next_truncation_max_tokens(self, current: int | None) -> int | None:
        base = self.config.max_tokens
        if not base:
            return None
        limit = self.effective_max_tokens_limit()
        return min((current or base) * 2, limit)

    def _get_request_kwargs_for_attempt(
        self,
        kwargs: dict[str, Any],
        attempt: int,
    ) -> dict[str, Any]:
        request_kwargs = dict(kwargs)
        if attempt <= 1:
            return request_kwargs

        extra_headers = dict(request_kwargs.get('extra_headers') or {})
        extra_headers['Aipy-model-switch'] = '1'
        request_kwargs['extra_headers'] = extra_headers
        return request_kwargs

    def get_api_params(self, **kwargs):
        disable_tools = kwargs.pop('disable_tools', False)
        omit_reasoning = kwargs.pop('omit_reasoning', False)

        # 对于 OpenAI 函数调用，如果 tools 参数存在，则默认要求 tool_choice
        # 为 required，并开启并行工具调用。
        if kwargs.get('tools') is not None:
            #kwargs.setdefault('tool_choice', 'required')
            kwargs.setdefault('parallel_tool_calls', True)

        params = super().get_api_params(**kwargs)

        # OpenAI 特定的流式选项
        if self.config.stream:
            params['stream_options'] = {'include_usage': True}

        params.update(self.config.extra_fields)
        params.update(kwargs)
        # Keep task-scoped metadata while allowing llm.json to add or override
        # OpenAI SDK's dedicated request extension fields.
        configured_extra_body = {
            **(self.config.extra_fields.get("extra_body") or {}),
            **self.config.extra_body,
        }
        if configured_extra_body or params.get("extra_body"):
            merged_extra_body = {
                **configured_extra_body,
                **(params.get("extra_body") or {}),
            }
            if omit_reasoning:
                merged_extra_body.pop("reasoning", None)
                merged_extra_body.pop("reasoning_effort", None)
            if merged_extra_body:
                params["extra_body"] = merged_extra_body
            else:
                params.pop("extra_body", None)
        if omit_reasoning:
            params.pop("reasoning_effort", None)
        # 请求头大小写不敏感，合并时按名称覆盖，避免同名请求头重复发送
        configured_extra_headers = merge_headers(
            self.config.extra_fields.get("extra_headers"),
            self.config.extra_headers,
        )
        if configured_extra_headers:
            params["extra_headers"] = merge_headers(
                params.get("extra_headers"),
                configured_extra_headers,
            )
        if disable_tools:
            params.pop('tools', None)
        if kwargs.get("max_completion_tokens") is not None:
            params["max_completion_tokens"] = kwargs["max_completion_tokens"]
            params.pop("max_tokens", None)
        elif "max_completion_tokens" in params:
            params.pop("max_tokens", None)

        return params

    def usable(self):
        return super().usable() and self.config.api_key

    def _get_client(self):
        verify = self.config.tls_verify
        if self.config.tls_legacy_server_connect:
            verify = ssl.create_default_context()
            if not self.config.tls_verify:
                verify.check_hostname = False
                verify.verify_mode = ssl.CERT_NONE
            verify.options |= ssl.OP_LEGACY_SERVER_CONNECT
        return openai.Client(api_key=self.config.api_key, base_url=self.base_url, timeout=self.config.timeout, http_client=httpx.Client(verify=verify))

    def _parse_usage(self, response) -> Counter:
        # 兼容 OpenAI 字段及部分网关的扁平缓存/推理字段
        return normalize_usage(response)

    def _parse_stream_response(self, response, stream_processor, *, preempt=None) -> AIMessage | ErrorMessage | StreamInterruptedMessage:
        usage = Counter()
        tool_calls_chunks = []
        finish_reason = None
        response_error = None
        interrupted = False
        with stream_processor as lm:
            try:
                for chunk in response:
                    if preempt is not None and preempt.is_interrupted():
                        interrupted = True
                        lm.interrupted = True
                        break
                    chunk_error = classify_openai_response(chunk, source='sse_chunk')
                    if chunk_error is not None and chunk_error.raw_message:
                        response_error = chunk_error.to_metadata()

                    if hasattr(chunk, 'usage') and chunk.usage is not None:
                        usage = self._parse_usage(chunk.usage)

                    if chunk.choices:
                        content = None
                        reason = False
                        delta = chunk.choices[0].delta
                        if chunk.choices[0].finish_reason:
                            finish_reason = chunk.choices[0].finish_reason

                        if delta.content:
                            content = delta.content
                        else:
                            # 兼容不同模型/服务返回的思考字段命名
                            # - reasoning_content: DeepSeek 等兼容服务常用字段
                            # - reasoning: OpenAI gpt-oss/vllm new release等推理模型官方字段（流式 delta.reasoning）
                            # 参考:
                            #   https://github.com/vllm-project/vllm/issues/27755
                            #   https://developers.openai.com/cookbook/articles/gpt-oss/handle-raw-cot#chat-completions-api
                            reasoning_content = getattr(delta, 'reasoning_content', None)
                            reasoning = getattr(delta, 'reasoning', None)
                            if reasoning_content:
                                reason = True
                                content = reasoning_content
                            elif reasoning:
                                reason = True
                                content = reasoning

                        if delta.tool_calls:
                            tool_calls_chunks.append(delta.tool_calls)

                        if content:
                            lm.process_chunk(content, reason=reason)
                    if preempt is not None and preempt.is_interrupted():
                        interrupted = True
                        lm.interrupted = True
                        break
            except Exception:
                if preempt is not None and preempt.is_interrupted():
                    interrupted = True
                    lm.interrupted = True
                else:
                    raise

        if interrupted or (preempt is not None and preempt.is_interrupted()):
            return StreamInterruptedMessage(
                content=lm.content,
                reason=lm.reason or None,
                usage=usage,
                emitted=bool(getattr(lm, "emitted", False)),
            )

        tool_calls = self._reconstruct_tool_calls(tool_calls_chunks)
        error_payload = None
        if response_error:
            error_payload = {
                'code': response_error.get('provider_error_code'),
                'type': response_error.get('provider_error_type'),
                'message': response_error.get('raw_message') or response_error.get('message'),
            }

        error_info = classify_openai_response(
            finish_reason=finish_reason,
            error_payload=error_payload,
            body_text=(response_error.get('raw_body') if response_error else None),
            choices_empty=not bool(lm.content or tool_calls),
            source='sse_aggregate',
        )
        # A pure length-truncation (no other, more specific error category)
        # is not converted to an ErrorMessage here: doing so used to discard
        # the partial content and tool-call fragments already received. It
        # is returned as a normal (if incomplete) AIMessage with
        # finish_reason='length' instead, so the caller can recover it
        # (Step-level continuation/compaction).
        if error_info is not None and error_info.category != 'response_truncated':
            return self._build_error_message(error_info, attempt=1)

        return AIMessage(role=MessageRole.ASSISTANT, content=lm.content, reason=lm.reason, finish_reason=finish_reason, usage=usage, tool_calls=tool_calls)

    def _reconstruct_tool_calls(self, tool_calls_chunks):
        if not tool_calls_chunks:
            return None

        tool_calls = {}
        for chunk in tool_calls_chunks:
            for tool_call in chunk:
                index = tool_call.index
                function = tool_call.function
                if index not in tool_calls:
                    tool_calls[index] = {'id': tool_call.id, 'type': tool_call.type or 'function', 'function': {'name': function.name, 'arguments': function.arguments}}
                    continue

                fn = tool_calls[index]['function']
                if function.name:
                    fn['name'] += function.name
                if function.arguments:
                    if fn['arguments'] is None:
                        fn['arguments'] = ''
                    fn['arguments'] += function.arguments

        result = []
        for index in sorted(tool_calls.keys()):
            tc = tool_calls[index]
            function = tc['function']
            tool_function = ToolFunction(name=function['name'])
            tool_function._arguments_text = function['arguments']
            tool_call = ToolCall(id=tc['id'], type=tc['type'], function=tool_function)
            result.append(tool_call)
        return result

    def _parse_response(self, response) -> AIMessage | ErrorMessage:
        choices = getattr(response, 'choices', None)
        error_info = classify_openai_response(
            response,
            choices_empty=not bool(choices),
            source='response',
        )
        # A pure length-truncation (no other, more specific error category)
        # is not converted to an ErrorMessage: doing so used to discard the
        # partial content and tool-call fragments already received. It is
        # returned as a normal (if incomplete) AIMessage with
        # finish_reason='length' instead, so the caller can recover it
        # (Step-level continuation/compaction).
        if error_info is not None and error_info.category != 'response_truncated':
            return self._build_error_message(error_info, attempt=1)

        message = response.choices[0].message
        # 兼容不同模型/服务返回的思考字段命名
        # - reasoning_content: DeepSeek 等兼容服务常用字段
        # - reasoning: OpenAI gpt-oss 等推理模型官方字段（message.reasoning）
        # 参考:
        #   https://github.com/vllm-project/vllm/issues/27755
        #   https://developers.openai.com/cookbook/articles/gpt-oss/handle-raw-cot#chat-completions-api
        reason = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None)
        finish_reason = response.choices[0].finish_reason
        return AIMessage(role=message.role, content=message.content, reason=reason, finish_reason=finish_reason, usage=self._parse_usage(response.usage), tool_calls=message.tool_calls)

    def get_completion(self, messages: list[Dict[str, Any]], **kwargs) -> AIMessage:
        if not self._client:
            self._client = self._get_client()
        if self._active_preempt is not None:
            if not self._active_preempt.begin_request(self._client):
                return None

        # 获取 API 参数
        api_params = self.get_api_params(**kwargs)
        model = api_params.pop('model')

        response = self._client.chat.completions.create(model=model, messages=cast(Any, messages), **api_params)
        return response

    def __call__(self, messages: list[Dict[str, Any]], stream_processor=None, **kwargs) -> AIMessage | ErrorMessage | StreamInterruptedMessage:
        # Popped here (not left in kwargs) so it never reaches
        # get_api_params()/the provider SDK. A caller that already computed
        # its own generation cap (e.g. context compaction sizing max_tokens
        # against its own window budget) sets this False so a truncated
        # reply fails once instead of this loop doubling max_tokens and
        # resending the full request up to _max_attempts() more times.
        allow_truncation_growth = kwargs.pop('allow_truncation_growth', True)
        steer_inbox = kwargs.pop('steer_inbox', None)
        messages = self._prepare_messages(messages)
        start = time.time()
        attempt = 0
        msg = None
        max_attempts = self._max_attempts()
        truncation_max_tokens = None
        requested_max_tokens = None
        usage_total = Counter()
        with SteerPreemptController(steer_inbox) as preempt:
            self._active_preempt = preempt
            try:
                for attempt in range(1, max_attempts + 1):
                    if preempt.is_interrupted():
                        return StreamInterruptedMessage(usage=usage_total)
                    try:
                        request_kwargs = self._get_request_kwargs_for_attempt(kwargs, attempt)
                        if truncation_max_tokens is not None:
                            request_kwargs['max_tokens'] = truncation_max_tokens
                        requested_max_tokens = (
                            request_kwargs.get('max_tokens')
                            or request_kwargs.get('max_completion_tokens')
                            or self.config.max_tokens
                        )
                        if not preempt.begin_request(self._client):
                            return StreamInterruptedMessage(usage=usage_total)
                        response = self.get_completion(messages, **request_kwargs)
                        if preempt.is_interrupted():
                            if response is not None:
                                preempt._safe_close(response)
                            if preempt.client_closed:
                                self._client = None
                            return StreamInterruptedMessage(usage=usage_total)
                        if not preempt.attach_response(response):
                            return StreamInterruptedMessage(usage=usage_total)
                        if self.config.stream:
                            sp = stream_processor() if callable(stream_processor) else stream_processor
                            try:
                                msg = self._parse_stream_response(response, sp, preempt=preempt)
                            except TypeError:
                                msg = self._parse_stream_response(response, sp)
                        else:
                            msg = self._parse_response(response)
                        usage_total.update(getattr(msg, 'usage', None) or {})
                        if isinstance(msg, StreamInterruptedMessage):
                            msg.usage = usage_total
                            return msg
                        if preempt.is_interrupted():
                            return StreamInterruptedMessage(
                                content=getattr(msg, 'content', '') or '',
                                reason=getattr(msg, 'reason', None),
                                usage=usage_total,
                            )
                        if getattr(msg, 'finish_reason', None) == 'length':
                            error_info = classify_openai_response(
                                finish_reason='length',
                                source='response',
                            )
                            next_max_tokens = (
                                self._next_truncation_max_tokens(truncation_max_tokens)
                                if allow_truncation_growth
                                else None
                            )
                            current_max_tokens = (
                                truncation_max_tokens or self.config.max_tokens
                            )
                            can_grow = (
                                next_max_tokens is not None
                                and next_max_tokens != current_max_tokens
                            )
                            if can_grow and self._should_continue_retry(error_info, attempt, preempt=preempt):
                                truncation_max_tokens = next_max_tokens
                                continue
                            if preempt.is_interrupted():
                                return StreamInterruptedMessage(usage=usage_total)
                        elif isinstance(msg, ErrorMessage):
                            error_info = self._error_info_from_message(msg)
                            next_max_tokens = None
                            if error_info.category == 'response_truncated':
                                next_max_tokens = (
                                    self._next_truncation_max_tokens(truncation_max_tokens)
                                    if allow_truncation_growth
                                    else None
                                )
                                current_max_tokens = (
                                    truncation_max_tokens or self.config.max_tokens
                                )
                                if (
                                    next_max_tokens is None
                                    or next_max_tokens == current_max_tokens
                                ):
                                    break
                            if self._should_continue_retry(error_info, attempt, preempt=preempt):
                                if next_max_tokens is not None:
                                    truncation_max_tokens = next_max_tokens
                                continue
                            if preempt.is_interrupted():
                                return StreamInterruptedMessage(usage=usage_total)
                        break
                    except openai.APIStatusError as e:
                        if preempt.is_interrupted():
                            if preempt.client_closed:
                                self._client = None
                            return StreamInterruptedMessage(usage=usage_total)
                        error_info = classify_openai_exception(e)
                        if self._should_continue_retry(error_info, attempt, preempt=preempt):
                            continue
                        if preempt.is_interrupted():
                            return StreamInterruptedMessage(usage=usage_total)
                        self.log.exception(f"{self.name} API call failed with status code {e.status_code}", e=e)
                        return self._build_error_message(error_info, attempt)
                    except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ReadTimeout, httpx.ConnectTimeout, httpx.HTTPStatusError, httpx.ConnectError, openai.APIConnectionError, openai.APITimeoutError) as e:
                        if preempt.is_interrupted():
                            if preempt.client_closed:
                                self._client = None
                            return StreamInterruptedMessage(usage=usage_total)
                        error_info = classify_openai_exception(e)
                        if self._should_continue_retry(error_info, attempt, preempt=preempt):
                            continue
                        if preempt.is_interrupted():
                            return StreamInterruptedMessage(usage=usage_total)
                        self.log.exception(f"{self.name} API call failed after {attempt} attempt(s)", e=e)
                        return self._build_error_message(error_info, attempt)
                    except Exception as e:
                        if preempt.is_interrupted():
                            if preempt.client_closed:
                                self._client = None
                            return StreamInterruptedMessage(usage=usage_total)
                        error_info = classify_openai_exception(e)
                        self.log.exception(f"{self.name} API call encountered non-retryable error on attempt {attempt}", e=e)
                        return self._build_error_message(error_info, attempt)
                    finally:
                        preempt.clear_active()
                        if preempt.client_closed:
                            self._client = None
            finally:
                self._active_preempt = None

        assert msg is not None

        if isinstance(msg, ErrorMessage):
            return self._build_error_message(OpenAIErrorInfo.from_metadata(msg.metadata, fallback_message=msg.content, fallback_status=msg.status_code), attempt)

        elapsed = int(time.time() - start)
        retries = attempt - 1
        usage_total['time'] = elapsed
        usage_total['retries'] = retries
        msg.cumulative_usage = usage_total
        msg.usage['time'] = elapsed
        msg.usage['retries'] = retries
        if requested_max_tokens:
            # Step uses the final attempt's actual request limit to
            # distinguish output-bound length finishes from a full window.
            msg.requested_max_tokens = int(requested_max_tokens)
        # 只返回工具调用（无正文）是正常回复，不算空响应
        if not msg.content and not getattr(msg, 'tool_calls', None):
            self.log.warning("Got empty LLM response")
        return msg

    def _error_info_from_message(self, message: ErrorMessage) -> OpenAIErrorInfo:
        return OpenAIErrorInfo.from_metadata(
            message.metadata,
            fallback_message=message.content,
            fallback_status=message.status_code,
        )

    def _should_continue_retry(
        self,
        error_info: OpenAIErrorInfo,
        attempt: int,
        *,
        preempt: SteerPreemptController | None = None,
    ) -> bool:
        """Return whether the caller should continue into the next retry attempt."""
        if preempt is not None and preempt.is_interrupted():
            return False
        if self._can_retry_attempt(error_info, attempt):
            delay = self._get_retry_delay(error_info, attempt)
            self._log_retry(
                attempt,
                RuntimeError(error_info.message),
                delay=delay,
                will_retry=True,
            )
            if preempt is not None:
                return not preempt.wait_retry(delay)
            time.sleep(delay)
            return True

        if error_info.retryable:
            self._log_retry(
                attempt,
                RuntimeError(error_info.message),
                will_retry=False,
            )
        return False

    def _can_retry_attempt(self, error_info: OpenAIErrorInfo, attempt: int) -> bool:
        return error_info.retryable and attempt < self._max_attempts()

    def _max_attempts(self) -> int:
        return max(1, self._retry.max_attempts)

    def _get_retry_delay(self, error_info: OpenAIErrorInfo, attempt: int) -> float:
        if error_info.retry_after is not None and error_info.retry_after >= 0:
            return error_info.retry_after
        return self._retry.backoff(attempt)

    def _build_error_message(self, error_info: OpenAIErrorInfo, attempt: int) -> ErrorMessage:
        metadata = error_info.to_metadata()
        metadata['attempts'] = attempt
        return ErrorMessage(content=error_info.message, status_code=error_info.http_status, metadata=metadata)
