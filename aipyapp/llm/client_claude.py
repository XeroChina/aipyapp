#! /usr/bin/env python3
# -*- coding: utf-8 -*-

from typing import Any, Dict
from collections import Counter

from .base import BaseClient, MessageRole, AIMessage, StreamInterruptedMessage, merge_headers
from .usage import normalize_usage

# https://docs.anthropic.com/en/api/messages
class ClaudeClient(BaseClient):
    MODEL = "claude-sonnet-4.5"
    ENV_API_KEY = "ANTHROPIC_API_KEY"
    #PARAMS = {'thinking': {'type': 'enabled', 'budget_tokens': 1024}}

    def __init__(self, config):
        super().__init__(config)
        self._system_prompt = None

    def _get_client(self):
        import anthropic
        return anthropic.Anthropic(api_key=self.config.api_key, timeout=self.config.timeout)

    def usable(self):
        return super().usable() and self.config.api_key
    
    def _parse_usage(self, response):
        # Anthropic 的缓存 token 独立于 input_tokens，由 normalize_usage() 映射
        return normalize_usage(response.usage)

    def _parse_stream_response(self, response, stream_processor, *, preempt=None):
        usage = Counter()
        interrupted = False

        def _merge_stream_usage(payload):
            # message_start 上报输入/缓存量，message_delta 上报最终输出量；
            # 两者均为累计值，按字段取最大值以免相互覆盖
            normalized = normalize_usage(payload)
            for key, value in normalized.items():
                usage[key] = max(usage.get(key, 0), value)
            usage['total_tokens'] = usage.get('input_tokens', 0) + usage.get('output_tokens', 0)

        with stream_processor as lm:
            try:
                for event in response:
                    if preempt is not None and preempt.is_interrupted():
                        interrupted = True
                        lm.interrupted = True
                        break
                    if hasattr(event, 'delta') and hasattr(event.delta, 'text') and event.delta.text:
                        content = event.delta.text
                        lm.process_chunk(content)
                    elif hasattr(event, 'message') and hasattr(event.message, 'usage') and event.message.usage:
                        _merge_stream_usage(event.message.usage)
                    elif hasattr(event, 'usage') and event.usage:
                        _merge_stream_usage(event.usage)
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

        usage['total_tokens'] = usage['input_tokens'] + usage['output_tokens']
        if interrupted or (preempt is not None and preempt.is_interrupted()):
            return StreamInterruptedMessage(
                content=lm.content,
                reason=lm.reason or None,
                usage=usage,
                emitted=bool(getattr(lm, "emitted", False)),
            )
        return AIMessage(content=lm.content, usage=usage)

    def _parse_response(self, response):
        content = response.content[0].text
        role = response.role
        return AIMessage(role=role, content=content, usage=self._parse_usage(response))
    
    def _prepare_messages(self, messages):
        if messages[0]['role'] == MessageRole.SYSTEM:
            self._system_prompt = messages[0]['content']
            messages = messages[1:]
        return messages

    def get_api_params(self, **kwargs):
        params = super().get_api_params(**kwargs)

        # Claude 特定的参数
        if self._system_prompt:
            params['system'] = self._system_prompt

        # 处理 extra_headers
        extra_headers = merge_headers(kwargs.pop('extra_headers', None), self.config.extra_headers)
        if extra_headers:
            params['extra_headers'] = extra_headers

        return params

    def get_completion(self, messages: list[Dict[str, Any]], **kwargs) -> AIMessage:
        if not self._client:
            self._client = self._get_client()
        if self._active_preempt is not None:
            if not self._active_preempt.begin_request(self._client):
                return None

        # 获取 API 参数
        api_params = self.get_api_params(**kwargs)

        message = self._client.messages.create(
            messages=messages,
            **api_params
        )
        return message
    