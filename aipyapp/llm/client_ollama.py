#! /usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import requests
from collections import Counter

from .base import BaseClient, AIMessage, StreamInterruptedMessage, merge_headers
from .usage import normalize_usage

# https://github.com/ollama/ollama/blob/main/docs/api.md
class OllamaClient(BaseClient):
    def __init__(self, config):
        super().__init__(config)
        self._session = requests.Session()

    def usable(self):
        return super().usable() and self.base_url
    
    def _parse_usage(self, response):
        # 兼容 Ollama 的 prompt_eval_count/eval_count 及新版缓存/推理字段
        return normalize_usage(response)

    def _parse_stream_response(self, response, stream_processor, *, preempt=None):
        usage = Counter()
        interrupted = False
        with stream_processor as lm:
            try:
                for chunk in response.iter_lines():
                    if preempt is not None and preempt.is_interrupted():
                        interrupted = True
                        lm.interrupted = True
                        break
                    chunk = chunk.decode(encoding='utf-8')
                    msg = json.loads(chunk)
                    if msg['done']:
                        usage = self._parse_usage(msg)
                        break

                    if 'message' in msg and 'content' in msg['message'] and msg['message']['content']:
                        content = msg['message']['content']
                        lm.process_chunk(content)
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
        return AIMessage(content=lm.content, usage=usage)

    def _parse_response(self, response):
        response = response.json()
        msg = response["message"]
        return AIMessage(role=msg['role'], content=msg['content'], usage=self._parse_usage(response))

    def get_api_params(self, **kwargs):
        # Ollama 使用特定的参数结构
        params = {
            "model": self.model,
            "messages": [],  # messages 将在 get_completion 中设置
            "stream": self.config.stream,
            "options": {}
        }

        # 设置 options
        if self.config.max_tokens:
            params["options"]["num_predict"] = self.config.max_tokens
        if self.config.temperature is not None:
            params["options"]["temperature"] = self.config.temperature

        # 合并自定义参数到 options
        for key, value in self.config.extra_fields.items():
            if key.startswith('options.'):
                option_key = key[8:]  # 移除 'options.' 前缀
                params["options"][option_key] = value
            else:
                params[key] = value

        return params

    def get_completion(self, messages, **kwargs):
        # 获取 API 参数
        api_params = self.get_api_params(**kwargs)

        # 设置 messages
        api_params["messages"] = messages

        # 处理 extra_headers，配置中的请求头（如desktop下发的任务元数据）优先
        extra_headers = merge_headers(kwargs.pop('extra_headers', None), self.config.extra_headers)

        response = self._session.post(
            f"{self.base_url}/api/chat",
            json=api_params,
            timeout=self.config.timeout,
            headers=extra_headers or None,
        )
        response.raise_for_status()
        return response
