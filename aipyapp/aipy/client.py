#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from .. import __version__
from ..llm import AIMessage, ErrorMessage, ModelCapability, StreamInterruptedMessage
from ..llm.base import BaseClient
from .budget import estimate_text_tokens
from .chat import ChatMessage
from .context import GATEWAY_COMPRESS_HEADER
from .tools.repeat_guard import has_dsml_keyword
from .toolcall_compat import needs_normalize, normalize_tool_calls
from .llm_utils import supports_function_calling

if TYPE_CHECKING:
    from .task import Task


REPEAT_LOW_MODELS = {"deepseek-flash", "deepseek-v4-flash", "deepseek-v4.1-flash"}


class LineReceiver(list):
    def __init__(self):
        super().__init__()
        self.buffer = ""

    @property
    def content(self):
        return '\n'.join(self)

    def feed(self, data: str):
        self.buffer += data
        new_lines = []

        while '\n' in self.buffer:
            line, self.buffer = self.buffer.split('\n', 1)
            if line:
                self.append(line)
                new_lines.append(line)

        return new_lines

    def empty(self):
        return not self and not self.buffer

    def done(self):
        buffer = self.buffer
        if buffer:
            self.append(buffer)
            self.buffer = ""
        return buffer


class StreamProcessor:
    """流式数据处理器，负责处理 LLM 流式响应并发送事件"""

    def __init__(self, task, name):
        self.task = task
        self.name = name
        self.lr = LineReceiver()
        self.lr_reason = LineReceiver()
        self.emitted = False
        self.interrupted = False

    @property
    def content(self):
        return self.lr.content

    @property
    def reason(self):
        return self.lr_reason.content

    def __enter__(self):
        """支持上下文管理器协议"""
        self.task.emit('stream_started', llm=self.name)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """支持上下文管理器协议"""
        # 收尾只需把残余 buffer 并入累积内容，chunk 早已逐个发出，无需再补事件
        self.lr.done()
        self.lr_reason.done()
        if self.interrupted:
            self.task.emit(
                'stream_interrupted',
                llm=self.name,
                content=self.content,
                reason=self.reason,
                emitted=self.emitted,
                interrupted_by="steer",
            )
            return
        self.task.emit('stream_completed', llm=self.name)

    def process_chunk(self, content, *, reason=False):
        """处理流式数据块并发送事件

        chunk 收到即发，不做按行缓冲：等一整行才发会让 UI 出现明显的
        逐行跳动。lr/lr_reason 仍然保留，只用于累积最终完整内容。
        """
        if not content:
            return

        # 处理思考内容的结束
        if not reason and self.lr.empty() and not self.lr_reason.empty():
            if self.lr_reason.done():
                self.emitted = True
                self.task.emit('stream', llm=self.name, chunk="\n\n----\n\n", reason=True)

        # 处理当前数据块
        lr = self.lr_reason if reason else self.lr
        lr.feed(content)
        self.emitted = True
        self.task.emit('stream', llm=self.name, chunk=content, reason=reason)


class SilentStreamProcessor:
    """流式数据收集器，不发送 UI 事件。"""

    def __init__(self):
        self.lr = LineReceiver()
        self.lr_reason = LineReceiver()

    @property
    def content(self):
        return self.lr.content

    @property
    def reason(self):
        return self.lr_reason.content

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.lr.buffer:
            self.process_chunk('\n')
        if self.lr_reason.buffer:
            self.lr_reason.done()

    def process_chunk(self, content, *, reason=False):
        if not content:
            return

        if not reason and self.lr.empty() and not self.lr_reason.empty():
            self.lr_reason.done()

        lr = self.lr_reason if reason else self.lr
        lr.feed(content)


class Client:
    def __init__(self, task: 'Task'):
        self.manager = task.client_manager
        self.current = self.manager.current
        self.task = task
        self.extra_headers = {
            'Aipy-Task-ID': f'{task.task_id}/{__version__}',
            'Aipy-Task-Depth': str(task.depth),
        }
        if task.parent:
            self.extra_headers['Aipy-Parent-Task-ID'] = task.parent.task_id
        self.extra_body = {}
        # 接收外部传入的上下文管理器
        self.context_manager = task.context_manager
        self.storage = task.message_storage
        self.log = task.get_logger('Client')

    @property
    def name(self):
        return self.current.name if self.current is not None else None

    def use(self, name):
        client = self.manager.get_client(name)
        if client and client.usable():
            self.current = client
            self.manager.current = client
            self.log = self.task.get_logger('client', name=self.current.name)
            return True
        return False

    def has_capability(self, message: ChatMessage) -> bool:
        # 判断 content 需要什么能力
        if isinstance(message.content, str):
            return True

        # TODO: 不应该硬编码字符串
        if self.current.config.type == 'trust':
            return True

        model = self.current.model
        model = model.rsplit('/', 1)[-1]
        model_info = self.manager.get_model_info(model)
        if not model_info:
            self.log.error(f"Model info not found for {model}")
            return False

        capabilities = set()
        for item in message.content:
            if item.type == 'image_url':
                capabilities.add(ModelCapability.IMAGE_INPUT)
            if item.type == 'file':
                capabilities.add(ModelCapability.FILE_INPUT)
            if item.type == 'text':
                capabilities.add(ModelCapability.TEXT)

        return any(capability in model_info.capabilities for capability in capabilities)

    def supports_function_calling(self) -> bool:
        if not self.current:
            return False

        if not self.task.has_feature('openai_call'):
            return False

        return supports_function_calling(self.manager, client=self.current)

    def request_headers(self) -> dict[str, str]:
        headers = dict(self.extra_headers)
        if not self.context_manager.config.gateway_compress:
            headers[GATEWAY_COMPRESS_HEADER] = "0"
        return headers

    def _supports_repeat_reasoning(self) -> bool:
        model = self.current.model
        if model and model.rsplit("/", 1)[-1] in REPEAT_LOW_MODELS:
            return True
        if model != "auto" or self.current.config.type.lower() != "trust":
            return False
        # Trustoken also proxies custom providers selected by this header.
        config = self.current.config
        headers = (
            self.extra_headers,
            config.extra_headers,
            config.extra_fields.get("extra_headers") or {},
        )
        return not any(
            key.lower() == "x-custom-conf-id" for layer in headers for key in layer
        )

    def request_extra_body(
        self, *, repeat_reasoning: bool, similarity_effort: str | None = None
    ) -> dict:
        if similarity_effort:
            return {**self.extra_body, "reasoning_effort": similarity_effort}
        # Provider clients are shared across steps and tasks.
        if not repeat_reasoning or not self._supports_repeat_reasoning():
            return self.extra_body
        config = self.current.config
        fields = config.extra_fields
        sources = (
            self.extra_body,
            config.extra_body,
            fields.get("extra_body") or {},
            fields,
        )
        for source in sources:
            if "reasoning_effort" in source:
                if source["reasoning_effort"] in ("none", "no_think", "minimal"):
                    return {**self.extra_body, "reasoning_effort": "low"}
                break
        # An omitted effort leaves the provider's default in effect.
        return self.extra_body

    def request_context(self):
        """Return the tool schema and model accounting used for a request."""
        client = self.current
        tools = self.task.tools if self.supports_function_calling() else None
        tool_schema_tokens = (
            estimate_text_tokens(json.dumps(tools, default=str, ensure_ascii=False))
            if tools
            else 0
        )
        client_type = getattr(getattr(client, "config", None), "type", None) or client.name
        return tools, tool_schema_tokens, f"{client_type}:{client.model}"

    def __call__(
        self,
        user_message: ChatMessage | list[ChatMessage],
        *,
        repeat_reasoning: bool = False,
        similarity_effort: str | None = None,
    ) -> ChatMessage:
        client = self.current
        if client is None:
            self.log.error("No LLM client is active; configure a provider first")
            return self.storage.store(
                ErrorMessage(content="No LLM client is active; configure a provider first")
            )

        def _make_stream_processor():
            return StreamProcessor(self.task, client.name)

        tools, tool_schema_tokens, model_key = self.request_context()
        pending_messages = (
            list(user_message) if isinstance(user_message, list) else [user_message]
        )
        self.context_manager.repair_tool_call_tail(pending=pending_messages)
        # Computed before ensure_context_capacity() so the compaction trigger
        # itself can use the calibrated (not just the raw) estimate — see
        # ContextManager.needs_compaction()'s model_key branch.
        consumed_ids = self.task.ensure_context_capacity(
            pending_messages,
            tool_schema_tokens=tool_schema_tokens,
            model_key=model_key,
        )
        request_messages = [
            message for message in pending_messages if message.id not in consumed_ids
        ]
        messages = self.context_manager.get_messages()
        messages.extend(request_messages)

        budget = self.context_manager.build_request_budget(
            request_messages, tool_schema_tokens=tool_schema_tokens, model_key=model_key
        )

        headers = self.request_headers()
        if self.task.data.task_type:
            headers['Aipy-Task-Type'] = self.task.data.task_type
        if self.task.data.task_difficulty:
            headers['Aipy-Task-Difficulty'] = self.task.data.task_difficulty
        call_kwargs = {
            "stream_processor": _make_stream_processor,
            "extra_body": self.request_extra_body(
                repeat_reasoning=repeat_reasoning, similarity_effort=similarity_effort
            ),
            "extra_headers": headers,
            "tools": tools,
        }
        steer_inbox = getattr(self.task, "_steer_inbox", None)
        if steer_inbox is not None and (isinstance(client, BaseClient) or getattr(client, "supports_steer_preempt", False)):
            call_kwargs["steer_inbox"] = steer_inbox
        msg = client(
            [m.to_llm_dict() for m in messages],
            **call_kwargs,
        )
        if isinstance(msg, StreamInterruptedMessage):
            return msg
        if isinstance(msg, AIMessage) and has_dsml_keyword(msg.content):
            msg.raw_contains_dsml = True
        if isinstance(msg, AIMessage) and not msg.tool_calls and needs_normalize(msg.content):
            msg.content = normalize_tool_calls(msg.content)
        msg = self.storage.store(msg)
        if isinstance(msg.message, AIMessage):
            actual_input = msg.message.usage.get('input_tokens', 0)
            trusted = not self.context_manager.config.gateway_compress
            self.context_manager.record_actual_input_tokens(
                model_key, budget.raw_input, actual_input, trusted=trusted
            )
            if len(request_messages) != 1:
                for m in request_messages:
                    self.context_manager.add_message(m)
                self.context_manager.add_message(msg)
            elif request_messages:
                self.context_manager.add_chat(request_messages[0], msg)
            else:
                self.context_manager.add_message(msg)
        return msg
