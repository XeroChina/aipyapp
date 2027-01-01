#! /usr/bin/env python3
# -*- coding: utf-8 -*-

import time
import json
import random
import hashlib
import base64
import threading
from dataclasses import dataclass
from enum import Enum
from collections import Counter
from abc import ABC, abstractmethod
from typing import Union, List, Dict, Any, Literal

from loguru import logger
import httpx
import openai
from pydantic import BaseModel, Field, PrivateAttr
from .config import ClientConfig


class TextItem(BaseModel):
    type: Literal['text'] = 'text'
    text: str


class ImageUrl(BaseModel):
    url: str


class ImageItem(BaseModel):
    type: Literal['image_url'] = 'image_url'
    image_url: ImageUrl


class MessageRole(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"
    ERROR = "error"


class Message(BaseModel):
    role: MessageRole
    content: str = ""
    _mid_cache: str | None = None

    def dict(self):
        return {'role': self.role.value, 'content': self.content}

    @property
    def mid(self):
        if self._mid_cache is None:
            hash_bytes = hashlib.md5(self.model_dump_json().encode('utf-8')).digest()
            self._mid_cache = base64.urlsafe_b64encode(hash_bytes[:8]).decode('utf-8').rstrip('=')
        return self._mid_cache

    def to_llm_dict(self):
        msg = {'role': self.role.value}
        msg['content'] = self.content
        return msg


class UserMessage(Message):
    role: Literal[MessageRole.USER] = MessageRole.USER
    content: Union[str, List[Union[TextItem, ImageItem]]]
    # "user_turn": this is the human's own words (Task.prepare_user_prompt()
    # marks it explicitly), possibly wrapped in a task/chat prompt template
    # but never rewritten by the model. "generated" (the default) covers
    # everything else that also happens to be role:user — retry/parse-error
    # feedback, a compaction summary, a subtask echo — which context
    # compaction is free to fold into a summary. Never sent to the
    # provider (Message.to_llm_dict() only emits role/content); purely an
    # internal marker context compaction reads to decide what to protect
    # from being paraphrased away — see compaction.CompactionEngine.prepare().
    #
    # Compatibility note: a session resumed from before this field existed
    # deserializes every UserMessage with the default "generated" — none of
    # its prior turns are retroactively protected. This is a soft
    # degradation, not a correctness issue (compaction behaves exactly as
    # it did before this field existed for such a session), but is worth
    # knowing: only turns from a task that *started* on a build with this
    # field get the new protection.
    origin: Literal["user_turn", "generated"] = "generated"
    # The literal text the user typed, before Task.prepare_user_prompt()
    # wraps it in the task/chat prompt template (which repeats a fair
    # amount of boilerplate every turn — the overall-task banner, the
    # date, environment info on the first message). None when content is
    # not a plain string (a multimodal turn) or when this UserMessage was
    # never routed through prepare_user_prompt() at all. Compaction's
    # verbatim user-turn block (see compaction.render_verbatim_user_turns())
    # prefers this over content_str so it does not spend its budget
    # repeating that template boilerplate on every single retained turn.
    raw_text: str | None = None

    @property
    def content_str(self):
        if isinstance(self.content, str):
            return self.content
        contents = []
        for item in self.content:
            if item.type == 'text':
                contents.append(item.text)
            elif item.type == 'image_url':
                contents.append(item.image_url.url)
        return '\n'.join(contents)


class SystemMessage(Message):
    role: Literal[MessageRole.SYSTEM] = MessageRole.SYSTEM


class ToolFunction(BaseModel):
    name: str
    arguments: Dict[str, Any] | None = None
    _arguments_text: str | None = PrivateAttr(default=None)

    @property
    def arguments_text(self):
        return json.dumps(self.arguments, ensure_ascii=False, default=str) if self.arguments else self._arguments_text


class ToolCall(BaseModel):
    id: str
    type: Literal["function"]
    function: ToolFunction

    def to_llm_dict(self):
        arguments = self.function.arguments_text
        return {'id': self.id, 'type': self.type, 'function': {'name': self.function.name, 'arguments': arguments}}

    @property
    def tool_name(self):
        return self.function.name


class ToolMessage(Message):
    role: Literal[MessageRole.TOOL] = MessageRole.TOOL
    name: str | None = None
    tool_call_id: str

    def dict(self):
        return {'role': self.role.value, 'content': self.content, 'tool_call_id': self.tool_call_id}

    def to_llm_dict(self):
        msg = super().to_llm_dict()
        msg['tool_call_id'] = self.tool_call_id
        if self.name:
            msg['name'] = self.name
        return msg


class AIMessage(Message):
    role: Literal[MessageRole.ASSISTANT] = MessageRole.ASSISTANT
    reason: str | None = None
    finish_reason: str | None = None
    usage: Counter = Field(default_factory=Counter)
    cumulative_usage: Counter = Field(default_factory=Counter, exclude=True)
    # Request-scoped diagnostic data for Step's truncation classifier. It is
    # deliberately excluded from persistence and token/cost counters.
    requested_max_tokens: int | None = Field(default=None, exclude=True)
    # Request-scoped flag preserved before DSML normalization strips the tags.
    raw_contains_dsml: bool = Field(default=False, exclude=True)
    tool_calls: List[ToolCall] | None = None

    def dict(self):
        d = {'role': self.role.value, 'content': self.content}
        # if self.finish_reason:
        #    d['finish_reason'] = self.finish_reason # 这会导致Mistral报错
        if self.tool_calls:
            d['tool_calls'] = self.tool_calls
        return d

    def to_llm_dict(self):
        """用于构造发给LLM的上下文消息"""
        msg = super().to_llm_dict()
        if self.tool_calls:
            msg['tool_calls'] = [tc.to_llm_dict() for tc in self.tool_calls]

        # DeekSeek 要求即使没有 reason 也必须返回这个字段，不然报错
        msg['reasoning_content'] = self.reason
        return msg


class ErrorMessage(Message):
    role: Literal[MessageRole.ERROR] = MessageRole.ERROR
    status_code: int | None = None
    metadata: Dict[str, Any] | None = None


class StreamInterruptedMessage(Message):
    role: Literal[MessageRole.ASSISTANT] = MessageRole.ASSISTANT
    content: str = ""
    reason: str | None = None
    usage: Counter = Field(default_factory=Counter)
    emitted: bool = False
    interrupted_by: str = "steer"


class SteerPreemptController:
    """Coordinate immediate preemption of an in-flight LLM request/stream/retry."""

    def __init__(self, steer_inbox=None):
        self._inbox = steer_inbox
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._interrupted = False
        self._response = None
        self._client = None
        self.client_closed = False
        self._unsub = None

    def __enter__(self):
        subscribe = getattr(self._inbox, "subscribe", None)
        if callable(subscribe):
            self._unsub = subscribe(self._on_steer)
        elif self._inbox is not None and getattr(self._inbox, "has_pending", lambda: False)():
            self._on_steer()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    @staticmethod
    def _safe_close(obj):
        close = getattr(obj, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

    def _on_steer(self):
        self._wake.set()
        with self._lock:
            self._interrupted = True
            response = self._response
            client = self._client
            if response is None and client is not None:
                self.client_closed = True
        if response is not None:
            self._safe_close(response)
        elif client is not None:
            self._safe_close(client)

    def is_interrupted(self) -> bool:
        if self._interrupted:
            return True
        has_pending = getattr(self._inbox, "has_pending", None)
        return bool(callable(has_pending) and has_pending())

    def begin_request(self, client=None) -> bool:
        with self._lock:
            if self._interrupted:
                return False
            self._client = client
            self._response = None
        return not self.is_interrupted()

    def attach_response(self, response) -> bool:
        close_now = False
        with self._lock:
            if self._interrupted:
                close_now = True
            else:
                self._response = response
        if close_now:
            self._safe_close(response)
            return False
        if self.is_interrupted():
            self._on_steer()
            return False
        return True

    def clear_active(self):
        with self._lock:
            self._response = None
            self._client = None

    def wait_retry(self, delay: float) -> bool:
        if self.is_interrupted():
            return True
        if delay <= 0:
            return self.is_interrupted()
        self._wake.wait(delay)
        return self.is_interrupted()

    def close(self):
        unsub = self._unsub
        self._unsub = None
        if callable(unsub):
            try:
                unsub()
            except Exception:
                pass
        self.clear_active()


@dataclass
class RetryConfig:
    max_attempts: int = 6
    backoff_base: float = 1.0
    backoff_factor: float = 2.0
    jitter: float = 1.0

    def backoff(self, attempt: int) -> float:
        # Exponential backoff with jitter
        delay = self.backoff_base * (self.backoff_factor ** (attempt - 1))
        delay += random.uniform(0, self.jitter)
        return delay


def merge_headers(*layers) -> Dict[str, str]:
    """按顺序合并请求头，后面的同名字段（大小写不敏感）覆盖前面的"""
    merged: Dict[str, str] = {}
    for layer in layers:
        for name, value in (layer or {}).items():
            for existing in [k for k in merged if k.lower() == name.lower()]:
                del merged[existing]
            merged[name] = value
    return merged


class BaseClient(ABC):
    MODEL = None
    BASE_URL = None
    TEMPERATURE = 0.5

    def __init__(self, config: ClientConfig):
        self.config = config
        self.log = logger.bind(src='llm', name=config.name)
        self.console = None
        self._client = None
        self._retry = RetryConfig()
        self._active_preempt = None

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def model(self) -> str:
        return self.config.model or self.MODEL

    @property
    def base_url(self) -> str:
        return self.config.base_url or self.BASE_URL

    @property
    def max_tokens(self) -> int | None:
        return self.config.max_tokens

    def effective_max_tokens_limit(self) -> int | None:
        """The most generation tokens a single attempt could ever ask for.

        Base implementation: this client type has no truncation-retry
        growth ceiling above the configured ``max_tokens``, so that is the
        limit. Overridden by clients (e.g. OpenAIBaseClient) that do.
        """
        return self.config.max_tokens

    def get_api_params(self, **kwargs) -> dict:
        """
        生成 API 调用参数

        只处理通用参数，子类可以重载此方法来添加特定参数
        """
        params = {}

        # 只处理已知的通用参数
        if self.model:
            params["model"] = self.model
        # A caller-supplied max_tokens (e.g. context compaction sizing this
        # one request's output budget against its own window — see
        # ContextCompactor._summarize()) overrides the configured default,
        # same as how OpenAIBaseClient.get_api_params()'s own
        # params.update(kwargs) already lets it. Subclasses that build
        # their params from scratch without calling super() (GeminiClient,
        # OllamaClient) do not get this for free — check that a client
        # type actually reads it before relying on it for something new.
        max_tokens = kwargs.get("max_tokens") or kwargs.get("max_completion_tokens") or self.config.max_tokens
        if max_tokens:
            params["max_tokens"] = max_tokens
        if "temperature" in kwargs:
            params["temperature"] = kwargs["temperature"]
        elif self.config.temperature is not None:
            params["temperature"] = self.config.temperature
        if "extra_body" in kwargs:
            params["extra_body"] = kwargs["extra_body"]
        if self.config.stream:
            params["stream"] = self.config.stream

        return params

    def __repr__(self):
        return f"{self.name}/{self.config.type}:{self.model}"

    def usable(self):
        return self.model

    def _get_client(self):
        return self._client

    @abstractmethod
    def get_completion(self, messages: list[Dict[str, Any]], **kwargs) -> AIMessage:
        pass

    def _prepare_messages(self, messages: list[Dict[str, Any]]) -> list[Dict[str, Any]]:
        return messages

    @abstractmethod
    def _parse_usage(self, response) -> Counter:
        pass

    @abstractmethod
    def _parse_stream_response(self, response, stream_processor) -> AIMessage | ErrorMessage:
        pass

    @abstractmethod
    def _parse_response(self, response) -> AIMessage | ErrorMessage:
        pass

    def __call__(self, messages: list[Dict[str, Any]], stream_processor=None, **kwargs) -> AIMessage | ErrorMessage | StreamInterruptedMessage:
        steer_inbox = kwargs.pop("steer_inbox", None)
        requested_max_tokens = (
            kwargs.get("max_tokens")
            or kwargs.get("max_completion_tokens")
            or self.config.max_tokens
        )
        messages = self._prepare_messages(messages)
        start = time.time()
        attempt = 0
        with SteerPreemptController(steer_inbox) as preempt:
            self._active_preempt = preempt
            try:
                while True:
                    if preempt.is_interrupted():
                        return StreamInterruptedMessage()
                    attempt += 1
                    try:
                        if not preempt.begin_request(self._client):
                            return StreamInterruptedMessage()
                        response = self.get_completion(messages, **kwargs)
                        if preempt.is_interrupted():
                            if response is not None:
                                preempt._safe_close(response)
                            if preempt.client_closed:
                                self._client = None
                            return StreamInterruptedMessage()
                        if not preempt.attach_response(response):
                            return StreamInterruptedMessage()
                        if self.config.stream:
                            sp = stream_processor() if callable(stream_processor) else stream_processor
                            try:
                                msg = self._parse_stream_response(response, sp, preempt=preempt)
                            except TypeError:
                                msg = self._parse_stream_response(response, sp)
                        else:
                            msg = self._parse_response(response)
                        if preempt.is_interrupted() and not isinstance(msg, StreamInterruptedMessage):
                            return StreamInterruptedMessage(
                                content=getattr(msg, "content", "") or "",
                                reason=getattr(msg, "reason", None),
                                usage=getattr(msg, "usage", None) or Counter(),
                            )
                        break
                    except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ReadTimeout, httpx.ConnectTimeout, httpx.HTTPStatusError, httpx.ConnectError, openai.APIConnectionError, openai.APITimeoutError) as e:
                        if preempt.is_interrupted():
                            if preempt.client_closed:
                                self._client = None
                            return StreamInterruptedMessage()
                        if attempt >= self._retry.max_attempts:
                            self._log_retry(attempt, e, will_retry=False)
                            self.log.exception(f"{self.name} API call failed after {attempt} attempt(s)", e=e)
                            return ErrorMessage(content=f"{e} (attempts={attempt})")
                        delay = self._retry.backoff(attempt)
                        self._log_retry(attempt, e, delay=delay, will_retry=True)
                        if preempt.wait_retry(delay):
                            return StreamInterruptedMessage()
                    except openai.APIStatusError as e:
                        if preempt.is_interrupted():
                            if preempt.client_closed:
                                self._client = None
                            return StreamInterruptedMessage()
                        self.log.exception(f"{self.name} API call failed with status code {e.status_code}", e=e)
                        return ErrorMessage(content=e.response.text, status_code=e.status_code)
                    except Exception as e:
                        if preempt.is_interrupted():
                            if preempt.client_closed:
                                self._client = None
                            return StreamInterruptedMessage()
                        self.log.exception((f"{self.name} API call encountered non-retryable error on attempt {attempt}"), e=e)
                        return ErrorMessage(content=f"{e} (attempts={attempt})")
                    finally:
                        preempt.clear_active()
                        if preempt.client_closed:
                            self._client = None
            finally:
                self._active_preempt = None

        if isinstance(msg, (ErrorMessage, StreamInterruptedMessage)):
            return msg

        msg.usage['time'] = int(time.time() - start)
        msg.usage['retries'] = attempt - 1
        if requested_max_tokens:
            msg.requested_max_tokens = int(requested_max_tokens)
        # 只返回工具调用（无正文）是正常回复，不算空响应
        if not msg.content and not getattr(msg, 'tool_calls', None):
            self.log.warning("Got empty LLM response")
        return msg

    def _log_retry(
        self,
        attempt: int,
        e: Exception,
        delay: float | None = None,
        *,
        will_retry: bool,
    ) -> None:
        """Log retry progress and final retry exhaustion to terminal."""
        if will_retry:
            assert delay is not None
            msg = (
                f"{self.name} API error attempt {attempt}/{self._retry.max_attempts}, "
                f"retrying in {delay:.2f}s: {e}"
            )
        else:
            msg = (
                f"{self.name} API error attempt {attempt}/{self._retry.max_attempts}, "
                f"no more retries: {e}"
            )
        self.log.warning(msg)
        try:
            print(msg, flush=True)
        except (BrokenPipeError, OSError):
            pass
