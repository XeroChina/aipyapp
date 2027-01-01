#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations
from typing import List, TYPE_CHECKING, Any, Callable
import os
import re
import time
from collections import Counter

from loguru import logger
from pydantic import BaseModel, Field

from ..llm import AIMessage, ErrorMessage, UserMessage, ToolMessage, StreamInterruptedMessage
from ..llm.base import BaseClient
from ..llm.usage import TOKEN_USAGE_KEYS
from ..i18n import T
from .budget import estimate_text_tokens
from .chat import ChatMessage
from .client import StreamProcessor
from .toolcall_compat import find_unparsed_tool_call, normalize_tool_calls
from .continuation import (
    CONTINUATION_PROMPT,
    ContinuationOutcome,
    ContinuationState,
    advance_continuation,
)
from .response import Response
from .result_store import ResultStore, render_preview
from .tool_result_truncation import truncate_tool_result_content
from .tools import ToolCallResult, ToolName, TaskStatus
from .tools.repeat_guard import (
    REPEAT_REMINDER_COUNTS,
    SIMILAR_REMINDER_INTERVAL,
    has_dsml_keyword,
)
from .prompts import Prompts

if TYPE_CHECKING:
    from pathlib import Path

    from .blocks import CodeBlock
    from .task import Task


# Rounds without a repeated call before the configured effort returns.
REPEAT_REASONING_ROUNDS = 3
ROUND_REMINDER_INTERVAL = 10


class Round(BaseModel):
    # LLM的回复消息
    llm_response: Response = Field(default_factory=Response)
    # 工具调用执行结果
    toolcall_results: List[ToolCallResult] | None = None
    # 系统对执行结果的回应消息(如果有)
    system_feedback: ChatMessage | List[ChatMessage] | None = None
    # 上下文清理标记：是否已从上下文中删除
    context_deleted: bool = Field(default=False, description="Whether this round's messages have been deleted from context")

    def should_continue(self) -> bool:
        return self.llm_response.should_continue()

    def get_system_feedback(
        self,
        prompts: Prompts,
        max_tokens: int = 0,
        result_store: ResultStore | None = None,
        on_new_result_stored: Callable[[], None] | None = None,
    ) -> UserMessage | ToolMessage | list[ToolMessage] | None:
        if self.llm_response.errors:
            prompt = prompts.get_parse_error_prompt(
                self.llm_response.errors,
                skipped=self.llm_response.tool_calls or [],
            )

            # 如果 assistant 回复里包含 tool_calls，OpenAI/兼容接口要求：
            # assistant(tool_calls) 之后必须跟对应 tool(tool_call_id) 消息。
            tool_calls = getattr(getattr(self.llm_response.message, 'message', None), 'tool_calls', None)
            if tool_calls:
                tool_messages: list[ToolMessage] = []
                for tc in tool_calls:
                    tc_id = getattr(tc, 'id', None)
                    if tc_id:
                        tool_messages.append(ToolMessage(tool_call_id=tc_id, content=prompt, name=tc.tool_name))
                if tool_messages:
                    return tool_messages

            return UserMessage(content=prompt)

        if self.toolcall_results:
            tool_messages = []
            stored_new_result = False
            for res in self.toolcall_results:
                if res.is_openai():  # ToolCallResult has id
                    # 确保 result 是字符串
                    content = res.result.to_json() if hasattr(res.result, 'to_json') else str(res.result)
                    content, created = self._bound_feedback_content(
                        res, content, max_tokens, result_store
                    )
                    stored_new_result = stored_new_result or created
                    msg = ToolMessage(tool_call_id=res.id, content=content, name=res.tool_name)
                    tool_messages.append(msg)
            if tool_messages:
                if stored_new_result and on_new_result_stored:
                    on_new_result_stored()
                return tool_messages
            prompt = prompts.get_toolcall_results_prompt(self.toolcall_results, max_tokens=max_tokens)
            return UserMessage(content=prompt)

        return None

    def _bound_feedback_content(
        self,
        res: ToolCallResult,
        content: str,
        max_tokens: int,
        result_store: ResultStore | None,
    ) -> tuple[str, bool]:
        """Bound one tool result's feedback content to ``max_tokens``.

        When the result fits, or there is no result_store to fall back on,
        this is exactly the previous lossy truncation. When it doesn't fit
        and a result_store is available, the full text is stored and a
        preview (pointing at the stored result_id) is returned instead, so
        the model can page through the rest via the ReadResult tool.

        ReadResult's own output is never touched here at all — not
        archived again, and not lossily truncated either — even if it
        happens to exceed max_tokens: ReadResultTool already crops the page
        to fit the full serialized budget (see readresult_tool.py), and a
        second, generic truncation pass here would cut content the model
        was already told is available (via next_offset), silently skipping
        it on the next page instead of ever delivering it.
        """
        if res.name == ToolName.READRESULT:
            return content, False
        if (
            max_tokens <= 0
            or result_store is None
            or estimate_text_tokens(content) <= max_tokens
        ):
            return truncate_tool_result_content(content, max_tokens), False

        ref, created = result_store.put(
            tool_call_id=res.id, tool_name=res.tool_name, text=content
        )
        return render_preview(content, max_tokens, ref), created

    def _tool_call_failed(self, tool_call_result: ToolCallResult) -> bool:
        """判断工具调用是否失败"""
        # 检查工具调用层面的错误
        if tool_call_result.result.error is not None:
            return True

        # 对于 Exec 工具，还需要检查实际执行结果
        if tool_call_result.name == ToolName.EXEC:
            # ExecToolResult exposes the raw execution result under ``.result``.
            # When a loaded task's round is reconstructed from disk, the
            # ToolCallResult.result is a plain ToolResult that no longer carries
            # that field, so guard against it being absent.
            exec_result = getattr(tool_call_result.result, "result", None)
            if exec_result is not None and hasattr(exec_result, "has_error"):
                return exec_result.has_error()

        return False


class SteerInput(BaseModel):
    message: ChatMessage
    before_round: int


class StepData(BaseModel):
    # 用户的初始指令作为Step级别的字段
    initial_instruction: ChatMessage
    instruction: str  # 保持向后兼容
    title: str | None = None
    start_time: float = Field(default_factory=time.time)
    end_time: float | None = None

    # 每个Round包含完整的对话+执行循环
    rounds: List[Round] = Field(default_factory=list)

    @property
    def final_response(self):
        return self.rounds[-1].llm_response if self.rounds else None

    steer_inputs: list[SteerInput] = Field(default_factory=list)

    def add_round(self, round: Round):
        self.rounds.append(round)


class Step:
    def __init__(self, task: Task, data: StepData):
        self.task = task
        self._thinking_client = None
        self.log = task.get_logger('Step')
        self._data = data
        self._summary = Counter()
        self._cleaner = StepCleaner(task.context_manager)
        # A sub-request's length finish becomes a candidate provider window
        # only after a recovery compaction makes the next request succeed.
        self._pending_context_window_observations: dict[
            str, tuple[int, int, int, bool]
        ] = {}
        # 最近一次 process() 中各代码块及其是否已保存到文件
        self._block_saves: list[tuple[CodeBlock, bool]] = []
        self._last_saved_code: set[str] = set()
        self._repeat_reasoning_rounds = 0

        # 从现有数据初始化 summary counter
        self._initialize_summary_from_existing_data()

    def _initialize_summary_from_existing_data(self):
        """从现有 rounds 中初始化 summary counter"""
        for round_data in self._data.rounds:
            # NOTE: do not test the Response for truthiness here. `Response.__bool__`
            # is False for a plain text answer (no code_blocks / tool_calls) even though
            # it still carries real usage. Truthiness would silently drop the final
            # round's tokens when a task is reloaded from disk.
            response = round_data.llm_response
            if response is not None and hasattr(response, 'message'):
                usage = getattr(response.message, 'usage', None)
                if usage:
                    self._summary.update(usage)

    @property
    def data(self):
        return self._data

    def __getitem__(self, name: str):
        return getattr(self._data, name)

    def __setitem__(self, name: str, value: Any):
        setattr(self._data, name, value)

    def get(self, name: str, default: Any = None):
        return getattr(self._data, name, default)

    def _store_feedback(self, feedback, message_storage, add_to_context=False):
        """将反馈消息存入 MessageStorage，并可选地写入 ContextManager。"""
        if isinstance(feedback, list):
            stored_msgs = []
            for msg in feedback:
                stored = msg if isinstance(msg, ChatMessage) else message_storage.store(msg)
                if add_to_context:
                    self.task.context_manager.add_message(stored)
                stored_msgs.append(stored)
            return stored_msgs
        else:
            stored = message_storage.store(feedback)
            if add_to_context:
                self.task.context_manager.add_message(stored)
            return stored

    def _reasoning_options(self) -> dict:
        options = {"repeat_reasoning": self._repeat_reasoning_rounds > 0}
        if self._thinking_client is not None and self.task.client.current is self._thinking_client:
            effort = self._similarity_effort()
            if effort:
                options["similarity_effort"] = effort
        return options

    def request(self, user_message: ChatMessage | List[ChatMessage]) -> Response:
        client = self.task.client
        self.task.emit('request_started', llm=client.name)
        msg = client(
            user_message, **self._reasoning_options()
        )
        if isinstance(msg, StreamInterruptedMessage):
            if msg.usage:
                self._summary.update(msg.usage)
            ephemeral = ChatMessage(
                id="steer_interrupted",
                message=AIMessage(
                    content=msg.content,
                    reason=msg.reason,
                    finish_reason="steer_interrupted",
                    usage=msg.usage,
                ),
            )
            return Response(message=ephemeral, interrupted=True)
        if not self._compaction_reason_for_message(msg.message):
            self.task.emit('response_completed', llm=client.name, msg=msg)
        if isinstance(msg.message, ErrorMessage):
            response = Response(message=msg)
            self.log.error('LLM request error', error=msg.content)
        elif getattr(msg.message, 'finish_reason', None) == 'length':
            self._summary.update(msg.message.cumulative_usage or msg.usage)
            response = Response(message=msg)
        else:
            self._summary.update(msg.message.cumulative_usage or msg.usage)
            response = Response.from_message(msg)
        return response

    def _compaction_reason_for_message(self, message: Any) -> str | None:
        finish_reason = getattr(message, 'finish_reason', None)
        metadata = getattr(message, 'metadata', None) or {}
        if (
            metadata.get('category') == 'context_overflow' or
            metadata.get('hint_key') == 'context_overflow' or
            metadata.get('provider_error_code') == 'model_context_window_exceeded' or
            metadata.get('finish_reason') == 'model_context_window_exceeded' or
            finish_reason == 'model_context_window_exceeded'
        ):
            return 'context_overflow'

        if (
            finish_reason == 'length' or
            metadata.get('finish_reason') == 'length' or
            metadata.get('category') == 'response_truncated'
        ):
            return 'finish_reason_length'

        return None

    def _compaction_reason_for_response(self, response: Response) -> str | None:
        message = response.message.message if response is not None and response.message else None
        return self._compaction_reason_for_message(message)

    @staticmethod
    def _get_test_context_compaction_round() -> int | None:
        value = os.environ.get('AIPY_TEST_CONTEXT_COMPACTION_ROUND')
        if not value:
            return None
        try:
            round_no = int(value)
        except ValueError:
            return None
        return round_no if round_no > 0 else None

    def _message_ids_for_attempt(self, user_message: ChatMessage | List[ChatMessage], response: Response) -> List[str]:
        message_ids: List[str] = []
        if isinstance(user_message, list):
            message_ids.extend(msg.id for msg in user_message if msg)
        elif user_message:
            message_ids.append(user_message.id)

        if response is not None and response.message:
            message_ids.append(response.message.id)

        return message_ids

    def _discard_failed_attempt(self, user_message: ChatMessage | List[ChatMessage], response: Response):
        response_id = response.message.id if response is not None and response.message else None
        attempt_ids = self._message_ids_for_attempt(user_message, response)
        self.task.context_manager.discard_recent_messages_by_ids(attempt_ids)
        if response_id:
            self.task.message_storage.discard(response_id)

    def _restore_accepted_attempt(
        self, user_message: ChatMessage | List[ChatMessage], response: Response
    ) -> Response:
        """Restore a discarded text reply when it is the allowed terminal result."""
        messages = user_message if isinstance(user_message, list) else [user_message]
        context_ids = {message.id for message in self.task.context_manager.messages}
        for chat_message in messages:
            if chat_message is None or chat_message.id in context_ids:
                continue
            restored = self.task.message_storage.store(chat_message.message)
            self.task.context_manager.add_message(restored)
            context_ids.add(restored.id)
        restored_response = self.task.message_storage.store(response.message.message)
        if restored_response.id not in context_ids:
            self.task.context_manager.add_message(restored_response)
        return Response.from_message(restored_response)

    @staticmethod
    def _contains_aipy_tool_marker(response: Response) -> bool:
        message = response.message.message if response is not None else None
        content = getattr(message, "content", "") or ""
        return isinstance(content, str) and bool(
            re.search(r"<!--\s*ToolCall\s*:", content)
        )

    def _compaction_error_response(self, original: Response, message: str, retries: int, reason: str) -> Response:
        original_error = (
            getattr(original.message.message, 'content', None)
            if original is not None and original.message else None
        )
        if reason == 'context_overflow':
            metadata = {
                'category': 'context_overflow_after_compaction',
                'hint_key': 'context_overflow',
                'context_compaction_retries': retries,
                'original_error': original_error,
            }
        else:
            metadata = {
                'category': 'response_truncated_after_compaction',
                'finish_reason': 'length',
                'length_compaction_retries': retries,
                'original_error': original_error,
            }

        error = ErrorMessage(
            content=message,
            metadata=metadata,
        )
        return Response(message=self.task.message_storage.store(error))

    def _get_max_context_compaction_retries(self) -> int:
        # Was 6: with compaction now a single deliberate request instead of
        # a retry loop of its own (see ContextCompactor._summarize), each
        # retry here is more likely to actually change the outcome, so far
        # fewer are needed before giving up.
        try:
            legacy_default = self.task.settings.get('max_length_compaction_retries', 2)
            retries = int(self.task.settings.get('max_context_compaction_retries', legacy_default))
        except (TypeError, ValueError):
            retries = 2
        return max(0, retries)

    def _active_model_key(self) -> str | None:
        client = getattr(getattr(self.task, "client", None), "current", None)
        name = getattr(client, "name", None)
        model = getattr(client, "model", None)
        return f"{name}/{model}" if name or model else None

    def _observe_context_window_from_length(self, response: Response):
        """Keep a tentative provider-window observation after truncation.

        Only a later successful request *after a changed compaction* confirms
        it. A repeated truncation with a stable output instead disproves that
        candidate and, when its input changed, records a provider output cap.
        """
        message = response.message.message if response is not None and response.message else None
        usage = getattr(message, "usage", None) or {}
        if not hasattr(usage, "get"):
            return
        input_tokens = usage.get("input_tokens", 0) or 0
        output_tokens = usage.get("output_tokens", 0) or 0
        client = getattr(getattr(self.task, "client", None), "current", None)
        requested_output = getattr(message, "requested_max_tokens", None)
        try:
            requested_output = int(requested_output)
        except (TypeError, ValueError):
            return
        if requested_output <= 0 or input_tokens <= 0 or output_tokens <= 0:
            return
        manager = self.task.context_manager
        key = self._active_model_key()
        if key is None:
            return
        total = int(input_tokens + output_tokens)
        previous = self._pending_context_window_observations.get(key)

        def close(left: int, right: int, *, minimum: int = 128) -> bool:
            return abs(left - right) <= max(minimum, int(min(left, right) * 0.05))

        request_limited = output_tokens >= requested_output * 0.9
        if previous is not None:
            _previous_total, previous_input, previous_output, _ready = previous
            input_changed = not close(int(input_tokens), previous_input, minimum=256)
            output_stable = close(int(output_tokens), previous_output)
            if output_stable:
                # No amount of prompt compaction changes a fixed provider
                # output cap. Do not promote the tentative window value.
                self._pending_context_window_observations.pop(key, None)
                if input_changed and not request_limited:
                    compactor = getattr(self.task, "context_compactor", None)
                    record_cap = getattr(compactor, "record_observed_output_cap", None)
                    if callable(record_cap):
                        record_cap(min(int(output_tokens), previous_output), client)
                return

        if request_limited:
            self._pending_context_window_observations.pop(key, None)
            return

        # A near-equal candidate cannot make the next compression materially
        # different, and persisting it would only add estimator noise.
        if total >= manager.context_window_tokens * 0.9:
            self._pending_context_window_observations.pop(key, None)
            return

        self._pending_context_window_observations[key] = (
            total,
            int(input_tokens),
            int(output_tokens),
            False,
        )

    def _mark_pending_context_window_retried(self):
        """Mark a candidate only after compaction actually changed context."""
        key = self._active_model_key()
        if key is None:
            return
        candidate = self._pending_context_window_observations.get(key)
        if candidate is not None:
            total, input_tokens, output_tokens, _ready = candidate
            self._pending_context_window_observations[key] = (
                total, input_tokens, output_tokens, True
            )

    def _confirm_pending_context_window(self, response: Response):
        """Confirm a candidate when its compacted retry finished normally."""
        message = response.message.message if response is not None and response.message else None
        if (
            message is None
            or isinstance(message, ErrorMessage)
            or getattr(message, "finish_reason", None) == "length"
        ):
            return
        key = self._active_model_key()
        if key is None:
            return
        candidate = self._pending_context_window_observations.get(key)
        if candidate is None or not candidate[3]:
            return
        observed, _input_tokens, truncated_output, _ready = candidate
        usage = getattr(message, "usage", None) or {}
        retry_output = usage.get("output_tokens", 0) if hasattr(usage, "get") else 0
        if (retry_output or 0) <= truncated_output + 128:
            return
        self._pending_context_window_observations.pop(key, None)
        self.task.context_manager.set_observed_context_window(observed, key)
        self.log.info(
            "Confirmed smaller provider context window after compacted retry",
            observed_context_window=observed,
            model=key,
        )

    def _clear_pending_context_window(self):
        key = self._active_model_key()
        if key is not None:
            self._pending_context_window_observations.pop(key, None)

    def _candidate_context_window(self) -> int | None:
        key = self._active_model_key()
        candidate = (
            self._pending_context_window_observations.get(key)
            if key is not None
            else None
        )
        if candidate is None:
            return None
        total, input_tokens, output_tokens, _ready = candidate
        # A small prompt with a similarly large truncated output looks more
        # like a provider output cap than a full context window. Do not let
        # that unverified candidate trigger a destructive local fallback.
        if input_tokens < output_tokens * 2:
            return None
        current_window = self.task.context_manager.context_window_tokens
        if current_window <= 8192:
            return None
        return min(max(total, 8192), current_window)

    def _retry_unchanged_compaction_with_candidate(
        self,
        result: dict[str, Any],
        *,
        reason: str,
        pending_messages: list[ChatMessage],
        protected_message_ids: set[str],
        force_fallback: bool,
    ) -> dict[str, Any]:
        """Retry a no-op recovery compaction against its candidate window."""
        candidate_window = self._candidate_context_window()
        if (
            not result.get("success")
            or result.get("changed", True)
            or candidate_window is None
        ):
            return result
        retry = self.task.compress_context(
            reason=reason,
            pending_messages=pending_messages,
            protected_message_ids=protected_message_ids,
            force_fallback=force_fallback,
            temporary_context_window_tokens=candidate_window,
        )
        if not retry.get("success") and not force_fallback:
            retry = self.task.compress_context(
                reason=reason,
                pending_messages=pending_messages,
                protected_message_ids=protected_message_ids,
                force_fallback=True,
                temporary_context_window_tokens=candidate_window,
            )
        return retry if retry.get("success") else result

    def _attempt_text_continuation(
        self, response: Response, *, max_requests: int
    ) -> tuple[Response | None, int]:
        """Recover a text-only output-truncated response by asking the model
        to continue, instead of discarding it and retrying the whole round.

        By the time this runs, Client.__call__ has already committed the
        truncated assistant message (and the user turn that produced it) to
        context — a truncated response is a normal AIMessage now (see the
        base_openai.py finish_reason='length' fix), so Client.__call__ has
        no way to know it was incomplete. This method therefore reads
        `context_manager.get_messages()` directly for the request base
        (which already includes that committed user turn — it must not be
        appended again), and on success replaces the truncated assistant
        message in context with the completed one; on failure it leaves
        context untouched and the caller's existing discard-and-retry path
        removes the truncated attempt as before.

        ``max_requests`` is the caller's *remaining* shared recovery budget
        for this episode (continuation attempts across every truncated
        round in a row, until one completes normally or the whole episode
        gives up) — not a fresh per-call allowance. It must not be read
        from config here: that would let each retry (after a compaction
        that does not fix persistent truncation) hand out a brand new
        budget, silently multiplying the total number of continuation
        requests an episode can make well past what was configured. The
        caller tracks and decrements the shared budget using the returned
        request count.

        Scope: plain text only. A response truncated mid tool_calls is not
        handled here — per the continuation rules a truncated tool call is
        never patched together from fragments; the caller's existing
        discard-and-retry path regenerates the whole round instead.

        Returns ``(response_or_none, requests_made)``. ``response_or_none``
        is a Response with the stitched-together complete text, or None if
        continuation is not applicable, made no progress, hit an error, or
        exhausted ``max_requests`` while still truncated.
        ``requests_made`` counts every request actually sent to the
        provider in this call (including failed/no-progress ones — the
        tokens were spent either way), for the caller to subtract from its
        remaining budget; it is 0 when nothing was applicable to try at all.
        Usage from every request made is folded into the step's cost
        summary either way.
        """
        message = response.message.message if response.message else None
        if message is None or getattr(message, 'tool_calls', None):
            return None, 0

        if max_requests <= 0:
            return None, 0

        client_wrapper = self.task.client
        low_level_client = client_wrapper.current
        if low_level_client is None:
            return None, 0

        context_manager = self.task.context_manager
        original_message_id = response.message.id
        # Everything already committed EXCEPT the truncated assistant reply
        # itself (which this call is about to replace) — the user turn that
        # produced it is already in here, so it is not re-added below.
        base_messages = [
            m for m in context_manager.get_messages() if m.id != original_message_id
        ]
        base_tokens = context_manager.estimator.estimate_many(base_messages)
        window = context_manager.context_window_tokens
        output_reserve = max(
            context_manager.reserved_output_tokens,
            getattr(low_level_client, "max_tokens", None) or 0,
        )

        state = ContinuationState(accumulated_text=message.content or "")
        reason_text = message.reason
        usage_total = Counter(message.usage or {})
        continuation_usage = Counter()
        requests_made = 0

        def _make_stream_processor():
            return StreamProcessor(self.task, low_level_client.name)

        try:
            inbox = getattr(self.task, "_steer_inbox", None)
            for _ in range(max_requests):
                if inbox is not None and inbox.has_pending():
                    return None, requests_made
                partial_assistant = AIMessage(content=state.accumulated_text, reason=reason_text)
                continuation_prompt = UserMessage(content=CONTINUATION_PROMPT)

                # Proactive capacity check: the accumulated text only grows
                # across continuation attempts, so without this a request
                # could be sent knowing it will not fit, wasting a round
                # trip (and, since it comes back an ErrorMessage from the
                # provider's own overflow classification, giving up in a way
                # indistinguishable from any other continuation failure).
                estimated_input = (
                    base_tokens
                    + estimate_text_tokens(state.accumulated_text)
                    + estimate_text_tokens(CONTINUATION_PROMPT)
                )
                if estimated_input + output_reserve >= window:
                    return None, requests_made

                # A temporary request only: neither the partial assistant
                # text nor the continuation prompt is committed to context
                # (see the module docstring) — they exist only in this
                # request's message list.
                request_messages = [
                    *(m.to_llm_dict() for m in base_messages),
                    partial_assistant.to_llm_dict(),
                    continuation_prompt.to_llm_dict(),
                ]
                call_kwargs = {
                    "stream_processor": _make_stream_processor,
                    "extra_body": client_wrapper.request_extra_body(
                        **self._reasoning_options()
                    ),
                    "extra_headers": client_wrapper.request_headers(),
                    "tools": None,
                }
                if inbox is not None and (isinstance(low_level_client, BaseClient) or getattr(low_level_client, "supports_steer_preempt", False)):
                    call_kwargs["steer_inbox"] = inbox
                reply = low_level_client(
                    request_messages,
                    **call_kwargs,
                )
                requests_made += 1
                if isinstance(reply, (ErrorMessage, StreamInterruptedMessage)):
                    return None, requests_made
                usage_total.update(reply.usage or {})
                continuation_usage.update(reply.usage or {})

                new_state, outcome = advance_continuation(
                    state, reply.content or "", max_requests=max_requests
                )
                if outcome != ContinuationOutcome.PROGRESS:
                    return None, requests_made
                state = new_state
                reason_text = reason_text or reply.reason

                if getattr(reply, 'finish_reason', None) != 'length':
                    final_message = AIMessage(
                        content=normalize_tool_calls(state.accumulated_text),
                        reason=reason_text,
                        finish_reason=reply.finish_reason,
                        usage=usage_total,
                        raw_contains_dsml=has_dsml_keyword(state.accumulated_text),
                        tool_calls=reply.tool_calls,
                    )
                    stored = self.task.message_storage.store(final_message)
                    # Replace the truncated assistant message in context
                    # with the completed one — the only commit this method
                    # makes; nothing else about context changes.
                    context_manager.discard_recent_messages_by_ids([original_message_id])
                    self.task.message_storage.discard(original_message_id)
                    # prefer_estimator=True: stored.usage is usage_total, the
                    # SUM across every continuation request made (correct
                    # for cost reporting, already folded into self._summary
                    # above) — not what any single request actually sent, so
                    # it must not be trusted as the new context size (see
                    # ContextManager.add_message's docstring).
                    context_manager.add_message(stored, prefer_estimator=True)
                    return Response.from_message(stored), requests_made

            return None, requests_made
        finally:
            self._summary.update(continuation_usage)

    def _save_response_blocks(self, response: Response) -> dict[Path, str]:
        blocks = response.code_blocks
        if not blocks:
            return {}

        # Exec can replace a same-named block with unrelated inline code.
        # Compare the actual writes before dispatch, once for the whole batch.
        unchanged = set()
        for block in blocks:
            matches = block.matches_file()
            if matches is None:
                # Only infer a renamed copy when there are no disk bytes to compare.
                matches = block.code in self._last_saved_code
            if matches:
                unchanged.add((block.abs_path, block.code))
        saved = self.task.blocks.add_blocks(blocks)
        self._block_saves = list(zip(blocks, saved))
        writes = {block.abs_path: block.code for block, ok in self._block_saves if ok}
        if not writes:
            return {}

        changed = {
            path: code
            for path, code in writes.items()
            if (path, code) not in unchanged
        }
        self._last_saved_code = set(writes.values())
        return changed

    def process(self, response: Response) -> list[ToolCallResult] | None:
        self._block_saves = []
        if isinstance(response.message.message, ErrorMessage):
            return None

        if response.task_status:
            self.task.emit('task_status', status=response.task_status)

        writes = self._save_response_blocks(response)
        if response.tool_calls and not response.errors:
            return self.task.tool_registry.process(response.tool_calls, block_writes=writes)

        if writes:
            self.task.tool_registry.repeat_guard.reset_calls()
        # A partial batch can break dependencies or let Finish run alone.
        if response.tool_calls and response.errors:
            self.log.warning(
                'Skip tool calls due to parse errors',
                skipped=[tc.id for tc in response.tool_calls],
            )
        return None

    def run(self) -> Response | None:
        try:
            return self._run()
        finally:
            self['end_time'] = time.time()

    def _similarity_effort(self) -> str | None:
        client = self.task.client
        active = getattr(client, "current", None)
        config = getattr(active, "config", None)
        effort = getattr(config, "similarity_reasoning_effort", None)
        if not effort or active.model != config.model:
            return None
        fields = config.extra_fields
        body = {**(fields.get("extra_body") or {}), **config.extra_body, **client.extra_body}
        if "thinking" in fields or "reasoning_effort" in fields:
            return None
        if "thinking" in body or body.get("reasoning_effort") not in ("none", "no_think"):
            return None
        return effort

    def _escalate_to_thinking(self, reason: str = "similarity") -> bool:
        if self._thinking_client is not None or not self._similarity_effort():
            return False
        self._thinking_client = self.task.client.current
        if reason == "dsml":
            self.log.warning(
                "Repeated DSML output exceeded threshold; escalating to thinking mode"
            )
            message = T(
                "Detected repeated DSML output; switching to thinking mode for this step."
            )
        else:
            self.log.warning(
                "Repeated similar code/content persisted after warning; escalating to thinking mode"
            )
            message = T(
                "Detected repeated similar code/content after warning; switching to thinking mode for this step."
            )
        self.task.emit("runtime_message", message=message, status="info")
        return True

    def _run(self) -> Response | None:
        max_rounds = self.task.max_rounds
        self._thinking_client = None
        message_storage = self.task.message_storage
        user_message = self.data.initial_instruction

        MAX_NO_TOOL_CALL_RETRIES = self.task.max_no_tool_call_retries
        no_tool_call_retries = 0
        # 本 step 中通过带 path 的代码块写入的文件（绝对路径，去重保序）
        saved_files: list[str] = []
        max_context_compaction_retries = self._get_max_context_compaction_retries()
        context_compaction_retries = 0
        # Shared across every truncated round within one recovery episode
        # (reset together with context_compaction_retries once a round
        # completes normally — see below) so a compaction retry that does
        # not fix persistent truncation cannot hand continuation a brand
        # new budget on the next round, multiplying the total continuation
        # requests an episode can make past what max_continuation_requests
        # configures.
        continuation_requests_used = 0
        recovery_protected_message_ids: set[str] = set()
        forced_fallback_attempted = False
        request_round = 0
        last_reminded_round = 0
        test_context_compaction_round = self._get_test_context_compaction_round()
        test_context_compaction_triggered = False

        response = None
        round = None
        while len(self['rounds']) < max_rounds:
            # 停止信号（用户取消/关闭会话）到达时，立即退出执行循环
            is_stopped = getattr(self.task, "is_stopped", None)
            if callable(is_stopped) and is_stopped():
                break

            # A retry or a continuation does not advance the accepted round count.
            number = len(self.data.rounds) + 1
            if number % ROUND_REMINDER_INTERVAL == 0 and number != last_reminded_round:
                previous = self.data.rounds[-1]
                content = self.task.prompts.get_round_reminder_prompt(number)
                reminder = message_storage.store(UserMessage(content=content))
                prior = previous.system_feedback
                messages = prior if isinstance(prior, list) else ([prior] if prior else [])
                previous.system_feedback = [*messages, reminder]
                user_message = previous.system_feedback
                last_reminded_round = number

            # 请求LLM回复
            inbox = getattr(self.task, "_steer_inbox", None)
            pending_steers = inbox.take() if inbox else []
            if pending_steers:
                prior = (
                    list(user_message) if isinstance(user_message, list)
                    else ([user_message] if user_message else [])
                )
                consumed = []
                for request_id, text in pending_steers:
                    try:
                        message = self.task.prepare_user_prompt(text)
                    except Exception:
                        inbox.unconsumed(request_id)
                        continue
                    self.data.steer_inputs.append(SteerInput(
                        message=message, before_round=len(self.data.rounds),
                    ))
                    consumed.append((request_id, message))
                if consumed:
                    # New user input may legitimately ask to rerun the same code.
                    self.task.tool_registry.reset_repeat_guard()
                    self._thinking_client = None
                    self._repeat_reasoning_rounds = 0
                    self._last_saved_code.clear()
                    # IDs are content-based. Only feedback after the latest
                    # assistant reply can already belong to this request.
                    context_ids = set()
                    for existing in reversed(self.task.context_manager.messages):
                        if isinstance(existing.message, AIMessage):
                            break
                        context_ids.add(existing.id)
                    for message in prior + [message for _, message in consumed]:
                        if message.id not in context_ids:
                            self.task.context_manager.add_message(message)
                            context_ids.add(message.id)
                    user_message = []
                    previous = self.data.rounds[-1] if self.data.rounds else None
                    assistant = previous.llm_response.message if previous else None
                    # Finish feedback may already be in context when a steer extends the turn.
                    if previous and not prior and previous.system_feedback:
                        feedback = previous.system_feedback
                        prior = feedback if isinstance(feedback, list) else [feedback]
                    for i, (request_id, message) in enumerate(consumed):
                        inbox.consumed(request_id, message, prior if i == 0 else (), assistant if i == 0 else None)
                    self.task._auto_save()
            response = self.request(user_message)
            if getattr(response, "interrupted", False):
                continue
            request_round += 1

            test_round_triggered = (
                test_context_compaction_round is not None and
                not test_context_compaction_triggered and
                request_round == test_context_compaction_round
            )
            if test_round_triggered:
                test_context_compaction_triggered = True

            compaction_reason = self._compaction_reason_for_response(response)
            if compaction_reason == 'finish_reason_length' and not test_round_triggered:
                if inbox is not None and inbox.has_pending():
                    self._discard_failed_attempt(user_message, response)
                    continue
                self._observe_context_window_from_length(response)
                remaining_continuation_budget = max(
                    0,
                    self.task.context_manager.config.max_continuation_requests
                    - continuation_requests_used,
                )
                continuation_response, requests_made = self._attempt_text_continuation(
                    response, max_requests=remaining_continuation_budget
                )
                continuation_requests_used += requests_made
                if continuation_response is None and inbox is not None and inbox.has_pending():
                    self._discard_failed_attempt(user_message, response)
                    continue
                if continuation_response is not None:
                    # Continuation recovered a complete response from the
                    # truncated one: treat it exactly like a normal reply
                    # and fall through to the rest of the loop body below,
                    # skipping the discard-and-retry branch entirely.
                    response = continuation_response
                    compaction_reason = None
                    self._clear_pending_context_window()
                    # Step.request() skipped 'response_completed' for the
                    # original truncated reply (_compaction_reason_for_message
                    # was truthy for it), and nothing else emits it — without
                    # this, consumers of that event (non-streaming display,
                    # agent response logging) never see the merged, complete
                    # text at all.
                    self.task.emit(
                        'response_completed', llm=self.task.client.name, msg=response.message
                    )
                    self.task.emit(
                        'runtime_message',
                        message="模型回复被截断，已自动续写补全",
                        status='info',
                    )
            if compaction_reason is None:
                self._confirm_pending_context_window(response)
            if compaction_reason or test_round_triggered:
                # The failed assistant response must never be summarized or
                # become the tail of the next request.
                self._discard_failed_attempt(user_message, response)
                if context_compaction_retries >= max_context_compaction_retries:
                    pending_messages = (
                        user_message if isinstance(user_message, list) else [user_message]
                    )
                    forced = {"success": False, "error": "fallback already attempted"}
                    if not forced_fallback_attempted:
                        forced_fallback_attempted = True
                        forced = self.task.compress_context(
                            reason=compaction_reason or 'finish_reason_length',
                            pending_messages=pending_messages,
                            protected_message_ids=recovery_protected_message_ids,
                            force_fallback=True,
                        )
                        forced = self._retry_unchanged_compaction_with_candidate(
                            forced,
                            reason=compaction_reason or 'finish_reason_length',
                            pending_messages=pending_messages,
                            protected_message_ids=recovery_protected_message_ids,
                            force_fallback=True,
                        )
                        if forced.get('success'):
                            if forced.get("changed", True):
                                self._mark_pending_context_window_retried()
                            recovery_protected_message_ids.update(
                                message.id for message in pending_messages
                            )
                            user_message = []
                            continue
                    message = response.message.message if response.message else None
                    if (
                        compaction_reason == 'finish_reason_length'
                        and not getattr(message, 'tool_calls', None)
                        and not isinstance(message, ErrorMessage)
                        and not self._contains_aipy_tool_marker(response)
                    ):
                        self.log.warning(
                            "Accepting text-only length-truncated response after fallback failed",
                            error=forced.get('error'),
                        )
                        response = self._restore_accepted_attempt(user_message, response)
                        self.task.emit(
                            'response_completed',
                            llm=self.task.client.name,
                            msg=response.message,
                        )
                        compaction_reason = None
                    else:
                        self.log.error(
                            "Forced context fallback could not recover request",
                            error=forced.get('error'),
                        )
                        return self._compaction_error_response(
                            response,
                            "Request cannot fit after local context fallback.",
                            context_compaction_retries,
                            compaction_reason or 'finish_reason_length',
                        )

                if compaction_reason or test_round_triggered:
                    context_compaction_retries += 1
                    reason = (
                        'test_context_compaction_round'
                        if test_round_triggered and not compaction_reason
                        else compaction_reason
                    )
                    pending_messages = (
                        user_message if isinstance(user_message, list) else [user_message]
                    )
                    result = self.task.compress_context(
                        reason=reason,
                        pending_messages=pending_messages,
                        protected_message_ids=recovery_protected_message_ids,
                    )
                    used_fallback = False
                    if not result.get('success'):
                        used_fallback = True
                        result = self.task.compress_context(
                            reason=reason,
                            pending_messages=pending_messages,
                            protected_message_ids=recovery_protected_message_ids,
                            force_fallback=True,
                        )
                    result = self._retry_unchanged_compaction_with_candidate(
                        result,
                        reason=reason,
                        pending_messages=pending_messages,
                        protected_message_ids=recovery_protected_message_ids,
                        force_fallback=used_fallback,
                    )
                    if result.get('success'):
                        if result.get("changed", True):
                            self._mark_pending_context_window_retried()
                        recovery_protected_message_ids.update(
                            message.id for message in pending_messages
                        )
                        user_message = []
                        continue
                    self.log.error("Context compaction and fallback failed", error=result.get('error'))
                    return self._compaction_error_response(
                        response,
                        "Request cannot fit after local context fallback.",
                        context_compaction_retries,
                        compaction_reason or 'finish_reason_length',
                    )

            context_compaction_retries = 0
            continuation_requests_used = 0
            recovery_protected_message_ids.clear()
            forced_fallback_attempted = False
            self.task.emit('parse_reply_completed', response=response)

            # 网络/API 错误时立即终止，不进入 no_tool_call 重试循环
            if isinstance(response.message.message, ErrorMessage):
                break

            # 创建新的Round，包含LLM回复
            round = Round(llm_response=response)

            # 始终将round添加到rounds列表中
            self._data.add_round(round)

            # 处理工具调用
            round.toolcall_results = self.process(response)
            saved_blocks = [block for block, ok in self._block_saves if ok]
            for block in saved_blocks:
                path = str(block.abs_path)
                if path not in saved_files:
                    saved_files.append(path)

            max_tokens = self.task.context_manager.config.tool_result_max_tokens

            # 检查是否调用了 Finish 工具，— 如有则立即结束
            if round.toolcall_results:
                if any(r.name == ToolName.FINISH and not r.result.error for r in round.toolcall_results):
                    # 将 FinishResult 对应的 ToolMessage 写入 context，
                    # 保证用户继续对话时 OpenAI API 收到的消息序列合法
                    # （assistant tool_calls 之后必须紧跟对应的 role:tool 消息）
                    finish_feedback = round.get_system_feedback(
                        self.task.prompts,
                        max_tokens=max_tokens,
                        result_store=self.task.result_store,
                    )
                    if finish_feedback:
                        round.system_feedback = self._store_feedback(finish_feedback, message_storage, add_to_context=True)
                    if inbox:
                        if len(self.data.rounds) < max_rounds and not inbox.finish_if_empty():
                            user_message = []
                            no_tool_call_retries = 0
                            continue
                        inbox.close()
                        result = next(
                            r.result for r in round.toolcall_results
                            if r.name == ToolName.FINISH and not r.result.error
                        )
                        self.task.emit(
                            "final_response_submitted", status=result.status,
                            deliverables=result.deliverables,
                        )
                    break

            raw_msg = response.message.message
            has_dsml = bool(
                getattr(raw_msg, "raw_contains_dsml", False)
                or has_dsml_keyword(response.message.content)
            )
            if self.task.tool_registry.repeat_guard.observe_dsml(has_dsml):
                self._escalate_to_thinking(reason="dsml")

            # 生成系统反馈消息
            system_feedback = round.get_system_feedback(
                self.task.prompts,
                max_tokens=max_tokens,
                result_store=self.task.result_store,
            )
            self._update_repeat_reasoning(round.toolcall_results or [])
            if not system_feedback:
                # 模型想调用工具但写法残缺、未能解析时，反馈格式错误而不是"纯文本"
                unparsed_tool_call = find_unparsed_tool_call(response.message.content)
                if saved_blocks:
                    # 没有工具调用，但代码块已按 path 写入文件：反馈保存结果，本轮不计入
                    # 无工具调用重试；也不清零计数，避免反复只重写同一文件（如 todo）而永不终止
                    feedback = self.task.prompts.get_blocks_saved_prompt(
                        self._block_saves, unparsed_tool_call=unparsed_tool_call
                    )
                    user_message = message_storage.store(UserMessage(content=feedback))
                    round.system_feedback = user_message
                    continue

                # LLM 返回了纯文本，没有任何工具调用 —— 强制要求使用工具
                no_tool_call_retries += 1
                if no_tool_call_retries >= MAX_NO_TOOL_CALL_RETRIES:
                    self.task.emit('no_tool_call_max_retries', retries=no_tool_call_retries)
                    self._notify_no_tool_call_max_retries(no_tool_call_retries)
                    # 未调用 Finish 而被强制终止，按失败上报
                    self.task.emit(
                        'final_response_submitted',
                        status=TaskStatus.FAILURE.value,
                        deliverables=saved_files or None,
                    )
                    break
                feedback = self.task.prompts.get_no_tool_call_prompt(
                    attempt=no_tool_call_retries,
                    max_retries=MAX_NO_TOOL_CALL_RETRIES,
                    blocks=self._block_saves,
                    unparsed_tool_call=unparsed_tool_call,
                    tool_names=self._available_tool_names(),
                    instruction=self.data.instruction,
                    saved_files=saved_files,
                )
                user_message = message_storage.store(UserMessage(content=feedback))
                # 将反馈存入 round，以便上下文管理
                round.system_feedback = user_message
                continue

            no_tool_call_retries = 0
            stored = self._store_feedback(system_feedback, message_storage)
            results = round.toolcall_results or []
            decision = self.task.tool_registry.repeat_guard.finish_round(results, saved_blocks)
            if decision and decision.escalate:
                self._escalate_to_thinking()
            content = self.task.prompts.get_repeat_reminder_prompt(decision) if decision else None
            if content:
                reminder = message_storage.store(UserMessage(content=content))
                messages = stored if isinstance(stored, list) else [stored]
                stored = [*messages, reminder]
            round.system_feedback = stored
            user_message = stored
        else:
            # The loop exited normally at max_rounds (no break): notify the
            # user instead of ending the instruction silently.
            self._notify_max_rounds_reached(max_rounds)

        # When the loop exits at max_rounds (or on a request error, or after
        # no-tool-call retries are exhausted), the last round's assistant
        # tool_calls message is already in the context but its role:tool
        # feedback never got written -- normally that only happens after the
        # next request() succeeds. Without flushing it, later requests violate
        # the OpenAI message-sequence constraint (a missing tool message).
        self._flush_last_round_feedback()

        return response

    def _update_repeat_reasoning(self, results: list[ToolCallResult]) -> None:
        """Think while the model keeps repeating a call it was reminded about."""
        # Calls in one reply were generated together, so only the count before
        # the reply shows that the model had already seen the reminder.
        before_reply: dict[str, int] = {}
        for result in results:
            if result.similar_count >= 2 * SIMILAR_REMINDER_INTERVAL:
                self._repeat_reasoning_rounds = REPEAT_REASONING_ROUNDS
                return
            if result.repeat_key is not None:
                before_reply.setdefault(result.repeat_key, result.repeat_count)
        if any(n >= REPEAT_REMINDER_COUNTS[0] for n in before_reply.values()):
            self._repeat_reasoning_rounds = REPEAT_REASONING_ROUNDS
        elif self._repeat_reasoning_rounds:
            self._repeat_reasoning_rounds -= 1

    def _notify_max_rounds_reached(self, max_rounds: int):
        """Notify the user when the step reaches the maximum number of rounds."""
        self.task.emit(
            'runtime_message',
            message=T(
                "Reached the maximum rounds ({}), this instruction has ended. "
                "Simply reply to continue the task.",
                max_rounds,
            ),
            status='warning',
        )

    def _notify_no_tool_call_max_retries(self, retries: int):
        """Notify the user when the step is terminated for lack of tool calls."""
        self.task.emit(
            'runtime_message',
            message=T(
                "The model replied {} times in a row without calling any tool, "
                "this instruction has been terminated. Simply reply to continue the task.",
                retries,
            ),
            status='warning',
        )

    def _available_tool_names(self) -> list[str]:
        """当前任务可用的内置工具名，用于提示模型"""
        registry = getattr(self.task, 'tool_registry', None)
        features = getattr(self.task, 'features', None)
        if registry is None or features is None:
            return []
        try:
            return list(registry.get_aipy_tool_descriptions(features))
        except Exception:
            self.log.exception('Failed to list available tools')
            return []

    def _flush_last_round_feedback(self):
        """Write the last round's feedback into the context if not already there.

        This keeps the message sequence valid for OpenAI-style providers after
        the step exits without sending the feedback as a request.
        """
        if not self['rounds']:
            return
        last_round = self['rounds'][-1]
        feedback = last_round.system_feedback
        if not feedback:
            return
        feedback_messages = feedback if isinstance(feedback, list) else [feedback]
        feedback_messages = [m for m in feedback_messages if isinstance(m, ChatMessage)]
        if not feedback_messages:
            return
        context_ids = {m.id for m in self.task.context_manager.messages}
        for msg in feedback_messages:
            if msg.id not in context_ids:
                self.task.context_manager.add_message(msg)
                context_ids.add(msg.id)

    def get_summary(self):
        summary = dict(self._summary)

        # 防御性保护：确保所有必要的 token 键都存在
        for key in TOKEN_USAGE_KEYS:
            summary.setdefault(key, 0)

        end_time = self['end_time'] if self['end_time'] is not None else time.time()
        summary['elapsed_time'] = int(end_time - self['start_time'])
        summary['rounds'] = len(self['rounds'])
        summaries = "{rounds} | {elapsed_time}s | Tokens: {total_tokens} (⇧{input_tokens} + ⇩{output_tokens})".format(**summary)

        extra = []
        if summary.get('reasoning_tokens'):
            extra.append(f"reasoning {summary['reasoning_tokens']}")
        cache_tokens = summary.get('cache_read_tokens', 0) + summary.get('cache_write_tokens', 0)
        if cache_tokens:
            extra.append(f"cache {cache_tokens}")
        if extra:
            summaries += " [" + ", ".join(extra) + "]"
        summary['summary'] = summaries
        return summary

    def delete_cleanup(self) -> tuple[int, int, int, int]:
        """删除步骤时的清理"""
        return self._cleaner.delete_step(self)


class StepCleaner:
    """Step级别的清理器"""

    def __init__(self, context_manager):
        self.context_manager = context_manager
        self.log = logger.bind(src='StepCleaner')

    def _execute_cleaning(self, step: 'Step', messages_to_clean: List[str], operation_name: str, log_prefix: str) -> tuple[int, int, int, int]:
        """执行清理的核心公共逻辑

        Args:
            step: 要清理的Step对象
            messages_to_clean: 需要清理的消息ID列表
            operation_name: 操作名称 (cleanup/compact/delete)
            log_prefix: 日志前缀

        Returns:
            (cleaned_count, remaining_messages, tokens_saved, tokens_remaining)
        """
        # 执行清理
        if not messages_to_clean:
            self.log.info("No messages need to be cleaned")
            stats = self.context_manager.get_stats()
            return 0, stats['message_count'], 0, stats['total_tokens']

        # 获取清理前的统计信息
        stats_before = self.context_manager.get_stats()
        messages_before = stats_before['message_count']
        tokens_before = stats_before['total_tokens']

        # 执行清理（只清理上下文消息，不影响rounds记录）
        self.log.info(f"Executing {log_prefix} with {len(messages_to_clean)} message IDs")
        deleted_result = self.context_manager.delete_messages_by_ids(messages_to_clean)
        self.log.info(f"delete_messages_by_ids returned: {deleted_result}")

        # 获取清理后的统计信息
        stats_after = self.context_manager.get_stats()
        messages_after = stats_after['message_count']
        tokens_after = stats_after['total_tokens']

        # 计算清理结果
        cleaned_count = messages_before - messages_after
        tokens_saved = tokens_before - tokens_after

        self.log.info(f"{operation_name} completed: {cleaned_count} messages deleted")
        self.log.info(f"Messages: {messages_before} -> {messages_after}")
        self.log.info(f"Tokens: {tokens_before} -> {tokens_after} (saved: {tokens_saved})")

        return cleaned_count, messages_after, tokens_saved, tokens_after

    def _get_delete_messages(self, step: 'Step') -> List[str]:
        """delete 策略：删除所有消息（包括初始指令）"""
        messages_to_clean = []

        # 1. 删除initial_instruction
        if step.data.initial_instruction:
            messages_to_clean.append(step.data.initial_instruction.id)
            self.log.info(f"Will delete initial_instruction: {step.data.initial_instruction.id}")

        # 2. 删除所有rounds的消息
        for i, round in enumerate(step.data.rounds):
            self.log.info(f"Processing Round {i}: {self._get_round_summary(round)}")
            if round.llm_response.message:
                msg_id = round.llm_response.message.id
                messages_to_clean.append(msg_id)
                self.log.info(f"✅ Will delete Round {i} LLM response: {msg_id}")

            # 检查系统反馈
            if round.system_feedback:
                if isinstance(round.system_feedback, list):
                    for msg in round.system_feedback:
                        messages_to_clean.append(msg.id)
                        self.log.info(f"✅ Will delete Round {i} system feedback: {msg.id}")
                else:
                    feedback_id = round.system_feedback.id
                    messages_to_clean.append(feedback_id)
                    self.log.info(f"✅ Will delete Round {i} system feedback: {feedback_id}")

            # 标记为删除
            round.context_deleted = True

        self.log.info(f"Will delete {len(messages_to_clean)} messages from step deletion")
        return messages_to_clean

    def delete_step(self, step: 'Step') -> tuple[int, int, int, int]:
        """删除Step时清理所有相关消息：initial_instruction + 所有rounds

        Returns:
            (cleaned_count, remaining_messages, tokens_saved, tokens_remaining)
        """
        self.log.info(f"Deleting step context: {step.data.instruction[:50]}...")

        # 使用策略选择器获取要清理的消息
        messages_to_clean = self._get_delete_messages(step)

        # 使用公共清理逻辑
        cleaned_count, remaining_messages, tokens_saved, tokens_remaining = self._execute_cleaning(step, messages_to_clean, "Step deletion", "Step deletion")

        return cleaned_count, remaining_messages, tokens_saved, tokens_remaining

    def _get_round_summary(self, round: Round) -> str:
        """获取Round的简要描述用于日志"""
        if round.llm_response.errors:
            return "LLM_ERROR"
        elif not round.toolcall_results:
            return "TEXT_ONLY"
        elif all(round._tool_call_failed(tcr) for tcr in round.toolcall_results):
            return f"TOOL_FAILED: {len(round.toolcall_results)} tools"
        else:
            success_count = sum(1 for tcr in round.toolcall_results if not round._tool_call_failed(tcr))
            return f"SUCCESS: {success_count}/{len(round.toolcall_results)} tools"
