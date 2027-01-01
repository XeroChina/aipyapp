#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Event observer that bridges aipy task events to ACP `session/update` notifications.

The aipy `Task` runs synchronously in a worker thread, while the ACP connection
runs on the main asyncio loop. High-frequency LLM stream chunks are buffered and
coalesced on the loop to avoid one cross-thread RPC per token. Low-frequency
tool and error updates are still flushed synchronously so ordering is preserved.

The observer exposes ``on_*`` handlers that are registered on the task's
``event_bus`` (via ``add_listener``) for the duration of a single turn.
"""

from __future__ import annotations

import asyncio
import threading
import uuid
from typing import Any

from loguru import logger

import acp
try:
    from acp import start_tool_call, text_block, tool_content, update_tool_call
except ImportError:  # published SDK (1.1.x) lacks these helpers
    from .compat import start_tool_call, text_block, tool_content, update_tool_call
from acp.schema import AgentMessageChunk, AgentThoughtChunk

from .sandbox_postprocess import enrich_tool_result_if_sandbox_blocked


class ACPObserver:
    """Forward one aipy Task's events as ACP ``session/update`` notifications.

    Event handlers run on the Task worker thread while ``session_update`` is a
    coroutine on the main asyncio loop. Streamed text is batched into a small
    queue drained by the loop at short intervals; tool events flush the text
    queue first, then send synchronously to avoid out-of-order UI updates.
    """

    _FLUSH_INTERVAL = 0.03
    _MAX_BATCH_CHARS = 4096
    _MAX_PENDING_CHARS = 65536

    def __init__(
        self,
        conn: acp.Client,
        session_id: str,
        loop: asyncio.AbstractEventLoop,
        user_message_id: str | None = None,
        task: Any | None = None,
    ):
        self._conn = conn
        self._session_id = session_id
        self._loop = loop
        self._user_message_id = user_message_id
        self._task = task
        # Whether a streamed chunk was already sent in this request; used to
        # suppress a duplicate response_completed send.
        self._streamed_in_request = False
        # Agent message ID for the current LLM request (regenerated on every
        # request_started).
        self._current_agent_message_id: str | None = None
        self._send_timeout = 30.0
        self._pending_updates: list[Any] = []
        self._pending_chars = 0
        self._pending_lock = threading.Lock()
        self._flush_handle: asyncio.TimerHandle | None = None
        self._drain_task: asyncio.Task | None = None
        self._closed = False
        self._log = logger.bind(src="acp.observer")

    # ------------------------------------------------------------------ utils
    def _send_direct(self, update: Any) -> None:
        """Synchronously send one low-frequency ``session_update``."""
        coro = self._conn.session_update(self._session_id, update)
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            future.result(timeout=self._send_timeout)
        except Exception:
            self._log.exception("Failed to send session/update")

    def _send_queued(self, update: Any) -> None:
        """Queue a high-frequency stream update; the asyncio loop drains it shortly."""
        with self._pending_lock:
            if self._closed:
                return
            self._pending_updates.append(update)
            self._pending_chars += _update_text_len(update)
            delay = (
                0
                if self._pending_chars >= self._MAX_BATCH_CHARS
                else self._FLUSH_INTERVAL
            )
            should_block = self._pending_chars >= self._MAX_PENDING_CHARS
        self._loop.call_soon_threadsafe(self._schedule_drain, delay)
        if should_block:
            self.flush_sync()

    def _send_ordered(self, update: Any) -> None:
        """Flush the stream queue, then send the low-frequency event synchronously."""
        self.flush_sync()
        self._send_direct(update)

    def _schedule_drain(self, delay: float) -> None:
        if self._closed:
            return
        if delay <= 0:
            if self._flush_handle is not None:
                self._flush_handle.cancel()
                self._flush_handle = None
            self._start_drain()
            return
        if self._flush_handle is None:
            self._flush_handle = self._loop.call_later(delay, self._start_drain)

    def _start_drain(self) -> None:
        self._flush_handle = None
        if self._drain_task is not None and not self._drain_task.done():
            return
        self._drain_task = self._loop.create_task(self._drain_pending())
        self._drain_task.add_done_callback(self._on_drain_done)

    def _on_drain_done(self, task: asyncio.Task) -> None:
        if self._drain_task is task:
            self._drain_task = None
        try:
            task.result()
        except Exception:
            self._log.exception("Failed to drain session/update queue")
        with self._pending_lock:
            has_pending = bool(self._pending_updates)
        if has_pending and not self._closed:
            self._schedule_drain(self._FLUSH_INTERVAL)

    async def _drain_pending(self) -> None:
        while True:
            with self._pending_lock:
                batch = self._pending_updates
                self._pending_updates = []
                self._pending_chars = 0
            if not batch:
                return
            for update in _coalesce_stream_updates(batch):
                try:
                    await self._conn.session_update(self._session_id, update)
                except Exception:
                    self._log.exception("Failed to send queued session/update")

    async def flush(self) -> None:
        """Wait until all queued stream updates have been sent."""
        if self._flush_handle is not None:
            self._flush_handle.cancel()
            self._flush_handle = None
        while True:
            task = self._drain_task
            if (
                task is not None
                and not task.done()
                and task is not asyncio.current_task()
            ):
                try:
                    await task
                except Exception:
                    self._log.exception("Failed to wait for session/update drain")
                continue
            with self._pending_lock:
                has_pending = bool(self._pending_updates)
            if not has_pending:
                return
            await self._drain_pending()

    async def aclose(self) -> None:
        """Flush and close the observer; late events are dropped after closing."""
        await self.flush()
        with self._pending_lock:
            self._closed = True
            self._pending_updates = []
            self._pending_chars = 0
        if self._flush_handle is not None:
            self._flush_handle.cancel()
            self._flush_handle = None

    def flush_sync(self) -> None:
        """Synchronously wait for the stream queue to flush from the worker thread."""
        future = asyncio.run_coroutine_threadsafe(self.flush(), self._loop)
        try:
            future.result(timeout=self._send_timeout)
        except Exception:
            self._log.exception("Failed to flush session/update queue")

    # ----------------------------------------- chunk builders with messageId
    def _agent_message_chunk(self, text: str) -> AgentMessageChunk:
        """Build an ``agent_message_chunk`` carrying the current messageId."""
        meta = (
            {"messageId": self._current_agent_message_id}
            if self._current_agent_message_id
            else None
        )
        return AgentMessageChunk(
            session_update="agent_message_chunk",
            content=text_block(text + "\n"),
            field_meta=meta,
        )

    def _agent_thought_chunk(self, text: str) -> AgentThoughtChunk:
        """Build an ``agent_thought_chunk`` carrying the current messageId."""
        meta = (
            {"messageId": self._current_agent_message_id}
            if self._current_agent_message_id
            else None
        )
        return AgentThoughtChunk(
            session_update="agent_thought_chunk",
            content=text_block(text + "\n"),
            field_meta=meta,
        )

    # ---------------------------------------------------------- LLM streaming
    def on_request_started(self, event: Any) -> None:  # noqa: ARG002
        """Reset per-request state and mint a new agent message UUID."""
        self._streamed_in_request = False
        self._current_agent_message_id = str(uuid.uuid4())

    def on_stream(self, event: Any) -> None:
        """Forward LLM deltas as ACP ``agent_message_chunk`` / thought chunks."""
        lines = event.lines or []
        if not lines:
            return
        text = "".join(lines)
        if not text:
            return
        # Reasoning goes to the thought channel; normal output to the message channel.
        if event.reason:
            self._send_queued(self._agent_thought_chunk(text))
        else:
            self._send_queued(self._agent_message_chunk(text))
            self._streamed_in_request = True

    def on_response_completed(self, event: Any) -> None:
        """Fallback for non-streaming backends: send the full response once."""
        if self._streamed_in_request:
            return
        msg = event.msg
        content = getattr(msg, "content", None)
        if content is None:
            return
        if not isinstance(content, str):
            content = str(content)
        if not content:
            return
        self._send_ordered(self._agent_message_chunk(content))

    # --------------------------------------------------------------- tool calls
    def on_tool_call_started(self, event: Any) -> None:
        """Tool call started: push ``start_tool_call`` (status in_progress)."""
        tc = event.tool_call
        title = tc.funcname or str(tc.name)
        self._send_ordered(
            start_tool_call(
                tool_call_id=tc.id,
                title=title,
                kind="other",
                status="in_progress",
                raw_input=tc.arguments if isinstance(tc.arguments, dict) else None,
            )
        )

    def on_tool_call_completed(self, event: Any) -> None:
        """Tool call finished: detect error fields and push ``update_tool_call``."""
        result = event.result
        tool_result = result.result
        tool_result, sandbox_blocked = enrich_tool_result_if_sandbox_blocked(
            tool_name=result.tool_name, raw_result=tool_result, task=self._task
        )
        text, failed = _format_tool_result(tool_result)
        if sandbox_blocked:
            failed = True
        status = "failed" if failed else "completed"
        self._send_ordered(
            update_tool_call(
                tool_call_id=result.id,
                status=status,
                content=[tool_content(text_block(text))],
            )
        )

    # ------------------------------------------------------------------ misc
    def on_exception(self, event: Any) -> None:
        """Send internal Task exceptions as an agent message with ``[error]``."""
        msg = getattr(event, "msg", "") or "Internal error"
        if self._current_agent_message_id is None:
            self._current_agent_message_id = str(uuid.uuid4())
        self._send_ordered(self._agent_message_chunk(f"[error] {msg}"))


def _update_text_len(update: Any) -> int:
    text = _text_block_text(getattr(update, "content", None))
    return len(text)


def _text_block_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        value = content.get("text")
        return value if isinstance(value, str) else ""
    value = getattr(content, "text", None)
    return value if isinstance(value, str) else ""


def _chunk_meta(update: Any) -> Any:
    return getattr(update, "field_meta", None) or getattr(update, "_meta", None)


def _coalesce_stream_updates(updates: list[Any]) -> list[Any]:
    """Merge adjacent agent text/thought chunks that share the same messageId."""
    out: list[Any] = []
    current_kind: str | None = None
    current_meta: Any = None
    current_text: list[str] = []

    def flush_current() -> None:
        nonlocal current_kind, current_meta, current_text
        if current_kind is None:
            return
        content = "".join(current_text)
        model = (
            AgentThoughtChunk
            if current_kind == "agent_thought_chunk"
            else AgentMessageChunk
        )
        out.append(
            model(
                session_update=current_kind,
                content=text_block(content),
                field_meta=current_meta,
            )
        )
        current_kind = None
        current_meta = None
        current_text = []

    for update in updates:
        kind = getattr(update, "session_update", None)
        text = _text_block_text(getattr(update, "content", None))
        if kind not in {"agent_message_chunk", "agent_thought_chunk"} or text == "":
            flush_current()
            out.append(update)
            continue
        meta = _chunk_meta(update)
        if kind != current_kind or meta != current_meta:
            flush_current()
            current_kind = kind
            current_meta = meta
        current_text.append(text)

    flush_current()
    return out


def _format_tool_result(result: Any) -> tuple[str, bool]:
    """Render ``ToolCallResult.result`` as a ``(text, failed)`` pair.

    Prefers pydantic's ``model_dump_json`` to preserve structure; dicts fall
    back to ``json.dumps``; everything else is ``str(result)``. A non-empty
    ``error`` field counts as failed.
    """
    failed = False
    error = getattr(result, "error", None)
    if error is not None:
        failed = True

    if hasattr(result, "model_dump_json"):
        try:
            return result.model_dump_json(exclude_none=True), failed
        except Exception:
            pass
    if isinstance(result, dict):
        try:
            import json

            return json.dumps(result, ensure_ascii=False, default=str), failed
        except Exception:
            return str(result), failed
    return str(result), failed
