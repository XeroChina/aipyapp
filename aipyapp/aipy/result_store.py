#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Storage and retrieval for tool results too large to inline in context.

A result over budget is stored in full via ``MessageStorage`` (content-addressed,
so re-storing identical content is a no-op) and indexed by a ``StoredResultRef``.
Only a bounded preview plus the ref's ``result_id`` goes into the LLM context;
the full text stays retrievable via the ``ReadResult`` tool's pagination.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pydantic import BaseModel

from ..llm import AIMessage, ToolMessage
from .budget import estimate_text_tokens
from .chat import MessageStorage
from .tool_result_truncation import truncate_tool_result_content

# Default per-page token budget for ReadResult responses, applied on top of
# (and never exceeding) whatever char-based ``limit`` the caller requested.
DEFAULT_PAGE_TOKEN_BUDGET = 4096

# Prefix for the ToolMessage.tool_call_id an archived full result is stored
# under. Must never equal a real tool_call_id: ContextManager._find_tool_message()
# searches MessageStorage by exact tool_call_id match (to recover a missing
# role:tool response for repair_tool_call_tail), and returns the first match
# by insertion order. Storing the archive under the SAME tool_call_id as the
# real (small, preview) feedback ToolMessage — which is stored later — made
# that search return the archived full text instead, silently restoring
# 30,000 raw characters into context in place of a 13-character preview.
_ARCHIVE_TOOL_CALL_ID_PREFIX = "aipy-archived-result:"


class StoredResultRef(BaseModel):
    result_id: str
    message_id: str
    tool_call_id: str
    tool_name: str
    total_chars: int
    sha256: str


@dataclass
class ResultPage:
    result_id: str
    content: str
    next_offset: int
    total_chars: int
    eof: bool


def _shorten_to_token_budget(text: str, token_budget: int) -> str:
    """Cut ``text`` down to at most ``token_budget`` estimated tokens.

    A plain prefix cut (binary search over length): the caller already
    windowed the text to the requested char range, so shortening further
    just trims the tail of that window and the resulting ``next_offset``
    reflects exactly what was returned.
    """
    if token_budget <= 0:
        # 0 (or negative) means "no limit", matching
        # truncate_tool_result_content's convention for tool_result_max_tokens.
        return text
    if estimate_text_tokens(text) <= token_budget:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate_text_tokens(text[:mid]) <= token_budget:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo]


class ResultStore:
    """Per-task index over large tool results, backed by ``MessageStorage``."""

    def __init__(
        self,
        message_storage: MessageStorage,
        result_refs: dict[str, StoredResultRef],
    ):
        self.message_storage = message_storage
        self.result_refs = result_refs

    def put(
        self, *, tool_call_id: str, tool_name: str, text: str
    ) -> tuple[StoredResultRef, bool]:
        """Store ``text`` and return ``(ref, created)``.

        Content-addressed: the same ``(tool_call_id, tool_name, text)`` always
        maps to the same ``result_id``, so a repeat call returns the existing
        ref with ``created=False`` instead of writing a duplicate entry.
        """
        stored = self.message_storage.store(
            ToolMessage(
                tool_call_id=f"{_ARCHIVE_TOOL_CALL_ID_PREFIX}{tool_call_id}",
                name=tool_name,
                content=text,
            )
        )
        result_id = stored.id
        existing = self.result_refs.get(result_id)
        if existing is not None:
            return existing, False

        ref = StoredResultRef(
            result_id=result_id,
            message_id=stored.id,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            total_chars=len(text),
            sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        )
        self.result_refs[result_id] = ref
        return ref, True

    def get_text(self, result_id: str) -> str | None:
        ref = self.result_refs.get(result_id)
        if ref is None:
            return None
        message = self.message_storage.get(ref.message_id)
        if message is None:
            return None
        if isinstance(message, AIMessage):
            parts = []
            if message.content:
                parts.append(message.content)
            if message.tool_calls:
                for tc in message.tool_calls:
                    parts.append(tc.function.arguments_text or "")
            if parts:
                return "\n".join(parts) if len(parts) > 1 else parts[0]
            return ""
        return message.content

    def read_page(
        self,
        result_id: str,
        offset: int,
        limit: int,
        *,
        token_budget: int = DEFAULT_PAGE_TOKEN_BUDGET,
    ) -> ResultPage | None:
        """Return a page of a stored result, or None when the id/text is gone.

        Char range ``[offset, offset+limit)`` is windowed first, then further
        shortened to ``token_budget`` estimated tokens. Never creates a new
        result ref: pagination only reads an existing entry.
        """
        text = self.get_text(result_id)
        if text is None:
            return None

        total_chars = len(text)
        end = min(total_chars, offset + limit)
        content = text[offset:end] if offset < total_chars else ""
        content = _shorten_to_token_budget(content, token_budget)
        next_offset = offset + len(content)
        return ResultPage(
            result_id=result_id,
            content=content,
            next_offset=next_offset,
            total_chars=total_chars,
            eof=next_offset >= total_chars,
        )


def render_preview(full_text: str, max_tokens: int, ref: StoredResultRef) -> str:
    """Bound ``full_text`` to ``max_tokens`` and append a pointer to the full result."""
    preview = truncate_tool_result_content(full_text, max_tokens)
    return (
        f"{preview}\n\n"
        f"[Full result: {ref.total_chars:,d} chars, stored as result_id=\"{ref.result_id}\". "
        f"Use the ReadResult tool (result_id=\"{ref.result_id}\", offset=0) to read more.]"
    )
