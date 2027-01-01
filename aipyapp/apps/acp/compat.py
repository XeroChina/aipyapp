#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ACP helper builders missing from the published agent-client-protocol SDK.

aipy 0.5.4's ``apps/acp`` imports four helpers from the top-level ``acp``
package:

* ``text_block``        – a text content block
* ``tool_content``      – a tool-call content wrapper around a content block
* ``start_tool_call``    – the ``tool_call`` session update (status in_progress)
* ``update_tool_call``   – the ``tool_call_update`` session update

Those symbols only exist in the private SDK bundled with AiPy Pro 2.3.0
(``acp/contrib`` + patched ``acp/__init__``); PyPI's agent-client-protocol
1.1.x ships the schema models but not the helpers.  These wrappers rebuild the
same wire shape using the public models so ``aipy acp`` can start on a plain
pip install.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

from acp.schema import (
    ContentToolCallContent,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
)


def text_block(text: str) -> TextContentBlock:
    """Build a ``text`` content block."""
    return TextContentBlock(type="text", text=text)


def tool_content(block: Any) -> ContentToolCallContent:
    """Wrap a content block as tool-call content."""
    return ContentToolCallContent(type="content", content=block)


def start_tool_call(
    *,
    tool_call_id: str,
    title: str,
    kind: str = "other",
    status: str = "in_progress",
    content: Optional[Iterable[Any]] = None,
    locations: Any = None,
    raw_input: Any = None,
    raw_output: Any = None,
    field_meta: Any = None,
) -> ToolCallStart:
    """Build a ``tool_call`` session update (tool call started)."""
    return ToolCallStart(
        session_update="tool_call",
        tool_call_id=tool_call_id,
        title=title,
        kind=kind,
        status=status,
        content=list(content) if content is not None else None,
        locations=locations,
        raw_input=raw_input,
        raw_output=raw_output,
        field_meta=field_meta,
    )


def update_tool_call(
    *,
    tool_call_id: str,
    status: Optional[str] = None,
    content: Optional[Iterable[Any]] = None,
    title: Optional[str] = None,
    kind: Optional[str] = None,
    locations: Any = None,
    raw_input: Any = None,
    raw_output: Any = None,
    field_meta: Any = None,
) -> ToolCallProgress:
    """Build a ``tool_call_update`` session update (progress / completion)."""
    return ToolCallProgress(
        session_update="tool_call_update",
        tool_call_id=tool_call_id,
        status=status,
        content=list(content) if content is not None else None,
        title=title,
        kind=kind,
        locations=locations,
        raw_input=raw_input,
        raw_output=raw_output,
        field_meta=field_meta,
    )
