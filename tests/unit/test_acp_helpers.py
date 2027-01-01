#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ACP helper shims for the published agent-client-protocol SDK (xero2).

aipy 0.5.4's ``apps/acp`` imports ``start_tool_call``, ``update_tool_call``,
``text_block`` and ``tool_content`` from the top-level ``acp`` package.  Those
helpers only exist in the private SDK bundled with AiPy Pro, not in the
published ``agent-client-protocol`` 1.1.x on PyPI, so ``aipy acp`` crashed at
import time outside AiPy Pro.  ``aipyapp.apps.acp.compat`` rebuilds them on
top of the public schema models.
"""

from acp.schema import (
    ContentToolCallContent,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
)

from aipyapp.apps.acp.compat import (
    start_tool_call,
    text_block,
    tool_content,
    update_tool_call,
)


def test_text_block_builds_text_content():
    block = text_block("hello")
    assert isinstance(block, TextContentBlock)
    assert block.type == "text"
    assert block.text == "hello"


def test_tool_content_wraps_block():
    content = tool_content(text_block("out"))
    assert isinstance(content, ContentToolCallContent)
    assert content.type == "content"
    assert content.content.text == "out"


def test_start_tool_call_defaults():
    msg = start_tool_call(tool_call_id="id-1", title="Run code", kind="other")
    assert isinstance(msg, ToolCallStart)
    assert msg.session_update == "tool_call"
    assert msg.tool_call_id == "id-1"
    assert msg.title == "Run code"
    assert msg.status == "in_progress"


def test_update_tool_call_with_content():
    msg = update_tool_call(
        tool_call_id="id-1",
        status="completed",
        content=[tool_content(text_block("done"))],
    )
    assert isinstance(msg, ToolCallProgress)
    assert msg.session_update == "tool_call_update"
    assert msg.tool_call_id == "id-1"
    assert msg.status == "completed"
    assert msg.content[0].content.text == "done"


def test_acp_modules_import_with_public_sdk():
    """agent/observer/client must import without the private SDK helpers."""
    from aipyapp.apps.acp.agent import AipyAcpAgent  # noqa: F401
    from aipyapp.apps.acp import observer  # noqa: F401
    from aipyapp.apps.acp import client  # noqa: F401
