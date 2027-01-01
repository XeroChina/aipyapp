#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""MCP tool — delegate a tool call to the MCP manager."""

from __future__ import annotations

import json

from pydantic import BaseModel

from .base import Tool, ToolName, ToolResult, register_tool


class MCPToolArgs(BaseModel):
    """MCP tool arguments"""

    model_config = {"extra": "allow"}


class MCPToolResult(ToolResult):
    """MCP tool result"""

    model_config = {"extra": "allow"}


@register_tool
class MCPTool(Tool):
    """MCP tool"""

    name = ToolName.MCP
    args_schema = MCPToolArgs
    result_schema = MCPToolResult
    is_mcp_fallback = True
    expose_in_schema = False

    def execute(self, task, args) -> MCPToolResult:
        mcp_args = args
        arguments = mcp_args.model_dump() if hasattr(mcp_args, "model_dump") else {}
        result = task.mcp.call_tool(self.funcname, arguments)

        # Expand the dict returned by call_tool into MCPToolResult fields
        result = json.loads(json.dumps(result, default=str, ensure_ascii=False))
        if result.get("error"):
            # A string "error" value would fail validation against the
            # Error-typed `error` field, so rename it.
            result["err"] = result["error"]
            del result["error"]
        return MCPToolResult(**result)
