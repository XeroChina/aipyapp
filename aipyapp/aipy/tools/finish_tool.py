#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Finish tool — mark the task as complete."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field

from ..types import Error
from .base import TaskStatus, Tool, ToolName, ToolResult, register_tool


class FinishArgs(BaseModel):
    """Mark the task as complete. The final response to the user MUST be
    delivered as normal text output BEFORE calling this tool.

    When to use:
    - When the task is fully complete and all previous tool calls succeeded —
      call Finish with status="success".
    - When you want to reply conversationally — output your reply as text, then
      call Finish.
    - When you cannot proceed (e.g., missing info, refusal) — explain why in
      text, then call Finish with status="failure".

    CRITICAL Rules:
    - Output your final response as natural text FIRST, then call Finish. The
      user sees your text output; Finish just signals completion.
    - Every agent turn MUST end with a tool call. Never output plain text
      without a tool call.
    - MUST be called alone. Do NOT combine with other tool calls in the same
      response.
    - Only call `Finish` after all errors are resolved. If any previous tool
      call failed, fix the error first before calling `Finish`.
    """

    status: TaskStatus = Field(
        title="Task status",
        description="Whether the task succeeded or failed. Use 'success' for "
        "completed tasks, 'failure' for tasks that cannot be completed.",
    )
    deliverables: Optional[List[str]] = Field(
        default=None,
        title="Deliverables",
        description="Optional list of generated file paths (absolute paths). "
        "Include this if the task required creating or modifying files.",
    )


class FinishResult(ToolResult):
    """finish tool result"""

    status: TaskStatus = Field(title="Task status")
    deliverables: Optional[List[str]] = Field(default=None, title="Deliverables")


@register_tool
class FinishTool(Tool):
    """Finish tool"""

    name = ToolName.FINISH
    args_schema = FinishArgs
    result_schema = FinishResult
    is_finish = True

    def execute(self, task, args) -> FinishResult:
        if not isinstance(args, FinishArgs):
            return FinishResult(
                status=TaskStatus.FAILURE,
                error=Error.new("Invalid arguments for finish tool"),
            )

        if getattr(task, "_steer_inbox", None) is None:
            task.emit(
                "final_response_submitted",
                status=args.status,
                deliverables=args.deliverables,
            )
        return FinishResult(status=args.status, deliverables=args.deliverables)
