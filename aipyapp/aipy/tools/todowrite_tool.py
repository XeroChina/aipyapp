#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""TodoWrite tool — maintain a structured task list for the current task."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field

from ..todo import TodoItem, TodoStore, remaining, summarize
from ..types import Error
from .base import Tool, ToolName, ToolResult, register_tool


class TodoWriteArgs(BaseModel):
    """Create and maintain a structured task list for the current task. Tracks
    progress, organizes multi-step work, and surfaces status to the user.

    The `todos` argument is the FULL updated list — every call replaces the
    whole list, so always pass all items with their latest statuses.

    <when_to_use>
    Use proactively when:
    - The task requires 3+ distinct steps or actions (not just 3 tool calls for
      a single conceptual step)
    - The work is non-trivial and benefits from planning
    - The user provides multiple tasks (numbered or comma-separated) or
      explicitly asks for a todo list
    - New instructions arrive — capture them as todos
    - You start a task — mark it `in_progress` (only one at a time) before
      working
    - You finish a task — mark it `completed` and add any follow-ups discovered
      during the work

    Skip when:
    - The work is a single, straightforward task (or <3 trivial steps)
    - The request is purely informational or conversational
    - Tracking adds no organizational value
    </when_to_use>

    <states>
    - `pending` — not started
    - `in_progress` — actively working (exactly ONE at a time)
    - `completed` — finished successfully
    - `cancelled` — no longer needed
    </states>

    <rules>
    - Update status in real time; don't batch completions
    - Mark `completed` only after the required work is actually done, including
      any required verification. Never based on intent.
    - Keep exactly one `in_progress` while work remains
    - If blocked or partial, keep it `in_progress` and add a follow-up todo
      describing the blocker
    - Preserve user-provided commands verbatim (flags, args, order)
    - Items should be specific and actionable; break large work into smaller
      steps
    - Pass the complete list every time; do not send partial updates
    </rules>

    <example>
    User: "Add a dark mode toggle and run the tests"
    Todos:
      1. Add dark mode toggle (in_progress, high)
      2. Run the test suite (pending, high)
    After the toggle works, mark (1) completed and (2) in_progress, then run
    the tests and mark (2) completed.
    </example>
    """

    todos: List[TodoItem] = Field(
        title="Updated todo list",
        description="The complete updated todo list (full replacement)",
    )


class TodoWriteResult(ToolResult):
    """TodoWrite tool result"""

    todos: Optional[List[TodoItem]] = Field(
        default=None, title="Current todo list after the update"
    )
    summary: Optional[str] = Field(default=None, title="Status summary")
    remaining: Optional[int] = Field(
        default=None, title="Number of pending/in-progress todos"
    )
    path: Optional[str] = Field(default=None, title="Todo file path")


@register_tool
class TodoWriteTool(Tool):
    """TodoWrite tool"""

    name = ToolName.TODOWRITE
    args_schema = TodoWriteArgs
    result_schema = TodoWriteResult
    feature = "todo"

    def execute(self, task, args) -> TodoWriteResult:
        if not isinstance(args, TodoWriteArgs):
            return TodoWriteResult(
                error=Error.new("Invalid arguments for TodoWrite tool")
            )

        manager = getattr(task, "manager", None)
        default_name = TodoStore.DEFAULT_FILENAME
        filename = getattr(manager, "todo_filename", default_name) or default_name
        path = Path(task.cwd) / filename
        store = TodoStore(path)

        try:
            store.save(args.todos)
        except Exception as e:
            task.get_logger("TodoWriteTool").exception(
                f"TodoWrite failed to persist todos: {e}"
            )
            return TodoWriteResult(
                path=str(path),
                error=Error.new("Failed to write todo file", exception=str(e)),
            )

        task.emit("todo_updated", todos=[t.model_dump() for t in args.todos])

        return TodoWriteResult(
            todos=args.todos,
            summary=summarize(args.todos),
            remaining=remaining(args.todos),
            path=str(path),
        )
