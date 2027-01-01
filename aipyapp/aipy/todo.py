#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Todo list storage backed by a YAML file in the task working directory.

Provides a lightweight, session-scoped task list that the LLM maintains via
the ``TodoWrite`` tool. Unlike the memory system there is no frozen snapshot:
every tool response reflects the live state, and the whole list is rewritten
on each update (full replacement, no partial edits).

The file lives at ``<task.cwd>/<filename>`` (``TODO.yaml`` by default) so the
plan is visible to the user alongside the task artifacts.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal

import yaml
from pydantic import BaseModel, Field, StringConstraints

TODO_STATUSES = ("pending", "in_progress", "completed", "cancelled")
TODO_PRIORITIES = ("high", "medium", "low")

TodoStatus = Literal["pending", "in_progress", "completed", "cancelled"]
TodoPriority = Literal["high", "medium", "low"]
TodoContent = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class TodoItem(BaseModel):
    """A single todo entry."""

    content: TodoContent = Field(
        title="Task description",
        description="Brief, specific, actionable description of the task",
    )
    status: TodoStatus = Field(
        default="pending",
        title="Status",
        description="One of: pending, in_progress, completed, cancelled",
    )
    priority: TodoPriority = Field(
        default="medium", title="Priority", description="One of: high, medium, low"
    )


def summarize(todos: List[TodoItem]) -> str:
    """Render a compact human-readable status summary."""
    counts: Dict[str, int] = {status: 0 for status in TODO_STATUSES}
    for todo in todos:
        counts[todo.status] = counts.get(todo.status, 0) + 1
    parts = [f"{counts[status]} {status}" for status in TODO_STATUSES if counts[status]]
    return ", ".join(parts) if parts else "empty"


def remaining(todos: List[TodoItem]) -> int:
    """Number of todos that are not completed or cancelled."""
    return sum(1 for todo in todos if todo.status in ("pending", "in_progress"))


class TodoStore:
    """Load and persist a todo list as YAML on disk."""

    DEFAULT_FILENAME = "TODO.yaml"

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self) -> List[TodoItem]:
        """Read the todo list; returns an empty list when absent or invalid."""
        if not self.path.exists():
            return []
        try:
            raw = yaml.safe_load(self.path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            return []

        if isinstance(raw, dict):
            raw = raw.get("todos", [])
        if not isinstance(raw, list):
            return []

        todos: List[TodoItem] = []
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            try:
                todos.append(TodoItem(**entry))
            except Exception:
                continue
        return todos

    def save(self, todos: List[TodoItem]) -> None:
        """Atomically replace the on-disk todo list with ``todos``."""
        payload: Dict[str, Any] = {"todos": [todo.model_dump() for todo in todos]}
        content = yaml.safe_dump(
            payload, allow_unicode=True, sort_keys=False, default_flow_style=False
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            dir=str(self.path.parent), suffix=".tmp", prefix=".todo_"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(content)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, str(self.path))
        except BaseException:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise
