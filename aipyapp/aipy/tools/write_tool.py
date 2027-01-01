#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Write tool — write a text file to disk."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from ..memory import is_memory_path
from ..types import Error
from .base import Tool, ToolName, ToolResult, register_tool


class WriteToolArgs(BaseModel):
    """Write a text file to disk.

    Notes:
    - Parent directories are created automatically when needed.
    - Intended for regular text files.
    """

    path: str = Field(
        title="File path",
        description="Text file path to write",
        min_length=1,
        strip_whitespace=True,
    )
    content: str = Field(
        title="File content", description="Content to write to the file"
    )
    append: Optional[bool] = Field(
        False,
        title="Append mode",
        description="Append to the file instead of overwriting it.",
    )


class WriteToolResult(ToolResult):
    """Write tool result"""

    path: str | None = Field(default=None, title="Resolved file path")
    bytes_written: int | None = Field(default=None, title="Bytes written")
    appended: bool | None = Field(default=None, title="Whether append mode was used")
    warning: str | None = Field(
        default=None, title="Memory limit notice (write still succeeded)"
    )


@register_tool
class WriteTool(Tool):
    """Write tool"""

    name = ToolName.WRITE
    args_schema = WriteToolArgs
    result_schema = WriteToolResult

    def execute(self, task, args) -> WriteToolResult:
        if not isinstance(args, WriteToolArgs):
            return WriteToolResult(error=Error.new("Invalid arguments for Write tool"))

        try:
            path = Path(args.path).expanduser()
            if not path.is_absolute():
                path = task.cwd / path
            path = path.resolve()

            memory_store = getattr(getattr(task, "manager", None), "memory_store", None)
            memory_dir = memory_store.memory_dir if memory_store else None

            path.parent.mkdir(parents=True, exist_ok=True)

            if is_memory_path(path, memory_dir):
                # Memory writes are validated and possibly truncated, so they
                # are always full-content writes.
                content = args.content
                if args.append and path.exists():
                    try:
                        content = path.read_text(encoding="utf-8") + args.content
                    except (OSError, UnicodeDecodeError) as e:
                        return WriteToolResult(
                            path=str(path),
                            error=Error.new(
                                "Failed to read existing memory file for append; "
                                "refusing to overwrite it",
                                exception=str(e),
                            ),
                        )
                guard = memory_store.check_write(path, content)
                if guard.error:
                    return WriteToolResult(path=str(path), error=Error.new(guard.error))
                with open(path, "w", encoding="utf-8") as f:
                    written = f.write(guard.content)
                return WriteToolResult(
                    path=str(path),
                    bytes_written=written,
                    appended=False,
                    warning=guard.notice,
                )

            mode = "a" if args.append else "w"
            with open(path, mode, encoding="utf-8") as f:
                written = f.write(args.content)

            return WriteToolResult(
                path=str(path), bytes_written=written, appended=bool(args.append)
            )
        except Exception as e:
            task.get_logger("WriteTool").exception(f"Write failed with exception: {e}")
            return WriteToolResult(
                path=str(path) if "path" in locals() else args.path,
                error=Error.new("Write failed with exception", exception=str(e)),
            )
