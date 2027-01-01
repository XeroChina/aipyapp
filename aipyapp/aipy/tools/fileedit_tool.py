#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""FileEdit tool — modify an existing text file incrementally."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from ..types import Error
from .base import Tool, ToolName, ToolResult, register_tool


class FileEditToolArgs(BaseModel):
    """Modify an existing text file incrementally.

    Notes:
    - Intended for fixing or refining existing files without rewriting the
      entire file.
    - Prefer `FileEdit` over `Write` when making small targeted fixes to
      generated project files.
    """

    path: str = Field(
        title="File path",
        description="Text file path to edit",
        min_length=1,
        strip_whitespace=True,
    )
    old: str = Field(
        title="Text to replace",
        description="Exact string to find and replace (must match exactly "
        "including whitespace)",
        min_length=1,
    )
    new: str = Field(
        title="Replacement text",
        description="Replacement string (can be empty for deletion)",
    )
    replace_all: Optional[bool] = Field(
        False,
        title="Replace all occurrences",
        description="Replace all occurrences. false: Replace only the first "
        "occurrence (safer). true: Replace all occurrences.",
    )


class FileEditToolResult(ToolResult):
    """FileEdit tool result"""

    path: str | None = Field(default=None, title="Resolved file path")
    replacements: int | None = Field(
        default=None, title="Number of replacements applied"
    )
    warning: str | None = Field(
        default=None, title="Memory limit notice (edit still succeeded)"
    )


@register_tool
class FileEditTool(Tool):
    """FileEdit tool"""

    name = ToolName.FILEEDIT
    args_schema = FileEditToolArgs
    result_schema = FileEditToolResult

    def execute(self, task, args) -> FileEditToolResult:
        if not isinstance(args, FileEditToolArgs):
            return FileEditToolResult(
                error=Error.new("Invalid arguments for FileEdit tool")
            )

        try:
            path = Path(args.path).expanduser()
            if not path.is_absolute():
                path = task.cwd / path
            path = path.resolve()

            memory_store = getattr(getattr(task, "manager", None), "memory_store", None)

            if not path.exists():
                return FileEditToolResult(
                    path=str(path), error=Error.new("File not found")
                )
            if not path.is_file():
                return FileEditToolResult(
                    path=str(path), error=Error.new("Path is not a file")
                )

            content = path.read_text(encoding="utf-8")
            old_str = args.old
            new_str = args.new
            replace_all = bool(args.replace_all)

            if old_str not in content:
                return FileEditToolResult(
                    path=str(path),
                    error=Error.new(f"No match found for {old_str[:50]}..."),
                )

            match_count = content.count(old_str)
            if match_count > 1 and not replace_all:
                return FileEditToolResult(
                    path=str(path),
                    error=Error.new(
                        f"Multiple matches found for {old_str[:50]}...",
                        suggestion="set replace_all: true or provide more "
                        "specific context",
                    ),
                )

            replacements = match_count if replace_all else 1
            new_content = content.replace(old_str, new_str, -1 if replace_all else 1)

            guard = (
                memory_store.check_write(path, new_content) if memory_store else None
            )
            if guard and guard.error:
                return FileEditToolResult(path=str(path), error=Error.new(guard.error))

            content = guard.content if guard else new_content
            path.write_text(content, encoding="utf-8")

            return FileEditToolResult(
                path=str(path),
                replacements=replacements,
                warning=guard.notice if guard else None,
            )
        except UnicodeDecodeError as e:
            return FileEditToolResult(
                path=str(path) if "path" in locals() else args.path,
                error=Error.new("Failed to decode file as UTF-8 text", details=str(e)),
            )
        except Exception as e:
            task.get_logger("FileEditTool").exception(
                f"FileEdit failed with exception: {e}"
            )
            return FileEditToolResult(
                path=str(path) if "path" in locals() else args.path,
                error=Error.new("FileEdit failed with exception", exception=str(e)),
            )
