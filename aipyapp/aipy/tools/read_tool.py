#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Read tool — read a text file from disk with optional line pagination."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from ..types import Error
from .base import Tool, ToolName, ToolResult, register_tool


class ReadToolArgs(BaseModel):
    """Read a text file from disk with optional line pagination.

    Notes:
    - Intended for regular text files.
    - Always reads with paging: default offset=1, limit=2000 (max 2000).
    """

    path: str = Field(
        title="File path",
        description="Text file path to read",
        min_length=1,
        strip_whitespace=True,
    )
    offset: Optional[int] = Field(
        default=None, title="Offset", description="1-based starting line number"
    )
    limit: Optional[int] = Field(
        default=None,
        title="Limit",
        description="Maximum number of lines to return (default: 2000, max: 2000)",
    )


class ReadToolResult(ToolResult):
    """Read tool result"""

    path: str | None = Field(default=None, title="Resolved file path")
    content: str | None = Field(default=None, title="File content")
    offset: int | None = Field(default=None, title="Line offset used")
    limit: int | None = Field(default=None, title="Line limit used")
    lines_returned: int | None = Field(default=None, title="Number of lines returned")
    truncated: bool | None = Field(
        default=None, title="Whether output was truncated due to limit"
    )


@register_tool
class ReadTool(Tool):
    """Read tool"""

    name = ToolName.READ
    args_schema = ReadToolArgs
    result_schema = ReadToolResult

    def execute(self, task, args) -> ReadToolResult:
        if not isinstance(args, ReadToolArgs):
            return ReadToolResult(error=Error.new("Invalid arguments for Read tool"))

        # Resolve path before try so the except block does not rely on locals()
        path: Path = Path(args.path).expanduser()
        if not path.is_absolute():
            path = task.cwd / path
        path = path.resolve()

        try:
            if not path.exists():
                return ReadToolResult(path=str(path), error=Error.new("File not found"))
            if not path.is_file():
                return ReadToolResult(
                    path=str(path), error=Error.new("Path is not a file")
                )

            # Resolve pagination parameters: always read with paging
            limit = min(args.limit, 2000) if args.limit is not None else 2000
            offset = max(args.offset, 1) if args.offset is not None else 1

            # Paginated read: use islice to skip lines without loading the whole file
            with open(path, "r", encoding="utf-8") as f:
                start_idx = offset - 1  # offset is 1-based, convert to 0-based index
                selected_lines = list(itertools.islice(f, start_idx, start_idx + limit))
            content = "".join(selected_lines)
            lines_returned = len(selected_lines)
            truncated = lines_returned == limit
            return ReadToolResult(
                path=str(path),
                content=content,
                offset=offset,
                limit=limit,
                lines_returned=lines_returned,
                truncated=truncated,
            )
        except UnicodeDecodeError as e:
            return ReadToolResult(
                path=str(path),
                error=Error.new("Failed to decode file as UTF-8 text", details=str(e)),
            )
        except Exception as e:
            task.get_logger("ReadTool").exception(f"Read failed with exception: {e}")
            return ReadToolResult(
                path=str(path),
                error=Error.new("Read failed with exception", exception=str(e)),
            )
