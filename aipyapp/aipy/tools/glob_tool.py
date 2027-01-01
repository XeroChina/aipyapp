#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Glob tool — match file paths on disk using a glob pattern."""

from __future__ import annotations

import glob as globlib
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field

from ..types import Error
from .base import Tool, ToolName, ToolResult, register_tool


class GlobToolArgs(BaseModel):
    """Match file paths on disk using a glob pattern.

    Notes:
    - Useful for discovering artifacts before calling `Read`.
    """

    pattern: str = Field(
        title="Glob pattern",
        description="Glob pattern to match files or directories",
        min_length=1,
        strip_whitespace=True,
    )
    recursive: Optional[bool] = Field(
        True,
        title="Recursive matching",
        description="Enable recursive matching for patterns such as **/*.md.",
    )


class GlobToolResult(ToolResult):
    """Glob tool result"""

    pattern: str | None = Field(default=None, title="Resolved glob pattern")
    matches: List[str] = Field(default_factory=list, title="Matched paths")


@register_tool
class GlobTool(Tool):
    """Glob tool"""

    name = ToolName.GLOB
    args_schema = GlobToolArgs
    result_schema = GlobToolResult

    def execute(self, task, args) -> GlobToolResult:
        if not isinstance(args, GlobToolArgs):
            return GlobToolResult(error=Error.new("Invalid arguments for Glob tool"))

        try:
            raw_pattern = Path(args.pattern).expanduser()
            if raw_pattern.is_absolute():
                resolved_pattern = str(raw_pattern)
            else:
                resolved_pattern = str(task.cwd / args.pattern)

            matches = sorted(
                str(Path(match).resolve())
                for match in globlib.glob(
                    resolved_pattern, recursive=bool(args.recursive)
                )
            )
            return GlobToolResult(pattern=resolved_pattern, matches=matches)
        except Exception as e:
            task.get_logger("GlobTool").exception(f"Glob failed with exception: {e}")
            return GlobToolResult(
                pattern=args.pattern,
                error=Error.new("Glob failed with exception", exception=str(e)),
            )
