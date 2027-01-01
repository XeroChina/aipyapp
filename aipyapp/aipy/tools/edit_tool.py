#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Edit tool — modify existing code blocks incrementally."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from ..types import Error
from .base import Tool, ToolName, ToolResult, register_tool


class EditToolArgs(BaseModel):
    """Modify existing code blocks incrementally. The code block must exist
    before this call.

    Error handling:
    - If `old` string is not found: Edit fails with an error message.
    - If `old` string appears multiple times and `replace_all` is false: Edit
      fails with an error message.
    - Always provide sufficient context in `old` string to ensure unique matching.
    - Use `FileEdit` instead when you need to modify a real file on disk.
    """

    name: str = Field(title="Code block name", description="Code block name to edit", min_length=1, strip_whitespace=True)
    old: str = Field(title="Code to replace", description="Exact string to find and replace (must match exactly including whitespace)", min_length=1)
    new: str = Field(title="Replacement code", description="Replacement string (can be empty for deletion)")
    replace_all: Optional[bool] = Field(False, title="Replace all occurrences", description="Replace all occurrences. false: Replace only the first occurrence (safer). true: Replace all occurrences.")


class EditToolResult(ToolResult):
    """Edit tool result"""

    block_name: str = Field(title="Code block name edited", min_length=1, strip_whitespace=True)
    new_version: int | None = Field(title="New version number", gt=1, default=None)


@register_tool
class EditTool(Tool):
    """Edit tool"""

    name = ToolName.EDIT
    args_schema = EditToolArgs
    result_schema = EditToolResult
    # Native tool calls run code or files, so only aipy_call has blocks to edit.
    feature = "aipy_call"
    is_edit = True

    def execute(self, task, args) -> EditToolResult:
        if not isinstance(args, EditToolArgs):
            return EditToolResult(block_name="unknown", error=Error.new("Invalid arguments for Edit tool"))

        block_name = args.name

        original_block = task.blocks.get(block_name)
        if not original_block:
            return EditToolResult(block_name=block_name, error=Error.new("Code block not found"))

        old_str = args.old
        new_str = args.new
        replace_all = args.replace_all

        # Check whether the string to replace is present
        if old_str not in original_block.code:
            return EditToolResult(block_name=block_name, error=Error.new(f"No match found for {old_str[:50]}..."))

        # Check the number of matches
        match_count = original_block.code.count(old_str)
        if match_count > 1 and not replace_all:
            return EditToolResult(block_name=block_name, error=Error.new(f"Multiple matches found for {old_str[:50]}...", suggestion="set replace_all: true or provide more specific context"))

        # Perform the replacement to generate new code
        new_code = original_block.code.replace(old_str, new_str, -1 if replace_all else 1)

        # Create a new code block (version + 1)
        new_block = original_block.model_copy(update={"version": original_block.version + 1, "code": new_code, "deps": original_block.deps.copy() if original_block.deps else {}})
        new_block.co = None  # reset compiled object
        task.blocks.add_block(new_block, validate=False)
        return EditToolResult(block_name=block_name, new_version=new_block.version)
