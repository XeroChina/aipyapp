#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Tool system package.

Exports the public API and registers all built-in tools by importing their
modules (each module triggers its ``@register_tool`` decorator).
"""

from __future__ import annotations

from .base import (
    ExecLang,
    TaskStatus,
    Tool,
    ToolCall,
    ToolCallResult,
    ToolName,
    ToolResult,
    ToolSource,
    register_tool,
)
from .registry import ToolRegistry, inline_refs

# Import all tool modules to trigger registration.
from . import glob_tool  # noqa: F401
from . import read_tool  # noqa: F401
from . import write_tool  # noqa: F401
from . import fileedit_tool  # noqa: F401
from . import runpython_tool  # noqa: F401
from . import job_tool  # noqa: F401
from . import edit_tool  # noqa: F401
from . import exec_tool  # noqa: F401
from . import mcp_tool  # noqa: F401
from . import subtask_tool  # noqa: F401
from . import survey_tool  # noqa: F401
from . import askuser_tool  # noqa: F401
from . import skill_tool  # noqa: F401
from . import todowrite_tool  # noqa: F401
from . import finish_tool  # noqa: F401
from . import readresult_tool  # noqa: F401

# Re-export the args/result models for tests and callers.
from .glob_tool import GlobToolArgs, GlobToolResult
from .read_tool import ReadToolArgs, ReadToolResult
from .write_tool import WriteToolArgs, WriteToolResult
from .fileedit_tool import FileEditToolArgs, FileEditToolResult
from .runpython_tool import RunPythonToolArgs, RunPythonToolResult
from .job_tool import JobToolArgs, JobToolResult
from .edit_tool import EditToolArgs, EditToolResult
from .exec_tool import ExecToolArgs, ExecToolResult
from .mcp_tool import MCPToolArgs, MCPToolResult
from .subtask_tool import SubTaskArgs, SubTaskResult
from .survey_tool import SurveyToolArgs, SurveyToolResult
from .askuser_tool import AskUserToolArgs, AskUserToolResult
from .skill_tool import SkillToolArgs, SkillToolResult
from .todowrite_tool import TodoWriteArgs, TodoWriteResult
from .finish_tool import FinishArgs, FinishResult
from .readresult_tool import ReadResultArgs, ReadResultResult

__all__ = [
    "ExecLang",
    "TaskStatus",
    "Tool",
    "ToolCall",
    "ToolCallResult",
    "ToolName",
    "ToolResult",
    "ToolSource",
    "ToolRegistry",
    "register_tool",
    "inline_refs",
    "GlobToolArgs",
    "GlobToolResult",
    "ReadToolArgs",
    "ReadToolResult",
    "WriteToolArgs",
    "WriteToolResult",
    "FileEditToolArgs",
    "FileEditToolResult",
    "RunPythonToolArgs",
    "RunPythonToolResult",
    "JobToolArgs",
    "JobToolResult",
    "EditToolArgs",
    "EditToolResult",
    "ExecToolArgs",
    "ExecToolResult",
    "MCPToolArgs",
    "MCPToolResult",
    "SubTaskArgs",
    "SubTaskResult",
    "SurveyToolArgs",
    "SurveyToolResult",
    "AskUserToolArgs",
    "AskUserToolResult",
    "SkillToolArgs",
    "SkillToolResult",
    "TodoWriteArgs",
    "TodoWriteResult",
    "FinishArgs",
    "FinishResult",
    "ReadResultArgs",
    "ReadResultResult",
]
