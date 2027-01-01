#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""AskUser tool — ask the user a question interactively."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from ..types import Error
from .base import Tool, ToolName, ToolResult, register_tool


class AskUserToolArgs(BaseModel):
    """Ask the user a question interactively.

    Notes:
    - Only available in terminal interactive mode.
    - If the user interrupts, the tool returns an error.
    - `select` mode requires at least 2 options.
    """

    mode: Literal["confirm", "select", "input", "file"] = Field(..., description="询问模式：confirm=确认, select=选择, input=输入, file=文件选择")
    question: str = Field(..., description="向用户展示的问题或提示文字", min_length=1)
    options: Optional[list[str]] = Field(None, description="select 模式下可选的选项列表（至少2项）")
    default: Optional[str] = Field(None, description="可选的默认值，用户直接回车时使用")
    file_filter: Optional[str] = Field(None, description="file 模式下文件过滤模式，如 '*.py', '*.md'")
    allow_multiple: bool = Field(False, description="select 模式下是否允许多选")


class AskUserToolResult(ToolResult):
    """AskUser tool result"""

    mode: str = Field(title="询问模式")
    question: str = Field(title="问题内容")
    answer: Any = Field(title="用户回答")
    answer_text: str = Field(title="回答文本")
    message: Optional[str] = Field(default=None, title="友好提示")
    file_exists: Optional[bool] = Field(default=None, title="文件是否存在")


@register_tool
class AskUserTool(Tool):
    """AskUser tool"""

    name = ToolName.ASKUSER
    args_schema = AskUserToolArgs
    result_schema = AskUserToolResult
    feature = "askuser"

    def execute(self, task, args) -> AskUserToolResult:
        if not isinstance(args, AskUserToolArgs):
            return AskUserToolResult(mode="unknown", question="", answer=None, answer_text="", error=Error.new("Invalid arguments for AskUser tool"))

        mode = args.mode
        question = args.question
        options = args.options
        default = args.default
        allow_multiple = args.allow_multiple

        # When the runtime exposes a user-input provider (e.g. ACP elicitation),
        # delegate the prompt to it instead of blocking on the local TTY.
        provider = getattr(task, "user_input_provider", None)
        if callable(provider):
            result = provider(
                "AskUser",
                {
                    "mode": mode,
                    "question": question,
                    "options": options,
                    "default": default,
                    "file_filter": args.file_filter,
                    "allow_multiple": allow_multiple,
                },
            )
            if result is not None:
                return result

        try:
            import questionary
        except ImportError:
            return AskUserToolResult(mode=mode, question=question, answer=None, answer_text="", error=Error.new("questionary library is not installed, cannot ask interactively", suggestion="run pip install questionary"))

        try:
            if mode == "confirm":
                default_bool = None
                if default:
                    default_bool = default.lower() in ("y", "yes", "true")
                result = questionary.confirm(question, default=default_bool).ask()
                if result is None:
                    return AskUserToolResult(mode=mode, question=question, answer=None, answer_text="", error=Error.new("User cancelled the input"))
                return AskUserToolResult(mode=mode, question=question, answer=result, answer_text="yes" if result else "no", message=f"User answered: {'yes' if result else 'no'}")

            elif mode == "select":
                if allow_multiple:
                    result = questionary.checkbox(question, choices=options).ask()
                else:
                    result = questionary.select(question, choices=options, default=default).ask()

                if result is None:
                    return AskUserToolResult(mode=mode, question=question, answer=None, answer_text="", error=Error.new("User cancelled the selection"))
                if isinstance(result, list):
                    return AskUserToolResult(mode=mode, question=question, answer=result, answer_text=", ".join(result), message=f"User selected: {', '.join(result)}")
                else:
                    return AskUserToolResult(mode=mode, question=question, answer=result, answer_text=result, message=f"User selected: {result}")

            elif mode == "input":
                result = questionary.text(question, default=default or "").ask()
                if result is None:
                    return AskUserToolResult(mode=mode, question=question, answer=None, answer_text="", error=Error.new("User cancelled the input"))
                return AskUserToolResult(mode=mode, question=question, answer=result, answer_text=result, message=f"User input: {result}")

            elif mode == "file":
                result = questionary.path(question, default=default or "", only_directories=False).ask()
                if result is None:
                    return AskUserToolResult(mode=mode, question=question, answer=None, answer_text="", error=Error.new("User cancelled the file selection"))
                file_path = Path(result).expanduser().resolve()
                return AskUserToolResult(mode=mode, question=question, answer=str(file_path), answer_text=str(file_path), file_exists=file_path.exists(), message=f"User selected file: {file_path}")

        except KeyboardInterrupt:
            return AskUserToolResult(mode=mode, question=question, answer=None, answer_text="", error=Error.new("User interrupted the operation"))
        except Exception as e:
            task.get_logger("AskUserTool").exception(f"AskUser failed: {e}")
            return AskUserToolResult(mode=mode, question=question, answer=None, answer_text="", error=Error.new(f"Interactive question failed: {e}", exception=str(e)))
