#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Exec tool — execute a snippet, an existing file, or a stored code block."""

from __future__ import annotations

import uuid
from typing import Optional

from pydantic import BaseModel, Field, PrivateAttr

from ..blocks import CodeBlock
from ..types import Error
from ...exec import ExecResult, ProcessResult, PythonResult
from .base import ExecLang, Tool, ToolName, ToolResult, register_tool
from .runpython_tool import resolve_script_path


_RUN_NOTES = """
    - If execution exceeds 30 seconds, the result includes a `job_id`, current
      state, the first and last 40 terminal lines, and the full temporary
      output path. Use `Job` with that `job_id` to poll or request
      termination.

    Platform restrictions:
    - `bash`: Linux or macOS only.
    - `powershell`: Windows only.
    - `applescript`: macOS only.
    """

# Used when `path` is given without `lang`.
_LANG_BY_SUFFIX = {
    ".py": ExecLang.PYTHON,
    ".sh": ExecLang.BASH,
    ".bash": ExecLang.BASH,
    ".ps1": ExecLang.POWERSHELL,
    ".applescript": ExecLang.APPLESCRIPT,
    ".scpt": ExecLang.APPLESCRIPT,
    ".js": ExecLang.JAVASCRIPT,
    ".mjs": ExecLang.JAVASCRIPT,
    ".cjs": ExecLang.JAVASCRIPT,
    ".html": ExecLang.HTML,
    ".htm": ExecLang.HTML,
}

# These have nothing to run without a file on disk.
_FILE_ONLY_LANGS = {ExecLang.HTML, ExecLang.MARKDOWN}


class ExecCodeArgs(BaseModel):
    """What native tool-call mode offers: run a snippet or an existing file."""

    code: Optional[str] = Field(
        None,
        title="Code content",
        description="Code to execute directly. It is not written to any file.",
    )
    path: Optional[str] = Field(
        None,
        title="File path",
        description="Existing file to execute. It is never modified.",
        min_length=1,
        strip_whitespace=True,
    )
    lang: Optional[ExecLang] = Field(
        None,
        title="Programming language",
        description="Language of the code or file. With `code`, defaults to "
        "python. With `path`, defaults to the language of the file extension.",
    )


ExecCodeArgs.__doc__ = (
    """Execute a code snippet or an existing file.

    Pass exactly one of:
    - `code`: run this code directly. Nothing is written to disk.
    - `path`: run this existing file as it is.
    Passing both is an error. To create a script and run it, call `Write`
    first, then `Exec` with `path`.

    Language rules:
    - Supported languages: python, bash, powershell, applescript, javascript,
      and html (`path` only, opened in the browser).
    - `code` MUST be valid code in the specified language.

    Notes:
    - To run a script with arguments, use a command as `code`, e.g.
      {"lang": "bash", "code": "bash build.sh --release"}.
    - Prefer `RunPython` for Python files from the project or shared directory."""
    + _RUN_NOTES
)


class ExecBlockArgs(BaseModel):
    """What aipy_call mode offers: run a code block from the response."""

    name: str = Field(
        title="Code block name",
        description="Name of the code block to execute.",
        min_length=1,
        strip_whitespace=True,
    )


ExecBlockArgs.__doc__ = (
    """Execute a code block defined with Block-Start/Block-End markers.

    Pass only the block `name`. The language comes from the code block.

    Notes:
    - Supported languages: python, html, bash, powershell, applescript, javascript.
    - Use `RunPython` instead of `Exec` when you need to run a real Python file
      from the project or shared directory."""
    + _RUN_NOTES
)


class ExecToolArgs(ExecCodeArgs):
    """Everything Exec accepts, whichever subset the current mode advertises.

    `name` alone runs a stored block. Next to `code` it only labels the code.
    """

    name: Optional[str] = Field(
        None,
        title="Code block name",
        description="Identifier for the code.",
        min_length=1,
        strip_whitespace=True,
    )


class ExecToolResult(ToolResult):
    """Exec tool result"""

    block: CodeBlock = Field(title="Code block executed", default="")
    block_name: str = Field(
        title="Code block name executed", min_length=1, strip_whitespace=True
    )
    result: ExecResult | ProcessResult | PythonResult | None = Field(
        title="Execution result", default=None
    )
    # Whether the model named the block in its call.
    _named: bool = PrivateAttr(default=True)

    def hidden_from_model(self) -> set[str]:
        # The model already has the code in its own call or code block. A name it
        # did not choose means nothing to it and looks like a `job_id`.
        return {"block"} if self._named else {"block", "block_name"}


@register_tool
class ExecTool(Tool):
    """Exec tool"""

    name = ToolName.EXEC
    args_schema = ExecToolArgs
    result_schema = ExecToolResult
    feature = "exec_code"
    is_exec = True

    @classmethod
    def advertised_schema(cls, features) -> type[BaseModel]:
        # In aipy_call mode the code already sits in a named response block.
        return ExecBlockArgs if features.has("aipy_call") else ExecCodeArgs

    def execute(self, task, args) -> ExecToolResult:
        result = self._execute(task, args)
        result._named = bool(getattr(args, "name", None))
        return result

    def _execute(self, task, args) -> ExecToolResult:
        if not isinstance(args, ExecToolArgs):
            return ExecToolResult(
                block_name=getattr(args, "name", "unknown"),
                error=Error.new("Invalid arguments for Exec tool"),
            )

        if args.code and args.path:
            return self._error(
                args,
                "Pass either `code` or `path`, not both. Nothing was written or "
                "executed",
                suggestion="To run the existing file, pass only `path`. To run "
                "this code, pass only `code`. To save code to a file and run it, "
                "call Write first, then Exec with `path`.",
            )
        if args.code:
            return self._run_code(task, args)
        if args.path:
            return self._run_file(task, args)
        if args.name:
            block = task.blocks.get(args.name)
            if not block:
                return self._error(args, "Code block not found")
            return self._run(task, block)
        return self._error(args, "Nothing to execute: pass `code` or `path`")

    @staticmethod
    def _error(args: ExecToolArgs, message: str, **details) -> ExecToolResult:
        return ExecToolResult(
            block_name=args.name or "unknown", error=Error.new(message, **details)
        )

    def _run_code(self, task, args: ExecToolArgs) -> ExecToolResult:
        lang = args.lang or ExecLang.PYTHON
        if lang in _FILE_ONLY_LANGS:
            return self._error(
                args,
                f"{lang.value} cannot be executed from `code`",
                suggestion="Save it with Write, then call Exec with `path`.",
            )
        block = CodeBlock(
            name=args.name or f"exec_{uuid.uuid4().hex[:8]}",
            code=args.code,
            lang=lang.value,
        )
        task.blocks.add_block(block, validate=False)
        return self._run(task, block)

    def _run_file(self, task, args: ExecToolArgs) -> ExecToolResult:
        try:
            path = resolve_script_path(args.path, task.cwd)
            if not path.is_file():
                return self._error(args, "File not found", path=str(path))
            # Python compiles this text. Other languages run the file itself.
            code = path.read_text(encoding="utf-8", errors="replace")
        except (OSError, RuntimeError, ValueError) as e:
            return self._error(
                args, "Cannot read file", path=args.path, exception=str(e)
            )
        lang = args.lang or _LANG_BY_SUFFIX.get(path.suffix.lower())
        if lang is None:
            return self._error(
                args,
                "Cannot tell the language from the file extension",
                path=str(path),
                suggestion="Pass `lang`.",
            )
        if not code:
            return self._error(args, "File is empty", path=str(path))
        # Not stored: the file on disk stays the only copy.
        block = CodeBlock(name=path.name, code=code, lang=lang.value, path=str(path))
        result = self._run(task, block)
        # The model did not send this code, so do not echo the file back.
        return ExecToolResult(
            block_name=block.name,
            **{k: getattr(result, k) for k in ("result", "error") if getattr(result, k)},
        )

    def _run(self, task, block: CodeBlock) -> ExecToolResult:
        try:
            inbox = getattr(task, "_steer_inbox", None)
            if inbox is not None and getattr(task.runner, "supports_interrupt", False):
                result = task.runner(block, interrupt_inbox=inbox)
            else:
                result = task.runner(block)
            return ExecToolResult(block=block, block_name=block.name, result=result)
        except Exception as e:
            task.get_logger("ExecTool").exception(
                f"Execution failed with exception: {e}"
            )
            return ExecToolResult(
                block=block,
                block_name=block.name,
                error=Error.new("Execution failed with exception", exception=str(e)),
            )
