#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Base abstractions for the tool system.

This module defines the core building blocks used by every tool:

- ``ToolName`` / ``ToolSource`` / ``TaskStatus`` / ``ExecLang`` enums.
- ``ToolResult`` base class (with ``error`` + ``to_json``).
- ``ToolCall`` / ``ToolCallResult`` generic transport structures.
- ``Tool`` abstract base class and the ``register_tool`` decorator.

``ToolSource`` carries two orthogonal semantics: the ``OPENAI``/``AIPY`` values
are used by the ``ToolCall``/``ToolCallResult`` transport ``source`` field, while
the ``SYSTEM``/``USER`` values describe a tool's origin (built-in vs. user
tool). ``Tool.source`` uses the SYSTEM/USER values.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, ClassVar

from pydantic import BaseModel, Field, model_validator
from pydantic.aliases import AliasChoices
from pydantic_core import PydanticSerializationError

from ..types import Error


class ToolSource(str, Enum):
    """Tool source"""

    OPENAI = "openai"
    AIPY = "aipy"
    SYSTEM = "system"
    USER = "user"


class ToolName(str, Enum):
    """Tool name"""

    GLOB = "Glob"
    READ = "Read"
    WRITE = "Write"
    FILEEDIT = "FileEdit"
    RUNPYTHON = "RunPython"
    JOB = "Job"
    EDIT = "Edit"
    EXEC = "Exec"
    MCP = "MCP"
    SUBTASK = "SubTask"
    SURVEY = "Survey"
    ASKUSER = "AskUser"
    SKILL = "Skill"
    TODOWRITE = "TodoWrite"
    FINISH = "Finish"
    READRESULT = "ReadResult"


class TaskStatus(str, Enum):
    """Task completion status"""

    SUCCESS = "success"
    FAILURE = "failure"


class ExecLang(str, Enum):
    """Executable languages"""

    PYTHON = "python"
    HTML = "html"
    BASH = "bash"
    POWERSHELL = "powershell"
    APPLESCRIPT = "applescript"
    JAVASCRIPT = "javascript"
    MARKDOWN = "markdown"


class ToolResult(BaseModel):
    """Tool result"""

    error: Error | None = Field(title="Tool error", default=None)

    def hidden_from_model(self) -> set[str]:
        """Fields kept for events and storage but not sent to the model."""
        return set()

    def to_json(self):
        options = {
            "exclude": self.hidden_from_model(),
            "exclude_none": True,
            "exclude_unset": True,
        }
        try:
            return self.model_dump_json(**options)
        except PydanticSerializationError:
            # A tool may echo a lone surrogate. JSON escapes preserve it in feedback.
            data = self.model_dump(mode="json", **options)
            return json.dumps(data, ensure_ascii=True, separators=(",", ":"))


class ToolCall(BaseModel):
    """Tool call"""

    id: str = Field(title="Unique ID for this ToolCall")
    source: ToolSource = Field(title="Tool source")
    name: ToolName | str
    funcname: str = Field(default="", title="Actual function name for display/log")
    arguments: Any = Field(
        validation_alias=AliasChoices("arguments", "input"), title="Tool arguments"
    )

    @model_validator(mode="before")
    @classmethod
    def validate_tool_call(cls, data: Any) -> Any:
        """Validate and normalize ToolCall data."""
        if not isinstance(data, dict):
            return data

        # 1. Handle action -> name alias
        if "name" not in data and "action" in data:
            data["name"] = data.pop("action")

        # 2. Handle input -> arguments alias (before validation_alias applies)
        if "arguments" not in data and "input" in data:
            data["arguments"] = data.pop("input")

        return data

    def __str__(self):
        return f"ToolCall(name='{self.name}', args={self.arguments})"

    def __repr__(self):
        return self.__str__()

    @property
    def tool_name(self) -> str:
        return self.funcname or (
            self.name.value if isinstance(self.name, ToolName) else str(self.name)
        )

    def is_openai(self) -> bool:
        return self.source == ToolSource.OPENAI

    def is_aipy(self) -> bool:
        return self.source == ToolSource.AIPY


class ToolCallResult(BaseModel):
    """Tool call result"""

    id: str = Field(title="Unique ID for this ToolCall")
    source: ToolSource = Field(title="Tool source")
    name: ToolName | str
    funcname: str = Field(default="", title="Actual function name for display/log")
    arguments: Any = Field(default=None, title="Tool arguments the call was made with")
    result: ToolResult = Field(title="Tool result")
    repeat_count: int = Field(default=0, exclude=True)
    repeat_key: str | None = Field(default=None, exclude=True)
    repeat_threshold_hit: bool = Field(default=False, exclude=True)
    # How many variants of this code ran in the step, differing only in numbers.
    # 0 unless this call added a variant.
    similar_count: int = Field(default=0, exclude=True)

    def is_openai(self) -> bool:
        return self.source == ToolSource.OPENAI

    def is_aipy(self) -> bool:
        return self.source == ToolSource.AIPY

    @property
    def tool_name(self) -> str:
        return self.funcname or (
            self.name.value if isinstance(self.name, ToolName) else str(self.name)
        )


class Tool(ABC):
    """Abstract base class for all tools.

    Subclasses must define ``name``, ``description``, ``args_schema``,
    ``result_schema`` and implement ``execute(task, args)``.

    Marker attributes express special-tool semantics so orchestration does not
    hard-code tool names:

    - ``is_finish``: Finish tool — must be called alone and ends the task.
    - ``is_exec``: Exec tool — depends on code blocks and skips on failed edits.
    - ``is_edit``: Edit tool — records failed code blocks.
    - ``is_mcp_fallback``: MCP tool — fallback for unknown tool names.
    """

    name: ToolName
    description: str = ""
    args_schema: type[BaseModel]
    result_schema: type[ToolResult]
    feature: str | None = None

    # Origin of the tool: built-in tools default to SYSTEM; user tools loaded
    # from ~/.aipyapp/tools/ are registered with source=USER.
    source: ToolSource = ToolSource.SYSTEM

    # Set by the registry before execute() for tools that need the original
    # function name (e.g. MCP fallback).
    funcname: str = ""

    is_finish: ClassVar[bool] = False
    is_exec: ClassVar[bool] = False
    is_edit: ClassVar[bool] = False
    is_mcp_fallback: ClassVar[bool] = False

    # Whether the tool is exposed as an OpenAI tool definition. MCP is a
    # fallback for unknown names and is not exposed in the schema.
    expose_in_schema: ClassVar[bool] = True

    @classmethod
    def advertised_schema(cls, features: Any) -> type[BaseModel]:
        """Arguments shown to the model. ``args_schema`` still validates calls."""
        return cls.args_schema

    @abstractmethod
    def execute(self, task: Any, args: Any) -> ToolResult:
        """Execute the tool and return a result."""

    def is_available(self, task: Any = None) -> bool:
        """Whether the tool is available in the current environment.

        Subclasses may override this to gate availability (e.g. platform
        capability or required dependencies). Defaults to available.
        """
        return True


def register_tool(cls: type[Tool]) -> type[Tool]:
    """Class decorator that registers a tool into the global ToolRegistry."""
    from .registry import ToolRegistry

    ToolRegistry.register(cls)
    return cls
