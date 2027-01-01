#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Build ACP elicitation requests from aipy's user-interaction tools.

Bridges the synchronous AskUser tool to the ACP ``elicitation/create`` flow.
When the connected client advertises ``clientCapabilities.elicitation.form``,
the ACP agent installs a ``user_input_provider`` on each session task; the
AskUser tool delegates its prompt to the provider instead of blocking on the
local TTY.

This module maps tool arguments to an ``ElicitationSchema`` (JSON Schema form) and
converts the client's ``AcceptElicitationResponse.content`` back into the
``ToolResult`` shape the tool normally returns.
"""

from __future__ import annotations

from typing import Any

from acp.schema import (
    AcceptElicitationResponse,
    CancelElicitationResponse,
    DeclineElicitationResponse,
    ElicitationBooleanPropertySchema,
    ElicitationMultiSelectPropertySchema,
    ElicitationSchema,
    ElicitationStringPropertySchema,
    StringMultiSelectItems,
)

from ...aipy.tools.askuser_tool import AskUserToolResult
from ...aipy.types import Error
from ...i18n import T


def build_askuser_elicitation(args: dict[str, Any]) -> tuple[str, ElicitationSchema]:
    """Build a ``(message, requestedSchema)`` pair for the AskUser tool.

    ``args`` mirrors :class:`AskUserToolArgs` (``mode``, ``question``,
    ``options``, ``default``, ``allow_multiple``, ``file_filter``).
    """
    mode = args.get("mode")
    question = args.get("question") or ""
    options = args.get("options") or []
    allow_multiple = bool(args.get("allow_multiple"))
    default = args.get("default")

    properties: dict[str, Any] = {}
    required: list[str] = []

    if mode == "confirm":
        properties["answer"] = ElicitationBooleanPropertySchema(
            type="boolean",
            title=question,
            description=question,
            default=_coerce_bool(default),
        )
        required.append("answer")
    elif mode == "select":
        if allow_multiple:
            properties["answer"] = ElicitationMultiSelectPropertySchema(
                type="array",
                title=question,
                description=question,
                items=StringMultiSelectItems(type="string", enum=options),
            )
        else:
            properties["answer"] = ElicitationStringPropertySchema(
                type="string",
                title=question,
                description=question,
                enum=options,
                default=default,
            )
        required.append("answer")
    elif mode in ("input", "file"):
        properties["answer"] = ElicitationStringPropertySchema(
            type="string", title=question, description=question, default=default
        )
        required.append("answer")
    else:
        raise ValueError(T("Unsupported AskUser mode: {}").format(mode))

    schema = ElicitationSchema(
        type="object", title=question, properties=properties, required=required
    )
    return question, schema


def build_survey_elicitation(args: dict[str, Any]) -> tuple[str, ElicitationSchema]:
    """Build a ``(message, requestedSchema)`` pair for the Survey tool.

    ``args`` mirrors the v0.6 :class:`SurveyTool` args: ``questions`` is a list
    of ``{id, title, question, options, required, type}`` dicts.
    """
    questions = args.get("questions") or []
    properties: dict[str, Any] = {}
    required: list[str] = []

    for index, q in enumerate(questions):
        if not isinstance(q, dict):
            continue
        qid = str(q.get("id") or q.get("title") or f"question_{index + 1}")
        qtype = q.get("type") or "single_choice"
        qtext = q.get("question") or q.get("title") or qid
        qoptions = q.get("options") or []
        if qtype == "multiple_choice":
            properties[qid] = ElicitationMultiSelectPropertySchema(
                type="array",
                title=qtext,
                description=qtext,
                items=StringMultiSelectItems(type="string", enum=qoptions),
            )
        else:
            properties[qid] = ElicitationStringPropertySchema(
                type="string", title=qtext, description=qtext, enum=qoptions
            )
        if q.get("required", True):
            required.append(qid)

    schema = ElicitationSchema(type="object", properties=properties, required=required)
    return T("Please answer the survey questions"), schema


def elicitation_response_to_tool_result(
    tool_name: str, args: dict[str, Any], response: Any
) -> Any:
    """Convert an ``elicitation/create`` response into a ``ToolResult``.

    Mirrors the data shapes produced by the AskUser tool so the LLM sees
    consistent results whether the prompt ran locally or over ACP.
    """
    if (
        isinstance(response, DeclineElicitationResponse)
        or getattr(response, "action", None) == "decline"
    ):
        return _askuser_error(T("User declined the input"))
    if (
        isinstance(response, CancelElicitationResponse)
        or getattr(response, "action", None) == "cancel"
    ):
        return _askuser_error(T("User cancelled input"))

    if not isinstance(response, AcceptElicitationResponse):
        return _askuser_error(T("Invalid elicitation response"))

    content = response.content or {}
    if tool_name == "AskUser":
        return _askuser_content_to_result(args, content)
    if tool_name == "Survey":
        return _survey_content_to_result(content)
    return _askuser_error(T("Unknown user interaction tool: {}").format(tool_name))


def _askuser_error(message: str) -> AskUserToolResult:
    return AskUserToolResult(
        mode="unknown",
        question="",
        answer=None,
        answer_text="",
        error=Error.new(message),
    )


def _askuser_content_to_result(
    args: dict[str, Any], content: dict[str, Any]
) -> AskUserToolResult:
    mode = args.get("mode")
    question = args.get("question") or ""
    answer = content.get("answer")

    if answer is None:
        return AskUserToolResult(
            mode=mode,
            question=question,
            answer=None,
            answer_text="",
            error=Error.new(T("User did not provide an answer")),
        )

    if mode == "confirm":
        val = bool(answer)
        return AskUserToolResult(
            mode=mode,
            question=question,
            answer=val,
            answer_text=T("yes") if val else T("no"),
            message=T("User answered: {}").format(T("yes") if val else T("no")),
        )
    if mode == "select":
        if isinstance(answer, list):
            text = ", ".join(str(x) for x in answer)
            return AskUserToolResult(
                mode=mode,
                question=question,
                answer=answer,
                answer_text=text,
                message=T("User selected: {}").format(text),
            )
        text = str(answer)
        return AskUserToolResult(
            mode=mode,
            question=question,
            answer=answer,
            answer_text=text,
            message=T("User selected: {}").format(text),
        )
    if mode in ("input", "file"):
        text = str(answer)
        return AskUserToolResult(
            mode=mode,
            question=question,
            answer=answer,
            answer_text=text,
            message=T("User input: {}").format(text),
        )
    return AskUserToolResult(
        mode=mode,
        question=question,
        answer=None,
        answer_text="",
        error=Error.new(T("Unsupported AskUser mode: {}").format(mode)),
    )


def _survey_content_to_result(content: dict[str, Any]) -> Any:
    from ...aipy.tools.base import ToolResult

    return ToolResult(error=None)


def _coerce_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}
