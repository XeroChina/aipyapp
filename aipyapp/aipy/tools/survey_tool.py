#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Survey tool — collect information from the user via a survey form."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field, ValidationError
from promptabs import SurveyRunner

from ..types import Error
from .base import Tool, ToolName, ToolResult, register_tool


class SurveyToolArgs(BaseModel):
    """Collect information from the user via an interactive survey form.

    Use a survey when you **must** ask the user for information to complete a
    task (e.g., to determine requirements, choose an approach, or understand
    priorities). The survey provides an interactive, user-friendly way to
    collect structured information.

    **How it works:**
    1. Define a JSON survey in a code block (see <survey_guide> for the
       complete survey guide)
    2. Call this tool to trigger the interactive survey
    3. You receive a Results object with all answers and optional feedback
    4. Use the answers to provide your recommendation or next steps

    For detailed guidance on when to use surveys, survey structure, and best
    practices, see <survey_guide>.
    """

    name: str = Field(
        title="Survey code block name",
        description="Name of the survey code block to execute",
        min_length=1,
        strip_whitespace=True,
    )


class SurveyToolResult(ToolResult):
    """Survey tool result"""

    block_name: str = Field(
        title="Survey code block name", min_length=1, strip_whitespace=True
    )
    answers: Dict[str, Any] = Field(title="Survey answers", default_factory=dict)
    feedback: Optional[str] = Field(default=None, title="User feedback")


@register_tool
class SurveyTool(Tool):
    """Survey tool"""

    name = ToolName.SURVEY
    args_schema = SurveyToolArgs
    result_schema = SurveyToolResult
    feature = "survey"

    def execute(self, task, args) -> SurveyToolResult:
        if not isinstance(args, SurveyToolArgs):
            return SurveyToolResult(
                block_name="unknown",
                error=Error.new("Invalid arguments for Survey tool"),
            )

        block_name = args.name

        block = task.blocks.get(block_name)
        if not block:
            return SurveyToolResult(
                block_name=block_name, error=Error.new("Survey code block not found")
            )

        try:
            # Create and run the survey
            runner = SurveyRunner.from_json_string(block.code)
            results = runner.run()

            if not results:
                tr = SurveyToolResult(
                    block_name=block_name,
                    error=Error.new("User did not complete the survey"),
                )
            else:
                tr = SurveyToolResult(
                    block_name=block_name,
                    answers=results.answers,
                    feedback=results.feedback,
                )

        except json.JSONDecodeError as e:
            task.get_logger("SurveyTool").exception(f"Failed to parse survey JSON: {e}")
            tr = SurveyToolResult(
                block_name=block_name,
                error=Error.new("Failed to parse survey JSON", details=str(e)),
            )
        except ValidationError as e:
            task.get_logger("SurveyTool").exception(f"Survey validation error: {e}")
            tr = SurveyToolResult(
                block_name=block_name,
                error=Error.new("Survey validation error", details=e.errors()),
            )
        except Exception as e:
            task.get_logger("SurveyTool").exception(f"Survey execution failed: {e}")
            tr = SurveyToolResult(
                block_name=block_name,
                error=Error.new("Survey execution failed", exception=str(e)),
            )
        return tr
