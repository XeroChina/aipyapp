#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""SubTask tool — delegate a sub-problem to a subtask agent."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from ..types import Error
from .base import Tool, ToolName, ToolResult, register_tool


class SubTaskArgs(BaseModel):
    """Delegate a complex, self-contained part of the main task to an
    independent subtask agent. The subtask's final output message is returned
    to you as a summary.

    The `instruction` must be self-contained: include the objective, relevant
    facts and decisions, constraints, absolute file paths, expected
    deliverables, acceptance criteria, and the required return format. Do not
    copy unrelated parent conversation history. For large inputs, place them in
    the shared directory and pass their absolute paths.

    <parent_subtask_communication>
    There are three methods for parent-subtask communication:

    1. **Direct message return (Recommended - Simplest):**
    - The subtask's final output message is directly returned to the parent
      task's LLM.
    - The subtask LLM can include any information in its output (analysis,
      code, results, explanations).
    - The parent task LLM receives the complete subtask output and can use it
      directly to make decisions.
    - **Use cases:** Results, analysis, code reviews, research findings, any
      data that can be communicated through natural language output.
    - **Advantages:** Simplest approach, no additional API calls needed, most
      flexible.

    2. **Session state (for lightweight structured data):**
    - Parent and subtask share the same persistent session, enabling
      bidirectional data exchange.
    - **Parent → Subtask:** Use
      `set_persistent_state(key1=value1, key2=value2, ...)` before calling
      SubTask. The subtask retrieves it with `get_persistent_state('key')`.
    - **Subtask → Parent:** The subtask uses
      `set_persistent_state(result_key=value, ...)` to pass data back. The
      parent retrieves it with `get_persistent_state('result_key')`.
    - **Data structure requirement:** You MUST clearly specify the data
      structure (type, format, schema) in the code comments or documentation,
      so the parent LLM knows how to interpret and use the data.
    - **Use cases:** Configuration parameters, small structured data, flags,
      feature toggles.
    - **Advantages:** Type-safe, structured data exchange.

    **Example:**
    ```python
    # Parent stores config
    utils.set_persistent_state(
        config={
            "threshold": 0.8,  # float: confidence threshold (0.0-1.0)
            "max_items": 100   # int: maximum items to process
        }
    )

    # Subtask retrieves and returns result with clear structure
    utils.set_persistent_state(
        validation_result={
            "valid": True,     # bool: whether validation passed
            "errors": [],      # list[str]: any validation errors
            "warnings": ["item_count_high"]  # list[str]: any warnings
        }
    )
    ```

    3. **Shared files (for large data or complex artifacts):**
    - Prefer writing and reading regular files directly under the absolute
      shared directory path shown in the task context.
    - **Parent → Subtask:** Write files into the shared directory and pass
      their absolute paths to the subtask.
    - **Subtask → Parent:** Write files into the shared directory and return
      their absolute paths to the parent.
    - `save_shared_data(filename, data)` and `load_shared_data(filename)` are
      deprecated compatibility helpers and should not be the default choice for
      new tasks.
    - **Supported formats:** Any file type that your code can safely read or
      write in the shared directory.
    - **Use cases:** Large datasets, trained models, binary data, reports,
      release artifacts, or any outputs that need to be shared across stages.
    - **Advantages:** Clear file ownership, uniform path handling, works
      naturally with absolute paths and mixed file types.
    - **Data structure requirement:** Document the file format and data
      structure clearly in your code, especially for non-JSON formats.
    </parent_subtask_communication>

    **Important Notes:**
    - SubTask always has an independent context and message store. There is no
      context-inheritance mode.
    - Unlike `set_persistent_state`/`get_persistent_state`,
      `set_state`/`get_block_state` are NOT shared between parent and subtask.
    - Always clearly document data structures when using session state or
      shared files to ensure correct interpretation.
    - Only the final output message of the subtask is returned to the parent
      LLM. SubTask should include all necessary information in that final
      output.
    """

    instruction: str = Field(
        title="SubTask instruction",
        description=(
            "Self-contained instruction with the objective, relevant context, "
            "constraints, file paths, expected deliverables, and acceptance "
            "criteria required by the independent subtask"
        ),
        min_length=1,
        strip_whitespace=True,
    )
    title: Optional[str] = Field(
        default=None, title="SubTask title", description="Title of the subtask"
    )
    role: Optional[str] = Field(
        default=None,
        title="SubTask role",
        description=(
            "Role name (e.g. programmer/operator/researcher); defaults to "
            "inheriting the parent task role"
        ),
    )


class SubTaskResult(ToolResult):
    """SubTask tool result"""

    result: Optional[str] = Field(default=None, title="SubTask result content")


@register_tool
class SubTaskTool(Tool):
    """SubTask tool"""

    name = ToolName.SUBTASK
    args_schema = SubTaskArgs
    result_schema = SubTaskResult
    feature = "subtask"

    def execute(self, task, args) -> SubTaskResult:
        if not isinstance(args, SubTaskArgs):
            return SubTaskResult(error=Error.new("Invalid arguments for SubTask tool"))

        try:
            # Create a subtask
            response = task.run_subtask(args.instruction, args.title, role=args.role)
            content = response.message.content
            if isinstance(content, list):
                # Handle multimodal content simply: extract only text
                text_parts = []
                for item in content:
                    text = getattr(item, "text", None)
                    if text:
                        text_parts.append(text)
                content = "\n".join(text_parts)

            return SubTaskResult(result=str(content) if content is not None else None)
        except Exception as e:
            task.get_logger("SubTaskTool").exception(
                f"SubTask failed with exception: {e}"
            )
            return SubTaskResult(
                error=Error.new("SubTask failed with exception", exception=str(e))
            )
