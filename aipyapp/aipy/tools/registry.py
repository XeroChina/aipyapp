#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""ToolRegistry — discovery, schema generation, and orchestration.

The registry owns:

- Registration of tool classes (via ``@register_tool`` or ``register``).
- ``get_openai_tools(features)`` — feature-gated OpenAI schema generation.
- ``call(name, task, args)`` — unified dispatch with exception fallback.
- ``process(tool_calls)`` — orchestration preserving the guards:
  duplicate-ID detection, Finish-exclusivity, failed-code-block skipping,
  and step-scoped tool call detection.
"""

from __future__ import annotations

import importlib
import importlib.util
import pkgutil
from pathlib import Path
from typing import Any, Dict, List, TYPE_CHECKING

from pydantic import BaseModel, ValidationError

from ..types import Error
from .repeat_guard import RepeatGuard, has_extra_block_writes
from .base import Tool, ToolCall, ToolCallResult, ToolName, ToolResult, ToolSource

if TYPE_CHECKING:
    from ..task import Task


def inline_refs(schema: dict) -> dict:
    """Inline ``$defs`` references so the schema is self-contained."""
    defs = schema.get("$defs", {})

    def resolve(node):
        if isinstance(node, dict):
            if "$ref" in node:
                ref = node["$ref"]
                if ref.startswith("#/$defs/"):
                    key = ref.split("/")[-1]
                    return resolve(defs[key])
            return {k: resolve(v) for k, v in node.items() if k != "$defs"}
        elif isinstance(node, list):
            return [resolve(x) for x in node]
        else:
            return node

    out = resolve(schema)
    out.pop("$defs", None)
    return out


def _resolve_schema_type(schema: dict) -> str:
    """Resolve the real type from a JSON schema property.

    Handles ``anyOf``/``oneOf`` unions (e.g. ``{"anyOf": [{"type": "integer"},
    {"type": "null"}]}``) by picking the first non-null branch, and ``$ref``.
    Falls back to ``any`` when the type cannot be determined.
    """
    if "type" in schema:
        return schema["type"]
    for key in ("anyOf", "oneOf"):
        if key in schema:
            for sub in schema[key]:
                if isinstance(sub, dict) and sub.get("type") != "null":
                    return _resolve_schema_type(sub)
    if "$ref" in schema:
        return "object"
    if "enum" in schema:
        return "string"
    return "any"


def _optimize_schema(schema: dict) -> dict:
    """Remove redundant fields from a JSON schema to reduce token usage.

    Strips Pydantic-only metadata that carries no value for the LLM:
    - ``title`` (redundant with the field name / description)
    - ``strip_whitespace`` / ``minLength`` (validation details)
    - ``anyOf``/``oneOf`` with a ``null`` branch (optionality is already
      conveyed by the ``required`` list) -> simplified to the non-null type
    - ``default: null`` (noise for optional fields)
    """
    props = schema.get("properties", {})
    for pinfo in props.values():
        if not isinstance(pinfo, dict):
            continue
        pinfo.pop("title", None)
        pinfo.pop("strip_whitespace", None)
        pinfo.pop("minLength", None)
        for key in ("anyOf", "oneOf"):
            if key in pinfo:
                types = [
                    sub.get("type")
                    for sub in pinfo[key]
                    if isinstance(sub, dict) and sub.get("type") != "null"
                ]
                if len(types) == 1:
                    pinfo["type"] = types[0]
                    pinfo.pop(key, None)
        if pinfo.get("default") is None:
            pinfo.pop("default", None)
    return schema


def _format_aipy_tool_description(args_schema: type[BaseModel]) -> str:
    """Build the text parameter description for a single tool.

    Uses the tool's advertised schema as the single source of truth (same as
    ``get_openai_tools``), rendering parameters as text instead of JSON schema.
    Its ``__doc__`` (if any) becomes the leading description line.
    """
    schema = inline_refs(args_schema.model_json_schema())
    doc = (args_schema.__doc__ or "").strip()
    lines = []
    if doc:
        lines.append(doc)
    required = set(schema.get("required", []))
    properties = schema.get("properties", {})
    if properties:
        lines.append("- `input`:")
        for prop_name, prop_schema in properties.items():
            ptype = _resolve_schema_type(prop_schema)
            desc = (prop_schema.get("description") or "").strip()
            req = "required" if prop_name in required else "optional"
            suffix = f" ({ptype}, {req}"
            if "default" in prop_schema:
                suffix += f", default: {prop_schema['default']}"
            suffix += ")"
            lines.append(f"  - `{prop_name}`: {desc}{suffix}")
    return "\n".join(lines)


class ToolRegistry:
    """Registry that discovers, loads, and calls tools."""

    _tools: Dict[str, type[Tool]] = {}

    @classmethod
    def register(cls, tool_cls: type[Tool], allow_override: bool = False) -> bool:
        """Register a tool class by its name value.

        ``allow_override`` permits a user tool (``source=USER``) to replace an
        existing same-name system tool (``source=SYSTEM``). Built-in
        registration (``allow_override=False``) preserves existing behavior.
        """
        name = tool_cls.name
        key = name.value if isinstance(name, ToolName) else str(name)

        existing = cls._tools.get(key)
        if existing is not None:
            if not allow_override:
                return False
            # Only a user tool may override a system tool.
            if (
                tool_cls.source == ToolSource.USER
                and existing.source == ToolSource.SYSTEM
            ):
                cls._tools[key] = tool_cls
                return True
            return False

        cls._tools[key] = tool_cls
        return True

    @classmethod
    def get(cls, name: ToolName | str) -> type[Tool] | None:
        """Return the tool class for a name, or None if unknown."""
        key = name.value if isinstance(name, ToolName) else str(name)
        return cls._tools.get(key)

    @classmethod
    def list_all(cls) -> List[type[Tool]]:
        """Return all registered tool classes."""
        return list(cls._tools.values())

    @classmethod
    def discover(cls, package: str = "aipyapp.aipy.tools") -> None:
        """Auto-scan a package and import every ``*_tool`` module.

        Importing a module triggers its ``@register_tool`` decorator, so this
        registers any tool module that has not been imported yet.
        """
        pkg = importlib.import_module(package)
        for mod_info in pkgutil.iter_modules(pkg.__path__):
            if mod_info.name.endswith("_tool"):
                importlib.import_module(f"{package}.{mod_info.name}")

    def __init__(self, task: "Task" | None = None):
        self.task = task
        self.processed_ids = set()
        self._user_tool_dirs: list[Path] = []
        self.repeat_guard = RepeatGuard()

    def reset_step_state(self) -> None:
        self.processed_ids.clear()
        self.reset_repeat_guard()

    def reset_repeat_guard(self) -> None:
        self.repeat_guard.reset()

    def add_user_tool_directory(self, directory: str | Path) -> bool:
        """Add a user tool directory to load tools from.

        Validates that the path exists and is a directory, and dedupes
        already-added directories. Returns True on success.
        """
        dir_path = Path(directory).expanduser()
        if not dir_path.exists():
            self._log(f"User tool directory does not exist: {dir_path}")
            return False
        if not dir_path.is_dir():
            self._log(f"User tool path is not a directory: {dir_path}")
            return False
        if dir_path in self._user_tool_dirs:
            self._log(f"User tool directory already added: {dir_path}")
            return False

        self._user_tool_dirs.append(dir_path)
        self._log(f"Added user tool directory: {dir_path}")
        return True

    def load_user_tools(self) -> int:
        """Load user tools from all added user tool directories.

        Imports each ``*.py`` file (skipping ``__*``/``_*`` names), discovers
        ``Tool`` subclasses, and registers them with ``source=USER`` so they
        can override same-name system tools. Returns the number of newly
        registered tools.
        """
        loaded = 0
        for tool_dir in self._user_tool_dirs:
            loaded += self._load_tools_from_directory(tool_dir)
        self._log(f"Loaded {loaded} user tool(s)")
        return loaded

    def _load_tools_from_directory(self, directory: Path) -> int:
        """Load user tools from a single directory."""
        if not directory.exists():
            self._log(f"Tool directory does not exist: {directory}")
            return 0

        loaded = 0
        for tool_file in directory.glob("*.py"):
            if tool_file.name.startswith("__") or tool_file.name.startswith("_"):
                continue
            try:
                loaded += self._load_tools_from_file(tool_file)
            except Exception as e:
                self._log(f"Failed to load tool file {tool_file}: {e}")

        return loaded

    def _load_tools_from_file(self, filepath: Path) -> int:
        """Import a single user tool file and register its Tool subclasses.

        Returns the number of Tool subclasses discovered and registered.
        """
        name = filepath.stem
        spec = importlib.util.spec_from_file_location(name, filepath)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        count = 0
        for attr_name in dir(module):
            attr = getattr(module, attr_name)
            if (
                isinstance(attr, type)
                and issubclass(attr, Tool)
                and attr is not Tool
                and hasattr(attr, "name")
            ):
                attr.source = ToolSource.USER
                self.register(attr, allow_override=True)
                count += 1
        return count

    def _log(self, message: str) -> None:
        """Log a message via the bound task logger, falling back to print."""
        if self.task is not None and getattr(self.task, "log", None) is not None:
            self.task.log.info(message)
        else:
            print(f"[ToolRegistry] {message}")

    def get_openai_tools(self, features) -> List[Dict[str, Any]]:
        """Generate OpenAI tool definitions for feature-gated tools.

        A tool is included when its ``feature`` is None (always available) or
        the feature switch is enabled. Finish is always available. User tools
        (``source=USER``) have no ``feature`` gate and are always included when
        available. ``is_available()`` is honored for every tool.
        """
        tools = []
        for tool_cls in self.list_all():
            if not tool_cls.expose_in_schema:
                continue
            if tool_cls.source != ToolSource.USER:
                if tool_cls.feature is not None and not features.has(tool_cls.feature):
                    continue
            if not tool_cls().is_available(self.task):
                continue
            args_schema = tool_cls.advertised_schema(features)
            schema = args_schema.model_json_schema()
            schema = inline_refs(schema)
            schema = _optimize_schema(schema)
            schema.pop("title", None)
            schema.pop("description", None)
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool_cls.name.value
                        if isinstance(tool_cls.name, ToolName)
                        else str(tool_cls.name),
                        "description": (args_schema.__doc__ or "").strip(),
                        "parameters": schema,
                    },
                }
            )
        return tools

    def get_aipy_tool_descriptions(self, features) -> Dict[str, str]:
        """Generate text parameter descriptions for ``aipy_call`` tools.

        Symmetric to ``get_openai_tools``: uses the same filtering rules
        (``expose_in_schema``, feature gating, ``is_available``) and the same
        source (``args_schema``), but renders each tool's parameters as text
        instead of a JSON schema. Returns ``{tool_name: text_description}``.
        """
        descriptions = {}
        for tool_cls in self.list_all():
            if not tool_cls.expose_in_schema:
                continue
            if tool_cls.source != ToolSource.USER:
                if tool_cls.feature is not None and not features.has(tool_cls.feature):
                    continue
            if not tool_cls().is_available(self.task):
                continue
            name = (
                tool_cls.name.value
                if isinstance(tool_cls.name, ToolName)
                else str(tool_cls.name)
            )
            descriptions[name] = _format_aipy_tool_description(
                tool_cls.advertised_schema(features)
            )
        return descriptions

    def get_aipy_internal_tools(self, features) -> str:
        """Generate the entire ``<internal_tools>`` section for ``aipy_call`` mode.

        Builds every tool block (``<{tag}_tool>`` + ``Tool Name`` + auto-generated
        parameter description) in a fixed order, honoring feature gates. The
        returned string is injected wholesale into ``tools.j2`` via the
        ``aipy_internal_tools`` variable.

        Tool usage guidance (e.g. the SubTask communication guide and the Survey
        tool description) lives in each tool's ``args_schema`` docstring, so it
        is rendered here from the same source used for the OpenAI schema.
        """
        descriptions = self.get_aipy_tool_descriptions(features)
        # (tag, tool_name, feature_gate) in fixed render order. A ``None`` gate
        # means no additional gate beyond the filtered descriptions.
        spec = [
            ("glob", "Glob", "exec_code"),
            ("read", "Read", "exec_code"),
            ("write", "Write", "exec_code"),
            ("fileedit", "FileEdit", "exec_code"),
            ("runpython", "RunPython", "exec_code"),
            ("job", "Job", "exec_code"),
            ("exec", "Exec", "exec_code"),
            ("edit", "Edit", None),
            ("subtask", "SubTask", "subtask"),
            ("survey", "Survey", None),
            ("askuser", "AskUser", "askuser"),
            ("todowrite", "TodoWrite", "todo"),
            ("skill", "Skill", None),
            ("readresult", "ReadResult", None),
            ("finish", "Finish", None),
        ]
        blocks = []
        for tag, name, gate in spec:
            if gate is not None and not features.has(gate):
                continue
            if name not in descriptions:
                continue
            desc = descriptions[name]
            block = f"<{tag}_tool>\nTool Name: `{name}`\n{desc}\n</{tag}_tool>\n\n"
            blocks.append(block)
        return "<internal_tools>\n" + "".join(blocks) + "</internal_tools>"

    @staticmethod
    def _is_feature_enabled(task: "Task", tool_cls: type[Tool]) -> bool:
        """Whether the tool's feature gate (if any) is enabled for the task.

        Mirrors the filtering in ``get_openai_tools``: user tools and tools
        without a ``feature`` are always enabled.
        """
        if tool_cls.source == ToolSource.USER or tool_cls.feature is None:
            return True
        features = getattr(task, "features", None)
        return features is None or features.has(tool_cls.feature)

    def call(self, task: "Task", tool_call: ToolCall) -> ToolCallResult:
        """Execute a single tool call with unified exception fallback."""
        task.emit("tool_call_started", tool_call=tool_call)
        tool_name = tool_call.name
        tool_cls = self.get(tool_name)

        if tool_cls is None:
            result = ToolResult(error=Error.new("Unknown tool"))
        elif not self._is_feature_enabled(task, tool_cls):
            # The prompt/schema hides feature-gated tools, but a model can still
            # emit the call (from history or guesswork), so gate execution too.
            name_str = (
                tool_cls.name.value
                if isinstance(tool_cls.name, ToolName)
                else str(tool_cls.name)
            )
            result = ToolResult(
                error=Error.new(f"Tool {name_str} is not available in this task")
            )
        else:
            try:
                # Convert raw arguments (dict) into the tool's Args model so
                # every tool receives validated arguments. Already-validated
                # Args instances pass through unchanged.
                args = tool_call.arguments
                if isinstance(args, dict):
                    args = tool_cls.args_schema(**args)
                elif not isinstance(args, tool_cls.args_schema):
                    # Non-dict, non-model arguments cannot be validated here.
                    name_str = (
                        tool_cls.name.value
                        if isinstance(tool_cls.name, ToolName)
                        else str(tool_cls.name)
                    )
                    result = ToolResult(
                        error=Error.new(f"Invalid arguments for {name_str} tool")
                    )
                    toolcall_result = ToolCallResult(
                        id=tool_call.id,
                        source=tool_call.source,
                        name=tool_name,
                        funcname=tool_call.tool_name,
                        arguments=tool_call.arguments,
                        result=result,
                    )
                    task.emit("tool_call_completed", result=toolcall_result)
                    return toolcall_result

                tool = tool_cls()
                tool.funcname = tool_call.funcname
                result = tool.execute(task, args)
            except ValidationError as e:
                # Argument validation failed: return a structured error instead
                # of executing the tool.
                name_str = (
                    tool_name.value
                    if isinstance(tool_name, ToolName)
                    else str(tool_name)
                )
                result = ToolResult(
                    error=Error.new(
                        f"Invalid arguments for {name_str} tool",
                        exception=str(e),
                    )
                )
            except Exception as e:
                log = task.get_logger(tool_cls.__name__)
                name_str = (
                    tool_name.value
                    if isinstance(tool_name, ToolName)
                    else str(tool_name)
                )
                log.exception(f"{name_str} failed with exception: {e}")
                result = ToolResult(
                    error=Error.new(
                        f"{name_str} failed with exception", exception=str(e)
                    )
                )

        funcname = tool_call.tool_name
        toolcall_result = ToolCallResult(
            id=tool_call.id,
            source=tool_call.source,
            name=tool_name,
            funcname=funcname,
            arguments=tool_call.arguments,
            result=result,
        )
        task.emit("tool_call_completed", result=toolcall_result)
        return toolcall_result

    def process(
        self, tool_calls: list[ToolCall], *, block_writes: dict[Path, str] | None = None
    ) -> list[ToolCallResult]:
        """Process a batch of tool calls, preserving orchestration guards.

        Guards:
        - Duplicate tool call IDs are rejected: native (OpenAI) IDs are issued
          by the server, so a repeat across batches is a replay; aipy marker
          IDs are chosen by the model and only need to be unique within a batch.
        - Finish must be called alone; if combined with other tools it is blocked.
        - Exec calls for code blocks whose previous edit failed are skipped.
        - Count matching requests independently of the tool output.
        - Count code that differs only in numbers, once per batch.
        """
        task = self.task
        results = []
        failed_blocks = set()  # code blocks whose edit failed
        batch_ids = set()  # aipy-marker IDs seen in this batch
        similar_in_batch: set[str] = set()

        # Finish must appear alone: if the batch has other tools, Finish is blocked
        finish_not_alone = (
            any(tc.name == ToolName.FINISH for tc in tool_calls) and len(tool_calls) > 1
        )
        inbox = getattr(task, "_steer_inbox", None)

        for tool_call in tool_calls:
            # Skip unstarted tool calls in the batch once a steering message arrives,
            # preserving paired tool results for valid OpenAI/Anthropic message history.
            if inbox is not None and inbox.has_pending():
                results.append(
                    ToolCallResult(
                        id=tool_call.id,
                        name=tool_call.name,
                        funcname=tool_call.funcname,
                        source=tool_call.source,
                        arguments=tool_call.arguments,
                        result=ToolResult(
                            error=Error.new(
                                "Skipped before execution: user sent a new steering message."
                            )
                        ),
                    )
                )
                continue

            # Check for duplicate tool call ID
            seen_ids = self.processed_ids if tool_call.source == ToolSource.OPENAI else batch_ids
            if tool_call.id in seen_ids:
                task.log.warning(f"Duplicate tool call ID detected: {tool_call.id}")
                results.append(
                    ToolCallResult(
                        id=tool_call.id,
                        name=tool_call.name,
                        funcname=tool_call.funcname,
                        source=tool_call.source,
                        arguments=tool_call.arguments,
                        result=ToolResult(
                            error=Error.new(
                                f"Tool call {tool_call.id} has already been "
                                "executed. Please do not reuse tool call IDs."
                            )
                        ),
                    )
                )
                continue

            seen_ids.add(tool_call.id)

            name = tool_call.name
            tool_cls = self.get(name)

            # Exec: skip execution if the code block's previous edit failed
            if tool_cls is not None and tool_cls.is_exec:
                block_name = getattr(tool_call.arguments, "name", None)
                if block_name and block_name in failed_blocks:
                    error = Error.new(
                        "Execution skipped: previous edit of the block failed",
                        block_name=block_name,
                    )
                    results.append(
                        ToolCallResult(
                            name=name,
                            funcname=tool_call.funcname or ToolName.EXEC.value,
                            source=tool_call.source,
                            id=tool_call.id,
                            arguments=tool_call.arguments,
                            result=tool_cls.result_schema(
                                block_name=block_name, error=error
                            ),
                        )
                    )
                    continue

            # Finish is not allowed with other tools in the same batch
            if tool_cls is not None and tool_cls.is_finish and finish_not_alone:
                error = Error.new(
                    "Finish must be called alone in a separate response. Fix "
                    "any tool errors first, then call Finish only when the "
                    "task is complete."
                )
                results.append(
                    ToolCallResult(
                        name=name,
                        funcname=tool_call.funcname or ToolName.FINISH.value,
                        source=tool_call.source,
                        id=tool_call.id,
                        arguments=tool_call.arguments,
                        result=tool_cls.result_schema(status="failure", error=error),
                    )
                )
                continue

            # A skipped call cannot claim a saved block as its own script.
            if block_writes:
                if has_extra_block_writes(block_writes, tool_call, task):
                    self.repeat_guard.reset_calls()
                block_writes = None

            # Only count calls that passed the guards, before a script can edit itself.
            call_sig, repeat_count, threshold_hit, similar_count = self.repeat_guard.observe_call(
                tool_call, task, similar_in_batch
            )
            result = self.call(task, tool_call)
            result.repeat_key = call_sig
            result.repeat_count = repeat_count
            result.repeat_threshold_hit = threshold_hit
            result.similar_count = similar_count
            results.append(result)

            # Edit: record failed code blocks so Exec skips them
            if tool_cls is not None and tool_cls.is_edit and result.result.error:
                block_name = getattr(tool_call.arguments, "name", None)
                if block_name:
                    failed_blocks.add(block_name)

        if block_writes:
            self.repeat_guard.reset_calls()
        return results
