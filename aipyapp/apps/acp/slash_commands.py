#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""ACP Slash Commands: advertise and run the agent's built-in slash commands.

Implements the ACP slash-command surface described at
https://agentclientprotocol.com/protocol/v1/slash-commands

The agent reuses the interactive shell's :class:`CommandManager` so the
commands advertised to ACP clients are exactly the ones the agent supports
(built-in ``aipyapp.cli.command.builtin`` commands plus custom markdown
commands). Commands arrive as regular prompts prefixed with ``/`` and their
captured console output is relayed back to the client as an
``agent_message_chunk``.

Commands that only make sense inside a real terminal (e.g. display style)
are excluded from advertisement and execution.
"""

from __future__ import annotations

import shlex
import threading
from io import StringIO
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from ... import T, __respath__

# Terminal-only commands that cannot run in a headless ACP session.
_ACP_EXCLUDED_COMMANDS = frozenset({"display", "sharehtml"})


def _cell_text(cell: Any) -> str:
    text = getattr(cell, "plain", None)
    if text is None:
        text = str(cell)
    return str(text).replace("|", "\\|").replace("\n", "<br>").strip()


def table_to_markdown(table: Table) -> str:
    """Render a rich ``Table`` as a Markdown table (no width-based truncation).

    Handles both rich layouts: newer versions store cells per column
    (``column._cells``), older ones per row (``row.cells``).
    """
    columns = list(table.columns)
    headers = [_cell_text(col.header) for col in columns]
    legacy_rows = getattr(table, "rows", None) or []

    row_count = max(
        (len(getattr(col, "_cells", None) or []) for col in columns), default=0
    )
    if row_count == 0:
        row_count = sum(1 for row in legacy_rows if getattr(row, "cells", None))

    lines: list[str] = []
    title = getattr(table, "title", None)
    if title:
        lines.append(f"**{_cell_text(title)}**")
        lines.append("")
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join("---" for _ in headers) + " |")

    for index in range(row_count):
        cells: list[str] = []
        for c_index, col in enumerate(columns):
            col_cells = getattr(col, "_cells", None)
            if col_cells is not None and index < len(col_cells):
                value = col_cells[index]
            else:
                row = legacy_rows[index] if index < len(legacy_rows) else None
                row_cells = getattr(row, "cells", None)
                value = (
                    row_cells[c_index]
                    if row_cells is not None and c_index < len(row_cells)
                    else ""
                )
            cells.append(_cell_text(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


class _MarkdownConsole(Console):
    """Console that prints rich ``Table`` objects as Markdown tables.

    ACP clients render agent messages as Markdown; rich's box-drawing tables
    came out garbled and truncated (80 cols, ``no_wrap``).  Non-table output
    keeps the normal rich behaviour.
    """

    def print(self, *objects, **kwargs):
        if objects and all(isinstance(o, Table) for o in objects):
            file = self.file
            for table in objects:
                file.write(table_to_markdown(table) + "\n")
            try:
                file.flush()
            except Exception:
                pass
            return
        return super().print(*objects, **kwargs)


class SlashCommandRunner:
    """Owns the command manager shared by all ACP sessions.

    Built lazily on first use so the ACP server can start without pulling in
    the full interactive command machinery when no client asks for commands.
    """

    def __init__(self, runtime: Any, settings: Any) -> None:
        self._runtime = runtime
        self._settings = settings
        self._context: Any = None
        self._manager: Any = None
        # Guards the shared CommandContext (task/console) across sessions.
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ build
    def _build(self) -> None:
        from aipyapp.cli.command.common import CommandContext
        from aipyapp.cli.command.manager import CommandManager, CommandManagerConfig

        config_dir = None
        try:
            config_dir = self._settings.get("config_dir") or getattr(
                self._settings, "config_dir", None
            )
        except Exception:
            config_dir = None
        custom_dirs = []
        if isinstance(config_dir, (str, Path)):
            custom_dirs.append(Path(config_dir) / "commands")

        config = CommandManagerConfig(
            settings=self._settings,
            builtin_command_dir=Path(__respath__ / "commands"),
            custom_command_dirs=custom_dirs,
        )
        self._context = CommandContext(
            tm=self._runtime,
            task=None,
            console=Console(file=StringIO(), force_terminal=False, highlight=False),
            settings=self._settings,
        )
        self._manager = CommandManager(config, self._context)

    @property
    def _mgr(self) -> Any:
        if self._manager is None:
            self._build()
        return self._manager

    # -------------------------------------------------------------- advertise
    def command_names(self) -> set[str]:
        """Return the set of slash command names available for execution."""
        return set(self._mgr.commands.keys())

    def available_commands(self) -> list[Any]:
        """Build the ACP ``availableCommands`` list from the command registry."""
        from acp.schema import (
            AvailableCommand,
            AvailableCommandInput,
            UnstructuredCommandInput,
        )

        commands = []
        for name, command in self._mgr.commands.items():
            if name in _ACP_EXCLUDED_COMMANDS:
                continue
            hint = _command_input_hint(command)
            input_spec = None
            if hint:
                input_spec = AvailableCommandInput(
                    root=UnstructuredCommandInput(hint=hint)
                )
            commands.append(
                AvailableCommand(
                    name=name,
                    description=getattr(command, "description", "") or name,
                    input=input_spec,
                )
            )
        return commands

    # --------------------------------------------------------------- execute
    def run(self, text: str, task: Any = None) -> str:
        """Execute a ``/command`` text and return the captured console output.

        ``task`` is the ACP session's root :class:`Task`, made available to
        task-scoped commands (``/compact``, ``/context`` ...).
        """
        from aipyapp.cli.command.common import CommandMode, TaskModeResult

        name = parse_command_name(text)
        if name is None:
            return f"[error] {T('Unknown command or no output')}"

        with self._lock:
            command = self._mgr.commands.get(name)
            if command is None:
                return f"[error] {T('Unknown command or no output')}"

            ctx = self._context
            ctx.task = task
            # Run in a mode the command declares support for; ACP sessions map
            # to a task, but MAIN-only commands (e.g. /info) remain usable.
            ctx.mode = (command.modes or [CommandMode.MAIN])[0]

            buffer = StringIO()
            ctx.console = _MarkdownConsole(
                file=buffer, force_terminal=False, highlight=False, color_system=None
            )

            try:
                result = self._mgr.execute(text)
                if isinstance(getattr(result, "result", None), TaskModeResult):
                    buffer.write(T("This command is not available in ACP sessions"))
                output = buffer.getvalue().strip()
                return output or ""
            except Exception as e:
                buffer.write(f"[error] {e}")
                return buffer.getvalue().strip()
            finally:
                ctx.task = None


def _command_input_hint(command: Any) -> str | None:
    """Derive an input hint from subcommands that require positional values.

    Example: the ``agent`` command yields ``show <agent> | use <agent>``.
    """
    parser = getattr(command, "parser", None)
    if parser is None:
        return None
    try:
        actions = getattr(parser, "_actions", None) or []
    except Exception:
        return None

    for action in actions:
        subparsers = getattr(action, "choices", None)
        if not subparsers:
            continue
        hints = []
        for sub_name, sub_parser in subparsers.items():
            try:
                positionals = [
                    a
                    for a in getattr(sub_parser, "_actions", [])
                    if getattr(a, "required", False)
                    and getattr(a, "dest", None) != "help"
                ]
            except Exception:
                continue
            if positionals:
                arg_names = "/".join(getattr(a, "dest", "value") for a in positionals)
                hints.append(f"{sub_name} <{arg_names}>")
        if hints:
            return " | ".join(hints)
    return None


def parse_command_name(text: str) -> str | None:
    """Extract the command name from a ``/command ...`` text, or ``None``."""
    stripped = text.lstrip()
    if not stripped.startswith("/") or stripped.startswith("//"):
        return None
    try:
        words = shlex.split(stripped[1:])
    except ValueError:
        words = stripped[1:].split()
    if not words:
        return None
    return words[0]


def is_slash_command(text: str, command_names: set[str]) -> bool:
    """Return True when ``text`` starts with ``/`` and names a known command."""
    name = parse_command_name(text)
    return name is not None and name in command_names
