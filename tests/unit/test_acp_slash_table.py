#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ACP slash-command output: rich Tables become Markdown tables (xero6).

The ACP transport is plain text rendered as Markdown by clients; rich's
box-drawing tables (80 cols, no_wrap truncation) showed up garbled and
truncated.  ``SlashCommandRunner`` now prints rich ``Table`` objects as
Markdown so any ACP client renders them properly without losing cell text.
"""

import threading
from io import StringIO
from types import SimpleNamespace

from rich.table import Table

from aipyapp.apps.acp.slash_commands import (
    SlashCommandRunner,
    _MarkdownConsole,
    table_to_markdown,
)


def _role_table() -> Table:
    table = Table(title="角色")
    table.add_column("名称", no_wrap=True)
    table.add_column("描述")
    table.add_column("tips")
    table.add_row("aipy", "AiPy默认角色定义", "2")
    table.add_row(
        "programmer",
        "程序员角色：擅长编写、调试、测试与运行代码，以及 Git 等工具",
        "2",
    )
    return table


def test_table_to_markdown_has_header_separator_and_full_cells() -> None:
    md = table_to_markdown(_role_table())
    lines = md.splitlines()
    assert lines[0] == "**角色**"
    assert "| 名称 | 描述 | tips |" in md
    assert "| --- | --- | --- |" in md
    assert (
        "| programmer | 程序员角色：擅长编写、调试、测试与运行代码，以及 Git 等工具 | 2 |"
        in md
    )
    assert "…" not in md  # no rich truncation


def test_table_to_markdown_escapes_pipes() -> None:
    table = Table()
    table.add_column("a")
    table.add_row("x|y")
    md = table_to_markdown(table)
    assert "x\\|y" in md


def test_markdown_console_renders_table_and_plain_text() -> None:
    buf = StringIO()
    con = _MarkdownConsole(
        file=buf, force_terminal=False, highlight=False, color_system=None
    )
    con.print(_role_table())
    out = buf.getvalue()
    assert "| --- |" in out
    assert "┌" not in out

    buf2 = StringIO()
    con2 = _MarkdownConsole(
        file=buf2, force_terminal=False, highlight=False, color_system=None
    )
    con2.print("plain hello")
    assert "plain hello" in buf2.getvalue()


def test_runner_run_returns_markdown_for_table() -> None:
    from aipyapp.cli.command.common import CommandMode

    runner = SlashCommandRunner(runtime=None, settings={})

    class _Mgr:
        commands = {"role": SimpleNamespace(modes=[CommandMode.MAIN])}

        def execute(self, text):
            runner._context.console.print(_role_table())
            return SimpleNamespace(result=None)

    runner._manager = _Mgr()
    runner._context = SimpleNamespace(console=None, task=None, mode=None)
    runner._lock = threading.Lock()

    out = runner.run("/role")
    assert "| --- | --- | --- |" in out
    assert "| aipy | AiPy默认角色定义 | 2 |" in out
    assert "┌" not in out
