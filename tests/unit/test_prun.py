#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Baseline tests for aipyapp.exec.prun (subprocess code-block executors).

These did not exist before P0; they lock in the behaviour that the treekill
patch and the settings-bound timeout must not regress.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

from aipyapp.exec.prun import SubprocessExecutor, BashExecutor, MarkdownExecutor
from aipyapp.exec.types import ProcessResult


class _FakeBlock:
    """Minimal code-block stand-in (prun only reads ``abs_path``)."""

    def __init__(self, abs_path: str | None = None):
        self.abs_path = abs_path


class _FakeSettings:
    def __init__(self, mapping: dict | None = None):
        self.mapping = mapping or {}

    def get(self, key, default=None):
        return self.mapping.get(key, default)


@pytest.mark.skipif(sys.platform == "win32", reason="bash executor is POSIX-only")
def test_bash_executor_runs_script(tmp_path: Path) -> None:
    script = tmp_path / "hello.sh"
    script.write_text("echo hello-from-bash\n")
    result = BashExecutor()(_FakeBlock(str(script)))
    assert isinstance(result, ProcessResult)
    assert result.returncode == 0
    assert "hello-from-bash" in (result.stdout or "")


def test_executor_without_file_returns_error() -> None:
    result = BashExecutor()(_FakeBlock(None))
    assert result.errstr == "No file to execute"


def test_executor_timeout_reports_message() -> None:
    """A hanging script must surface a timeout message, not hang the caller."""

    class _Direct(SubprocessExecutor):
        command = [sys.executable, "-c", "import time; time.sleep(30)"]
        timeout = 2

        def get_cmd(self, block):
            return self.command.copy()

    d = _Direct()
    t = time.time()
    result = d(_FakeBlock(None))
    assert result.errstr and "timed out" in result.errstr
    assert time.time() - t < 10


def test_settings_timeout_override() -> None:
    e = BashExecutor(settings=_FakeSettings({"exec_timeout": 45}))
    assert e.timeout == 45
    e2 = BashExecutor(settings=_FakeSettings({"exec_timeout": "not-an-int"}))
    assert e2.timeout == 30  # falls back to the class default
    e3 = BashExecutor()
    assert e3.timeout == 30


def test_markdown_executor_no_execution() -> None:
    result = MarkdownExecutor()(_FakeBlock("x.md"))
    assert result.returncode == 0
    assert "Markdown file created" in (result.stdout or "")