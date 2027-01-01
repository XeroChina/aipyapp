#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for SubprocessPythonExecutor (xero9/S1).

Locks in: a Python block runs in a separate process and its stdout/errstr/
states are backfilled into PythonResult; events (show_image etc.) are forwarded
to the task; a block timeout surfaces an error instead of hanging; and the
existing in-process PythonExecutor keeps behaving the same.
"""

from __future__ import annotations

import time

import pytest

from aipyapp.aipy.blocks import CodeBlock
from aipyapp.exec.python.runtime import PythonRuntime
from aipyapp.exec.python.executor import PythonExecutor, SubprocessPythonExecutor


class _FakeTask:
    def __init__(self):
        self.events: list[tuple[str, dict]] = []
        self.blocks = {"blk": None}

    def emit(self, event: str, **kwargs) -> None:
        self.events.append((event, kwargs))


class _FakeRuntime(PythonRuntime):
    def __init__(self, task: _FakeTask):
        super().__init__(envs={}, session={}, settings={})
        self.task = task

    def install_packages(self, *packages: str) -> bool:
        return False

    def get_env(self, name: str, default=None, *, desc: str = None):
        return None

    def show_image(self, path: str = None, url: str = None) -> None:
        pass

    def input(self, prompt: str = "") -> str | None:
        return None


def _block(code: str, name: str = "blk") -> CodeBlock:
    return CodeBlock(name=name, lang="python", code=code, path=f"blocks/{name}.py")


def test_subprocess_executor_backfills_stdout_and_states() -> None:
    task = _FakeTask()
    ex = SubprocessPythonExecutor(_FakeRuntime(task), settings={"exec_py_mode": "subprocess"})
    try:
        result = ex(_block("print('from-subprocess')\nutils.set_state(success=True, n=7)\n"))
        assert "from-subprocess" in (result.stdout or "")
        assert result.states == {"success": True, "n": 7}
        assert result.errstr is None
    finally:
        ex.close()


def test_subprocess_executor_backfills_error_and_traceback() -> None:
    task = _FakeTask()
    ex = SubprocessPythonExecutor(_FakeRuntime(task), settings={"exec_py_mode": "subprocess"})
    try:
        result = ex(_block("raise RuntimeError('kaboom')\n"))
        assert "kaboom" in (result.errstr or "")
        assert "RuntimeError" in (result.traceback or "")
    finally:
        ex.close()


def test_subprocess_executor_forwards_show_image_event() -> None:
    task = _FakeTask()
    ex = SubprocessPythonExecutor(_FakeRuntime(task), settings={"exec_py_mode": "subprocess"})
    try:
        ex(_block("utils.show_image(path='out.png')\n"))
        assert any(e == "show_image" and kw.get("path") == "out.png" for e, kw in task.events)
    finally:
        ex.close()


def test_subprocess_executor_timeout_surfaces_error() -> None:
    task = _FakeTask()
    ex = SubprocessPythonExecutor(
        _FakeRuntime(task),
        settings={"exec_py_mode": "subprocess", "exec_py_timeout": 1, "exec_py_grace": 1},
    )
    t = time.time()
    try:
        result = ex(_block("import time\ntime.sleep(30)\n", name="hang"))
        assert result.errstr and ("timed out" in result.errstr or "block_timeout" in result.errstr)
        assert time.time() - t < 15
    finally:
        ex.close()


def test_inproc_executor_regression() -> None:
    """exec_py_mode=inproc must keep the existing behaviour (same-process exec)."""
    task = _FakeTask()
    ex = PythonExecutor(_FakeRuntime(task), settings={"exec_py_mode": "inproc"})
    result = ex(_block("print('from-inproc')\nutils.set_state(success=True, n=3)\n"))
    assert "from-inproc" in (result.stdout or "")
    assert result.states == {"success": True, "n": 3}
