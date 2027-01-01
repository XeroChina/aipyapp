"""Tests for the ACP Python-block watchdog (xero8).

Test-first: written before aipyapp/cli/block_watchdog.py exists.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from aipyapp.cli.block_watchdog import (
    DEFAULT_BLOCK_TIMEOUT,
    BlockWatchdog,
    get_block_timeout,
    patch_python_executor,
)


def test_get_block_timeout_parsing() -> None:
    assert get_block_timeout({}) == DEFAULT_BLOCK_TIMEOUT
    assert get_block_timeout({"AIPY_ACP_BLOCK_TIMEOUT": "180"}) == 180.0
    assert get_block_timeout({"AIPY_ACP_BLOCK_TIMEOUT": "2.5"}) == 2.5
    assert get_block_timeout({"AIPY_ACP_BLOCK_TIMEOUT": "0"}) == 0.0
    assert get_block_timeout({"AIPY_ACP_BLOCK_TIMEOUT": "-1"}) == 0.0
    assert get_block_timeout({"AIPY_ACP_BLOCK_TIMEOUT": "not-a-number"}) == DEFAULT_BLOCK_TIMEOUT


def test_watchdog_alerts_once_and_dumps_stacks(tmp_path: Path) -> None:
    dump = tmp_path / "log" / "block_timeout.txt"
    alerts: list[tuple[str, float, Path]] = []
    wd = BlockWatchdog(timeout=0.15, dump_path=dump, on_timeout=lambda *a: alerts.append(a), poll_interval=0.03)
    wd.start()
    try:
        wd.begin("slow_block")
        time.sleep(0.45)
        assert wd.alerted is True
        assert len(alerts) == 1
        name, elapsed, path = alerts[0]
        assert name == "slow_block"
        assert elapsed >= 0.15
        assert path == dump
        content = dump.read_text(encoding="utf-8")
        assert "slow_block exceeded" in content
        assert "Thread" in content or "Current thread" in content
        time.sleep(0.15)
        assert len(alerts) == 1
    finally:
        wd.close()


def test_watchdog_end_resets_state(tmp_path: Path) -> None:
    alerts: list[tuple[str, float, Path]] = []
    wd = BlockWatchdog(
        timeout=0.25,
        dump_path=tmp_path / "block_timeout.txt",
        on_timeout=lambda *a: alerts.append(a),
        poll_interval=0.03,
    )
    wd.start()
    try:
        wd.begin("first")
        time.sleep(0.10)
        wd.end()
        time.sleep(0.25)
        assert alerts == []
        assert wd.alerted is False
        wd.begin("second")
        time.sleep(0.10)
        wd.end()
        assert alerts == []
    finally:
        wd.close()


def test_watchdog_disabled_when_timeout_zero(tmp_path: Path) -> None:
    alerts: list[tuple[str, float, Path]] = []
    wd = BlockWatchdog(
        timeout=0,
        dump_path=tmp_path / "block_timeout.txt",
        on_timeout=lambda *a: alerts.append(a),
        poll_interval=0.02,
    )
    wd.start()
    try:
        wd.begin("blocked")
        time.sleep(0.12)
        assert alerts == []
        assert wd.alerted is False
    finally:
        wd.close()


def test_patch_python_executor_wraps_begin_end(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from aipyapp.exec.python.executor import PythonExecutor

    events: list[str] = []
    wd = BlockWatchdog(
        timeout=30,
        dump_path=tmp_path / "block_timeout.txt",
        poll_interval=0.05,
    )
    original = PythonExecutor.__call__
    calls = {"begin": [], "end": 0}

    def fake_orig(self, block):
        events.append("exec")
        return getattr(block, "name")

    monkeypatch.setattr(PythonExecutor, "__call__", fake_orig)
    monkeypatch.setattr(
        wd, "begin", lambda name, cancel_event=None: (calls["begin"].append(name), events.append("begin"))
    )
    def fake_end():
        calls["end"] += 1
        events.append("end")

    monkeypatch.setattr(wd, "end", fake_end)

    try:
        assert patch_python_executor(wd) is True
        assert patch_python_executor(wd) is False  # idempotent
        inst = PythonExecutor.__new__(PythonExecutor)
        block = type("Block", (), {"name": "my_block"})()
        assert PythonExecutor.__call__(inst, block) == "my_block"
        assert events == ["begin", "exec", "end"]
        assert calls["begin"] == ["my_block"]
        assert calls["end"] == 1
    finally:
        monkeypatch.setattr(PythonExecutor, "__call__", original)
        wd.close()


def test_patch_python_executor_ends_on_exception(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from aipyapp.exec.python.executor import PythonExecutor

    original = PythonExecutor.__call__
    wd = BlockWatchdog(timeout=30, dump_path=tmp_path / "block_timeout.txt")
    ended: list[bool] = []

    def failing(self, block):
        raise RuntimeError("boom")

    monkeypatch.setattr(PythonExecutor, "__call__", failing)
    monkeypatch.setattr(wd, "end", lambda: ended.append(True))
    try:
        patch_python_executor(wd)
        with pytest.raises(RuntimeError, match="boom"):
            PythonExecutor.__call__(PythonExecutor.__new__(PythonExecutor), object())
        assert ended == [True]
    finally:
        monkeypatch.setattr(PythonExecutor, "__call__", original)
        wd.close()
