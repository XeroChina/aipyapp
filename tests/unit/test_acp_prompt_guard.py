#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Whole-turn guard for ACP prompts (xero8).

A hung LLM call (``llm.json`` has no timeout) used to leave ``aipy acp``
waiting forever; the client could only kill the process after its grace
period. These tests pin the guard that bounds a whole turn and records it.

* ``get_prompt_timeout`` parses ``AIPY_ACP_PROMPT_TIMEOUT`` (0 disables);
* ``run_guarded`` runs the blocking ``Task.run`` in a thread and raises
  ``PromptTimeoutError`` after the bound, calling ``on_timeout`` once;
* ``PromptRecorder`` appends one JSON line per turn to
  ``<config>/log/acp_prompt.log``.
"""

import asyncio
import json
import time

import pytest

from aipyapp.apps.acp.prompt_guard import (
    DEFAULT_PROMPT_TIMEOUT,
    PROMPT_TIMEOUT_ENV,
    PromptRecorder,
    PromptTimeoutError,
    get_prompt_timeout,
    run_guarded,
)


def test_timeout_default_when_unset(monkeypatch):
    monkeypatch.delenv(PROMPT_TIMEOUT_ENV, raising=False)
    assert get_prompt_timeout() == DEFAULT_PROMPT_TIMEOUT


@pytest.mark.parametrize(
    "raw,expected",
    [("0", 0.0), ("120", 120.0), ("45.5", 45.5), ("", DEFAULT_PROMPT_TIMEOUT), ("abc", DEFAULT_PROMPT_TIMEOUT)],
)
def test_timeout_parsing(monkeypatch, raw, expected):
    monkeypatch.setenv(PROMPT_TIMEOUT_ENV, raw)
    assert get_prompt_timeout() == expected


def test_timeout_explicit_value_wins(monkeypatch):
    monkeypatch.setenv(PROMPT_TIMEOUT_ENV, "999")
    assert get_prompt_timeout("30") == 30.0
    assert get_prompt_timeout(0) == 0.0


@pytest.mark.asyncio
async def test_run_guarded_returns_result():
    out = await run_guarded(lambda a, b: a + b, args=(2, 3), timeout=5.0)
    assert out == 5


@pytest.mark.asyncio
async def test_run_guarded_times_out_and_notifies():
    fired = []

    def slow():
        time.sleep(0.4)
        return "late"

    started = time.monotonic()
    with pytest.raises(PromptTimeoutError):
        await run_guarded(slow, timeout=0.05, on_timeout=lambda: fired.append(1))
    assert fired == [1]
    assert time.monotonic() - started < 0.35  # did not wait for the thread


@pytest.mark.asyncio
async def test_run_guarded_disabled_timeout_runs_inline():
    assert await run_guarded(lambda: "ok", timeout=0) == "ok"


def test_recorder_appends_json_lines(tmp_path):
    rec = PromptRecorder(tmp_path / "log" / "acp_prompt.log")
    rec.record(session_id="s1", model="m", instruction="hi", elapsed=1.5, stop_reason="end_turn")
    rec.record(session_id="s1", instruction="hi", elapsed=300.0, stop_reason="cancelled", timed_out=True)

    lines = rec.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["session_id"] == "s1"
    assert first["stop_reason"] == "end_turn"
    assert first["elapsed"] == 1.5
    second = json.loads(lines[1])
    assert second["timed_out"] is True


def test_recorder_never_raises(tmp_path):
    rec = PromptRecorder(tmp_path / "log" / "x.log")
    # a non-serialisable payload must not break the turn
    rec.record(session_id="s1", instruction=object(), elapsed=0.1, stop_reason="end_turn")
    assert rec.path.exists()
