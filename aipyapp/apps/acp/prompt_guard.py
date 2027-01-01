#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Whole-turn guard for ACP prompts (xero8).

``aipy acp`` used to await ``asyncio.to_thread(task.run, ...)`` with no bound.
A single hung LLM request (``llm.json`` has no ``timeout`` by default) left the
turn running until the client killed the process after its grace period.

This module adds:

* :func:`get_prompt_timeout` — ``AIPY_ACP_PROMPT_TIMEOUT`` seconds (0 disables);
* :func:`run_guarded` — run a blocking callable in a thread with a hard bound,
  calling ``on_timeout`` (which stops the task) once and raising
  :class:`PromptTimeoutError`;
* :class:`PromptRecorder` — append one JSON line per turn to
  ``<config-dir>/log/acp_prompt.log`` so a stuck turn is diagnosable offline.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

DEFAULT_PROMPT_TIMEOUT = 300.0
PROMPT_TIMEOUT_ENV = "AIPY_ACP_PROMPT_TIMEOUT"


class PromptTimeoutError(TimeoutError):
    """Raised when a whole ACP turn exceeds its configured bound."""


def get_prompt_timeout(raw: Any = None) -> float:
    """Resolve the turn timeout in seconds (``0`` disables the guard).

    ``raw`` is usually the value from settings; when it is ``None`` the
    environment variable is consulted, then the default is used.
    """
    value: Any = raw
    if value is None:
        value = os.environ.get(PROMPT_TIMEOUT_ENV)
    if value is None or (isinstance(value, str) and not value.strip()):
        return DEFAULT_PROMPT_TIMEOUT
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return DEFAULT_PROMPT_TIMEOUT
    return max(0.0, seconds)


async def run_guarded(
    func: Callable[..., Any],
    *,
    timeout: float = 0.0,
    on_timeout: Optional[Callable[[], Any]] = None,
    args: tuple = (),
    kwargs: Optional[dict] = None,
) -> Any:
    """Run ``func(*args, **kwargs)`` in a thread, bounded by ``timeout``.

    The thread itself cannot be interrupted; ``on_timeout`` is the hook that
    asks the task to stop (``task.stop()``) so it unwinds as soon as it can.
    """
    call_kwargs = kwargs or {}
    if not timeout or timeout <= 0:
        # Guard disabled: still keep the event loop free, just without a bound.
        return await asyncio.to_thread(func, *args, **call_kwargs)

    started = time.monotonic()
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(func, *args, **call_kwargs), timeout=timeout
        )
    except asyncio.TimeoutError as exc:
        if on_timeout is not None:
            try:
                on_timeout()
            except Exception:
                pass
        raise PromptTimeoutError(
            f"prompt exceeded {timeout:.0f}s (elapsed {time.monotonic() - started:.1f}s)"
        ) from exc


class PromptRecorder:
    """Append-only JSONL record of ACP turns (best effort, never raises)."""

    def __init__(self, path: Any = None) -> None:
        self.path = Path(path) if path else None
        self._lock = threading.Lock()

    def record(self, **fields: Any) -> None:
        if self.path is None:
            return
        payload = {"ts": datetime.now(timezone.utc).isoformat()}
        payload.update(fields)
        try:
            line = json.dumps(payload, ensure_ascii=False, default=str)
        except Exception:
            try:
                line = json.dumps(
                    {k: str(v) for k, v in payload.items()}, ensure_ascii=False
                )
            except Exception:
                return
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
        except Exception:
            pass
