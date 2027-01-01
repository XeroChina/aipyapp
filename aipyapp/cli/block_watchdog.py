#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Watchdog for in-process Python code blocks (ACP bridge, xero8).

aipy executes Python blocks with ``exec()`` inside the bridge process and has
no block-level timeout.  When Windows stalls in a C-extension load (e.g.
``LoadLibraryEx`` for numpy's ``_multiarray_umath``), neither subprocess tree
kill nor ``session/cancel`` (async-exception injection) can interrupt the
worker thread.  This watchdog detects the stall, dumps every thread's Python
stack via ``faulthandler`` and calls a notifier so the ACP client can show an
actionable message instead of hanging silently.

Environment:
    AIPY_ACP_BLOCK_TIMEOUT   seconds before alerting (default 180; 0 disables)
"""

from __future__ import annotations

import faulthandler
import os
import threading
import time
from pathlib import Path
from typing import Callable, Optional

DEFAULT_BLOCK_TIMEOUT = 180.0
ENV_TIMEOUT = "AIPY_ACP_BLOCK_TIMEOUT"


def get_block_timeout(env: Optional[dict] = None) -> float:
    """Return configured timeout in seconds; <= 0 disables the watchdog."""
    src = os.environ if env is None else env
    raw = src.get(ENV_TIMEOUT, str(DEFAULT_BLOCK_TIMEOUT))
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_BLOCK_TIMEOUT
    return value if value > 0 else 0.0


class BlockWatchdog:
    """Detect a Python block that has been stuck for longer than ``timeout``."""

    def __init__(
        self,
        timeout: float = DEFAULT_BLOCK_TIMEOUT,
        dump_path: Optional[Path] = None,
        on_timeout: Optional[Callable[[str, float, Path], None]] = None,
        poll_interval: float = 1.0,
    ) -> None:
        self.timeout = float(timeout)
        self.dump_path = dump_path
        self.on_timeout = on_timeout
        self.poll_interval = max(0.05, float(poll_interval))
        self._cond = threading.Condition()
        self._active: Optional[str] = None
        self._started = 0.0
        self._alerted = False
        self._closed = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cancel_event = None

    @property
    def alerted(self) -> bool:
        with self._cond:
            return self._alerted

    def start(self) -> None:
        if self.timeout <= 0 or self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run, name="aipy-block-watchdog", daemon=True
        )
        self._thread.start()

    def begin(self, name: str, cancel_event=None) -> None:
        if self.timeout <= 0:
            return
        with self._cond:
            self._active = name or "python"
            self._started = time.monotonic()
            self._alerted = False
            self._cancel_event = cancel_event
            self._cond.notify_all()

    def end(self) -> None:
        with self._cond:
            self._active = None
            self._alerted = False
            self._cond.notify_all()

    def close(self, join_timeout: float = 2.0) -> None:
        self._closed.set()
        with self._cond:
            self._cond.notify_all()
        thread = self._thread
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(join_timeout)
        self._thread = None

    def dump_stacks(self, name: str, elapsed: float) -> Path:
        target = self.dump_path or (
            Path.home() / ".aipyapp" / "log" / "block_timeout.txt"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8") as fh:
            fh.write(f"Python block watchdog: {name} exceeded {elapsed:.1f}s\n")
            fh.write(f"timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            faulthandler.dump_traceback(file=fh, all_threads=True)
        return target

    def _run(self) -> None:
        while not self._closed.is_set():
            with self._cond:
                if self._active is None or self._alerted:
                    self._cond.wait(self.poll_interval)
                    continue
                elapsed = time.monotonic() - self._started
                if elapsed < self.timeout:
                    self._cond.wait(min(self.poll_interval, self.timeout - elapsed))
                    continue
                name = self._active
                self._alerted = True
                cancel_event = self._cancel_event
            # Prefer the built-in cancellation chain (cancel_event) over a hard
            # kill; kill_live_children() is only a fallback for subprocesses the
            # Python block spawned.
            if cancel_event is not None:
                try:
                    cancel_event.set()
                except Exception:
                    pass
            dump = self.dump_stacks(name, elapsed)
            try:
                from aipyapp.exec.treekill import kill_live_children

                killed = kill_live_children()
                if killed:
                    import loguru

                    loguru.logger.warning(
                        "block watchdog: killed {} live child process(es)", killed
                    )
            except Exception:
                pass
            if self.on_timeout is not None:
                try:
                    self.on_timeout(name, elapsed, dump)
                except Exception:
                    import loguru

                    loguru.logger.exception("block watchdog notifier failed")


def patch_python_executor(wd: BlockWatchdog) -> bool:
    """Wrap ``PythonExecutor.__call__`` with ``begin``/``end`` (idempotent)."""
    from aipyapp.exec.python.executor import PythonExecutor

    original = PythonExecutor.__call__
    if getattr(original, "_aipy_acp_watchdog", False):
        return False

    def watched_call(self, block, *args, **kwargs):
        wd.begin(getattr(block, "name", None) or "python", kwargs.get("cancel_event"))
        try:
            return original(self, block, *args, **kwargs)
        finally:
            wd.end()

    watched_call._aipy_acp_watchdog = True  # type: ignore[attr-defined]
    watched_call.__wrapped__ = original  # type: ignore[attr-defined]
    PythonExecutor.__call__ = watched_call  # type: ignore[assignment]
    return True
