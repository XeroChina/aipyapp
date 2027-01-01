#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""IPC for the subprocess Python worker (xero9 / A2 S1).

The agent process runs a persistent ``python -m aipyapp.exec.python.worker``
child and talks to it over line-delimited JSON on stdio.  User Python executes
inside the worker, so a C-level hang (e.g. numpy/matplotlib ``LoadLibraryEx``)
can never freeze the agent's main loop.  Code objects are marshaled to base64
so the worker runs exactly what the in-process compiler (``fix_and_compile``)
produced, preserving auto-fixes and cross-block imports.
"""

from __future__ import annotations

import base64
import json
import marshal
import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from types import CodeType
from typing import Any, Callable, Optional

from loguru import logger


def encode_frame(obj: dict) -> bytes:
    """Serialize one protocol frame as a single UTF-8 JSON line."""
    return (json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def decode_frame(line: bytes) -> dict:
    """Deserialize one protocol frame; raises ValueError on malformed input."""
    if not line:
        raise ValueError("empty frame")
    data = json.loads(line.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("frame is not a JSON object")
    return data


def marshal_code(co: CodeType) -> str:
    """Marshal a code object to a portable base64 string."""
    return base64.b64encode(marshal.dumps(co)).decode("ascii")


def unmarshal_code(s: str) -> CodeType:
    """Restore a code object marshaled by :func:`marshal_code`."""
    return marshal.loads(base64.b64decode(s.encode("ascii")))


def _python_root() -> str:
    """Filesystem root that contains the ``aipyapp`` package (fork or site-packages)."""
    import aipyapp

    return str(Path(aipyapp.__file__).resolve().parent.parent)


class PythonWorkerClient:
    """Owns the persistent worker subprocess and executes blocks inside it."""

    def __init__(
        self,
        python: Optional[str] = None,
        cwd: Optional[str] = None,
        timeout: float = 120.0,
        grace: float = 30.0,
        on_event: Optional[Callable[[str, dict], None]] = None,
    ):
        self.python = python or sys.executable
        self.cwd = cwd
        self.timeout = timeout
        self.grace = grace
        self.on_event = on_event
        self._proc: Optional[subprocess.Popen] = None
        self._in_queue: "queue.Queue[dict]" = queue.Queue()
        self._reader: Optional[threading.Thread] = None
        self._stderr: "deque[str]" = deque(maxlen=50)
        self._lock = threading.Lock()

    # -- lifecycle ---------------------------------------------------------

    def _ensure_started(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return
            self._start()

    def _start(self) -> None:
        from aipyapp.exec.treekill import install

        install()  # worker kill() must terminate the whole tree (Job Object)
        env = dict(os.environ)
        root = _python_root()
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = root + (os.pathsep + existing if existing else "")
        self._in_queue = queue.Queue()
        self._stderr.clear()
        self._proc = subprocess.Popen(
            [self.python, "-m", "aipyapp.exec.python.worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=self.cwd,
            env=env,
        )
        self._reader = threading.Thread(target=self._read_stdout, daemon=True)
        self._reader.start()
        threading.Thread(target=self._read_stderr, daemon=True).start()
        logger.info("PythonWorkerClient: worker started pid={}", self._proc.pid)

    def _read_stdout(self) -> None:
        proc = self._proc
        try:
            assert proc is not None and proc.stdout is not None
            for line in proc.stdout:
                try:
                    msg = decode_frame(line)
                except ValueError:
                    continue
                if msg.get("type") == "event":
                    self._dispatch_event(msg)
                else:
                    self._in_queue.put(msg)
        except Exception:
            pass
        finally:
            self._in_queue.put({"type": "_eof"})

    def _read_stderr(self) -> None:
        proc = self._proc
        try:
            assert proc is not None and proc.stderr is not None
            for line in proc.stderr:
                self._stderr.append(line.decode("utf-8", errors="ignore").rstrip("\n"))
        except Exception:
            pass

    def _dispatch_event(self, msg: dict) -> None:
        if self.on_event is not None:
            try:
                self.on_event(msg.get("event"), msg.get("kwargs") or {})
            except Exception:
                logger.debug("worker event dispatch failed")

    def _send(self, frame: dict) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write(encode_frame(frame))
        self._proc.stdin.flush()

    # -- execution ---------------------------------------------------------

    def execute(self, name: str, co: CodeType, filename: str, modules: dict) -> dict:
        self._ensure_started()
        frame = {
            "type": "exec",
            "name": name,
            "co_b64": marshal_code(co),
            "filename": filename,
            "modules": {k: marshal_code(v) for k, v in modules.items()},
        }
        self._send(frame)
        deadline = time.time() + self.timeout
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                return self._handle_timeout(name)
            try:
                msg = self._in_queue.get(timeout=remaining)
            except queue.Empty:
                return self._handle_timeout(name)
            if msg.get("type") == "result":
                return msg
            if msg.get("type") == "_eof":
                return self._unexpected_exit(name)

    def _handle_timeout(self, name: str) -> dict:
        # N2: alert first, then give a grace period before killing a
        # possibly-legitimate long block.
        if self.on_event is not None:
            try:
                self.on_event("block_timeout", {"block_name": name, "timeout": self.timeout})
            except Exception:
                pass
        deadline = time.time() + self.grace
        while time.time() < deadline:
            try:
                msg = self._in_queue.get(timeout=deadline - time.time())
            except queue.Empty:
                break
            if msg.get("type") == "result":
                return msg
        self._kill_and_restart()
        return {
            "type": "result",
            "name": name,
            "stdout": None,
            "stderr": None,
            "errstr": f"Python block '{name}' timed out after {self.timeout}s and was terminated",
            "traceback": None,
            "states": None,
        }

    def _unexpected_exit(self, name: str) -> dict:
        tail = "\n".join(self._stderr)[-2000:]
        self._proc = None
        return {
            "type": "result",
            "name": name,
            "stdout": None,
            "stderr": None,
            "errstr": f"Python worker exited unexpectedly while running '{name}'",
            "traceback": tail or None,
            "states": None,
        }

    def _kill_and_restart(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                proc.kill()  # treekill patch terminates the whole tree
            except Exception:
                pass
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
        self._in_queue = queue.Queue()

    def shutdown(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                assert proc.stdin is not None
                proc.stdin.write(encode_frame({"type": "shutdown"}))
                proc.stdin.flush()
                proc.wait(timeout=5)
            except Exception:
                self._kill_and_restart()

    def close(self) -> None:
        self.shutdown()
