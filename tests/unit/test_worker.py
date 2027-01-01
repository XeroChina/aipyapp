#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""End-to-end tests for the Python worker subprocess (xero9/S1).

Drives ``python -m aipyapp.exec.python.worker`` over its line-delimited JSON
protocol and asserts result/event frames.  The worker isolates user Python in
a separate process; a C-level hang there must not freeze the agent process.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from aipyapp.exec.python.ipc import decode_frame, encode_frame, marshal_code

REPO_ROOT = Path(__file__).resolve().parents[2]


def _spawn_worker() -> subprocess.Popen:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.Popen(
        [sys.executable, "-m", "aipyapp.exec.python.worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )


def _read_frame(proc: subprocess.Popen, timeout: float = 15.0) -> dict:
    holder: dict = {}

    def target() -> None:
        holder["line"] = proc.stdout.readline()

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        proc.kill()
        raise TimeoutError("worker did not respond within timeout")
    return decode_frame(holder["line"])


def _send_exec(proc: subprocess.Popen, code: str, name: str = "blk", modules: dict | None = None) -> dict:
    co = compile(code, f"<{name}>", "exec")
    frame = {
        "type": "exec",
        "name": name,
        "co_b64": marshal_code(co),
        "filename": f"<{name}>",
        "modules": {k: marshal_code(v) for k, v in (modules or {}).items()},
    }
    proc.stdin.write(encode_frame(frame))
    proc.stdin.flush()
    return _read_frame(proc)


def test_worker_returns_stdout_and_states() -> None:
    proc = _spawn_worker()
    try:
        result = _send_exec(
            proc,
            "print('hello-from-worker')\nutils.set_state(success=True, answer=42)\n",
        )
        assert result["type"] == "result"
        assert result["name"] == "blk"
        assert "hello-from-worker" in result["stdout"]
        assert result["states"]["success"] is True
        assert result["states"]["answer"] == 42
        assert result.get("errstr") is None
    finally:
        proc.stdin.write(encode_frame({"type": "shutdown"}))
        proc.stdin.flush()
        proc.wait(timeout=10)


def test_worker_emits_show_image_event() -> None:
    proc = _spawn_worker()
    try:
        proc.stdin.write(encode_frame({"type": "exec", "name": "img", "co_b64": marshal_code(
            compile("utils.show_image(path='out.png')\n", "<img>", "exec")
        ), "filename": "<img>", "modules": {}}))
        proc.stdin.flush()
        event = _read_frame(proc)
        result = _read_frame(proc)
        assert event["type"] == "event"
        assert event["event"] == "show_image"
        assert event["kwargs"]["path"] == "out.png"
        assert result["type"] == "result"
    finally:
        proc.stdin.write(encode_frame({"type": "shutdown"}))
        proc.stdin.flush()
        proc.wait(timeout=10)


def test_worker_reports_error_and_traceback() -> None:
    proc = _spawn_worker()
    try:
        result = _send_exec(proc, "raise ValueError('boom')\n")
        assert result["type"] == "result"
        assert "boom" in result["errstr"]
        assert "ValueError" in (result["traceback"] or "")
    finally:
        proc.stdin.write(encode_frame({"type": "shutdown"}))
        proc.stdin.flush()
        proc.wait(timeout=10)


def test_worker_cross_block_import_via_dict_importer() -> None:
    """A block can ``from blocks import other`` using marshaled code objects."""
    proc = _spawn_worker()
    try:
        other = compile("def f():\n    return 'from-other'\n", "<other>", "exec")
        result = _send_exec(
            proc,
            "from blocks import other\nprint(other.f())\n",
            name="main",
            modules={"other": other},
        )
        assert result["type"] == "result"
        assert "from-other" in result["stdout"]
    finally:
        proc.stdin.write(encode_frame({"type": "shutdown"}))
        proc.stdin.flush()
        proc.wait(timeout=10)
