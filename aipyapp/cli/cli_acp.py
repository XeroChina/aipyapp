#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ACP (Agent Client Protocol) stdio server for `aipy acp` (aipyapp).

Exposes an `aipyapp` session to any ACP v1 client (e.g. Orca) over stdio
(newline-delimited JSON-RPC 2.0).

Design
------
* One ACP session maps 1:1 to one `aipyapp.aipy.task.Task`.  Calling
  ``Task.run(text)`` repeatedly on the same Task keeps
  ``context_manager.messages`` alive, which gives real multi-turn context
  (aipy also auto-compacts and auto-saves ``task.json`` after every turn).
* aipy events (``stream`` / ``response_completed`` / ``exec_started`` /
  ``exec_completed`` / MCP tool calls / exceptions) are captured by a custom
  DisplayPlugin on the task's event bus and forwarded as ACP
  ``session/update`` notifications (agent message chunks, thought chunks,
  tool call start/progress).
* ``session/load`` restores a persisted ``task.json`` and replays the stored
  conversation as ``user_message_chunk`` / ``agent_message_chunk`` updates.
  aipy itself only writes ``task.json`` after a whole step finishes, so the
  bridge additionally persists the task state incrementally (on every
  response / code execution) to keep sessions recoverable after a crash or
  a client-forced agent restart.  If no state exists for a requested
  session, the bridge recreates an empty task under the same session id
  instead of tearing the client conversation down (set
  ``AIPY_ACP_LOAD_STRICT=1`` for spec-strict ``resource_not_found``).
* Turns are serialised through one global asyncio lock because aipy's
  ``Task.run`` calls ``os.chdir`` and manipulates process-wide state.
* stdout is reserved for the ACP protocol: everything else (aipy prints,
  loguru, etc.) is redirected to stderr or a log file.  ``sys.__stdout__`` is
  redirected too, because aipy's ``@restore_output`` helpers (``show_image``,
  ``install_packages``, ``get_env``) temporarily swap ``sys.stdout`` back to
  it; ``show_image`` is additionally patched to not draw ANSI art at all.
* On Windows every child process is placed in its own Job Object so that
  ``subprocess`` timeouts (and cancel) kill the whole process tree -- scoop
  shims and ``cmd`` wrappers otherwise leave the real program holding the
  pipes and ``communicate()`` blocks forever.
* ``session/cancel`` force-interrupts the running turn: aipy's ``Task.stop()``
  only sets a flag that aipy never checks, so the bridge terminates live child
  processes and injects an async exception into the worker thread running
  ``Task.run``.

Usage
-----
    aipy acp [--log-file PATH]

Environment
-----------
    AIPY_ACP_STUB=1          use the deterministic stub backend (for tests only)
    AIPY_ACP_LOAD_STRICT=1   make session/load fail with resource_not_found when
                             no persisted state exists (default: recreate session)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import threading
import time
import uuid
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

# --------------------------------------------------------------------------
# stdout guard: keep the real stdout for the protocol only, before any aipy
# import has a chance to print banners / MCP progress to sys.stdout.
# sys.__stdout__ is redirected as well: aipy's @restore_output (used by
# show_image / install_packages / get_env / input) swaps sys.stdout back to
# sys.__stdout__ while it runs, which would otherwise write raw ANSI / pip
# output into the ACP JSON-RPC stream.
# Finally fd 1 itself is pointed at stderr and the protocol keeps a private
# duplicate of the original stdout: anything a code block spawns
# (subprocess.run without capture_output, os.system, ...) inherits fd 1 and
# can no longer corrupt the JSON-RPC channel.
# --------------------------------------------------------------------------
_REAL_STDOUT = sys.stdout
_PROTO_STREAM: Any = None
try:
    _PROTO_FD = os.dup(_REAL_STDOUT.fileno())
    _PROTO_STREAM = os.fdopen(_PROTO_FD, "wb", buffering=0)
    os.dup2(2, 1)  # fd 1 (stdout) -> stderr; children inherit stderr
except Exception:  # pragma: no cover - exotic stdio setups
    _PROTO_STREAM = None
sys.stdout = sys.stderr
sys.__stdout__ = sys.stderr

from loguru import logger  # noqa: E402

from acp import (  # noqa: E402
    PROTOCOL_VERSION,
    RequestError,
    run_agent,
    start_tool_call,
    text_block,
    tool_content,
    update_agent_message_text,
    update_agent_thought_text,
    update_tool_call,
    update_user_message_text,
)
from acp.schema import (  # noqa: E402
    AgentCapabilities,
    AuthenticateResponse,
    Implementation,
    InitializeResponse,
    LoadSessionResponse,
    McpCapabilities,
    NewSessionResponse,
    PromptCapabilities,
    PromptResponse,
    SessionCapabilities,
)

AGENT_NAME = "aipy-acp-bridge"
AGENT_VERSION = "0.1.0"

# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
def setup_logging(log_file: Optional[Path] = None) -> None:
    logger.remove()
    logger.add(sys.stderr, level="WARNING")
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        logger.add(log_file, level="DEBUG", encoding="utf-8", rotation="5 MB", retention=3)


# --------------------------------------------------------------------------
# stdio transport bound to the *real* stdout even after sys.stdout redirect
# --------------------------------------------------------------------------
class _StdoutTransport(asyncio.BaseTransport):
    def __init__(self, stream: Any) -> None:
        self._stream = stream
        self._closing = False

    def write(self, data: bytes) -> None:  # type: ignore[override]
        if self._closing:
            return
        try:
            buf = getattr(self._stream, "buffer", self._stream)
            buf.write(data)
            buf.flush()
        except Exception:  # broken pipe etc.
            logger.exception("failed writing ACP frame to stdout")

    def can_write_eof(self) -> bool:  # type: ignore[override]
        return False

    def is_closing(self) -> bool:  # type: ignore[override]
        return self._closing

    def close(self) -> None:  # type: ignore[override]
        self._closing = True
        try:
            self._stream.buffer.flush()
        except Exception:
            pass

    def abort(self) -> None:  # type: ignore[override]
        self.close()

    def get_extra_info(self, name: str, default: Any = None) -> Any:  # type: ignore[override]
        return default


class _WritePipeProtocol(asyncio.BaseProtocol):
    def __init__(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._paused = False
        self._drain_waiter: Optional[asyncio.Future[None]] = None

    def pause_writing(self) -> None:  # type: ignore[override]
        self._paused = True
        if self._drain_waiter is None:
            self._drain_waiter = self._loop.create_future()

    def resume_writing(self) -> None:  # type: ignore[override]
        self._paused = False
        if self._drain_waiter is not None and not self._drain_waiter.done():
            self._drain_waiter.set_result(None)
        self._drain_waiter = None

    async def _drain_helper(self) -> None:
        if self._paused and self._drain_waiter is not None:
            await self._drain_waiter


async def make_stdio_streams(limit: int = 50 * 1024 * 1024) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    """Return (reader, writer) where writer always writes to the original stdout."""
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader(limit=limit)

    def _feed() -> None:
        try:
            while True:
                data = sys.stdin.buffer.readline()
                if not data:
                    break
                loop.call_soon_threadsafe(reader.feed_data, data)
        except Exception:
            logger.exception("stdin feeder stopped")
        finally:
            try:
                loop.call_soon_threadsafe(reader.feed_eof)
            except RuntimeError:
                pass

    threading.Thread(target=_feed, name="acp-stdin-feeder", daemon=True).start()
    proto = _WritePipeProtocol()
    transport = _StdoutTransport(_PROTO_STREAM if _PROTO_STREAM is not None else _REAL_STDOUT)
    writer = asyncio.StreamWriter(transport, proto, None, loop)  # type: ignore[arg-type]
    return reader, writer


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
@dataclass
class SessionState:
    session_id: str
    task: Any
    queue: "asyncio.Queue[Any]"
    cwd: str = ""
    cancel_requested: bool = False
    pump: Optional[asyncio.Task] = None
    worker_thread_id: Optional[int] = None


# --------------------------------------------------------------------------
# Display plugin: capture aipy TypedEvents for one Task and push ACP updates
# --------------------------------------------------------------------------
def _truncate(text: Optional[str], limit: int = 6000) -> str:
    if not text:
        return ""
    text = str(text)
    if len(text) > limit:
        return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"
    return text


def _result_to_tool_output(result: Any) -> tuple[str, str]:
    """Return (status, textual output) for an aipy ExecResult."""
    if result is None:
        return "completed", ""
    has_error = False
    try:
        has_error = bool(result.has_error())
    except Exception:
        has_error = bool(getattr(result, "errstr", None) or getattr(result, "traceback", None))
    parts: list[str] = []
    for attr in ("stdout", "stderr", "errstr", "traceback"):
        val = getattr(result, attr, None)
        if val:
            label = {"stdout": "stdout", "stderr": "stderr", "errstr": "error", "traceback": "traceback"}[attr]
            parts.append(f"[{label}]\n{val}")
    output = _truncate("\n".join(parts)) or "(no output)"
    return ("failed" if has_error else "completed"), output


def _aipy_display_plugin_class() -> type:
    """Build (once) the DisplayPlugin subclass that forwards aipy events to ACP."""
    from aipyapp.display import DisplayPlugin

    class AipyACPDisplay(DisplayPlugin):
        name = "acp_bridge"
        version = AGENT_VERSION
        description = "Streams aipy task events as ACP session/update notifications"
        author = "aipy-acp-bridge"

        def __init__(self, console: Any, quiet: bool = True) -> None:
            super().__init__(console, quiet=True)
            self.session_id: Optional[str] = None
            self._streamed_in_round = False
            self._tool_seq = 0
            self._active_tool_id: Optional[str] = None
            self._lock = threading.Lock()

        # -- plumbing ------------------------------------------------------
        def init(self) -> None:
            pass

        def save(self, path: str, clear: bool = False, code_format: str = None) -> None:
            # aipy calls save() in _auto_save() to write console.html; skip it.
            pass

        def print(self, message: str, style: str = None) -> None:
            # Never write raw aipy output to the protocol channel.
            logger.debug("aipy[display]: {}", message)

        def input(self, prompt: str) -> str:
            return ""

        def confirm(self, prompt: Any, default: str = "n", auto: Any = None) -> Any:
            return auto if auto is not None else (default == "y")

        def _emit(self, update: Any) -> None:
            sid = self.session_id
            if not sid:
                return
            state = _SESSIONS.get(sid)
            if state is None:
                return
            loop = getattr(state, "_loop", None) or _get_loop()
            if loop is None:
                return
            try:
                loop.call_soon_threadsafe(state.queue.put_nowait, update)
            except RuntimeError:
                pass  # loop closed during shutdown

        def _persist(self) -> None:
            """Incremental task.json checkpoint (crash-safe session recovery)."""
            sid = self.session_id
            if not sid:
                return
            state = _SESSIONS.get(sid)
            task = getattr(state, "task", None) if state is not None else None
            if task is not None:
                _persist_task(task)

        # -- aipy TypedEvent handlers -------------------------------------
        def on_request_started(self, event: Any) -> None:
            self._streamed_in_round = False

        def on_stream(self, event: Any) -> None:
            lines = getattr(event, "lines", None)
            if not lines:
                return
            text = "".join(str(x) for x in lines)
            if not text:
                return
            self._streamed_in_round = True
            if getattr(event, "reason", False):
                self._emit(update_agent_thought_text(text))
            else:
                self._emit(update_agent_message_text(text))

        def on_response_completed(self, event: Any) -> None:
            try:
                if self._streamed_in_round:
                    return
                msg = getattr(event, "msg", None)
                content = getattr(msg, "content", None) if msg is not None else None
                if not content:
                    return
                text = content if isinstance(content, str) else str(content)
                if text.strip():
                    self._emit(update_agent_message_text(text))
            finally:
                self._persist()

        def on_exec_started(self, event: Any) -> None:
            block = getattr(event, "block", None)
            name = getattr(block, "name", None) or "python"
            lang = getattr(block, "lang", None) or "python"
            code = getattr(block, "code", None) or ""
            self._tool_seq += 1
            self._active_tool_id = f"exec-{self.session_id or 's'}-{self._tool_seq}"
            self._emit(
                start_tool_call(
                    self._active_tool_id,
                    f"执行代码: {name}",
                    kind="execute",
                    status="in_progress",
                    raw_input={"lang": lang, "code": _truncate(code, 20000)},
                )
            )

        def on_exec_completed(self, event: Any) -> None:
            result = getattr(event, "result", None)
            status, output = _result_to_tool_output(result)
            tid = self._active_tool_id or f"exec-{self.session_id or 's'}-{self._tool_seq}"
            self._emit(
                update_tool_call(
                    tid,
                    status=status,
                    content=[tool_content(text_block(output))],
                    raw_output=output,
                )
            )
            self._active_tool_id = None
            self._persist()

        def on_tool_call_started(self, event: Any) -> None:
            tool_call = getattr(event, "tool_call", None)
            tool_name = getattr(tool_call, "tool_name", None) or getattr(tool_call, "name", None) or "mcp_tool"
            args = getattr(tool_call, "arguments", None)
            if args is not None and hasattr(args, "model_dump"):
                try:
                    args = args.model_dump()
                except Exception:
                    args = str(args)
            self._tool_seq += 1
            self._active_tool_id = f"mcp-{self.session_id or 's'}-{self._tool_seq}"
            self._emit(
                start_tool_call(
                    self._active_tool_id,
                    f"MCP 工具: {tool_name}",
                    kind="other",
                    status="in_progress",
                    raw_input=args if isinstance(args, (dict, list, str, int, float, bool)) or args is None else str(args),
                )
            )

        def on_tool_call_completed(self, event: Any) -> None:
            result = getattr(event, "result", None)
            tid = self._active_tool_id or f"mcp-{self.session_id or 's'}-{self._tool_seq}"
            value = getattr(result, "result", None)
            if value is None and result is not None:
                value = result
            text = _truncate(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str) if value is not None else "")
            self._emit(
                update_tool_call(
                    tid,
                    status="completed",
                    content=[tool_content(text_block(text or "(no output)"))],
                    raw_output=text,
                )
            )
            self._active_tool_id = None
            self._persist()

        def on_exception(self, event: Any) -> None:
            msg = getattr(event, "msg", None) or "aipy exception"
            exc = getattr(event, "exception", None)
            detail = f"{msg}: {exc}" if exc is not None else str(msg)
            self._emit(update_agent_message_text(f"\n\n⚠️ aipy 内部错误: {detail}\n"))

        def on_show_image(self, event: Any) -> None:
            # aipy's show_image is patched in ACP mode to only emit this event
            # (no ANSI art to stdout); surface the target as a text update.
            target = getattr(event, "path", None) or getattr(event, "url", None)
            if target:
                self._emit(update_agent_message_text(f"\n\n🖼 图片: {target}\n"))

    return AipyACPDisplay


# --------------------------------------------------------------------------
# Global registries used by the display plugin (task event bus runs in
# worker threads and has no direct reference to the bridge instance).
# --------------------------------------------------------------------------
_SESSIONS: dict[str, SessionState] = {}
_LOOP: Optional[asyncio.AbstractEventLoop] = None


def _get_loop() -> Optional[asyncio.AbstractEventLoop]:
    return _LOOP


def _load_strict() -> bool:
    """Spec-strict session/load: raise resource_not_found for unknown sessions."""
    return os.environ.get("AIPY_ACP_LOAD_STRICT", "").strip().lower() in ("1", "true", "yes", "on")


def _persist_task(task: Any, target: Optional[Path] = None) -> bool:
    """Atomically write ``task.json`` for an aipy Task.

    aipy only calls ``Task._auto_save()`` after ``Task.run()`` returns, so a
    bridge process that is killed mid-turn (LLM stalled, client restart,
    crash) leaves the session directory without any state, and a following
    ``session/load`` fails with "session not found".  Writing the same
    payload incrementally + atomically makes the session reloadable.
    """
    data = getattr(task, "data", None)
    cwd = getattr(task, "cwd", None)
    if data is None or cwd is None or not hasattr(data, "model_dump_json"):
        return False
    cwd_path = Path(cwd)
    try:
        cwd_path.mkdir(parents=True, exist_ok=True)
        path = Path(target) if target else cwd_path / "task.json"
        payload = data.model_dump_json(indent=2, exclude_none=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        with open(tmp, "w", encoding="utf-8", newline="") as fh:
            fh.write(payload)
        os.replace(tmp, path)
        return True
    except Exception as exc:  # never let persistence break an ACP turn
        logger.warning("task.json save failed: {}: {}", type(exc).__name__, exc)
        return False


# --------------------------------------------------------------------------
# Turn cancellation / child-process control
# --------------------------------------------------------------------------
class TurnCancelled(BaseException):
    """Raised inside a prompt worker thread to abort a running ``Task.run()``.

    It derives from BaseException so aipy's per-block ``except Exception``
    handlers do not swallow it; ``prompt()`` catches it explicitly.
    """


def _raise_in_thread(thread_id: int, exc_type: type) -> bool:
    """Schedule ``exc_type`` to be raised in the thread with ``thread_id``."""
    try:
        import ctypes

        res = ctypes.pythonapi.PyThreadState_SetAsyncExc(
            ctypes.c_ulong(int(thread_id)), ctypes.py_object(exc_type)
        )
        if res > 1:  # should not happen: undo to avoid corrupting other threads
            ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(int(thread_id)), None)
            return False
        return res == 1
    except Exception:
        logger.exception("failed to inject {} into thread {}", exc_type, thread_id)
        return False


_LIVE_POPEN: "weakref.WeakSet[Any]" = weakref.WeakSet()


def _kill_live_children() -> int:
    """Terminate process trees of children still running (best effort)."""
    killed = 0
    for proc in list(_LIVE_POPEN):
        try:
            if proc.poll() is None:
                proc.kill()
                killed += 1
        except Exception:
            pass
    return killed


def _install_windows_tree_kill() -> bool:
    """On Windows patch ``subprocess.Popen`` so ``kill()`` kills the whole tree.

    ``subprocess.run(..., timeout=...)`` calls ``Popen.kill()`` and then waits
    (without a timeout) for the stdout/stderr pipes to close.  If the child is
    a launcher (scoop shim, ``cmd.exe``, a wrapper script) that spawned the
    real program, killing only the launcher leaves the grandchild holding the
    pipe handles and ``communicate()`` blocks forever — the timeout silently
    never returns.  Putting every child into its own Job Object and
    terminating the job kills all descendants.

    Returns True when the patch is (already) installed.
    """
    if os.name != "nt":
        return False
    if getattr(subprocess.Popen, "_aipy_tree_kill", False):
        return True
    try:
        import ctypes
        from ctypes import wintypes
    except Exception:
        return False

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            (name, ctypes.c_uint64)
            for name in (
                "ReadOperationCount",
                "WriteOperationCount",
                "OtherOperationCount",
                "ReadTransferCount",
                "WriteTransferCount",
                "OtherTransferCount",
            )
        ]

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
        k32.SetInformationJobObject.restype = wintypes.BOOL
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.AssignProcessToJobObject.restype = wintypes.BOOL
        k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k32.TerminateJobObject.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL
    except Exception:
        return False

    _KILL_ON_CLOSE = 0x2000
    _EXTENDED_LIMIT_INFO = 9

    def _new_job(proc_handle: int) -> int:
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return 0
        try:
            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = _KILL_ON_CLOSE
            ok = k32.SetInformationJobObject(
                job, _EXTENDED_LIMIT_INFO, ctypes.byref(info), ctypes.sizeof(info)
            )
            if not ok:
                k32.CloseHandle(job)
                return 0
            if not k32.AssignProcessToJobObject(job, proc_handle):
                # e.g. already inside a non-nestable job: fall back to plain kill
                k32.CloseHandle(job)
                return 0
        except Exception:
            k32.CloseHandle(job)
            return 0
        return job

    class _TreeKillPopen(subprocess.Popen):
        _aipy_job = 0

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            handle = getattr(self, "_handle", None)
            job = _new_job(int(handle)) if handle else 0
            self._aipy_job = job
            if job:
                weakref.finalize(self, k32.CloseHandle, job)
            _LIVE_POPEN.add(self)

        def _terminate_tree(self) -> None:
            job = getattr(self, "_aipy_job", 0)
            if job:
                self._aipy_job = 0
                try:
                    k32.TerminateJobObject(job, 1)
                except Exception:
                    pass

        def kill(self) -> None:
            self._terminate_tree()
            try:
                super().kill()
            except OSError:
                pass

        def terminate(self) -> None:
            self._terminate_tree()
            try:
                super().terminate()
            except OSError:
                pass

    _TreeKillPopen._aipy_tree_kill = True  # type: ignore[attr-defined]
    subprocess.Popen = _TreeKillPopen  # type: ignore[misc, assignment]
    return True


def _patch_aipy_runtime_for_acp() -> bool:
    """Stop aipy's ``show_image`` from drawing ANSI art in ACP mode.

    ``CliPythonRuntime.show_image`` is decorated with ``@restore_output`` (which
    runs with ``sys.stdout`` restored to the real stdout) and calls
    ``term_image.Image.draw()`` — a 24-bit colour block rendering that ends up
    in the ACP JSON-RPC stream and breaks the client parser.  Replace it with a
    pure event emit; the display plugin turns the event into a text update.
    """
    try:
        from aipyapp.aipy import runtime as runtime_mod
    except Exception:
        logger.exception("cannot import aipy runtime to patch show_image")
        return False
    cls = getattr(runtime_mod, "CliPythonRuntime", None)
    if cls is None:
        return False
    if getattr(cls.show_image, "_aipy_acp_patched", False):
        return True

    def show_image(self: Any, path: str = None, url: str = None) -> None:  # type: ignore[no-untyped-def]
        try:
            self.task.emit("show_image", path=path, url=url)
        except Exception:
            logger.exception("show_image event emit failed")

    show_image._aipy_acp_patched = True  # type: ignore[attr-defined]
    cls.show_image = show_image  # type: ignore[assignment]
    return True


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------
class AipyBackend:
    """Real backend driving aipyapp TaskManager/Task in-process."""

    def __init__(self, config_dir: Optional[str] = None) -> None:
        from aipyapp.aipy import TaskManager
        from aipyapp.display import DisplayManager
        from rich.console import Console

        settings = self._build_settings(config_dir)

        # NOTE: aipy's DisplayManager.create_display_plugin has an UnboundLocalError
        # when quiet=True and record=False (``file`` never assigned), so keep the
        # defaults (record=True, quiet=False); our plugin ignores the console anyway.
        display_cfg = {"style": "classic"}
        self.display_manager = DisplayManager(
            display_cfg, console=Console(file=sys.stderr, quiet=True)
        )
        self.tm = TaskManager(settings, display_manager=self.display_manager)
        self.display_manager.register_plugin(_aipy_display_plugin_class())
        self.display_manager.set_style("acp_bridge")
        self._create_lock = threading.Lock()
        _patch_aipy_runtime_for_acp()

    @staticmethod
    def _build_settings(config_dir: Optional[str] = None) -> Any:
        from aipyapp.aipy import CONFIG_DIR, ConfigManager
        from aipyapp.i18n import get_lang, set_lang

        cfg = Path(config_dir).expanduser() if config_dir else CONFIG_DIR
        conf = ConfigManager(cfg)
        settings = conf.get_config()
        lang = settings.get("lang")
        if lang:
            set_lang(lang)
            settings.lang = lang
        else:
            settings.lang = get_lang()
        settings.gui = False
        settings.debug = False
        settings.config_dir = cfg
        if conf.check_config(gui=True) == "TrustToken":
            from aipyapp.config import LLMConfig

            llm_config = LLMConfig(settings.config_dir / "config")
            if llm_config.need_config():
                raise RuntimeError(
                    "aipy 未配置可用的 LLM：请先在 ~/.aipyapp/config/llm.json 或 aipyapp.toml 中配置"
                )
            settings["llm"] = llm_config.config
        settings["config_manager"] = conf
        return settings

    # -- session lifecycle -------------------------------------------------
    @staticmethod
    def _resolve_base(cwd: Optional[str]) -> Path:
        base = Path(cwd).expanduser() if cwd else Path.cwd()
        if not base.is_absolute():
            base = (Path.cwd() / base).resolve()
        return base

    def create_task(self, cwd: Optional[str], session_id: Optional[str] = None) -> Any:
        base = self._resolve_base(cwd)
        with self._create_lock:
            prev = self.tm.cwd
            try:
                self.tm.cwd = base / "work"
                if session_id:
                    # Rebuild a Task for an existing session id (used when the
                    # persisted state is missing): task.cwd becomes
                    # <cwd>/work/<session_id>, reusing any leftover work files.
                    from aipyapp.aipy.task import Task, TaskData

                    task = Task(self.tm, TaskData(id=session_id))
                    self.tm.tasks.append(task)
                else:
                    task = self.tm.new_task()
            finally:
                self.tm.cwd = prev
        task.display.session_id = task.task_id
        # Persist immediately so the session is loadable even if this process
        # dies before the first turn completes.
        _persist_task(task)
        return task

    def find_task_file(self, cwd: Optional[str], session_id: str) -> Optional[Path]:
        work = self._resolve_base(cwd) / "work"
        direct = work / session_id / "task.json"
        if direct.is_file():
            return direct
        if work.is_dir():
            for child in work.iterdir():
                candidate = child / "task.json"
                if candidate.is_file():
                    try:
                        data = json.loads(candidate.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    if data.get("id") == session_id:
                        return candidate
        return None

    def load_task(self, cwd: Optional[str], session_id: str) -> Optional[Any]:
        path = self.find_task_file(cwd, session_id)
        if path is None:
            return None
        base = self._resolve_base(cwd)
        with self._create_lock:
            prev = self.tm.cwd
            try:
                self.tm.cwd = base / "work"
                task = self.tm.load_task(path)
            finally:
                self.tm.cwd = prev
        if task.display is not None:
            task.display.session_id = task.task_id
        return task

    @staticmethod
    def history_messages(task: Any) -> list[tuple[str, str]]:
        """Extract (role, text) pairs from a task's stored context for session/load replay."""
        out: list[tuple[str, str]] = []
        try:
            messages = task.context_manager.messages
        except Exception:
            return out
        for message in messages:
            try:
                role_raw = getattr(message, "role", None)
                role = str(getattr(role_raw, "value", role_raw) or "").lower()
                content = getattr(message, "content", None)
            except Exception:
                continue
            if content is None:
                continue
            text = content if isinstance(content, str) else str(content)
            if not text.strip():
                continue
            if "user" in role:
                out.append(("user", text))
            elif "assistant" in role:
                out.append(("assistant", text))
        return out

    async def run_prompt(self, state: SessionState, text: str) -> None:
        task = state.task

        def _work() -> Any:
            state.worker_thread_id = threading.get_ident()
            prev_cwd = os.getcwd()
            try:
                return task.run(text)
            finally:
                state.worker_thread_id = None
                try:
                    os.chdir(prev_cwd)
                except OSError:
                    pass

        try:
            await asyncio.to_thread(_work)
        finally:
            # Persist whatever progress exists even if the turn raised/was cancelled.
            _persist_task(task)


class StubTask:
    """Deterministic fake task used by end-to-end protocol tests (AIPY_ACP_STUB=1)."""

    def __init__(self, session_id: str, base_dir: Path) -> None:
        self.task_id = session_id
        self.base_dir = base_dir
        self.cwd = base_dir / "work" / session_id
        self.history: list[tuple[str, str]] = []
        self._stop = threading.Event()
        self.display = type("StubDisplay", (), {"session_id": session_id})()
        self._push: Optional[Callable[[Any], None]] = None

    def bind(self, push: Callable[[Any], None]) -> None:
        self._push = push

    def stop(self) -> None:
        self._stop.set()

    def reset(self) -> None:
        self._stop.clear()

    def _save(self) -> None:
        d = self.base_dir / "work" / "stub_sessions"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{self.task_id}.json").write_text(
            json.dumps({"id": self.task_id, "history": self.history}, ensure_ascii=False), encoding="utf-8"
        )

    def run(self, text: str) -> None:
        assert self._push is not None
        self.history.append(("user", text))
        turn = sum(1 for role, _ in self.history if role == "user")
        reply = f"[stub] turn {turn} | you said: {text}"
        for chunk in [reply[i : i + 3] for i in range(0, len(reply), 3)]:
            if self._stop.is_set():
                self._push(update_agent_message_text("\n[stub cancelled]"))
                return
            self._push(update_agent_message_text(chunk))
            time.sleep(0.02)
        tid = f"stub-tool-{self.task_id[:8]}-{turn}"
        self._push(start_tool_call(tid, "模拟代码执行", kind="execute", status="in_progress", raw_input={"code": "print(1)"}))
        time.sleep(0.02)
        self._push(update_tool_call(tid, status="completed", content=[tool_content(text_block("1"))], raw_output="1"))
        self._push(update_agent_message_text(f"\n[stub] context turns={turn}"))
        self.history.append(("assistant", reply))
        self._save()


class StubBackend:
    """Fake backend for tests: no aipyapp import needed, deterministic streaming."""

    def create_task(self, cwd: Optional[str], session_id: Optional[str] = None) -> Any:
        base = Path(cwd or os.getcwd())
        sid = session_id or uuid.uuid4().hex
        task = StubTask(sid, base)
        return task

    def load_task(self, cwd: Optional[str], session_id: str) -> Optional[Any]:
        base = Path(cwd or os.getcwd())
        f = base / "work" / "stub_sessions" / f"{session_id}.json"
        if not f.is_file():
            return None
        data = json.loads(f.read_text(encoding="utf-8"))
        task = StubTask(session_id, base)
        task.history = [tuple(x) for x in data.get("history", [])]  # type: ignore[misc]
        return task

    @staticmethod
    def history_messages(task: Any) -> list[tuple[str, str]]:
        return list(getattr(task, "history", []))

    async def run_prompt(self, state: SessionState, text: str) -> None:
        task = state.task

        def _push(update: Any) -> None:
            loop = getattr(state, "_loop", None) or _LOOP
            if loop is not None:
                loop.call_soon_threadsafe(state.queue.put_nowait, update)

        task.bind(_push)  # type: ignore[attr-defined]
        await asyncio.to_thread(task.run, text)


# --------------------------------------------------------------------------
# ACP agent
# --------------------------------------------------------------------------
class AipyACPAgent:
    def __init__(self, backend: Any, config_dir: Optional[str] = None) -> None:
        self.backend = backend
        self.config_dir = config_dir
        self.sessions: dict[str, SessionState] = {}
        self._conn: Any = None
        self._run_lock = asyncio.Lock()
        self._init_error: Optional[str] = None
        try:
            if backend == "aipy":
                self.backend = AipyBackend(config_dir)
            elif backend == "stub":
                self.backend = StubBackend()
            else:
                self.backend = backend
        except BaseException as exc:  # SystemExit from aipy config errors included
            self._init_error = f"{type(exc).__name__}: {exc}"
            logger.exception("backend init failed")
            self.backend = None

    def on_connect(self, conn: Any) -> None:
        self._conn = conn

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _require_backend(backend: Any) -> Any:
        if backend is None:
            raise RequestError.internal_error({"reason": "aipy backend is not initialized"})
        return backend

    def _check_ready(self) -> None:
        if self.backend is None:
            raise RequestError.internal_error(
                {"reason": f"aipy backend init failed: {self._init_error}"}
            )

    @staticmethod
    def extract_prompt_text(prompt: Any) -> str:
        parts: list[str] = []
        for block in prompt or []:
            btype = getattr(block, "type", None)
            if btype is None and isinstance(block, dict):
                btype = block.get("type")
            if btype == "text":
                text = getattr(block, "text", None)
                if text is None and isinstance(block, dict):
                    text = block.get("text")
                if text:
                    parts.append(str(text))
            elif btype == "resource_link":
                name = getattr(block, "name", None) or ""
                uri = getattr(block, "uri", None) or ""
                parts.append(f"[{name}]({uri})")
            else:
                logger.warning("unsupported prompt block type ignored: {}", btype)
        return "\n".join(parts).strip()

    def _register(self, task: Any, cwd: str, session_id: Optional[str] = None) -> SessionState:
        sid = session_id or task.task_id
        state = SessionState(session_id=sid, task=task, queue=asyncio.Queue(), cwd=cwd)
        setattr(state, "_loop", _LOOP or asyncio.get_running_loop())
        _SESSIONS[sid] = state
        self.sessions[sid] = state
        display = getattr(task, "display", None)
        if display is not None:
            try:
                display.session_id = sid
            except Exception:
                pass
        state.pump = asyncio.create_task(self._pump(state))
        return state

    async def _pump(self, state: SessionState) -> None:
        while True:
            update = await state.queue.get()
            try:
                if self._conn is not None:
                    await self._conn.session_update(state.session_id, update)
            except asyncio.CancelledError:
                state.queue.task_done()
                raise
            except Exception:
                logger.exception("failed to send session/update for {}", state.session_id)
            finally:
                try:
                    state.queue.task_done()
                except ValueError:
                    pass

    async def _teardown(self) -> None:
        for state in list(self.sessions.values()):
            if state.pump is not None and not state.pump.done():
                state.pump.cancel()

    # -- ACP methods -------------------------------------------------------
    async def initialize(
        self,
        protocol_version: int,
        client_capabilities: Any = None,
        client_info: Any = None,
    ) -> InitializeResponse:
        logger.info(
            "initialize: client protocol={} info={} caps={}",
            protocol_version,
            getattr(client_info, "name", None) if client_info is not None else None,
            client_capabilities,
        )
        caps = AgentCapabilities(
            load_session=True,
            prompt_capabilities=PromptCapabilities(audio=False, embedded_context=False, image=False),
            mcp_capabilities=McpCapabilities(http=False, sse=False),
            session_capabilities=SessionCapabilities(),
        )
        return InitializeResponse(
            protocol_version=PROTOCOL_VERSION,
            agent_info=Implementation(name=AGENT_NAME, version=AGENT_VERSION),
            agent_capabilities=caps,
            auth_methods=[],
        )

    async def authenticate(self, method_id: str, **kwargs: Any) -> AuthenticateResponse:
        return AuthenticateResponse()

    async def new_session(self, cwd: str, mcp_servers: Any = None, **_kwargs: Any) -> NewSessionResponse:
        self._check_ready()
        if mcp_servers:
            raise RequestError.invalid_params(
                {"reason": "aipy-acp-bridge does not accept per-session MCP servers; configure MCP in aipy instead"}
            )
        task = self.backend.create_task(cwd)
        state = self._register(task, cwd)
        logger.info("new_session -> {} (cwd={})", state.session_id, cwd)
        return NewSessionResponse(session_id=state.session_id)

    async def load_session(self, cwd: str, session_id: str, mcp_servers: Any = None, **_kwargs: Any) -> LoadSessionResponse:
        self._check_ready()
        if mcp_servers:
            raise RequestError.invalid_params({"reason": "per-session MCP servers are not supported"})
        if session_id in self.sessions:
            return LoadSessionResponse()
        task = self.backend.load_task(cwd, session_id)
        if task is None:
            if _load_strict():
                logger.warning("load_session: session {} not found under {} (strict mode)", session_id, cwd)
                raise RequestError.resource_not_found(f"session not found: {session_id}")
            # ACP session/load has no "start fresh" signal, so failing hard would
            # leave the client conversation permanently unusable (e.g. the agent
            # process was restarted mid-turn and task.json was never written).
            # Recreate an empty task bound to the same session id instead.
            logger.warning(
                "load_session: session {} has no persisted task.json under {}; "
                "recreating an empty task under the same session id (previous context is unrecoverable)",
                session_id,
                cwd,
            )
            task = self.backend.create_task(cwd, session_id=session_id)
            state = self._register(task, cwd, session_id=session_id)
            note = (
                "⚠️ 未找到该会话上次保存的状态（通常是上一轮执行被中断或客户端重启了 Agent 进程，"
                "aipy 只在整轮结束后才写 task.json）。已按原会话 ID 新建 aipy 任务并沿用原工作目录，"
                "目录中的文件仍保留，但之前的对话上下文无法恢复，请重新说明需求。"
            )
            if self._conn is not None:
                try:
                    await self._conn.session_update(state.session_id, update_agent_message_text(note))
                except Exception:
                    logger.exception("recovery notice failed")
            return LoadSessionResponse()
        state = self._register(task, cwd, session_id=session_id)
        # Replay stored history as session/update notifications (ACP session/load semantics).
        for role, text in self.backend.history_messages(task):
            update = update_user_message_text(text) if role == "user" else update_agent_message_text(text)
            if self._conn is not None:
                try:
                    await self._conn.session_update(state.session_id, update)
                except Exception:
                    logger.exception("history replay failed")
        logger.info("load_session -> {} (replayed {} messages)", session_id, len(self.backend.history_messages(task)))
        return LoadSessionResponse()

    async def prompt(self, prompt: Any, session_id: str, message_id: Optional[str] = None) -> PromptResponse:
        self._check_ready()
        state = self.sessions.get(session_id)
        if state is None:
            raise RequestError.invalid_params({"reason": f"unknown session: {session_id}"})
        text = self.extract_prompt_text(prompt)
        async with self._run_lock:
            # Exclusive turn: only one aipy Task.run at a time (Task.run does os.chdir).
            state.cancel_requested = False
            try:
                state.task.reset()
            except Exception:
                pass
            try:
                await self.backend.run_prompt(state, text)
            except TurnCancelled:
                state.cancel_requested = True
                logger.info("prompt: turn interrupted by cancel for session {}", session_id)
                state.queue.put_nowait(update_agent_message_text("\n\n⏹ 已取消当前回合。\n"))
            except asyncio.CancelledError:
                state.cancel_requested = True
                raise
            except Exception as exc:
                logger.exception("prompt failed for session {}", session_id)
                state.queue.put_nowait(update_agent_message_text(f"\n\n⚠️ aipy 执行失败: {type(exc).__name__}: {exc}\n"))
            await state.queue.join()
            stop_reason = "cancelled" if state.cancel_requested else "end_turn"
        return PromptResponse(stop_reason=stop_reason)

    async def cancel(self, session_id: str) -> None:
        state = self.sessions.get(session_id)
        if state is None:
            logger.warning("cancel for unknown session {}", session_id)
            return
        state.cancel_requested = True
        try:
            state.task.stop()
        except Exception:
            logger.exception("task.stop() failed")
        self._abort_running_turn(state)

    @staticmethod
    def _abort_running_turn(state: SessionState) -> None:
        """Force-interrupt the running turn.

        aipy's ``Task.stop()`` only sets a flag exposed as ``utils.should_stop()``
        and never checks it between rounds, so a code block / LLM call that is
        already running keeps blocking until the client kills the whole process.

        1. Terminate live child processes (git, pip, browsers, ...) so a blocked
           ``subprocess`` wait/communicate returns instead of blocking forever.
        2. Inject ``TurnCancelled`` into the worker thread running ``Task.run`` so
           Python-level blocking (LLM read loops, sleeps in loops) unwinds.
        3. If the thread is stuck in a C call it cannot be interrupted at all;
           the client can still fall back to killing the agent process.
        """
        killed = _kill_live_children()
        worker = state.worker_thread_id
        injected = _raise_in_thread(worker, TurnCancelled) if worker else False
        logger.info(
            "cancel: session {} -> killed_children={} injected={} worker_thread={}",
            state.session_id,
            killed,
            injected,
            worker,
        )


# --------------------------------------------------------------------------
# Entrypoint
# --------------------------------------------------------------------------
async def _amain(args: argparse.Namespace) -> None:
    global _LOOP
    _LOOP = asyncio.get_running_loop()

    log_file = Path(args.log_file).expanduser() if args.log_file else None
    if args.config_dir:
        default_log = Path(args.config_dir).expanduser() / "log" / "acp_bridge.log"
    else:
        default_log = Path.home() / ".aipyapp" / "log" / "acp_bridge.log"
    setup_logging(log_file or default_log)

    # Make subprocess timeouts / cancels terminate the whole process tree (Windows).
    tree_kill = _install_windows_tree_kill()
    logger.info("process-tree kill installed: {}", tree_kill)

    stub_mode = args.stub or os.environ.get("AIPY_ACP_STUB") == "1"
    backend: Any = "stub" if stub_mode else "aipy"
    agent = AipyACPAgent(backend=backend, config_dir=args.config_dir)
    logger.info("aipyacp bridge starting (stub={}, protocol=v{})", stub_mode, PROTOCOL_VERSION)

    reader, writer = await make_stdio_streams()
    try:
        await run_agent(agent, input_stream=writer, output_stream=reader)
    finally:
        await agent._teardown()


# --------------------------------------------------------------------------
# `aipy acp` CLI adapter (generated by patch_aipy_acp.py -- do not edit here,
# edit acp_bridge.py and re-run the patch script instead)
# --------------------------------------------------------------------------
def main(settings) -> None:
    """Entry point called by ``aipyapp.__main__`` for the ``acp`` subcommand."""
    import argparse as _argparse

    getter = getattr(settings, "get", None)
    config_dir = getter("config_dir") if getter else None
    log_file = getter("acp_log_file") if getter else None
    args = _argparse.Namespace(
        config_dir=str(config_dir) if config_dir else None,
        log_file=str(log_file) if log_file else None,
        stub=os.environ.get("AIPY_ACP_STUB") == "1",
    )
    try:
        asyncio.run(_amain(args))
    except KeyboardInterrupt:
        pass
