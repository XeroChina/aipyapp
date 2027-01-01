#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import os
import tempfile
import threading
import time
import traceback
import uuid
from pathlib import Path

from loguru import logger

from .python import PythonRuntime, PythonExecutor
from .html import HtmlExecutor
from .prun import BashExecutor, PowerShellExecutor, AppleScriptExecutor, NodeExecutor, MarkdownExecutor
from .types import ExecResult, ProcessResult


EXECUTORS = {executor.name: executor for executor in [
    PythonExecutor,
    HtmlExecutor,
    BashExecutor,
    PowerShellExecutor,
    AppleScriptExecutor,
    NodeExecutor,
    MarkdownExecutor,
]}


class TerminalOutput:
    """Thread-safe, immediately flushed terminal output file."""

    def __init__(self, task_id: str):
        safe_task_id = "".join(c for c in task_id if c.isalnum() or c in "-_")[:32]
        fd, path = tempfile.mkstemp(
            prefix=f"aipy-exec-{safe_task_id or 'task'}-",
            suffix=".log",
            text=True,
        )
        self.path = Path(path)
        self._file = os.fdopen(fd, "w", encoding="utf-8", errors="replace")
        self._lock = threading.Lock()
        self._closed = False

    def write(self, data) -> int:
        text = str(data)
        with self._lock:
            if self._closed:
                return 0
            written = self._file.write(text)
            self._file.flush()
            return written

    def flush(self) -> None:
        with self._lock:
            if not self._closed:
                self._file.flush()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._file.flush()
            self._file.close()
            self._closed = True

    def excerpt(self, edge_lines: int = 40) -> str | None:
        with self._lock:
            if not self._closed:
                self._file.flush()
            try:
                lines = self.path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                return None

        if not lines:
            return None
        if len(lines) <= edge_lines * 2:
            return "\n".join(lines)

        omitted = len(lines) - edge_lines * 2
        return "\n".join([
            *lines[:edge_lines],
            f"... [{omitted} lines omitted] ...",
            *lines[-edge_lines:],
        ])


class ManagedBlockExecution:
    """One cancellable block execution running in a daemon thread."""

    def __init__(self, task_id: str, executor, block):
        self.job_id = f"exec_{uuid.uuid4().hex[:12]}"
        self.executor = executor
        self.block = block
        self.output = TerminalOutput(task_id)
        self.cancel_event = threading.Event()
        self.state = "idle"
        self.result: ExecResult | None = None
        self.started_at: float | None = None
        self.ended_at: float | None = None
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._done = False
        self._thread = threading.Thread(
            target=self._run,
            name=self.job_id,
            daemon=True,
        )

    def start(self) -> None:
        with self._lock:
            self.state = "running"
            self.started_at = time.monotonic()
        self._thread.start()

    def _run(self) -> None:
        try:
            result = self.executor(
                self.block,
                terminal_stream=self.output,
                cancel_event=self.cancel_event,
            )
            if not isinstance(result, ExecResult):
                result = ExecResult(errstr=f"Invalid executor result: {type(result)!r}")
        except BaseException as e:
            result = ExecResult(errstr=str(e), traceback=traceback.format_exc())

        with self._lock:
            self.result = result
            if self.cancel_event.is_set():
                self.state = "terminated"
            elif result.has_error():
                self.state = "failed"
            else:
                self.state = "completed"
            self.ended_at = time.monotonic()
            result.state = self.state
            result.job_id = self.job_id
            result.output_path = str(self.output.path)
        self.output.close()
        with self._cond:
            self._done = True
            self._cond.notify_all()

    def wait(self, timeout: float | None = None, *, interrupt_inbox=None) -> bool:
        if interrupt_inbox is None:
            self._thread.join(timeout=timeout)
            return not self._thread.is_alive()

        def _wake():
            with self._cond:
                self._cond.notify_all()

        subscribe = getattr(interrupt_inbox, "subscribe", None)
        has_pending = getattr(interrupt_inbox, "has_pending", None)
        unsub = subscribe(_wake) if callable(subscribe) else None
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        try:
            with self._cond:
                while not self._done:
                    if callable(has_pending) and has_pending():
                        break
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        break
                    self._cond.wait(timeout=remaining)
        finally:
            if callable(unsub):
                unsub()
        if self._done:
            self._thread.join(timeout=0.05)
            return not self._thread.is_alive()
        return False

    def cancel(self) -> None:
        self.cancel_event.set()
        with self._lock:
            if self.state == "running":
                self.state = "termination_requested"

    def is_active(self) -> bool:
        return self._thread.is_alive()

    def duration_ms(self) -> int:
        with self._lock:
            if self.started_at is None:
                return 0
            end = self.ended_at or time.monotonic()
            return int((end - self.started_at) * 1000)

    def snapshot(self) -> dict:
        with self._lock:
            state = self.state
            result = self.result

        return {
            "job_id": self.job_id,
            "state": state,
            "exit_code": result.returncode if isinstance(result, ProcessResult) else None,
            "terminal_output": self.output.excerpt(),
            "output_path": str(self.output.path),
            "duration_ms": self.duration_ms(),
            "timed_out": False,
            "process_error": result.errstr if result and result.has_error() else None,
        }

    def running_result(self) -> ExecResult:
        data = self.snapshot()
        return ExecResult(
            state=data["state"],
            job_id=self.job_id,
            terminal_output=data["terminal_output"],
            output_path=data["output_path"],
        )


class BlockExecutor:
    supports_interrupt = True

    def __init__(self, task_id: str, wait_timeout: float = 30, session_env: dict | None = None):
        self.task_id = task_id
        self.wait_timeout = wait_timeout
        # 该任务的 safe-delete / sandbox 会话参数；与 Task.session_env 是同一个 dict，由 ACP 层原地更新。
        self.session_env = session_env if session_env is not None else {}
        self.executors = {}
        self.runtimes = {}
        self.log = logger.bind(src="block_executor", task_id=task_id)
        self._jobs: dict[str, ManagedBlockExecution] = {}
        self._jobs_lock = threading.Lock()
        self._active_job_id: str | None = None

    def _set_runtime(self, lang, runtime):
        if lang not in self.runtimes:
            if lang not in EXECUTORS:
                self.log.warning(f"No executor found for {lang}")
            self.runtimes[lang] = runtime
            self.log.info(f"Registered runtime for {lang}: {runtime}")
        else:
            self.log.warning(f"Runtime for {lang} already registered: {self.runtimes[lang]}")

    def set_python_runtime(self, runtime):
        assert isinstance(runtime, PythonRuntime), "Expected a PythonRuntime instance"
        self._set_runtime("python", runtime)

    def get_executor(self, block):
        lang = block.get_lang()
        if lang in self.executors:
            return self.executors[lang]

        if lang not in EXECUTORS:
            self.log.warning(f"No executor found for {lang}")
            return None

        runtime = self.runtimes.get(lang)
        executor = EXECUTORS[lang](runtime)
        executor.session_env = self.session_env
        self.executors[lang] = executor
        self.log.info(f"Registered executor for {lang}: {executor}")
        return executor

    def __call__(self, block, *, interrupt_inbox=None) -> ExecResult:
        self.log.info(f"Exec: {block}")
        executor = self.get_executor(block)
        if executor is None:
            return ExecResult(errstr=f"Exec: Ignore unsupported block: {block}")

        with self._jobs_lock:
            active = self._jobs.get(self._active_job_id) if self._active_job_id else None
            if active and active.is_active():
                data = active.snapshot()
                return ExecResult(
                    state="busy",
                    job_id=active.job_id,
                    terminal_output=data["terminal_output"],
                    output_path=data["output_path"],
                    errstr="Another Exec block is still running",
                )

            execution = ManagedBlockExecution(self.task_id, executor, block)
            self._jobs[execution.job_id] = execution
            self._active_job_id = execution.job_id

        execution.start()
        if not execution.wait(self.wait_timeout, interrupt_inbox=interrupt_inbox):
            return execution.running_result()

        result = execution.result or ExecResult(
            state="failed",
            job_id=execution.job_id,
            output_path=str(execution.output.path),
            errstr="Execution finished without a result",
        )
        # Every started execution keeps its job ID and output path, including
        # executions that complete within the initial wait window. This keeps
        # the result shape stable and allows one final Job poll.
        return result

    def has_job(self, job_id: str) -> bool:
        with self._jobs_lock:
            return job_id in self._jobs

    def poll_job(self, job_id: str, timeout: float | None = None, *, interrupt_inbox=None) -> dict | None:
        with self._jobs_lock:
            execution = self._jobs.get(job_id)
        if execution is None:
            return None
        if timeout:
            execution.wait(timeout, interrupt_inbox=interrupt_inbox)
        data = execution.snapshot()
        if not execution.is_active():
            with self._jobs_lock:
                self._jobs.pop(job_id, None)
                if self._active_job_id == job_id:
                    self._active_job_id = None
        return data

    def terminate_job(self, job_id: str, timeout: float = 1.0) -> dict | None:
        with self._jobs_lock:
            execution = self._jobs.get(job_id)
        if execution is None:
            return None
        execution.cancel()
        execution.wait(timeout)
        cleanup = getattr(execution.executor, "cleanup", None)
        if callable(cleanup):
            cleanup()
        with execution._lock:
            if not execution.is_active():
                execution.state = "terminated"
                if execution.result is not None:
                    execution.result.state = "terminated"
        data = execution.snapshot()
        if not execution.is_active():
            with self._jobs_lock:
                self._jobs.pop(job_id, None)
                if self._active_job_id == job_id:
                    self._active_job_id = None
        return data

    def cleanup_all(self, wait_timeout: float = 3.0) -> None:
        with self._jobs_lock:
            executions = list(self._jobs.values())
        for execution in executions:
            if execution.is_active():
                execution.cancel()

        deadline = time.monotonic() + wait_timeout
        for execution in executions:
            if not execution.is_active():
                continue
            remaining = max(0.0, deadline - time.monotonic())
            execution.wait(remaining)
            if execution.is_active():
                self.log.warning(
                    f"Exec thread did not stop after cancellation: {execution.job_id}"
                )

        cleaned_executors = set()
        for execution in executions:
            executor_id = id(execution.executor)
            if executor_id in cleaned_executors:
                continue
            cleaned_executors.add(executor_id)
            cleanup = getattr(execution.executor, "cleanup", None)
            if callable(cleanup):
                cleanup()
