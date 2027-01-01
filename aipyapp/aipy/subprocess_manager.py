#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Lightweight subprocess manager for background tool jobs."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

from .python_env import python_subprocess_env

if TYPE_CHECKING:
    from .task import Task


class ProcessState(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    TERMINATED = "terminated"
    TIMED_OUT = "timed_out"


@dataclass
class ProcessSnapshot:
    job_id: str
    state: str
    exit_code: int | None
    stdout: str
    stderr: str
    stdout_truncated: bool
    stderr_truncated: bool
    duration_ms: int
    timed_out: bool
    cwd: str
    process_error: str | None = None

    @property
    def output_chars(self) -> int:
        return len(self.stdout) + len(self.stderr)

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "state": self.state,
            "exit_code": self.exit_code,
            "stdout": self.stdout or None,
            "stderr": self.stderr or None,
            "stdout_truncated": self.stdout_truncated,
            "stderr_truncated": self.stderr_truncated,
            "output_chars": self.output_chars,
            "duration_ms": self.duration_ms,
            "timed_out": self.timed_out,
            "cwd": self.cwd,
            "process_error": self.process_error,
        }


class ManagedProcess:
    MAX_OUTPUT_BYTES = 256 * 1024

    def __init__(self, argv: list[str], cwd: Path, kind: str, env: dict[str, str] | None = None):
        self.job_id = f"{kind}_{uuid.uuid4().hex[:12]}"
        self.argv = argv
        self.cwd = cwd
        self.kind = kind
        self.env = env  # None 表示继承进程环境
        self._process: subprocess.Popen | None = None
        self._state = ProcessState.IDLE
        self._start_time: float | None = None
        self._end_time: float | None = None
        self._exit_code: int | None = None
        self._stdout = bytearray()
        self._stderr = bytearray()
        self._stdout_truncated = False
        self._stderr_truncated = False
        self._timed_out = False
        self._error: str | None = None
        self._lock = threading.Lock()
        self._reader_threads: list[threading.Thread] = []

    @staticmethod
    def _popen_group_kwargs() -> dict:
        if os.name == "nt":
            return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
        return {"start_new_session": True}

    @property
    def state(self) -> ProcessState:
        return self._state

    def start(self) -> str:
        with self._lock:
            if self._state != ProcessState.IDLE:
                raise RuntimeError(f"Process already {self._state.value}")
            try:
                self._process = subprocess.Popen(
                    self.argv,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    cwd=str(self.cwd),
                    env={**python_subprocess_env(), **(self.env or {})},
                    text=False,
                    bufsize=0,
                    **self._popen_group_kwargs(),
                )
                self._start_time = time.time()
                self._state = ProcessState.RUNNING
                self._start_readers()
                return self.job_id
            except Exception as e:
                self._state = ProcessState.FAILED
                self._error = str(e)
                self._end_time = time.time()
                raise

    def wait(self, timeout: int | None = None, *, kill_on_timeout: bool = True, interrupt_inbox=None) -> ProcessSnapshot:
        process = self._get_process()
        if not kill_on_timeout and interrupt_inbox is not None:
            wake = threading.Event()
            subscribe = getattr(interrupt_inbox, "subscribe", None)
            has_pending = getattr(interrupt_inbox, "has_pending", None)
            unsub = subscribe(wake.set) if callable(subscribe) else None
            deadline = None if timeout is None else time.monotonic() + max(0.0, float(timeout))
            try:
                while process.poll() is None:
                    if callable(has_pending) and has_pending():
                        return self.poll()
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        return self.poll()
                    step = 0.05 if remaining is None else min(0.05, remaining)
                    wake.wait(step)
                    wake.clear()
                return self._finalize(process)
            finally:
                if callable(unsub):
                    unsub()
        try:
            process.wait(timeout=timeout)
            return self._finalize(process)
        except subprocess.TimeoutExpired:
            if not kill_on_timeout:
                return self.poll()
            try:
                self._kill_process_tree(process)
                process.wait(timeout=1.0)
            except Exception as e:
                with self._lock:
                    self._error = str(e)
            return self._finalize(process, state=ProcessState.TIMED_OUT, timed_out=True)

    def poll(self) -> ProcessSnapshot:
        process = self._get_process()
        if self._state == ProcessState.RUNNING and process.poll() is not None:
            return self._finalize(process)
        return self.snapshot()

    def terminate(self, timeout: float = 1.0) -> ProcessSnapshot:
        process = self._get_process()
        if process.poll() is None:
            try:
                self._terminate_process_tree(process)
                process.wait(timeout=timeout)
            except Exception:
                self._kill_process_tree(process)
                process.wait(timeout=0.5)
        return self._finalize(process, state=ProcessState.TERMINATED)

    def kill(self) -> ProcessSnapshot:
        process = self._get_process()
        if process.poll() is None:
            self._kill_process_tree(process)
            process.wait(timeout=0.5)
        return self._finalize(process, state=ProcessState.TERMINATED)

    def snapshot(self) -> ProcessSnapshot:
        with self._lock:
            return ProcessSnapshot(
                job_id=self.job_id,
                state=self._state.value,
                exit_code=self._exit_code,
                stdout=self._decode(bytes(self._stdout)),
                stderr=self._decode(bytes(self._stderr)),
                stdout_truncated=self._stdout_truncated,
                stderr_truncated=self._stderr_truncated,
                duration_ms=self._duration_ms(),
                timed_out=self._timed_out,
                cwd=str(self.cwd),
                process_error=self._error,
            )

    def _get_process(self) -> subprocess.Popen:
        with self._lock:
            if self._process is None:
                raise RuntimeError("Process not started")
            return self._process

    def _start_readers(self) -> None:
        if self._process is None:
            return
        for name, stream in (("stdout", self._process.stdout), ("stderr", self._process.stderr)):
            if stream is None:
                continue
            thread = threading.Thread(target=self._drain_stream, args=(name, stream), daemon=True)
            thread.start()
            self._reader_threads.append(thread)

    def _drain_stream(self, name: str, stream) -> None:
        try:
            while True:
                chunk = stream.read(8192)
                if not chunk:
                    break
                self._append_output(name, chunk)
        finally:
            try:
                stream.close()
            except Exception:
                pass

    def _append_output(self, name: str, chunk: bytes) -> None:
        with self._lock:
            buffer = self._stdout if name == "stdout" else self._stderr
            remaining = self.MAX_OUTPUT_BYTES - len(buffer)
            if remaining > 0:
                buffer.extend(chunk[:remaining])
            if len(chunk) > remaining:
                if name == "stdout":
                    self._stdout_truncated = True
                else:
                    self._stderr_truncated = True

    def _join_readers(self, timeout: float = 1.0) -> None:
        for thread in self._reader_threads:
            if thread.is_alive():
                thread.join(timeout=timeout)

    def _finalize(
        self,
        process: subprocess.Popen,
        *,
        state: ProcessState | None = None,
        timed_out: bool = False,
    ) -> ProcessSnapshot:
        self._join_readers()
        with self._lock:
            self._exit_code = process.returncode
            self._end_time = time.time()
            self._timed_out = self._timed_out or timed_out
            if state is not None:
                self._state = state
            elif self._exit_code == 0:
                self._state = ProcessState.COMPLETED
            else:
                self._state = ProcessState.FAILED
        return self.snapshot()

    def _duration_ms(self) -> int:
        if self._start_time is None:
            return 0
        end = self._end_time or time.time()
        return int((end - self._start_time) * 1000)

    def _decode(self, data: bytes) -> str:
        return data.decode("utf-8", errors="replace") if data else ""

    def _terminate_process_tree(self, process: subprocess.Popen) -> None:
        if os.name == "nt":
            process.terminate()
        else:
            os.killpg(process.pid, signal.SIGTERM)

    def _kill_process_tree(self, process: subprocess.Popen) -> None:
        if os.name == "nt":
            process.kill()
        else:
            os.killpg(process.pid, signal.SIGKILL)


class PythonFileProcess(ManagedProcess):
    def __init__(self, script_path: Path, args: list[str], cwd: Path, env: dict[str, str] | None = None):
        super().__init__([sys.executable, str(script_path), *args], cwd, "python", env)


class SubProcessManager:
    def __init__(self, task: "Task"):
        self.task = task
        self._jobs: dict[str, ManagedProcess] = {}
        self._lock = threading.Lock()

    def register(self, process: ManagedProcess) -> str:
        with self._lock:
            self._jobs[process.job_id] = process
        return process.job_id

    def get(self, job_id: str) -> ManagedProcess | None:
        with self._lock:
            return self._jobs.get(job_id)

    def poll(self, job_id: str) -> dict | None:
        process = self.get(job_id)
        if process is None:
            return None
        snapshot = process.poll()
        self._unregister_if_finished(snapshot)
        return snapshot.to_dict()

    def wait(self, job_id: str, timeout: int | None = None, *, interrupt_inbox=None) -> dict | None:
        process = self.get(job_id)
        if process is None:
            return None
        snapshot = process.wait(timeout, kill_on_timeout=False, interrupt_inbox=interrupt_inbox)
        self._unregister_if_finished(snapshot)
        return snapshot.to_dict()

    def terminate(self, job_id: str) -> dict | None:
        process = self.get(job_id)
        if process is None:
            return None
        snapshot = process.terminate()
        self.unregister(job_id)
        return snapshot.to_dict()

    def kill(self, job_id: str) -> dict | None:
        process = self.get(job_id)
        if process is None:
            return None
        snapshot = process.kill()
        self.unregister(job_id)
        return snapshot.to_dict()

    def unregister(self, job_id: str) -> None:
        with self._lock:
            self._jobs.pop(job_id, None)

    def list(self) -> list[dict]:
        with self._lock:
            processes = list(self._jobs.values())

        jobs = []
        for process in processes:
            snapshot = process.poll()
            self._unregister_if_finished(snapshot)
            jobs.append(snapshot.to_dict())
        return jobs

    def cleanup_all(self) -> None:
        with self._lock:
            job_ids = list(self._jobs)
        for job_id in job_ids:
            try:
                self.terminate(job_id)
            except Exception:
                self.unregister(job_id)

    def _unregister_if_finished(self, snapshot: ProcessSnapshot) -> None:
        if snapshot.state in {
            ProcessState.COMPLETED.value,
            ProcessState.FAILED.value,
            ProcessState.TERMINATED.value,
            ProcessState.TIMED_OUT.value,
        }:
            self.unregister(snapshot.job_id)


__all__ = [
    "ManagedProcess",
    "ProcessSnapshot",
    "ProcessState",
    "PythonFileProcess",
    "SubProcessManager",
]
