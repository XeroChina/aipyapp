#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""RunPython tool — execute a Python file using the system Python interpreter."""

from __future__ import annotations

import subprocess
import sys
import threading
import traceback
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field

from ..subprocess_manager import ProcessState, PythonFileProcess
from ..python_env import python_subprocess_env
from ..types import Error
from ...exec import ProcessResult
from ...exec.session_env import merged_env
from .base import Tool, ToolName, ToolResult, register_tool


class RunPythonToolArgs(BaseModel):
    """Execute a Python file using the system Python interpreter.

    Notes:
    - Preferred for validating generated project files, CLI entry points, and
      tests that should run in a normal Python environment.
    - Use `background: true` for long-running Python scripts and servers that
      may keep running.
    """

    path: str = Field(
        title="Python file path",
        description="Path to the Python file to execute",
        min_length=1,
        strip_whitespace=True,
    )
    args: List[str] = Field(
        default_factory=list,
        title="CLI arguments",
        description="Optional command-line arguments passed to the Python file.",
    )
    cwd: Optional[str] = Field(
        default=None,
        title="Working directory",
        description="Optional working directory for execution. Defaults to "
        "the current task working directory.",
    )
    background: Optional[bool] = Field(
        False,
        title="Run in background",
        description="Run the Python file as a background job. Use for "
        "long-running scripts and servers.",
    )
    wait_seconds: Optional[int] = Field(
        1,
        title="Background wait seconds",
        description="When background is true, seconds to wait for completion "
        "before returning a job_id.",
        ge=1,
        le=1800,
    )


def resolve_script_path(path: str, task_cwd: Path) -> Path:
    script = Path(path).expanduser()
    if not script.is_absolute():
        script = task_cwd / script
    return script.resolve()


class RunPythonToolResult(ToolResult):
    """RunPython tool result"""

    path: str | None = Field(default=None, title="Resolved Python file path")
    cwd: str | None = Field(default=None, title="Resolved working directory")
    result: ProcessResult | None = Field(default=None, title="Execution result")
    background: bool | None = Field(
        default=None, title="Whether the job is still running in background"
    )
    job_id: str | None = Field(default=None, title="Background job ID")
    state: str | None = Field(default=None, title="Background job state")
    stdout: str | None = Field(default=None, title="Current stdout")
    stderr: str | None = Field(default=None, title="Current stderr")
    stdout_truncated: bool | None = Field(
        default=None, title="Whether stdout was truncated"
    )
    stderr_truncated: bool | None = Field(
        default=None, title="Whether stderr was truncated"
    )
    output_chars: int | None = Field(default=None, title="Output character count")
    duration_ms: int | None = Field(default=None, title="Duration in milliseconds")


@register_tool
class RunPythonTool(Tool):
    """RunPython tool"""

    name = ToolName.RUNPYTHON
    args_schema = RunPythonToolArgs
    result_schema = RunPythonToolResult

    def execute(self, task, args) -> RunPythonToolResult:
        if not isinstance(args, RunPythonToolArgs):
            return RunPythonToolResult(
                error=Error.new("Invalid arguments for RunPython tool")
            )

        try:
            script_path = resolve_script_path(args.path, task.cwd)

            if not script_path.exists():
                return RunPythonToolResult(
                    path=str(script_path), error=Error.new("Python file not found")
                )
            if not script_path.is_file():
                return RunPythonToolResult(
                    path=str(script_path),
                    error=Error.new("Execution path is not a file"),
                )

            run_cwd = Path(args.cwd).expanduser() if args.cwd else task.cwd
            if not run_cwd.is_absolute():
                run_cwd = task.cwd / run_cwd
            run_cwd = run_cwd.resolve()

            def tee_stream(stream, chunks, level: str):
                if stream is None:
                    return
                log = task.log.info if level == "INFO" else task.log.error
                try:
                    for line in iter(stream.readline, ""):
                        chunks.append(line)
                        text = line.rstrip("\n")
                        if text:
                            log(text)
                finally:
                    stream.close()

            cmd = [sys.executable, str(script_path), *args.args]
            # 该任务的 safe-delete / sandbox 会话参数；共用的 aipyapp 进程环境里没有它们。
            env = merged_env(getattr(task, "session_env", None))
            if args.background:
                process = PythonFileProcess(script_path, args.args, run_cwd, env)
                process.start()
                snapshot = process.wait(
                    args.wait_seconds or 1,
                    kill_on_timeout=False,
                    interrupt_inbox=getattr(task, "_steer_inbox", None),
                )

                if snapshot.state == ProcessState.RUNNING.value:
                    task.subprocess_manager.register(process)
                    data = snapshot.to_dict()
                    return RunPythonToolResult(
                        path=str(script_path),
                        cwd=str(run_cwd),
                        background=True,
                        job_id=data.get("job_id"),
                        state=data.get("state"),
                        stdout=data.get("stdout"),
                        stderr=data.get("stderr"),
                        stdout_truncated=data.get("stdout_truncated"),
                        stderr_truncated=data.get("stderr_truncated"),
                        output_chars=data.get("output_chars"),
                        duration_ms=data.get("duration_ms"),
                    )

                result = ProcessResult(
                    stdout=snapshot.stdout.strip() if snapshot.stdout else None,
                    stderr=snapshot.stderr.strip() if snapshot.stderr else None,
                    returncode=snapshot.exit_code,
                    errstr=snapshot.process_error,
                )
                return RunPythonToolResult(
                    path=str(script_path),
                    cwd=str(run_cwd),
                    result=result,
                    background=False,
                    state=snapshot.state,
                )

            try:
                cp = subprocess.Popen(
                    cmd,
                    shell=False,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    stdin=subprocess.DEVNULL,
                    text=True,
                    encoding="utf-8",
                    errors="ignore",
                    bufsize=1,
                    cwd=str(run_cwd),
                    env={**python_subprocess_env(), **(getattr(task, "session_env", None) or {})},
                )
                stdout_chunks = []
                stderr_chunks = []

                stdout_thread = threading.Thread(
                    target=tee_stream,
                    args=(cp.stdout, stdout_chunks, "INFO"),
                    daemon=True,
                )
                stderr_thread = threading.Thread(
                    target=tee_stream,
                    args=(cp.stderr, stderr_chunks, "ERROR"),
                    daemon=True,
                )
                stdout_thread.start()
                stderr_thread.start()

                try:
                    cp.wait(timeout=30 * 60)
                except subprocess.TimeoutExpired:
                    cp.kill()
                    cp.wait()
                    stdout_thread.join()
                    stderr_thread.join()
                    result = ProcessResult(
                        stdout="".join(stdout_chunks).strip() or None,
                        stderr="".join(stderr_chunks).strip() or None,
                        errstr="Execution timed out after 30 minutes",
                        returncode=cp.returncode,
                    )
                else:
                    stdout_thread.join()
                    stderr_thread.join()
                    result = ProcessResult(
                        stdout="".join(stdout_chunks).strip() or None,
                        stderr="".join(stderr_chunks).strip() or None,
                        returncode=cp.returncode,
                    )
            except Exception as e:
                result = ProcessResult(
                    errstr=str(e), traceback=str(traceback.format_exc())
                )

            return RunPythonToolResult(
                path=str(script_path), cwd=str(run_cwd), result=result
            )
        except Exception as e:
            task.get_logger("RunPythonTool").exception(
                f"RunPython failed with exception: {e}"
            )
            return RunPythonToolResult(
                path=str(script_path) if "script_path" in locals() else args.path,
                cwd=str(run_cwd) if "run_cwd" in locals() else None,
                error=Error.new("RunPython failed with exception", exception=str(e)),
            )
