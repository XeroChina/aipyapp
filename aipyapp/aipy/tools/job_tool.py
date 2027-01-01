#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Job tool — manage a background job created by RunPython."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from ..types import Error
from .base import Tool, ToolName, ToolResult, register_tool


class JobToolArgs(BaseModel):
    """Manage a background job created by RunPython or a long-running Exec.

    Actions:
    - poll: query job state and output. Optional wait_seconds waits for
      completion without killing the job.
    - terminate: gracefully stop a subprocess or request cooperative Exec
      cancellation.
    - kill: force stop a subprocess; for Exec this is also cooperative
      cancellation.
    """

    job_id: str = Field(
        title="Job ID",
        description="Background job ID returned by RunPython or Exec.",
        min_length=1,
        strip_whitespace=True,
    )
    action: Literal["poll", "terminate", "kill"] = Field(
        title="Action",
        description="Action to perform: poll, terminate, or kill. Exec "
        "cancellation is cooperative.",
    )
    wait_seconds: Optional[int] = Field(
        None,
        title="Wait seconds",
        description="For poll only: seconds to wait for completion before "
        "returning current state.",
        ge=1,
        le=1800,
    )


class JobToolResult(ToolResult):
    """Job tool result"""

    job_id: str | None = Field(default=None, title="Background job ID")
    state: str | None = Field(default=None, title="Job state")
    exit_code: int | None = Field(default=None, title="Exit code")
    stdout: str | None = Field(default=None, title="Standard output")
    stderr: str | None = Field(default=None, title="Standard error")
    terminal_output: str | None = Field(
        default=None, title="Current terminal output excerpt"
    )
    output_path: str | None = Field(
        default=None, title="Full terminal output file path"
    )
    stdout_truncated: bool | None = Field(
        default=None, title="Whether stdout was truncated"
    )
    stderr_truncated: bool | None = Field(
        default=None, title="Whether stderr was truncated"
    )
    output_chars: int | None = Field(default=None, title="Output character count")
    duration_ms: int | None = Field(default=None, title="Duration in milliseconds")
    timed_out: bool | None = Field(default=None, title="Whether polling timed out")
    cwd: str | None = Field(default=None, title="Working directory")
    process_error: str | None = Field(default=None, title="Process management error")


@register_tool
class JobTool(Tool):
    """Job tool"""

    name = ToolName.JOB
    args_schema = JobToolArgs
    result_schema = JobToolResult

    def execute(self, task, args) -> JobToolResult:
        if not isinstance(args, JobToolArgs):
            return JobToolResult(error=Error.new("Invalid arguments for Job tool"))

        try:
            runner = getattr(task, "runner", None)
            inbox = getattr(task, "_steer_inbox", None)
            has_runner_job = getattr(runner, "has_job", None)
            if callable(has_runner_job) and has_runner_job(args.job_id):
                if args.action == "poll":
                    if inbox is not None and getattr(runner, "supports_interrupt", False):
                        data = runner.poll_job(args.job_id, args.wait_seconds, interrupt_inbox=inbox)
                    else:
                        data = runner.poll_job(args.job_id, args.wait_seconds)
                else:
                    # Python threads cannot be force-killed safely. Both
                    # actions request cooperative cancellation at the next
                    # trace point.
                    data = runner.terminate_job(args.job_id)
            else:
                if args.action == "poll":
                    if args.wait_seconds:
                        try:
                            data = task.subprocess_manager.wait(
                                args.job_id, args.wait_seconds, interrupt_inbox=inbox
                            )
                        except TypeError:
                            data = task.subprocess_manager.wait(args.job_id, args.wait_seconds)
                    else:
                        data = task.subprocess_manager.poll(args.job_id)
                elif args.action == "terminate":
                    data = task.subprocess_manager.terminate(args.job_id)
                else:
                    data = task.subprocess_manager.kill(args.job_id)

            if data is None:
                return JobToolResult(job_id=args.job_id, error=Error.new("Job not found", suggestion="The job may have already completed and been collected, or the job_id is incorrect."))

            return JobToolResult(**data)
        except Exception as e:
            task.get_logger("JobTool").exception(f"Job failed with exception: {e}")
            return JobToolResult(job_id=args.job_id, error=Error.new("Job failed with exception", exception=str(e)))
