#!/usr/bin/env python
# -*- coding: utf-8 -*-

from typing import List, Optional, Tuple

from .utils import row2table
from ..base import CommandMode, ParserCommand
from aipyapp import T


class JobCommand(ParserCommand):
    """Job command"""

    name = "job"
    description = T("Manage background jobs")
    modes = [CommandMode.TASK]

    def get_arg_values(self, name, subcommand=None, partial=None) -> Optional[List[Tuple[str, str]]]:
        if name == "job_id":
            jobs = self.manager.context.task.subprocess_manager.list()
            return [(job["job_id"], job["state"]) for job in jobs]
        return None

    def add_subcommands(self, subparsers):
        subparsers.add_parser("list", help=T("List background jobs"))

        parser = subparsers.add_parser("poll", help=T("Poll a background job"))
        parser.add_argument("job_id", type=str, help=T("Background job ID"))
        parser.add_argument("--wait", type=int, default=None, help=T("Seconds to wait for completion"))

        parser = subparsers.add_parser("terminate", help=T("Terminate a background job"))
        parser.add_argument("job_id", type=str, help=T("Background job ID"))

        parser = subparsers.add_parser("kill", help=T("Kill a background job"))
        parser.add_argument("job_id", type=str, help=T("Background job ID"))

    def cmd(self, args, ctx):
        return self.cmd_list(args, ctx)

    def cmd_list(self, args, ctx):
        jobs = ctx.task.subprocess_manager.list()
        if not jobs:
            ctx.console.print(T("No background jobs"))
            return True

        rows = [
            [
                job.get("job_id"),
                job.get("state"),
                job.get("exit_code"),
                job.get("duration_ms"),
                job.get("output_chars"),
                job.get("cwd"),
            ]
            for job in jobs
        ]
        table = row2table(
            rows,
            title=T("Background Jobs"),
            headers=[T("Job ID"), T("State"), T("Exit Code"), T("Duration ms"), T("Output Chars"), T("CWD")],
        )
        ctx.console.print(table)
        return True

    def cmd_poll(self, args, ctx):
        manager = ctx.task.subprocess_manager
        data = manager.wait(args.job_id, args.wait) if args.wait else manager.poll(args.job_id)
        return self._print_job_result(ctx, args.job_id, data)

    def cmd_terminate(self, args, ctx):
        data = ctx.task.subprocess_manager.terminate(args.job_id)
        return self._print_job_result(ctx, args.job_id, data)

    def cmd_kill(self, args, ctx):
        data = ctx.task.subprocess_manager.kill(args.job_id)
        return self._print_job_result(ctx, args.job_id, data)

    def _print_job_result(self, ctx, job_id: str, data: dict | None) -> bool:
        if data is None:
            ctx.console.print(f"[red]{T('Job not found')}: {job_id}[/red]")
            return False

        rows = [
            ["job_id", data.get("job_id")],
            ["state", data.get("state")],
            ["exit_code", data.get("exit_code")],
            ["duration_ms", data.get("duration_ms")],
            ["output_chars", data.get("output_chars")],
            ["cwd", data.get("cwd")],
        ]
        table = row2table(rows, title=T("Background Job"), headers=[T("Field"), T("Value")])
        ctx.console.print(table)

        stdout = data.get("stdout")
        stderr = data.get("stderr")
        if stdout:
            ctx.console.print(f"\n[bold]{T('Stdout')}[/bold]")
            ctx.console.print(stdout)
        if stderr:
            ctx.console.print(f"\n[bold red]{T('Stderr')}[/bold red]")
            ctx.console.print(stderr)
        return True
