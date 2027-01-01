#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""ACP CLI test client for the aipyapp ACP agent.

Spawns ``python -m aipyapp acp`` (or any user-provided command) as a
subprocess, performs the ACP handshake, then drops into a simple REPL where
each line of input is sent as an ACP ``session/prompt``. Streamed
``session/update`` notifications from the agent are pretty-printed to the
terminal so you can watch user echoes, agent messages, and tool calls in
real time.

Usage examples::

    # Use current Python interpreter and default cwd:
    python -m aipyapp.apps.acp.client

    # One-shot prompt then exit:
    python -m aipyapp.apps.acp.client -p "查询成都的天气"

    # Point at a different agent binary:
    python -m aipyapp.apps.acp.client --command /path/to/aipyapp --command-arg acp

    # Resume an existing session by id:
    python -m aipyapp.apps.acp.client --session-id <id>

While the agent is busy, press Ctrl-C **once** to send ``session/cancel``;
press Ctrl-C again (or ``Ctrl-D``) to exit the REPL.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import acp
from acp import spawn_agent_process
try:
    from acp import text_block
except ImportError:  # published SDK (1.1.x) lacks this helper
    from .compat import text_block
from acp.schema import (
    AllowedOutcome,
    ClientCapabilities,
    Implementation,
    PermissionOption,
    ReadTextFileResponse,
    RequestPermissionResponse,
    WriteTextFileResponse,
)


# ----------------------------------------------------------------- formatting
def _bold(s: str) -> str:
    return f"\033[1m{s}\033[0m" if sys.stderr.isatty() else s


def _color(s: str, code: str) -> str:
    return f"\033[{code}m{s}\033[0m" if sys.stderr.isatty() else s


def _short(value: Any, limit: int = 240) -> str:
    """Compactly render arbitrary JSON-able values for diagnostic output."""
    try:
        text = (
            value
            if isinstance(value, str)
            else json.dumps(value, ensure_ascii=False, default=str)
        )
    except Exception:
        text = repr(value)
    if len(text) > limit:
        return text[:limit] + f"... <{len(text) - limit} more chars>"
    return text


# ---------------------------------------------------------------- ACP client
class CliClient:
    """Minimal ACP ``Client`` implementation for terminal interaction."""

    def __init__(self, *, auto_allow: bool = True) -> None:
        self._auto_allow = auto_allow
        self._conn: acp.Agent | None = None
        # Track tool-call titles so updates can reference them by id only.
        self._tool_titles: dict[str, str] = {}
        # Buffer agent text per session for nicer prompt redraws.
        self._line_open: bool = False

    # -- helpers ---------------------------------------------------------
    def on_connect(self, conn: acp.Agent) -> None:
        self._conn = conn

    def _print(self, line: str) -> None:
        # Always close any in-progress streamed line first.
        if self._line_open:
            print(file=sys.stderr)
            self._line_open = False
        print(line, file=sys.stderr, flush=True)

    def _stream(self, text: str) -> None:
        sys.stderr.write(text)
        sys.stderr.flush()
        self._line_open = not text.endswith("\n")

    # -- ACP protocol surface --------------------------------------------
    async def session_update(self, session_id: str, update: Any, **_: Any) -> None:
        # Nicely display slash-command advertisements; print other session
        # update events as raw JSON for protocol-level debugging.
        if getattr(update, "session_update", None) == "available_commands_update":
            _print_available_commands(
                getattr(update, "available_commands", None) or [], file=sys.stderr
            )
            return
        try:
            payload = update.model_dump(by_alias=True, exclude_none=True)
        except Exception:
            payload = repr(update)
        envelope = {"sessionId": session_id, "update": payload}
        self._print(json.dumps(envelope, ensure_ascii=False, default=str))

    async def request_permission(
        self, session_id: str, tool_call: Any, options: list[PermissionOption], **_: Any
    ) -> RequestPermissionResponse:
        title = getattr(tool_call, "title", None) or getattr(
            tool_call, "tool_call_id", "?"
        )
        if self._auto_allow and options:
            chosen = self._pick_default_option(options)
            self._print(
                _color("permission> ", "33") + f"{title}: auto-allow [{chosen.name}]"
            )
            return RequestPermissionResponse(
                outcome=AllowedOutcome(outcome="selected", option_id=chosen.option_id)
            )

        # Interactive permission selection.
        self._print(_color("permission> ", "33") + str(title))
        for idx, opt in enumerate(options):
            self._print(f"  [{idx}] {opt.name} ({opt.kind})")
        loop = asyncio.get_running_loop()
        choice = await loop.run_in_executor(
            None, lambda: input("select option index (empty=cancel): ").strip()
        )
        if not choice:
            from acp.schema import DeniedOutcome

            return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))
        try:
            opt = options[int(choice)]
        except Exception:
            opt = options[0]
        return RequestPermissionResponse(
            outcome=AllowedOutcome(outcome="selected", option_id=opt.option_id)
        )

    async def write_text_file(
        self, session_id: str, path: str, content: str, **_: Any
    ) -> WriteTextFileResponse | None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(content, encoding="utf-8")
        self._print(_color("fs.write> ", "34") + f"{path} ({len(content)} chars)")
        return WriteTextFileResponse()

    async def read_text_file(
        self,
        session_id: str,
        path: str,
        limit: int | None = None,
        line: int | None = None,
        **_: Any,
    ) -> ReadTextFileResponse:
        text = Path(path).read_text(encoding="utf-8")
        if line is not None or limit is not None:
            lines = text.splitlines(keepends=True)
            start = max((line or 1) - 1, 0)
            end = start + limit if limit else None
            text = "".join(lines[start:end])
        self._print(_color("fs.read> ", "34") + f"{path}")
        return ReadTextFileResponse(content=text)

    # Terminal API + ext methods are intentionally unimplemented; the
    # router will raise method_not_found if the agent calls them.
    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        raise acp.RequestError.method_not_found(f"ext method {method} not supported")

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        return None

    # -- internals -------------------------------------------------------
    @staticmethod
    def _extract_text(content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        text = getattr(content, "text", None)
        if text:
            return text
        if isinstance(content, list):
            return "".join(CliClient._extract_text(c) for c in content)
        return ""

    @staticmethod
    def _render_tool_content(item: Any) -> Any:
        # ContentToolCallContent has nested .content with .text; try a few shapes.
        inner = getattr(item, "content", None)
        if inner is not None:
            text = getattr(inner, "text", None)
            if text:
                return text
        text = getattr(item, "text", None)
        if text:
            return text
        try:
            return item.model_dump(by_alias=True, exclude_none=True)
        except Exception:
            return repr(item)

    @staticmethod
    def _pick_default_option(options: list[PermissionOption]) -> PermissionOption:
        # Prefer "allow_always", then "allow_once", else first.
        by_kind = {opt.kind: opt for opt in options}
        for kind in ("allow_always", "allow_once"):
            if kind in by_kind:
                return by_kind[kind]
        return options[0]


# ------------------------------------------------------------------ runner
async def _run(args: argparse.Namespace) -> int:
    cwd = str(Path(args.cwd).expanduser().resolve())
    command = args.command or sys.executable
    extra_args = list(args.command_arg or [])
    if not args.command:
        # Default: invoke this Python's `aipyapp acp` entry point.
        extra_args = ["-m", "aipyapp", "acp"] + extra_args

    client = CliClient(auto_allow=not args.prompt_permissions)

    print(
        _bold(f"[acp] spawning agent: {command} {' '.join(extra_args)}"),
        file=sys.stderr,
    )

    async with spawn_agent_process(client, command, *extra_args) as (conn, proc):
        # 1) initialize handshake
        init = await conn.initialize(
            protocol_version=acp.PROTOCOL_VERSION,
            client_capabilities=ClientCapabilities(),
            client_info=Implementation(
                name="aipy-acp-cli", title="aipy-acp-cli", version="0.1.0"
            ),
        )
        print(
            _bold(
                f"[acp] connected: protocol={init.protocol_version} "
                f"agent={getattr(init.agent_info, 'name', '?')}"
            ),
            file=sys.stderr,
        )

        # 2) new or load session
        if args.session_id:
            resp = await conn.load_session(cwd=cwd, session_id=args.session_id)
            session_id = args.session_id
            print(_bold(f"[acp] resumed session {session_id}"), file=sys.stderr)
        else:
            resp = await conn.new_session(cwd=cwd, mcp_servers=[])
            session_id = resp.session_id
            print(_bold(f"[acp] new session {session_id}"), file=sys.stderr)

        config_options = getattr(resp, "config_options", None)
        if config_options:
            print(_bold("[acp] session config options:"), file=sys.stderr)
            _print_config_options(config_options, file=sys.stderr)

        # 3) optional model selection via session/set_config_option
        if args.set_model:
            try:
                result = await conn.set_config_option(
                    config_id="model", session_id=session_id, value=args.set_model
                )
                print(
                    _bold(f"[acp] model switched to {args.set_model}:"), file=sys.stderr
                )
                _print_config_options(result.config_options, file=sys.stderr)
            except Exception as e:
                print(_bold(f"[acp] set_config_option failed: {e}"), file=sys.stderr)

        # 4) one-shot or REPL
        if args.prompt:
            await _send(conn, session_id, args.prompt)
            return _exit_code(proc)

        return await _repl(conn, session_id, proc)


def _print_config_options(config_options: list[Any], *, file) -> None:
    for option in config_options:
        current = option.current_value
        title = f"  - {option.name} [{option.id}] = {current}"
        if option.type == "select":
            choices = ", ".join(o.value for o in option.options)
            title += f"  (choices: {choices})"
        print(title, file=file)


def _print_available_commands(commands: list[Any], *, file) -> None:
    print(_bold(f"[acp] available slash commands ({len(commands)}):"), file=file)
    for command in commands:
        line = f"  - /{command.name}"
        if getattr(command, "description", None):
            line += f"  {command.description}"
        input_spec = getattr(command, "input", None)
        if input_spec is not None:
            hint = getattr(getattr(input_spec, "root", None), "hint", None)
            if hint:
                line += f"  [input: {hint}]"
        print(line, file=file)


async def _send(conn: Any, session_id: str, text: str) -> None:
    try:
        resp = await conn.prompt(prompt=[text_block(text)], session_id=session_id)
    except asyncio.CancelledError:
        raise
    except Exception as e:
        print(_bold(f"[acp] prompt failed: {e}"), file=sys.stderr)
        return
    print(_bold(f"[acp] turn ended: {resp.stop_reason}"), file=sys.stderr)


async def _repl(conn: Any, session_id: str, proc: Any) -> int:
    loop = asyncio.get_running_loop()
    print(
        _bold(
            "[acp] REPL ready — type a prompt and Enter. "
            "Empty line = quit. Ctrl-C cancels in-flight turn."
        ),
        file=sys.stderr,
    )
    while True:
        try:
            line = await loop.run_in_executor(None, _read_line, "you> ")
        except (EOFError, KeyboardInterrupt):
            print(file=sys.stderr)
            break
        if line is None:
            break
        line = line.strip()
        if not line:
            break

        prompt_task = asyncio.create_task(
            conn.prompt(prompt=[text_block(line)], session_id=session_id)
        )
        try:
            resp = await _await_with_cancel(conn, session_id, prompt_task)
        except Exception as e:
            print(_bold(f"[acp] prompt failed: {e}"), file=sys.stderr)
            continue
        print(_bold(f"[acp] turn ended: {resp.stop_reason}"), file=sys.stderr)

    return _exit_code(proc)


async def _await_with_cancel(conn: Any, session_id: str, task: asyncio.Task) -> Any:
    """Wait for ``task``; on first Ctrl-C send cancel to agent, on second raise."""
    while True:
        try:
            return await asyncio.shield(task)
        except KeyboardInterrupt:
            if task.done():
                raise
            print(_bold("[acp] sending cancel..."), file=sys.stderr)
            try:
                await conn.cancel(session_id=session_id)
            except Exception as e:
                print(_bold(f"[acp] cancel failed: {e}"), file=sys.stderr)


def _read_line(prompt: str) -> str | None:
    try:
        return input(prompt)
    except EOFError:
        return None


def _exit_code(proc: Any) -> int:
    rc = getattr(proc, "returncode", None)
    return int(rc) if isinstance(rc, int) else 0


# --------------------------------------------------------------------- CLI
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Interactive ACP CLI test client for the aipyapp ACP agent."
    )
    p.add_argument(
        "--command",
        help="Executable to spawn as the ACP agent (default: current Python "
        "running `-m aipyapp acp`).",
    )
    p.add_argument(
        "--command-arg",
        action="append",
        help="Extra argument to pass to --command. Repeatable.",
    )
    p.add_argument(
        "--cwd",
        default=os.getcwd(),
        help="Absolute working directory advertised to the agent (default: cwd).",
    )
    p.add_argument(
        "-p", "--prompt", help="Send a single prompt then exit (non-interactive)."
    )
    p.add_argument(
        "--session-id",
        help="Resume an existing session id instead of creating a new one.",
    )
    p.add_argument(
        "--set-model",
        metavar="PROVIDER",
        help="Switch the session model via session/set_config_option after setup.",
    )
    p.add_argument(
        "--prompt-permissions",
        action="store_true",
        help="Ask interactively for tool-permission decisions instead of "
        "auto-allowing.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        return asyncio.run(_run(args))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
