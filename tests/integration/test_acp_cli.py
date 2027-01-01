#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Integration tests for the `aipy acp` subcommand (ACP v1 over stdio).

These tests spawn `python -m aipyapp acp` with the deterministic stub backend
(``AIPY_ACP_STUB=1``) so they need neither an LLM key nor network access, and
drive it with the official ``agent-client-protocol`` client.
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

import pytest

import acp
from acp import connect_to_agent, text_block
from acp.schema import ClientCapabilities, Implementation

pytestmark = pytest.mark.integration


def _update_kind(update: Any) -> str | None:
    return getattr(update, "session_update", None)


def _update_text(update: Any) -> str:
    content = getattr(update, "content", None)
    return getattr(content, "text", None) or ""


class _TestClient:
    def __init__(self) -> None:
        self.updates: list[tuple[str, Any]] = []
        self._changed = asyncio.Event()

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        self.updates.append((session_id, update))
        self._changed.set()

    def mark(self) -> int:
        return len(self.updates)

    def text_since(self, mark: int, kinds: tuple[str, ...] = ("agent_message_chunk",)) -> str:
        return "".join(
            _update_text(u) for _, u in self.updates[mark:] if _update_kind(u) in kinds
        )

    def kinds_since(self, mark: int) -> list[str]:
        return [str(_update_kind(u)) for _, u in self.updates[mark:]]

    async def wait_for(self, mark: int, predicate: Callable[[list[tuple[str, Any]]], bool], timeout: float = 20.0) -> None:
        deadline = asyncio.get_running_loop().time() + timeout
        while not predicate(self.updates[mark:]):
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise TimeoutError(f"condition not met; updates={self.kinds_since(mark)}")
            self._changed.clear()
            try:
                await asyncio.wait_for(self._changed.wait(), timeout=remaining)
            except asyncio.TimeoutError:
                pass


class _Bridge:
    def __init__(self, proc: asyncio.subprocess.Process, conn: Any, client: _TestClient, stderr_path: Path) -> None:
        self.proc = proc
        self.conn = conn
        self.client = client
        self.stderr_path = stderr_path

    async def close(self) -> None:
        try:
            await self.conn.close()
        except Exception:
            pass
        if self.proc.returncode is None:
            try:
                self.proc.terminate()
            except ProcessLookupError:
                pass
        try:
            await asyncio.wait_for(self.proc.wait(), timeout=15)
        except asyncio.TimeoutError:
            self.proc.kill()
            await self.proc.wait()


async def _spawn(tmpdir: Path, extra_env: dict[str, str] | None = None) -> _Bridge:
    tmpdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["AIPY_ACP_STUB"] = "1"
    env.setdefault("NO_PROXY", "127.0.0.1,localhost")
    env.pop("AIPY_ACP_LOAD_STRICT", None)
    if extra_env:
        env.update(extra_env)
    stderr_path = tmpdir / "stderr.log"
    stderr_fp = open(stderr_path, "wb")
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "aipyapp",
        "acp",
        "--log-file",
        str(tmpdir / "bridge.log"),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=stderr_fp,
        env=env,
        cwd=str(tmpdir),
    )
    client = _TestClient()
    conn = connect_to_agent(client, proc.stdin, proc.stdout)
    return _Bridge(proc, conn, client, stderr_path)


async def _initialize(bridge: _Bridge):
    return await asyncio.wait_for(
        bridge.conn.initialize(
            protocol_version=acp.PROTOCOL_VERSION,
            client_capabilities=ClientCapabilities(),
            client_info=Implementation(name="pytest-acp-client", version="0.0.1"),
        ),
        timeout=30,
    )


async def test_acp_initialize_and_multiturn(tmp_path: Path) -> None:
    """Handshake, session/new, two prompt turns (context kept), then cancel."""
    bridge = await _spawn(tmp_path)
    try:
        init = await _initialize(bridge)
        assert init.protocol_version == 1
        assert init.agent_info and init.agent_info.name == "aipy-acp-bridge"
        assert init.agent_capabilities and init.agent_capabilities.load_session is True

        new = await asyncio.wait_for(bridge.conn.new_session(cwd=str(tmp_path)), timeout=15)
        sid = new.session_id
        assert sid

        mark = bridge.client.mark()
        resp1 = await asyncio.wait_for(bridge.conn.prompt([text_block("hello")], sid), timeout=30)
        assert resp1.stop_reason == "end_turn"
        text1 = bridge.client.text_since(mark)
        assert "[stub] turn 1 | you said: hello" in text1
        kinds = bridge.client.kinds_since(mark)
        assert "agent_message_chunk" in kinds
        assert any(k in ("tool_call", "tool_call_update") for k in kinds), kinds

        mark2 = bridge.client.mark()
        resp2 = await asyncio.wait_for(bridge.conn.prompt([text_block("again")], sid), timeout=30)
        assert resp2.stop_reason == "end_turn"
        text2 = bridge.client.text_since(mark2)
        assert "[stub] turn 2 | you said: again" in text2
        assert "context turns=2" in text2

        mark3 = bridge.client.mark()
        prompt_task = asyncio.create_task(bridge.conn.prompt([text_block("cancel me")], sid))
        await bridge.client.wait_for(
            mark3, lambda ups: any(_update_kind(u) == "agent_message_chunk" for _, u in ups)
        )
        await bridge.conn.cancel(sid)
        resp3 = await asyncio.wait_for(prompt_task, timeout=30)
        assert resp3.stop_reason == "cancelled"
    finally:
        await bridge.close()


async def test_acp_session_load_replays_history(tmp_path: Path) -> None:
    """A fresh process can session/load a persisted task and continue it."""
    bridge = await _spawn(tmp_path)
    try:
        await _initialize(bridge)
        new = await asyncio.wait_for(bridge.conn.new_session(cwd=str(tmp_path)), timeout=15)
        sid = new.session_id
        resp = await asyncio.wait_for(bridge.conn.prompt([text_block("first")], sid), timeout=30)
        assert resp.stop_reason == "end_turn"
    finally:
        await bridge.close()

    bridge2 = await _spawn(tmp_path)
    try:
        await _initialize(bridge2)
        mark = bridge2.client.mark()
        loaded = await asyncio.wait_for(
            bridge2.conn.load_session(cwd=str(tmp_path), session_id=sid), timeout=15
        )
        assert loaded is not None
        await bridge2.client.wait_for(
            mark,
            lambda ups: any(_update_kind(u) == "agent_message_chunk" and "turn 1" in _update_text(u) for _, u in ups)
            and any(_update_kind(u) == "user_message_chunk" for _, u in ups),
        )

        mark2 = bridge2.client.mark()
        resp2 = await asyncio.wait_for(bridge2.conn.prompt([text_block("third")], sid), timeout=30)
        assert resp2.stop_reason == "end_turn"
        text2 = bridge2.client.text_since(mark2)
        assert "[stub] turn 2 | you said: third" in text2  # turn 1 was restored from disk
        assert "[stub] context turns=2" in text2

        # Unknown session id: default is to recover (recreate an empty task
        # under the same id) so a client conversation survives an agent
        # restart; AIPY_ACP_LOAD_STRICT=1 restores spec-strict behaviour.
        mark3 = bridge2.client.mark()
        recovered = await asyncio.wait_for(
            bridge2.conn.load_session(cwd=str(tmp_path), session_id="does-not-exist"),
            timeout=15,
        )
        assert recovered is not None
        await bridge2.client.wait_for(
            mark3,
            lambda ups: any("无法恢复" in _update_text(u) for _, u in ups),
        )
    finally:
        await bridge2.close()

    bridge3 = await _spawn(tmp_path, extra_env={"AIPY_ACP_LOAD_STRICT": "1"})
    try:
        await _initialize(bridge3)
        with pytest.raises(Exception):
            await asyncio.wait_for(
                bridge3.conn.load_session(cwd=str(tmp_path), session_id="does-not-exist"),
                timeout=15,
            )
    finally:
        await bridge3.close()
