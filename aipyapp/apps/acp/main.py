#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""ACP (Agent Client Protocol) server entry point.

Runs aipyapp as an ACP-compatible agent over stdio. The protocol uses
stdin/stdout for newline-delimited JSON-RPC frames, so we MUST redirect any
incidental stdout writes to stderr before importing anything that may print.
"""

import asyncio
import os
import sys


def main(settings):
    """ACP server entry point: JSON-RPC over stdio with the client.

    Key steps:
      1. Inside the event loop, wrap the real stdin/stdout as asyncio streams
         (``stdio_streams`` must run while ``sys.stdout`` still points at the
         real fd, otherwise stdin receives no data).
      2. Immediately redirect subsequent ``sys.stdout`` writes to stderr so no
         print/library output can corrupt the JSON-RPC frames (loguru's sink is
         already configured to write to a log file in ``__main__``).
      3. Build :class:`AipyAcpAgent` and hand it to ``acp.run_agent`` to drive
         the event loop.
    """
    from loguru import logger

    import acp
    import acp.agent.connection as _agent_connection
    from acp.agent.router import build_agent_router as _orig_build_agent_router
    from acp.meta import AGENT_METHODS
    from acp.schema import DeleteSessionRequest
    from acp.utils import normalize_result

    from .agent import AipyAcpAgent

    log = logger.bind(src='acp')
    log.info("Starting ACP agent over stdio (pid={})", os.getpid())

    def _build_router_with_delete(agent, use_unstable_protocol: bool = False):
        """Add the ``session/delete`` route the installed acp lib does not register."""
        router = _orig_build_agent_router(
            agent, use_unstable_protocol=use_unstable_protocol
        )
        if callable(getattr(agent, "delete_session", None)):
            router.route_request(
                AGENT_METHODS["session_delete"],
                DeleteSessionRequest,
                agent,
                "delete_session",
                adapt_result=normalize_result,
                unstable=True,
            )
        return router

    # The AgentSideConnection builds its router from acp.agent.connection's
    # build_agent_router binding; patch it so session/delete is routed to the
    # agent's delete_session handler.
    _agent_connection.build_agent_router = _build_router_with_delete

    async def _serve():
        output_stream, input_stream = await acp.stdio_streams()
        # Redirect any incidental stdout writes (e.g. stray print() calls in
        # dependency modules) to stderr so they cannot corrupt the JSON-RPC
        # frames on stdout. The asyncio writer already holds the real stdout fd.
        _redirect_stdout_to_stderr()
        # Watchdog for in-process Python blocks: a C-level stall would otherwise
        # hang the agent silently.  On timeout it sets the block's cancel_event,
        # dumps every thread stack, kills leftover child processes and logs.
        from aipyapp.cli.block_watchdog import (
            BlockWatchdog,
            get_block_timeout,
            patch_python_executor,
        )

        timeout = get_block_timeout()
        if timeout > 0:
            wd = BlockWatchdog(
                timeout=timeout,
                on_timeout=lambda name, elapsed, dump: log.warning(
                    "python block {} exceeded {}s; stacks dumped to {}", name, elapsed, dump
                ),
            )
            wd.start()
            patch_python_executor(wd)
            log.info("python block watchdog armed: {}s", timeout)
        agent = AipyAcpAgent(settings)
        await acp.run_agent(
            agent, input_stream, output_stream, use_unstable_protocol=True
        )

    try:
        asyncio.run(_serve())
    except KeyboardInterrupt:
        log.info("ACP agent interrupted")
    except Exception:
        log.exception("ACP agent crashed")
        raise


def _redirect_stdout_to_stderr():
    """Point ``sys.stdout`` at stderr so stray writes never reach the stream."""
    try:
        sys.stdout.flush()
    except Exception:
        pass
    try:
        fd = sys.stderr.fileno()
        sys.stdout = os.fdopen(os.dup(fd), "w", encoding="utf-8", errors="replace")
    except Exception:
        sys.stdout = open(os.devnull, "w", encoding="utf-8", errors="replace")
