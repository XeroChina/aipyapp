#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Sandbox result post-processing hook.

v0.5 does not ship a sandbox engine, so this hook is a no-op that preserves the
signature used by the ACP observer/agent: it always reports the result as *not*
sandbox-blocked.
"""

from __future__ import annotations

from typing import Any


def enrich_tool_result_if_sandbox_blocked(
    *, tool_name: str, raw_result: Any, task: Any | None
) -> tuple[Any, bool]:
    """Return ``(raw_result, False)`` — v0.5 has no sandbox engine."""
    return raw_result, False
