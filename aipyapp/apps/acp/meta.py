#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""ACP ``_meta.aipy`` parsing and system prompt extension helpers.

Contract: clients may attach runtime overrides through the ``_meta.aipy``
field of ``new_session`` / ``load_session`` / ``session/prompt`` requests::

    {
      "_meta": {
        "aipy": {
          "task_id": "optional external task id (used by new_session)",
          "max_rounds": 2000,
          "cwd": "optional task working directory; takes precedence over the "
                 "ACP top-level cwd",
          "provider": {"name": "...", "type": "trust", "api_key": "..."} | "name_only",
          "system_prompt_ext": "text appended to the end of the system prompt
                                (includes role/skills prompts)",
          "replay_events": false
        }
      }
    }

The ACP SDK flattens the ``_meta`` dict keys into the handler kwargs, so
handlers see ``kwargs["aipy"]`` rather than ``kwargs["_meta"]["aipy"]``.

Besides the session lifecycle requests, ``session/prompt`` also honors
``_meta.aipy.system_prompt_ext``: the given string is appended to the end of
the system prompt before the turn is processed (see
``AipyAcpAgent._prompt_locked``). This lets a client inject a per-turn custom
prompt without creating a new session.

``max_rounds`` is a positive integer applied to the task by ``new_session``
and ``load_session``; omitting it preserves the task's configured limit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ...aipy.chat import SystemMessage


@dataclass
class AipySessionMeta:
    """Session-level override configuration parsed from ACP ``_meta.aipy``."""

    provider: dict[str, Any] | str | None = None
    system_prompt_ext: str | None = None
    task_id: str | None = None
    max_rounds: int | None = None
    cwd: str | None = None
    storage_dir: str | None = None
    replay_events: bool | None = None
    safe_delete: dict[str, Any] | None = None
    sandbox: dict[str, Any] | None = None
    history: list[dict[str, Any]] | None = None

    def is_empty(self) -> bool:
        return (
            self.provider is None
            and not self.system_prompt_ext
            and self.task_id is None
            and self.max_rounds is None
            and self.cwd is None
            and self.storage_dir is None
            and self.replay_events is None
            and self.safe_delete is None
            and self.sandbox is None
            and self.history is None
        )


def _aipy_namespace(kwargs: dict[str, Any]) -> dict[str, Any] | None:
    """Read the ``aipy`` namespace (SDK-flattened or nested ``_meta``)."""
    aipy = kwargs.get("aipy")
    if isinstance(aipy, dict):
        return aipy
    meta = kwargs.get("_meta")
    if isinstance(meta, dict):
        nested = meta.get("aipy")
        if isinstance(nested, dict):
            return nested
    return None


def extract_meta(kwargs: dict[str, Any]) -> AipySessionMeta | None:
    """Read the ``aipy`` namespace overrides from ACP request kwargs.

    Prefers ``kwargs["aipy"]``; otherwise falls back to
    ``kwargs["_meta"]["aipy"]``. Returns ``None`` when absent or empty.
    """
    if not isinstance(kwargs, dict):
        return None
    aipy = _aipy_namespace(kwargs)
    if not isinstance(aipy, dict):
        return None

    provider = aipy.get("provider")
    if provider is not None and not isinstance(provider, (dict, str)):
        raise ValueError("_meta.aipy.provider must be a dict or string")

    ext = aipy.get("system_prompt_ext")
    if ext is not None and not isinstance(ext, str):
        raise ValueError("_meta.aipy.system_prompt_ext must be a string")

    task_id = aipy.get("task_id", aipy.get("taskId"))
    if task_id is not None:
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("_meta.aipy.task_id must be a non-empty string")
        task_id = task_id.strip()

    max_rounds = aipy.get("max_rounds")
    if max_rounds is not None and (type(max_rounds) is not int or max_rounds <= 0):
        raise ValueError("_meta.aipy.max_rounds must be a positive integer")

    cwd = aipy.get("cwd")
    if cwd is not None:
        if not isinstance(cwd, str) or not cwd.strip():
            raise ValueError("_meta.aipy.cwd must be a non-empty string")
        cwd = cwd.strip()

    storage_dir = aipy.get("storage_dir", aipy.get("storageDir"))
    if storage_dir is not None:
        if not isinstance(storage_dir, str) or not storage_dir.strip():
            storage_dir = None
        else:
            storage_dir = storage_dir.strip()

    replay_events = aipy.get("replay_events", aipy.get("replayEvents"))
    if replay_events is not None and not isinstance(replay_events, bool):
        raise ValueError("_meta.aipy.replay_events must be a boolean")

    safe_delete = aipy.get("safe_delete", aipy.get("safeDelete"))
    if safe_delete is not None and not isinstance(safe_delete, dict):
        safe_delete = None

    sandbox = aipy.get("sandbox")
    if sandbox is not None and not isinstance(sandbox, dict):
        sandbox = None

    history = aipy.get("history")
    if history is not None and not isinstance(history, list):
        history = None

    parsed = AipySessionMeta(
        provider=provider,
        system_prompt_ext=ext,
        task_id=task_id,
        max_rounds=max_rounds,
        cwd=cwd,
        storage_dir=storage_dir,
        replay_events=replay_events,
        safe_delete=safe_delete,
        sandbox=sandbox,
        history=history,
    )
    return None if parsed.is_empty() else parsed


def build_system_prompt_with_ext(task, ext: str | None) -> Any:
    """Build a system message with the extension appended and store it.

    Reuses :meth:`Task.get_system_message`'s context (role / tools / skills /
    memory), then appends ``ext`` at the end; an empty ``ext`` yields the plain
    system prompt. Returns the stored :class:`ChatMessage`; the caller attaches
    it to ``context_manager.data.messages``.
    """
    base = task.get_system_message()
    content = base.content or ""
    ext = ext.strip() if isinstance(ext, str) else ""
    if ext:
        content = f"{content}\n\n{ext}"
    msg = SystemMessage(content=content)
    return task.message_storage.store(msg)


def replace_system_message(task, chat_message) -> None:
    """Replace the first system message in ``context_manager.data.messages``.

    If no system message exists, insert it at the front. Other messages keep
    their order.
    """
    messages = task.context_manager.data.messages
    for idx, m in enumerate(messages):
        # ChatMessage.role is exposed through the underlying message; the
        # top-level role string is 'system'.
        role = getattr(m, "role", None)
        role_value = getattr(role, "value", role)
        if role_value == "system":
            messages[idx] = chat_message
            return
    messages.insert(0, chat_message)
