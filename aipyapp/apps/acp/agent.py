#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""ACP Agent implementation backed by aipy's TaskManager + Task engine."""

from __future__ import annotations

import asyncio
import base64
import json
import shutil
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger

import acp
from acp import (
    InitializeResponse,
    LoadSessionResponse,
    NewSessionResponse,
    PromptResponse,
    SetSessionConfigOptionResponse,
)

# The published agent-client-protocol SDK ships the schema models but not these
# four helpers (only the private AiPy Pro SDK does); fall back to compat.
try:
    from acp import start_tool_call, text_block, tool_content, update_tool_call
except ImportError:  # pragma: no cover - depends on installed SDK
    from .compat import start_tool_call, text_block, tool_content, update_tool_call
from acp.schema import (
    AgentCapabilities,
    AgentMessageChunk,
    AvailableCommandsUpdate,
    ElicitationFormSessionMode,
    Implementation,
    ListSessionsResponse,
    McpCapabilities,
    PromptCapabilities,
    SessionCapabilities,
    SessionCloseCapabilities,
    SessionDeleteCapabilities,
    SessionInfo,
    SessionListCapabilities,
    SessionResumeCapabilities,
    UserMessageChunk,
)

from ... import T, __version__
from ...aipy.client import Client
from ...aipy.mcp_tool import MCPToolManager
from ...aipy.task import Task, TaskData
from ...aipy.taskmgr import TaskManager
from ...exec.session_env import replace_in_place, session_env_from_meta
from ...llm import ClientManager
from ...llm.usage import TOKEN_USAGE_KEYS

from .config_options import (
    AGENT_CONFIG_ID,
    MCP_SYS_CONFIG_ID,
    MCP_USER_CONFIG_ID,
    MODEL_CONFIG_ID,
    build_config_options,
)
from .model_catalog import get_catalog, models_for_client, persist_model
from .content import prompt_blocks_to_instruction
from .elicitation import (
    build_askuser_elicitation,
    build_survey_elicitation,
    elicitation_response_to_tool_result,
)
from .meta import (
    AipySessionMeta,
    build_system_prompt_with_ext,
    extract_meta,
    replace_system_message,
)
from .mcp import configure_mcp_servers
from .observer import ACPObserver, _format_tool_result
from .prompt_guard import (
    PromptRecorder,
    PromptTimeoutError,
    get_prompt_timeout,
    run_guarded,
)
from .sandbox_postprocess import enrich_tool_result_if_sandbox_blocked
from .slash_commands import SlashCommandRunner, is_slash_command


_PROTOCOL_VERSION = 1
_SESSION_LIST_PAGE_SIZE = 50
_ELICITATION_TIMEOUT = 300.0


def _iso8601(ts: float) -> str:
    """Format a unix timestamp as a naive ISO 8601 string (protocol convention)."""
    if ts is None:
        return ""
    try:
        return datetime.fromtimestamp(ts).isoformat(sep="T", timespec="seconds")
    except (ValueError, OSError, OverflowError):
        return ""


def _client_supports_form_elicitation(client_capabilities: Any) -> bool:
    """Return True when the client advertises form-based elicitation support."""
    if client_capabilities is None:
        return False
    elicitation = getattr(client_capabilities, "elicitation", None)
    if elicitation is None:
        return False
    form = getattr(elicitation, "form", None)
    return form is not None


def _client_supports_boolean_config(client_capabilities: Any) -> bool:
    """Return True when the client advertises boolean config-option support.

    Per the protocol, the agent may only include ``type: "boolean"`` entries
    in ``configOptions`` when the client declares ``session.configOptions
    .boolean`` in its capabilities.
    """
    if client_capabilities is None:
        return False
    session = getattr(client_capabilities, "session", None)
    if session is None:
        return False
    config_options = getattr(session, "config_options", None)
    if config_options is None:
        return False
    return getattr(config_options, "boolean", None) is not None


def _encode_cursor(offset: int) -> str:
    """Encode a page offset as an opaque base64 cursor token."""
    return base64.urlsafe_b64encode(
        json.dumps({"offset": offset}).encode("utf-8")
    ).decode("ascii")


def _decode_cursor(cursor: str | None) -> int:
    """Decode an opaque cursor token back to a page offset (0 for absent/invalid)."""
    if not cursor:
        return 0
    try:
        payload = json.loads(base64.urlsafe_b64decode(cursor.encode("ascii")))
        return max(0, int(payload.get("offset", 0)))
    except Exception:
        return 0


def _session_cwd_matches(session: SessionInfo, workdir: Path) -> bool:
    """Return True when a session's cwd is ``workdir`` or an immediate subdir.

    Used to keep sessions discovered at ``<cwd>/task.json`` (cwd == ``workdir``)
    and at ``<cwd>/<task_id>/task.json`` (cwd.parent == ``workdir``) when a
    ``cwd`` filter is applied to :meth:`AipyAcpAgent.list_sessions`.
    """
    cwd = Path(session.cwd).resolve()
    return cwd == workdir or cwd.parent == workdir


def _rebind_root_task_identity(
    task: Task, task_id: str, workdir: Path, storage_dir: Path | None = None
) -> None:
    """Rebind the root task's task_id / cwd to externally supplied values.

    Only allowed on the root task (``parent is None``). In v0.5 the task
    working directory is ``task.cwd`` (derived from the manager cwd at
    construction), so we override it to honor the client-supplied ``cwd``.
    """
    if task.parent is not None:
        raise ValueError("Only root task identity can be rebound")
    task_id = str(task_id or "").strip()
    if not task_id:
        raise ValueError("task_id is required")

    task.data.id = task_id
    task.task_id = task_id
    task.cwd = workdir
    task.storage_dir = storage_dir or workdir
    task.shared_dir = workdir / "shared"
    task.log = task.create_logger()


_PROVIDER_KEY_ALIASES = {
    "apiKey": "api_key",
    "baseUrl": "base_url",
    "baseURL": "base_url",
    "extraFields": "extra_fields",
    "fastModel": "fast_model",
    "chatModel": "chat_model",
    "isCustom": "is_custom",
    "channelType": "channel_type",
    "maxTokens": "max_tokens",
    "maxCompletionTokens": "max_completion_tokens",
    "providerId": "provider_id",
    "tlsVerify": "tls_verify",
}

_DESKTOP_PROVIDER_META_KEYS = frozenset(
    {
        "id",
        "provider_id",
        "fast_model",
        "chat_model",
        "is_custom",
        "channel_type",
        "max_completion_tokens",
    }
)

_CUSTOM_PROVIDER_HEADER = "x-custom-conf-id"


def _provider_id_from_payload(provider: Any) -> int | None:
    if not isinstance(provider, dict):
        return None

    raw_provider_id = provider.get("provider_id")
    if raw_provider_id is None:
        raw_provider_id = provider.get("providerId")
    if raw_provider_id is None or isinstance(raw_provider_id, bool):
        return None
    try:
        return int(raw_provider_id)
    except (TypeError, ValueError):
        return None


def _sync_provider_extra_headers(task: Task, provider: Any) -> None:
    extra_headers = getattr(getattr(task, "client", None), "extra_headers", None)
    if not isinstance(extra_headers, dict):
        return

    provider_id = _provider_id_from_payload(provider)
    if provider_id is not None and provider_id > 0:
        extra_headers[_CUSTOM_PROVIDER_HEADER] = str(provider_id)
    elif extra_headers.get(_CUSTOM_PROVIDER_HEADER):
        extra_headers.pop(_CUSTOM_PROVIDER_HEADER)


def _is_trustoken_provider(
    name: str, provider: dict[str, Any], cfg: dict[str, Any]
) -> bool:
    kind = str(cfg.get("type") or provider.get("type") or "").lower()
    provider_name = str(name or provider.get("name") or "").lower()
    base_url = str(cfg.get("base_url") or provider.get("base_url") or "").lower()
    return kind == "trust" or provider_name == "trustoken" or "trustoken" in base_url


def _trustoken_mcp_settings_patch(
    name: str, provider: dict[str, Any], cfg: dict[str, Any]
) -> dict[str, Any] | None:
    if not _is_trustoken_provider(name, provider, cfg):
        return None

    api_key = cfg.get("api_key") or provider.get("api_key") or provider.get("apiKey")
    if not api_key:
        return None

    trustoken_cfg = {
        "api_key": api_key,
        "type": cfg.get("type") or provider.get("type") or "trust",
    }
    base_url = (
        cfg.get("base_url") or provider.get("base_url") or provider.get("baseUrl")
    )
    if base_url:
        trustoken_cfg["base_url"] = base_url
    model = cfg.get("model") or provider.get("model")
    if model:
        trustoken_cfg["model"] = model
    return {"llm": {"trustoken": trustoken_cfg}}


def _normalize_provider_config(provider: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    name = provider.get("name")
    if not name:
        raise ValueError("provider.name is required")

    cfg: dict[str, Any] = {}
    raw_params = None
    raw_extra_fields = None

    for key, value in provider.items():
        if key == "name":
            continue
        normalized_key = _PROVIDER_KEY_ALIASES.get(key, key)
        if normalized_key in _DESKTOP_PROVIDER_META_KEYS:
            continue
        if normalized_key == "params":
            raw_params = value
            continue
        if normalized_key == "extra_fields":
            raw_extra_fields = value
            continue
        cfg[normalized_key] = value

    if raw_extra_fields is not None:
        if not isinstance(raw_extra_fields, dict):
            raise ValueError("provider.extra_fields must be an object")
        cfg["extra_fields"] = dict(raw_extra_fields)

    if raw_params is not None:
        if not isinstance(raw_params, dict):
            raise ValueError("provider.params must be an object")
        if raw_params:
            extra_fields = cfg.get("extra_fields")
            if extra_fields is None:
                extra_fields = {}
            elif not isinstance(extra_fields, dict):
                raise ValueError("provider.extra_fields must be an object")
            cfg["extra_fields"] = {**raw_params, **extra_fields}

    cfg.setdefault("enable", True)
    return name, cfg


def _deep_merge(target, patch: dict[str, Any]) -> None:
    """Recursively merge ``patch`` into ``target``.

    ``target`` may be a dynaconf ``Settings`` (implementing ``__setitem__`` /
    ``get``) or a plain dict. Leaf nodes are overwritten; sub-dicts are merged
    recursively.
    """
    for key, value in patch.items():
        existing = None
        try:
            existing = target.get(key)
        except Exception:
            existing = None
        if isinstance(value, dict) and isinstance(existing, dict):
            _deep_merge(existing, value)
        else:
            try:
                target[key] = value
            except Exception:
                setattr(target, key, value)


def step_summary(step) -> dict[str, Any]:
    """Build a compact step summary for the ACP prompt response field_meta."""
    if step is None:
        return {}
    get_summary = getattr(step, "get_summary", None)
    if callable(get_summary):
        try:
            return get_summary()
        except Exception:
            pass

    summary = dict(getattr(step, "_summary", None) or {})
    # 归一化后的 token 字段（含缓存/推理）确保存在
    for key in TOKEN_USAGE_KEYS:
        summary.setdefault(key, 0)

    start_time = summary.get('start_time')
    end_time = summary.get('end_time')
    if start_time is None:
        elapsed_time = 0
    else:
        effective_end = end_time if end_time is not None else time.time()
        elapsed_time = max(0, int(effective_end - start_time))

    step_data = getattr(step, "data", None)
    rounds = len(getattr(step_data, "rounds", None) or [])

    summary['elapsed_time'] = elapsed_time
    summary['rounds'] = rounds
    summarys = (
        "{rounds} | {elapsed_time}s | Tokens: {total_tokens}"
        " (⇧{input_tokens} + ⇩{output_tokens})".format(**summary)
    )
    summary['summary'] = summarys
    return summary


def _setting(settings: Any, key: str, default: Any = None) -> Any:
    """Read a setting from a dict-like or attribute-style settings object."""
    if settings is None:
        return default
    try:
        if hasattr(settings, "get"):
            value = settings.get(key, default)
            if value is not None:
                return value
    except Exception:
        pass
    return getattr(settings, key, default)


def _apply_model_choice(task: Any, value: str, config_dir: Any = None) -> str:
    """Switch the session's model (catalog hit) or provider name.

    Returns ``"model"`` or ``"provider"``; raises ``invalid_params`` otherwise.
    """
    value = value.strip()
    client = getattr(getattr(task, "client", None), "current", None)
    models = models_for_client(client) if client is not None else []
    if models and value in models:
        client.config.model = value
        persist_model(config_dir, getattr(client, "name", "") or "", value)
        sync = getattr(task, "_sync_context_window", None)
        if callable(sync):
            try:
                sync()
            except Exception:
                pass
        return "model"
    if task.use(value):
        get_catalog().invalidate()
        return "provider"
    raise acp.RequestError.invalid_params(f"unknown model or provider {value!r}")


class AipyAcpAgent(acp.Agent):
    """Bridges the ACP protocol to aipy's Task engine.

    Each ACP session maps 1:1 to an aipy ``Task`` instance, which provides
    automatic multi-turn context. ``Task.run`` is blocking, so it runs inside
    ``asyncio.to_thread`` while the asyncio loop keeps handling notifications
    and concurrent sessions.
    """

    def __init__(self, settings):
        self._settings = settings
        self._runtime = TaskManager(settings, display_manager=None)
        self._sessions: dict[str, Task] = {}
        self._session_locks: dict[str, asyncio.Lock] = {}
        self._cancelled: set[str] = set()
        self._conn: acp.Client | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        # Whether the connected client advertises form-based elicitation.
        self._elicitation_supported = False
        # Whether the connected client supports boolean session config options.
        self._boolean_config_supported = False
        self._slash_runner = SlashCommandRunner(self._runtime, settings)
        self._log = logger.bind(src="acp.agent")

        # Whole-turn guard (xero8): a hung LLM call must not run forever.
        self._prompt_timeout = get_prompt_timeout(
            _setting(settings, "acp_prompt_timeout")
        )
        config_dir = _setting(settings, "config_dir")
        self._prompt_recorder = PromptRecorder(
            Path(config_dir) / "log" / "acp_prompt.log" if config_dir else None
        )
        self._log.info(
            "ACP prompt guard armed: {}s -> {}",
            self._prompt_timeout,
            getattr(self._prompt_recorder.path, "as_posix", lambda: "off")(),
        )

    def _new_root_task(self, task_id: str | None = None) -> Task:
        """Create a root task; use ``task_id`` when provided, else generate one."""
        if not task_id:
            return self._runtime.new_task()
        data = TaskData(id=task_id)
        data.depth = 1
        task = Task(self._runtime, data=data)
        self._runtime.tasks.append(task)
        return task

    def _load_session_task(
        self,
        session_id: str,
        cwd: Path | None = None,
        storage_dir: Path | None = None,
    ) -> Task | None:
        """Load a task by id from disk; ``None`` when not found.

        ACP rebinds ``task.cwd`` to the client working directory, so a session's
        ``task.json`` lives directly in that directory (``<cwd>/task.json``), or
        in ``storage_dir`` if a separated storage layout is used.
        """
        try:
            task = self._sessions.get(session_id)
            if task is not None:
                return task
        except Exception:
            pass

        candidates: list[Path] = []
        if storage_dir is not None:
            candidates.append(storage_dir / "task.json")
        if cwd is not None:
            candidates.append(cwd / "task.json")
        work_home = getattr(self._runtime, "cwd", None) or Path.cwd()
        if work_home.is_dir():
            candidates.extend(
                candidate / "task.json"
                for candidate in sorted(work_home.iterdir())
                if candidate.is_dir()
            )

        for task_json in candidates:
            if not task_json.exists():
                continue
            try:
                with open(task_json, "r", encoding="utf-8") as f:
                    payload = json.load(f)
            except Exception:
                continue
            if payload.get("id") == session_id:
                loaded = self._runtime.load_task(task_json)
                if loaded is not None and storage_dir is not None:
                    loaded.storage_dir = storage_dir
                return loaded
        return None

    # ------------------------------------------------------------------ wiring
    def on_connect(self, conn: acp.Client) -> None:
        """Called by the SDK once the connection is established.

        Remembers the client handle and the main event loop; the loop handle is
        needed by the observer to invoke coroutines from the worker thread.
        """
        self._conn = conn
        self._loop = asyncio.get_running_loop()
        self._log.info("ACP client connected")

    # ------------------------------------------------------------ initialize
    async def initialize(
        self,
        protocol_version: int,
        client_capabilities=None,
        client_info=None,
        **kwargs: Any,
    ) -> InitializeResponse:
        """Protocol handshake: negotiate the version and declare capabilities.

        Only declares implemented capabilities: ``load_session`` and image /
        embedded_context inputs. MCP/HTTP/SSE servers are accepted via
        ``mcp_servers``; sessions can be listed and closed.
        """
        agreed = min(protocol_version, _PROTOCOL_VERSION)
        self._elicitation_supported = _client_supports_form_elicitation(
            client_capabilities
        )
        if self._elicitation_supported:
            self._log.info("Client supports form elicitation")
        self._boolean_config_supported = _client_supports_boolean_config(
            client_capabilities
        )
        return InitializeResponse(
            protocol_version=agreed,
            agent_capabilities=AgentCapabilities(
                load_session=True,
                prompt_capabilities=PromptCapabilities(
                    image=True, audio=False, embedded_context=True
                ),
                mcp_capabilities=McpCapabilities(http=True, sse=True),
                session_capabilities=SessionCapabilities(
                    list=SessionListCapabilities(),
                    close=SessionCloseCapabilities(),
                    resume=SessionResumeCapabilities(),
                    delete=SessionDeleteCapabilities(),
                ),
            ),
            agent_info=Implementation(
                name="aipyapp", title="aipyapp", version=str(__version__)
            ),
            auth_methods=[],
        )

    # ------------------------------------------------------------- new_session
    async def new_session(
        self,
        cwd: str,
        mcp_servers=None,
        additional_directories: list[str] | None = None,
        **kwargs: Any,
    ) -> NewSessionResponse:
        """Create a new ACP session: one session ↔ one aipy ``Task``.

        Callers may pass an external task id via ``_meta.aipy.task_id``; when
        absent a random id is generated. The root task ``cwd`` prefers
        ``_meta.aipy.cwd``, falling back to the top-level ``cwd``.
        """
        try:
            meta = extract_meta(kwargs)
        except ValueError as e:
            raise acp.RequestError.invalid_params(str(e)) from e

        effective_cwd = meta.cwd if meta and meta.cwd else cwd
        cwd_path = self._resolve_workdir(effective_cwd)
        storage_path = (
            self._resolve_workdir(meta.storage_dir)
            if meta and meta.storage_dir
            else None
        )

        task_id = meta.task_id if meta and meta.task_id else None
        task = await asyncio.to_thread(self._new_root_task, task_id)
        try:
            rebind_kwargs = {"storage_dir": storage_path} if storage_path is not None else {}
            _rebind_root_task_identity(
                task, task_id or task.task_id, cwd_path, **rebind_kwargs
            )
        except ValueError as e:
            raise acp.RequestError.invalid_params(str(e)) from e
        self._sessions[task.task_id] = task
        self._session_locks.setdefault(task.task_id, asyncio.Lock())
        self._install_user_input_provider(task)
        self._log.info(
            "ACP session created", session_id=task.task_id, cwd=str(cwd_path)
        )

        if meta is not None:
            self._apply_session_meta(task, meta)

        try:
            await asyncio.to_thread(configure_mcp_servers, task, mcp_servers)
        except Exception as e:
            self._log.exception("Failed to register mcp_servers")
            raise acp.RequestError.invalid_params(f"invalid mcp_servers: {e}") from e

        config_options = build_config_options(
            task,
            boolean_supported=self._boolean_config_supported,
            mcp=getattr(task, "mcp", None) or self._runtime.mcp,
            agent_service=self._runtime.role_manager,
        )
        await self._send_available_commands(task.task_id)
        return NewSessionResponse(
            session_id=task.task_id, config_options=config_options or None
        )

    # ------------------------------------------------------------ load_session
    async def load_session(
        self,
        cwd: str,
        session_id: str,
        mcp_servers=None,
        additional_directories: list[str] | None = None,
        **kwargs: Any,
    ) -> LoadSessionResponse | None:
        """Resume an existing session, replaying historical events before replying.

        Steps:
          1. Validate and resolve the working directory (prefer ``_meta.aipy.cwd``).
          2. Load the Task from disk (if present); if loading fails, create a
             new root task with ``session_id``.
          3. Rebind the task identity (cwd updated to the current cwd).
          4. Replay historical events for existing sessions, then reply.
        """
        if self._conn is None or self._loop is None:
            raise acp.RequestError.internal_error("ACP connection not ready")

        try:
            meta = extract_meta(kwargs)
        except ValueError as e:
            raise acp.RequestError.invalid_params(str(e)) from e

        effective_cwd = meta.cwd if meta and meta.cwd else cwd
        cwd_path = self._resolve_workdir(effective_cwd)
        storage_path = (
            self._resolve_workdir(meta.storage_dir)
            if meta and meta.storage_dir
            else None
        )

        loaded_from_storage = True
        task = None
        try:
            load_kwargs = {"storage_dir": storage_path} if storage_path is not None else {}
            task = await asyncio.to_thread(
                self._load_session_task, session_id, cwd_path, **load_kwargs
            )
        except Exception as e:
            loaded_from_storage = False
            self._log.warning(
                "Failed to load session, creating a new task",
                session_id=session_id,
                reason=str(e),
            )
        if task is None:
            loaded_from_storage = False
            task = await asyncio.to_thread(self._new_root_task, session_id)

        try:
            rebind_kwargs = {"storage_dir": storage_path} if storage_path is not None else {}
            _rebind_root_task_identity(
                task, session_id, cwd_path, **rebind_kwargs
            )
        except ValueError as e:
            raise acp.RequestError.invalid_params(str(e)) from e
        self._sessions[task.task_id] = task
        self._session_locks.setdefault(task.task_id, asyncio.Lock())
        self._install_user_input_provider(task)

        if meta is not None:
            self._apply_session_meta(task, meta)

        # 按 CLI 下发的历史截断步骤。与 CLI 的分工：CLI 在编辑/清空事件时已经直接截断磁盘上的 task.json
        # （executor/aipyapp 的 truncateAipyappTaskJSON）并关闭 executor 会话，磁盘上的步骤通常已经是对的；
        # 这里补的是进程里已经加载的 Task——_load_session_task 优先返回 self._sessions 里的那个，不会重读磁盘，
        # 它的步骤还停留在编辑之前。两边用同一条规则，必须保持一致：保留的每条用户输入对应一个步骤，按数量保留，
        # 末尾那条还没有答复的用户输入不算。
        # 已知的前提与失效方式：规则假定「用户输入数 == 步骤数」。某轮若在 CLI 记下用户输入之后、送到 aipyapp 之前
        # 就失败（智能体不可用、元数据出错……），用户输入会比步骤多一条，之后编辑时多保留一步该删掉的旧上下文；
        # CLI 若将来引入删除用户输入的历史压缩，则会反过来删掉最新的步骤。更稳的做法是按用户消息 ID 与步骤的
        # initial_instruction.id 对应（需要 CLI 在 prompt 里带上消息 ID，并同步改 truncateAipyappTaskJSON）。
        if meta and meta.history is not None:
            prompt_events = [
                ev for ev in meta.history
                if isinstance(ev, dict) and (
                    ev.get("method") == "session/prompt"
                    or ev.get("track") == "user"
                )
            ]
            retain_steps = len(prompt_events)
            if meta.history and isinstance(meta.history[-1], dict) and (
                meta.history[-1].get("method") == "session/prompt"
                or meta.history[-1].get("track") == "user"
            ):
                retain_steps = max(0, len(prompt_events) - 1)
            if len(task.steps) > retain_steps:
                await asyncio.to_thread(task.truncate_steps, retain_steps)

        try:
            await asyncio.to_thread(configure_mcp_servers, task, mcp_servers)
        except Exception as e:
            self._log.exception("Failed to register mcp_servers on load")
            raise acp.RequestError.invalid_params(f"invalid mcp_servers: {e}") from e

        # ACP requires load_session to replay history; the desktop client can
        # disable this explicitly to avoid re-inserting already-stored events.
        if loaded_from_storage and (meta is None or meta.replay_events is not False):
            await self._replay_events(task, task.task_id)

        await self._send_available_commands(task.task_id)
        return LoadSessionResponse(
            config_options=build_config_options(
                task,
                boolean_supported=self._boolean_config_supported,
                mcp=getattr(task, "mcp", None) or self._runtime.mcp,
                agent_service=self._runtime.role_manager,
            )
            or None
        )

    # ----------------------------------------------------------------- prompt
    async def prompt(
        self, session_id: str, prompt: list, **kwargs: Any
    ) -> PromptResponse:
        lock = self._session_locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            return await self._prompt_locked(prompt, session_id, **kwargs)

    async def _prompt_locked(
        self, prompt: list, session_id: str, **kwargs: Any
    ) -> PromptResponse:
        """Handle one turn of user input, drive the Task, and return the stop reason.

        Steps:
          1. Validate the session.
          2. Convert ACP ``ContentBlock`` values into an aipy instruction string
             (materializing non-text blocks onto disk when needed).
          3. Temporarily attach an :class:`ACPObserver` for event forwarding,
             scoped to this turn only.
          4. Run the synchronous ``Task.run`` in a thread pool; exceptions are
             reported as ``[error]`` messages.
          5. Return ``cancelled`` / ``end_turn`` depending on whether a
             ``cancel`` request arrived.
        """
        if self._conn is None or self._loop is None:
            raise acp.RequestError.internal_error("ACP connection not ready")

        task = self._sessions.get(session_id)
        if task is None:
            raise acp.RequestError.invalid_params(f"Unknown session: {session_id}")

        # Ensure the upload directory exists (multimodal resources are written there).
        task.cwd.mkdir(parents=True, exist_ok=True)

        try:
            instruction = prompt_blocks_to_instruction(prompt, task.cwd)
        except Exception as e:
            self._log.exception("Failed to convert prompt blocks")
            raise acp.RequestError.invalid_params(f"Invalid prompt content: {e}") from e

        if not instruction:
            return PromptResponse(stop_reason="end_turn")

        # The client may pass a custom prompt string via ``_meta.aipy
        # .system_prompt_ext``; append it to the system prompt for this turn.
        try:
            meta = extract_meta(kwargs)
        except ValueError as e:
            self._log.warning(
                "Invalid _meta in prompt request", session_id=session_id, reason=str(e)
            )
            meta = None
        if meta is not None and meta.system_prompt_ext is not None:
            chat_message = build_system_prompt_with_ext(task, meta.system_prompt_ext)
            replace_system_message(task, chat_message)

        # The client may pass the user message UUID via ``_meta.messageId``;
        # otherwise generate one.
        message_id: str = kwargs.get("messageId") or str(uuid.uuid4())

        # Slash commands are sent as regular prompts prefixed with ``/``; route
        # them to the command system instead of the LLM.
        try:
            if is_slash_command(instruction, self._slash_runner.command_names()):
                return await self._run_slash_command(
                    task, session_id, instruction, message_id
                )
        except Exception:
            self._log.exception("Slash command detection failed")

        # Attach a per-turn event observer; removed in finally to avoid replaying
        # across turns.
        observer = ACPObserver(
            self._conn, session_id, self._loop, user_message_id=message_id, task=task
        )
        task.event_bus.add_listener(observer)
        self._cancelled.discard(session_id)

        started_at = time.monotonic()
        stop_reason = "end_turn"
        timed_out = False
        error_text: str | None = None
        try:
            try:
                # Task.run is a synchronous blocking call; offload it to a
                # thread pool and bound the whole turn (xero8), so a hung LLM
                # request cannot run until the client kills the process.
                await run_guarded(
                    task.run,
                    args=(instruction,),
                    timeout=self._prompt_timeout,
                    on_timeout=lambda: self._on_prompt_timeout(session_id, task),
                )
            except PromptTimeoutError:
                timed_out = True
                stop_reason = "cancelled"
                self._log.warning(
                    "Prompt timed out for session {} after {}s",
                    session_id,
                    self._prompt_timeout,
                )
                try:
                    await self._conn.session_update(
                        session_id,
                        AgentMessageChunk(
                            session_update="agent_message_chunk",
                            content=text_block(
                                f"[timeout] 本轮执行超过 {self._prompt_timeout:.0f}s 未结束，"
                                "已中止本轮；任务状态已保存，可直接发送新消息继续。"
                            ),
                            field_meta={"messageId": str(uuid.uuid4())},
                        ),
                    )
                except Exception:
                    pass
            except Exception as e:
                stop_reason = "error"
                error_text = str(e)
                self._log.exception("Task.run failed for session {}", session_id)
                try:
                    error_msg_id = str(uuid.uuid4())
                    await self._conn.session_update(
                        session_id,
                        AgentMessageChunk(
                            session_update="agent_message_chunk",
                            content=text_block(f"[error] {e}"),
                            field_meta={"messageId": error_msg_id},
                        ),
                    )
                except Exception:
                    pass
        finally:
            try:
                task.event_bus.remove_listener(observer)
            except Exception:
                pass
            await observer.aclose()
            try:
                model = task.client.current.model
            except Exception:
                model = None
            self._prompt_recorder.record(
                session_id=session_id,
                model=model,
                instruction=instruction[:160],
                elapsed=round(time.monotonic() - started_at, 2),
                timeout=self._prompt_timeout,
                stop_reason=stop_reason,
                timed_out=timed_out,
                error=error_text,
            )

        last_step = task.steps[-1] if task.steps else None
        try:
            summary = step_summary(last_step) if last_step else None
        except Exception:
            self._log.exception("Failed to build prompt summary")
            summary = None
        summary_text = (
            f"{T('End processing instruction')} {summary.get('summary')}"
            if summary
            else ""
        )

        if session_id in self._cancelled:
            self._cancelled.discard(session_id)
            return PromptResponse(
                stop_reason="cancelled",
                field_meta={"userMessageId": message_id, "summary": summary_text},
            )
        return PromptResponse(
            stop_reason="end_turn",
            field_meta={"userMessageId": message_id, "summary": summary_text},
        )

    # ----------------------------------------------------------------- cancel
    def _on_prompt_timeout(self, session_id: str, task: Any) -> None:
        """Turn-guard hook: mark the turn cancelled and ask the task to stop."""
        self._cancelled.add(session_id)
        try:
            task.stop()
        except Exception:
            self._log.exception("Failed to stop task after prompt timeout")

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        """Handle a client cancel request: mark + call ``Task.stop()``.

        The mark lets a subsequent ``prompt`` return distinguish "cancelled"
        in its ``stop_reason``.
        """
        self._log.info("Cancel requested for session {}", session_id)
        self._cancelled.add(session_id)
        task = self._sessions.get(session_id)
        if task is not None:
            try:
                task.stop()
            except Exception:
                self._log.exception("Failed to stop task")

    # ------------------------------------------------------ session list/close
    async def list_sessions(
        self, cwd: str | None = None, cursor: str | None = None, **kwargs: Any
    ) -> ListSessionsResponse:
        """List known ACP sessions: active in-memory sessions plus saved sessions.

        Saved sessions are discovered by scanning the on-disk work home
        (``<work_home>/<task_id>/task.json``), so sessions survive agent
        restarts. When a ``cwd`` filter is given, its own ``task.json`` and the
        ``task.json`` files of its immediate sub-directories are scanned, so
        both the ``<cwd>/task.json`` and ``<cwd>/<task_id>/task.json`` layouts
        are covered. Supports opaque cursor-based pagination.
        """
        sessions: dict[str, SessionInfo] = {}

        # 1) Active in-memory sessions (accurate cwd / title).
        for session_id, task in self._sessions.items():
            sessions[session_id] = SessionInfo(
                session_id=session_id,
                cwd=str(task.cwd),
                title=getattr(task, "instruction", None),
                updated_at=self._task_updated_at(task),
            )

        # 2) Saved sessions persisted on disk. ACP rebinds task.cwd to the
        #    client working directory, so a saved session's task.json lives
        #    directly in that directory (``<cwd>/task.json``). When a ``cwd``
        #    filter is given we also scan its immediate sub-directories
        #    (``<cwd>/<task_id>/task.json``); otherwise scan the current
        #    workdir for the standard layout ``<workdir>/<task_id>/task.json``.
        filter_path = self._resolve_workdir(cwd) if cwd else None
        if filter_path is not None:
            self._collect_saved_session(filter_path, sessions)
            for candidate in sorted(filter_path.iterdir()):
                if not candidate.is_dir():
                    continue
                self._collect_saved_session(candidate, sessions)
        else:
            self._scan_current_workdir_sessions(sessions)

        all_sessions = list(sessions.values())
        if filter_path is not None:
            all_sessions = [
                s for s in all_sessions if _session_cwd_matches(s, filter_path)
            ]

        all_sessions.sort(
            key=lambda s: (s.updated_at or "", s.session_id), reverse=True
        )

        offset = _decode_cursor(cursor)
        page = all_sessions[offset : offset + _SESSION_LIST_PAGE_SIZE]
        next_cursor = None
        if offset + _SESSION_LIST_PAGE_SIZE < len(all_sessions):
            next_cursor = _encode_cursor(offset + _SESSION_LIST_PAGE_SIZE)

        return ListSessionsResponse(sessions=page, next_cursor=next_cursor)

    @staticmethod
    def _task_updated_at(task: Task) -> str | None:
        """Best-effort ``updated_at`` for a live task: last step end time."""
        steps = getattr(task, "steps", None) or []
        if not steps:
            return None
        last = steps[-1]
        data = getattr(last, "data", None)
        end_time = getattr(data, "end_time", None) if data is not None else None
        start_time = getattr(data, "start_time", None) if data is not None else None
        ts = end_time or start_time
        return _iso8601(ts) if ts else None

    @staticmethod
    def _collect_saved_session(cwd: Path, sessions: dict[str, SessionInfo]) -> None:
        """Scan ``<cwd>/task.json`` and add it to ``sessions`` when present.

        The session's reported ``cwd`` is the real working directory (the
        directory that holds its ``task.json``).
        """
        task_json = cwd / "task.json"
        if not task_json.exists():
            return
        try:
            with open(task_json, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception:
            return
        tid = payload.get("id")
        if not tid or tid in sessions:
            return
        steps = payload.get("steps") or []
        instruction = None
        if steps and isinstance(steps[0], dict):
            instruction = steps[0].get("instruction")
        updated_at = None
        if steps and isinstance(steps[-1], dict):
            for key in ("end_time", "start_time"):
                ts = steps[-1].get(key)
                if ts:
                    updated_at = _iso8601(ts)
                    break
        sessions[tid] = SessionInfo(
            session_id=tid,
            cwd=str(cwd.resolve()),
            title=instruction,
            updated_at=updated_at,
        )

    def _scan_current_workdir_sessions(self, sessions: dict[str, SessionInfo]) -> None:
        """Collect saved sessions stored under the current workdir.

        Scans ``<workdir>/<task_id>/task.json`` for every sub-directory of the
        current workdir (the task manager's work home, falling back to the
        process cwd), reading each task's data to build the session list.
        """
        work_home = Path(getattr(self._runtime, "cwd", None) or Path.cwd())
        if not work_home.is_dir():
            return
        for candidate in sorted(work_home.iterdir()):
            if not candidate.is_dir():
                continue
            self._collect_saved_session(candidate, sessions)

    async def close_session(self, session_id: str, **kwargs: Any) -> None:
        """Close an ACP session and drop its in-memory task.

        Stops the running task first (so a dead-looping / streaming turn is
        halted), then finalizes and drops the in-memory task.
        """
        task = self._sessions.pop(session_id, None)
        self._session_locks.pop(session_id, None)
        self._cancelled.discard(session_id)
        if task is not None:
            try:
                # Signal the running worker thread to stop; the Step run loop
                # polls ``is_stopped()`` between rounds and breaks out.
                task.stop()
            except Exception:
                self._log.exception("Failed to stop closed session {}", session_id)
            try:
                task.done(interrupted=True, rename=False)
            except Exception:
                self._log.exception("Failed to finalize closed session {}", session_id)
            finally:
                try:
                    task._close_journal()
                except Exception:
                    pass
                if getattr(task, "_acp_mcp_owned", False) is True:
                    try:
                        await asyncio.to_thread(task.mcp._lazy_client.close)
                    except Exception:
                        self._log.exception("Failed to close session MCP {}", session_id)
        self._log.info("ACP session closed", session_id=session_id)

    async def delete_session(self, session_id: str, **kwargs: Any) -> None:
        """Delete an ACP session: stop + finalize it and remove its saved dir.

        In addition to what :meth:`close_session` does (stop the running task,
        finalize, drop the in-memory task), it also removes the on-disk saved
        ``task.json`` (and companion ``shared/`` dir) from the session's working
        directory, so it no longer appears in :meth:`list_sessions`.
        """
        task = self._sessions.pop(session_id, None)
        self._session_locks.pop(session_id, None)
        self._cancelled.discard(session_id)
        if task is not None:
            try:
                task.stop()
            except Exception:
                self._log.exception("Failed to stop deleted session {}", session_id)
            try:
                task.done(interrupted=True, rename=False)
            except Exception:
                self._log.exception("Failed to finalize deleted session {}", session_id)
            finally:
                try:
                    task._close_journal()
                except Exception:
                    pass

        task_dir = self._find_session_dir(session_id, task)
        if task_dir is not None and task_dir.is_dir():
            # Only remove this session's artifacts (task.json / task.log /
            # shared/), never the whole working directory which may hold the
            # user's own files.
            for name in ("task.json", "task.log", "shared"):
                path = task_dir / name
                try:
                    if path.is_dir():
                        shutil.rmtree(path)
                    elif path.exists():
                        path.unlink()
                except Exception:
                    self._log.exception("Failed to delete session artifact {}", path)
        self._log.info("ACP session deleted", session_id=session_id)

    def _find_session_dir(
        self, session_id: str, task: Task | None = None
    ) -> Path | None:
        """Return the directory holding a session's ``task.json`` (or None).

        Prefers the active task's cwd (which holds its ``task.json``), else
        scans the work home for ``<dir>/task.json`` whose ``id`` matches.
        """
        if task is not None:
            storage_dir = getattr(task, "storage_dir", None)
            if isinstance(storage_dir, (str, Path)) and (Path(storage_dir) / "task.json").exists():
                return Path(storage_dir)
            cwd = getattr(task, "cwd", None)
            if isinstance(cwd, (str, Path)) and (Path(cwd) / "task.json").exists():
                return Path(cwd)
        work_home = getattr(self._runtime, "cwd", None) or Path.cwd()
        if work_home.is_dir():
            for candidate in sorted(work_home.iterdir()):
                if not candidate.is_dir():
                    continue
                task_json = candidate / "task.json"
                if not task_json.exists():
                    continue
                try:
                    with open(task_json, "r", encoding="utf-8") as f:
                        payload = json.load(f)
                except Exception:
                    continue
                if payload.get("id") == session_id:
                    return candidate
        return None

    # ----------------------------------------------- unsupported protocol calls
    async def set_session_mode(
        self, session_id: str, mode_id: str, **kwargs: Any
    ) -> None:
        raise acp.RequestError.method_not_found("set_session_mode")

    async def set_config_option(
        self, config_id: str, session_id: str, value: str | bool, **kwargs: Any
    ) -> SetSessionConfigOptionResponse | None:
        """Change a session configuration option and return the full option state.

        Supported options:

        * ``model`` — per-session LLM switch via ``Task.use()`` (the same code
          path the interactive ``/llm use <provider>`` command uses).
        * ``mcp_sys`` / ``mcp_user`` — flip the global system / user MCP
          switches via :meth:`MCPToolManager.enable_sys_mcp` /
          ``enable_user_mcp`` (mirrors ``/mcp enable|disable --sys|--user``).
        * ``agent`` — switch the session's role via the role manager.
        """
        task = self._sessions.get(session_id)
        if task is None:
            raise acp.RequestError.invalid_params(f"Unknown session: {session_id}")

        if config_id == MODEL_CONFIG_ID:
            if not isinstance(value, str) or not value.strip():
                raise acp.RequestError.invalid_params(
                    f"config option {config_id!r} requires a non-empty string value"
                )
            config_dir = (
                self._settings.get('config_dir') if hasattr(self._settings, 'get') else None
            )
            await asyncio.to_thread(_apply_model_choice, task, value.strip(), config_dir)
        elif config_id in (MCP_SYS_CONFIG_ID, MCP_USER_CONFIG_ID):
            if not isinstance(value, bool):
                raise acp.RequestError.invalid_params(
                    f"config option {config_id!r} requires a boolean value"
                )
            mcp = getattr(task, "mcp", None) or getattr(self._runtime, "mcp", None)
            if mcp is None:
                raise acp.RequestError.invalid_params("MCP is not available")
            if config_id == MCP_SYS_CONFIG_ID:
                mcp.enable_sys_mcp(value)
            else:
                mcp.enable_user_mcp(value)
        elif config_id == AGENT_CONFIG_ID:
            if not isinstance(value, str) or not value.strip():
                raise acp.RequestError.invalid_params(
                    f"config option {config_id!r} requires a non-empty string value"
                )
            await asyncio.to_thread(self._set_agent_sync, task, value.strip())
        else:
            raise acp.RequestError.invalid_params(f"unknown config option: {config_id}")

        return SetSessionConfigOptionResponse(
            config_options=build_config_options(
                task,
                boolean_supported=self._boolean_config_supported,
                mcp=getattr(task, "mcp", None) or self._runtime.mcp,
                agent_service=self._runtime.role_manager,
            )
        )

    def _set_agent_sync(self, task: Task, name: str) -> None:
        """Switch the session's role (per-session scope)."""
        role_manager = self._runtime.role_manager
        if name not in getattr(role_manager, "roles", {}):
            raise acp.RequestError.invalid_params(f"unknown role {name!r}")
        role_manager.use(name)
        task.role = role_manager.current_role

    async def authenticate(self, method_id: str, **kwargs: Any) -> None:
        raise acp.RequestError.method_not_found("authenticate")

    async def fork_session(
        self,
        session_id: str,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers=None,
        **kwargs: Any,
    ) -> None:
        raise acp.RequestError.method_not_found("fork_session")

    async def resume_session(
        self,
        session_id: str,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers=None,
        **kwargs: Any,
    ) -> LoadSessionResponse | None:
        """Resume an existing session; equivalent to ``load_session``."""
        return await self.load_session(
            cwd=cwd, session_id=session_id, mcp_servers=mcp_servers, **kwargs
        )

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        return None

    # ============================================================ ext_method
    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """Handle custom JSON-RPC extension methods (client sends ``_<method>``).

        Supported methods:
          * ``aipy/reloadSettings``     — hot-reload settings (rebuild llm/roles/skills)
          * ``aipy/setProvider``        — switch LLM provider (session/runtime-level)
          * ``aipy/setSystemPromptExt`` — modify the session-level system_prompt_ext
          * ``aipy/toggleMcp``          — enable/disable the MCP global switch/servers
          * ``aipy/loadMcpServer``      — dynamically register a new MCP server
          * ``aipy/mcpListTools``       — refresh the MCP tool cache and return stats
        """
        p = params if isinstance(params, dict) else {}

        if method == "aipy/reloadSettings":
            patch = p.get("settings")
            if not isinstance(patch, dict):
                raise acp.RequestError.invalid_params(
                    "params.settings must be an object"
                )
            rebuild = p.get("rebuild")
            if rebuild is None:
                rebuild = ["llm", "roles", "skills"]
            if not isinstance(rebuild, list):
                raise acp.RequestError.invalid_params("params.rebuild must be a list")
            await asyncio.to_thread(self._reload_settings_sync, patch, rebuild)
            return {"ok": True, "status": self._runtime.get_status()}

        elif method == "aipy/setProvider":
            provider = p.get("provider")
            if provider is None:
                raise acp.RequestError.invalid_params("params.provider is required")
            session_id = p.get("session_id")
            result = await asyncio.to_thread(
                self._set_provider_sync, session_id, provider
            )
            return result

        elif method == "aipy/setSystemPromptExt":
            system_prompt_ext = p.get("system_prompt_ext", p.get("systemPromptExt"))
            if system_prompt_ext is None:
                system_prompt_ext = ""
            if not isinstance(system_prompt_ext, str):
                raise acp.RequestError.invalid_params(
                    "params.system_prompt_ext must be a string"
                )
            session_id = p.get("session_id")
            if not session_id or not isinstance(session_id, str):
                raise acp.RequestError.invalid_params("params.session_id is required")
            result = await asyncio.to_thread(
                self._set_system_prompt_ext_sync, session_id, system_prompt_ext
            )
            return result

        elif method == "aipy/toggleMcp":
            servers = p.get("servers")
            if not isinstance(servers, dict):
                raise acp.RequestError.invalid_params(
                    "params.servers must be an object"
                )
            session_id = p.get("session_id")
            result = await asyncio.to_thread(self._toggle_mcp_sync, session_id, servers)
            return result

        elif method == "aipy/loadMcpServer":
            name = p.get("name")
            if not name or not isinstance(name, str):
                raise acp.RequestError.invalid_params("params.name is required")
            config = p.get("config")
            if not isinstance(config, dict):
                raise acp.RequestError.invalid_params("params.config must be an object")
            session_id = p.get("session_id")
            result = await asyncio.to_thread(
                self._load_mcp_server_sync, session_id, name, config
            )
            return result

        elif method == "aipy/mcpListTools":
            session_id = p.get("session_id")
            result = await asyncio.to_thread(self._mcp_list_tools_sync, session_id)
            return result

        else:
            raise acp.RequestError.method_not_found(f"_{method}")

    def _reload_settings_sync(self, patch: dict[str, Any], rebuild: list[str]) -> None:
        """Synchronously hot-reload settings; call from a thread pool."""
        runtime = self._runtime
        _deep_merge(runtime.settings, patch)

        if "llm" in rebuild:
            runtime.client_manager = ClientManager(
                runtime.settings.llm, max_tokens=runtime.settings.get("max_tokens")
            )
            # Active tasks still reference the old client_manager / client;
            # refresh them against the new manager.
            for task in self._sessions.values():
                task.client_manager = runtime.client_manager
                task.client = Client(task)
        if "roles" in rebuild:
            runtime.role_manager.load_roles()
        if "skills" in rebuild:
            if runtime.skill_registry is not None:
                runtime.skill_registry.init()
        if "mcp" in rebuild:
            self._reload_mcp_manager_sync()

    def _reload_mcp_manager_sync(self):
        """Rebuild runtime MCP without replacing ACP-owned session managers."""
        old_mcp = getattr(self._runtime, "mcp", None)
        old_status = dict(getattr(old_mcp, "_server_status", None) or {})
        old_sys_enabled = bool(getattr(old_mcp, "_sys_mcp_enabled", False))
        old_user_enabled = bool(getattr(old_mcp, "_user_mcp_enabled", False))

        self._runtime.mcp = MCPToolManager(self._runtime.settings)
        mcp = self._runtime.mcp

        server_status = getattr(mcp, "_server_status", None)
        if not isinstance(server_status, dict):
            server_status = {}
            mcp._server_status = server_status

        if old_status:
            for name in list(server_status):
                server_status[name] = old_status.get(name, False)
            mcp._sys_mcp_enabled = old_sys_enabled and any(
                server_status.get(name, False) for name in getattr(mcp, "sys_mcp", {})
            )
            mcp._user_mcp_enabled = old_user_enabled and any(
                server_status.get(name, False) for name in getattr(mcp, "user_mcp", {})
            )
        elif self._sessions:
            for name in list(server_status):
                server_status[name] = False
            mcp._sys_mcp_enabled = False
            mcp._user_mcp_enabled = False

        for task in self._sessions.values():
            if getattr(task, "_acp_mcp_owned", False) is not True:
                task.mcp = mcp
        return mcp

    def _get_mcp_sync(self, session_id: str | None = None):
        if session_id is None:
            return self._runtime.mcp
        task = self._sessions.get(session_id)
        if task is None:
            raise acp.RequestError.invalid_params(f"Unknown session: {session_id}")
        return task.mcp

    def _set_provider_sync(
        self, session_id: str | None, provider: Any
    ) -> dict[str, Any]:
        """Switch the LLM provider.

        * With ``session_id`` → only that task's client_manager / client change
          (session-level isolation).
        * Without ``session_id`` → change ``runtime.client_manager`` (affects
          future tasks; existing tasks unchanged).

        A dict ``provider`` creates a fresh client on the fly and switches;
        a str only switches to an existing client.
        """
        task = None
        if session_id is not None:
            task = self._sessions.get(session_id)
            if task is None:
                raise acp.RequestError.invalid_params(f"Unknown session: {session_id}")
            cm = task.client_manager
            use_fn = task.client.use
        else:
            cm = self._runtime.client_manager
            use_fn = cm.use

        if isinstance(provider, dict):
            try:
                name, cfg = _normalize_provider_config(provider)
            except ValueError as e:
                raise acp.RequestError.invalid_params(str(e)) from e
            try:
                client = cm._create_client(name, cfg)
            except Exception as e:
                raise acp.RequestError.invalid_params(
                    f"create provider failed: {e}"
                ) from e
            if client is None or not client.usable():
                raise acp.RequestError.invalid_params(
                    f"provider {name!r} is not usable"
                )
            cm.clients[name] = client
            if not use_fn(name):
                raise acp.RequestError.invalid_params(
                    f"failed to switch to provider {name!r}"
                )
            mcp_settings_patch = _trustoken_mcp_settings_patch(name, provider, cfg)
            if mcp_settings_patch is not None:
                _deep_merge(self._runtime.settings, mcp_settings_patch)
                self._reload_mcp_manager_sync()
        elif isinstance(provider, str):
            name = provider
            if not use_fn(name):
                raise acp.RequestError.invalid_params(f"unknown provider {name!r}")
        else:
            raise acp.RequestError.invalid_params("provider must be a string or object")

        if task is not None:
            _sync_provider_extra_headers(task, provider)
            # Persist the active LLM in the task data so saved sessions reflect
            # the provider that was actually used (best-effort; v0.5 TaskData
            # has no dedicated fields, so this is a soft no-op).
            try:
                task.data.llm = task.client.name
                task.data.model = (
                    task.client.current.model
                    if getattr(task.client, "current", None) is not None
                    else None
                )
            except Exception:
                self._log.debug("Failed to persist provider into task data")

        return {"ok": True, "provider": name}

    def _set_system_prompt_ext_sync(
        self, session_id: str, system_prompt_ext: str
    ) -> dict[str, Any]:
        """Rebuild the first system message of the given session, replacing
        the system-prompt extension."""
        task = self._sessions.get(session_id)
        if task is None:
            raise acp.RequestError.invalid_params(f"Unknown session: {session_id}")

        chat_message = build_system_prompt_with_ext(task, system_prompt_ext)
        replace_system_message(task, chat_message)
        return {"ok": True, "system_prompt_ext": system_prompt_ext}

    def _toggle_mcp_sync(
        self, session_id: str | None, servers: dict[str, bool]
    ) -> dict[str, Any]:
        """Enable or disable the given MCP servers in bulk.

        Session-scoped changes only affect that session's manager.
        """
        if session_id is not None:
            task = self._sessions.get(session_id)
            if task is None:
                raise acp.RequestError.invalid_params(f"Unknown session: {session_id}")
            mcp = task.mcp
        else:
            mcp = self._runtime.mcp

        unknown = [s for s in servers if s not in mcp.mcp_servers]
        if unknown:
            raise acp.RequestError.invalid_params(f"Unknown MCP server(s): {unknown!r}")
        server_status = getattr(mcp, "_server_status", None)
        if not isinstance(server_status, dict):
            server_status = {}
            mcp._server_status = server_status
        for name, state in servers.items():
            server_status[name] = bool(state)

        sys_mcp = getattr(mcp, "sys_mcp", {})
        user_mcp = getattr(mcp, "user_mcp", {})
        if isinstance(sys_mcp, dict):
            mcp._sys_mcp_enabled = any(
                server_status.get(name, False) for name in sys_mcp
            )
        if isinstance(user_mcp, dict):
            mcp._user_mcp_enabled = any(
                server_status.get(name, False) for name in user_mcp
            )

        return {"ok": True, "server_status": dict(server_status)}

    def _load_mcp_server_sync(
        self, session_id: str | None, name: str, config: dict[str, Any]
    ) -> dict[str, Any]:
        """Dynamically register a new MCP server.

        Same-name entries overwrite (last write wins) and the corresponding tool
        cache is cleared; the server is also written into ``mcp.user_mcp`` so
        ``get_available_tools`` can see it.
        """
        if session_id is not None:
            task = self._sessions.get(session_id)
            if task is None:
                raise acp.RequestError.invalid_params(f"Unknown session: {session_id}")
            mcp = task.mcp
        else:
            mcp = self._runtime.mcp

        if name in mcp.mcp_servers:
            self._log.warning("MCP server name collision, overriding: {}", name)
            mcp._tools_dict.pop(name, None)

        mcp.mcp_servers[name] = config
        mcp.user_mcp[name] = config
        try:
            mcp._lazy_client._servers[name] = config
        except AttributeError:
            self._log.warning(
                "LazyMCPClient missing _servers; tool discovery may fail for {}", name
            )
        mcp._server_status[name] = True
        mcp._user_mcp_enabled = True

        self._log.info("Registered MCP server via ext_method: {}", name)
        return {"ok": True, "name": name}

    def _mcp_list_tools_sync(self, session_id: str | None = None) -> dict[str, Any]:
        """Refresh the MCP tool cache and return a server/tool count summary."""
        if session_id is None:
            mcp = self._reload_mcp_manager_sync()
        else:
            self._reload_mcp_manager_sync()
            mcp = self._get_mcp_sync(session_id)

        sys_tools = mcp.list_tools(mcp_type="sys", force_load=True)
        user_tools = mcp.list_tools(mcp_type="user", force_load=True)
        sys_servers = mcp.get_server_info(mcp_type="sys")
        user_servers = mcp.get_server_info(mcp_type="user")
        total_servers = len(sys_servers) + len(user_servers)
        total_tools = len(sys_tools) + len(user_tools)

        return {
            "ok": True,
            "servers": {"sys": sys_servers, "user": user_servers},
            "server_count": total_servers,
            "tool_count": total_tools,
        }

    # =============================================================== helpers
    def _apply_session_meta(self, task: Task, meta: AipySessionMeta) -> None:
        """Apply the overrides carried by ``_meta.aipy`` to the given Task.

        - ``provider`` (dict) creates/overrides a client then switches; a
          string only switches to an existing client.
        - ``system_prompt_ext`` rebuilds the first system message (inserted at the
          front if none exists).
        """
        if meta.max_rounds is not None:
            task.max_rounds = meta.max_rounds

        provider = meta.provider
        if provider is not None:
            self._set_provider_sync(task.task_id, provider)

        if meta.system_prompt_ext is not None:
            chat_message = build_system_prompt_with_ext(task, meta.system_prompt_ext)
            replace_system_message(task, chat_message)

        # safe-delete / sandbox 的会话参数只属于这个任务：存在 task.session_env 上，执行代码时按任务注入。
        # 不能写 os.environ——aipyapp 进程被多个会话共用，写进去会互相覆盖（见 aipyapp/exec/session_env.py）。
        # 必须原地更新：BlockExecutor 与各执行器持有的是同一个 dict。
        # 这两个字段只要下发了一个，就以这次下发的为准（不再下发的，例如关掉沙箱，旧值要撤销）；都没下发说明这次
        # 元数据不涉及它们（只带了别的字段），保持原样。
        if meta.safe_delete is not None or meta.sandbox is not None:
            replace_in_place(task.session_env, session_env_from_meta(meta.safe_delete, meta.sandbox))

    def _resolve_workdir(self, cwd: str) -> Path:
        """Validate and normalize the client-supplied ``cwd``.

        ACP requires absolute paths.
        """
        path = Path(cwd).expanduser()
        if not path.is_absolute():
            raise acp.RequestError.invalid_params("ACP requires absolute paths for cwd")
        return path.resolve()

    # -------------------------------------------------------- user input bridge
    def _install_user_input_provider(self, task: Task) -> None:
        """Attach the ACP elicitation provider to a session task (if supported)."""
        if not self._elicitation_supported:
            return
        task.user_input_provider = self._make_user_input_provider(task.task_id)

    def _make_user_input_provider(self, session_id: str):
        """Return a sync callable that bridges AskUser/Survey to ACP elicitation.

        Called from the task worker thread (``Task.run`` runs via
        ``asyncio.to_thread``), so the async ``elicitation/create`` coroutine is
        scheduled on the main loop with ``run_coroutine_threadsafe`` and the
        worker thread blocks until the client responds.
        """

        def provider(tool_name: str, args: dict) -> Any:
            if self._conn is None or self._loop is None:
                return None
            try:
                future = asyncio.run_coroutine_threadsafe(
                    self._run_elicitation(session_id, tool_name, args), self._loop
                )
                return future.result(timeout=_ELICITATION_TIMEOUT)
            except Exception:
                self._log.exception("Elicitation failed for session {}", session_id)
                return None

        return provider

    async def _run_elicitation(
        self, session_id: str, tool_name: str, args: dict
    ) -> Any:
        """Build and send an ``elicitation/create`` request, then map the response."""
        if tool_name == "AskUser":
            message, schema = build_askuser_elicitation(args)
        elif tool_name == "Survey":
            message, schema = build_survey_elicitation(args)
        else:
            return None

        mode = ElicitationFormSessionMode(sessionId=session_id, requestedSchema=schema)
        try:
            response = await self._conn.create_elicitation(message=message, mode=mode)
        except Exception as e:
            self._log.warning(
                "Client rejected elicitation; falling back to TTY",
                session_id=session_id,
                tool_name=tool_name,
                reason=str(e),
            )
            return None
        return elicitation_response_to_tool_result(tool_name, args, response)

    # ------------------------------------------------------------- slash cmds
    async def _send_available_commands(self, session_id: str) -> None:
        """Advertise the agent's slash commands via ``available_commands_update``."""
        if self._conn is None:
            return
        try:
            commands = self._slash_runner.available_commands()
        except Exception:
            self._log.exception("Failed to build available commands")
            return
        if not commands:
            return
        try:
            await self._conn.session_update(
                session_id,
                AvailableCommandsUpdate(
                    session_update="available_commands_update",
                    available_commands=commands,
                ),
            )
        except Exception:
            self._log.exception("Failed to send available commands update")

    async def _run_slash_command(
        self, task: Task, session_id: str, command_text: str, user_message_id: str
    ) -> PromptResponse:
        """Execute a ``/command`` prompt and relay its output to the client.

        The command runs in a thread pool (the runner is synchronous and
        serializes access to its shared context); output is streamed back as
        a single ``agent_message_chunk``.
        """
        try:
            output = await asyncio.to_thread(self._slash_runner.run, command_text, task)
        except Exception as e:
            self._log.exception("Slash command execution failed")
            output = f"[error] {e}"

        if not output:
            output = f"[error] {T('Unknown command or no output')}"
        try:
            await self._conn.session_update(
                session_id,
                AgentMessageChunk(
                    session_update="agent_message_chunk",
                    content=text_block(output),
                    field_meta={"messageId": str(uuid.uuid4())},
                ),
            )
        except Exception:
            self._log.exception("Failed to send slash command output")
        return PromptResponse(
            stop_reason="end_turn", field_meta={"userMessageId": user_message_id}
        )

    async def _replay_events(self, task: Task, session_id: str) -> None:
        """Replay persisted history for ``session/load`` (required by ACP)."""
        if self._conn is None:
            return
        events = list(getattr(task, "events", None) or [])
        for event in events:
            try:
                await self._replay_one(event, session_id)
            except Exception:
                self._log.exception(
                    "Failed to replay event {}", getattr(event, "name", "?")
                )

    async def _replay_one(self, event, session_id: str) -> None:
        """Dispatch a single historical event to the matching ``session_update``.

        Covered event types:
          * ``step_started``           → user_message_chunk
          * ``response_completed``     → agent_message_chunk
          * ``tool_call_started``      → start_tool_call (in_progress)
          * ``tool_call_completed``    → update_tool_call (completed/failed)
        """
        assert self._conn is not None
        name = getattr(event, "name", None)

        if name == "step_started":
            instruction = getattr(event, "instruction", "") or ""
            if instruction:
                # Prefer the message_id persisted on the event, else mint a new UUID.
                msg_id = getattr(event, "message_id", None) or str(uuid.uuid4())
                await self._conn.session_update(
                    session_id,
                    UserMessageChunk(
                        session_update="user_message_chunk",
                        content=text_block(instruction),
                        field_meta={"messageId": msg_id},
                    ),
                )
        elif name == "response_completed":
            content = self._resolve_replay_content(event, session_id)
            if content:
                msg_id = getattr(event, "message_id", None) or str(uuid.uuid4())
                await self._conn.session_update(
                    session_id,
                    AgentMessageChunk(
                        session_update="agent_message_chunk",
                        content=text_block(content),
                        field_meta={"messageId": msg_id},
                    ),
                )
        elif name == "tool_call_started":
            tc = getattr(event, "tool_call", None)
            if tc is None:
                return
            await self._conn.session_update(
                session_id,
                start_tool_call(
                    tool_call_id=tc.id,
                    title=tc.funcname or str(tc.name),
                    kind="other",
                    status="in_progress",
                    raw_input=tc.arguments if isinstance(tc.arguments, dict) else None,
                ),
            )
        elif name == "tool_call_completed":
            result = getattr(event, "result", None)
            if result is None:
                return
            task = self._sessions.get(session_id)
            tool_result = result.result
            tool_result, sandbox_blocked = enrich_tool_result_if_sandbox_blocked(
                tool_name=result.tool_name, raw_result=tool_result, task=task
            )
            text, failed = _format_tool_result(tool_result)
            if sandbox_blocked:
                failed = True
            await self._conn.session_update(
                session_id,
                update_tool_call(
                    tool_call_id=result.id,
                    status="failed" if failed else "completed",
                    content=[tool_content(text_block(text))],
                ),
            )

    def _resolve_replay_content(self, event, session_id: str) -> str:
        """Resolve the text of a replayed ``response_completed`` event.

        Persisted messages are stored as ``{"id": <msg_id>}`` references; the
        full message is looked up from the task's ``message_storage``. Falls
        back to the event's inline content (e.g. non-persisted live events).
        """
        msg = getattr(event, "msg", None)

        if isinstance(msg, dict):
            content = msg.get("content")
            if content:
                return str(content)
            msg_id = msg.get("id")
        else:
            content = getattr(msg, "content", None) if msg is not None else None
            if content:
                return str(content)
            msg_id = getattr(msg, "id", None) if msg is not None else None

        if not msg_id:
            return ""

        task = self._sessions.get(session_id)
        if task is None:
            return ""
        stored = getattr(task, "message_storage", None)
        if stored is None:
            return ""
        stored_msg = stored.get(msg_id)
        content = (
            getattr(stored_msg, "content", None) if stored_msg is not None else None
        )
        return str(content) if content else ""
