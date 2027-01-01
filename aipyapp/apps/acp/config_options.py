#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""ACP Session Config Options.

Implements the ACP ``configOptions`` surface described at
https://agentclientprotocol.com/protocol/v2/session-config-options

The agent advertises:

* a ``model`` selector (category ``model``) — the same provider list the
  interactive ``/llm`` command renders; setting it performs a per-session
  LLM switch via ``Task.use()``, exactly like ``/llm use <name>``.
* two booleans (category ``mcp``) controlling the system / user MCP
  global switches — mirrors ``/mcp enable|disable --sys|--user``. These are
  only advertised when the client declares boolean config-option support.
* a ``role`` selector (category ``role``) listing the available roles from
  the role manager (falling back to the current default role when none are
  configured).

Agents MUST always provide a default value; when no LLM client is registered
the ``model`` option is omitted entirely so the client has nothing to select.
"""

from __future__ import annotations

from typing import Any

from acp.schema import (
    SessionConfigOptionBoolean,
    SessionConfigOptionSelect,
    SessionConfigSelectOption,
)

from ... import T
from .model_catalog import models_for_client

MODEL_CONFIG_ID = "model"
MODEL_CONFIG_CATEGORY = "model"

MCP_SYS_CONFIG_ID = "mcp_sys"
MCP_USER_CONFIG_ID = "mcp_user"
# The published agent-client-protocol 1.1.x schema types ``category`` as
# ``Literal['mode','model','model_config','speed','thought_level'] | str | None``
# (AiPy Pro's private SDK accepts arbitrary objects such as {"kind": "role"}).
# Plain strings keep NewSessionResponse valid on the public SDK.
MCP_CONFIG_CATEGORY = "mcp"

AGENT_CONFIG_ID = "agent"
AGENT_CONFIG_CATEGORY = "role"


def _client_model(client: Any) -> str:
    """Best-effort model name for a client."""
    model = getattr(client, "model", None)
    return str(model).strip() if model else ""


def _client_base_url(client: Any) -> str:
    """Best-effort base URL for a client (empty when unavailable)."""
    try:
        url = getattr(client, "base_url", None)
    except Exception:
        return ""
    return str(url).strip() if url else ""


def task_active_llm_name(task: Any) -> str | None:
    """Return the active LLM provider name for a task.

    Prefers ``task.client.name`` (the live client), falling back to the
    persisted ``task.data.llm`` (e.g. after a session reload) when present.
    """
    service = getattr(task, "client", None)
    if service is not None:
        name = getattr(service, "name", None)
        if isinstance(name, str) and name:
            return name
    data = getattr(task, "data", None)
    if data is not None:
        llm = getattr(data, "llm", None)
        if isinstance(llm, str) and llm:
            return llm
    return None


def build_model_config_option(client_manager: Any, current_name: str | None = None):
    """Build the ``model`` select option from the registered LLM clients.

    ``current_name`` must be one of ``ClientManager.clients`` keys; when it is
    missing (or no name is given) the first client becomes the default. Returns
    ``None`` when there are no usable clients to select from.
    """
    clients = getattr(client_manager, "clients", None)
    if not isinstance(clients, dict) or not clients:
        return None

    current = (
        current_name
        if isinstance(current_name, str) and current_name in clients
        else None
    )
    names = list(clients.keys())
    if current is not None and current in names:
        names = [current] + [n for n in names if n != current]

    # Prefer a catalog-backed list of concrete models for the active provider;
    # fall back to the provider-level selector when /models is unavailable.
    primary = clients[current] if current is not None else clients[names[0]]
    models = models_for_client(primary)
    if models:
        current_model = _client_model(primary)
        if current_model:
            ordered = [current_model] + [m for m in models if m != current_model]
        else:
            ordered = list(models)
        return SessionConfigOptionSelect(
            id=MODEL_CONFIG_ID,
            name=T("Model"),
            description=T("Select the LLM model used by this session"),
            category=MODEL_CONFIG_CATEGORY,
            type="select",
            current_value=current_model or ordered[0],
            options=[SessionConfigSelectOption(value=m, name=m) for m in ordered],
        )

    options = []
    for name in names:
        client = clients[name]
        model = _client_model(client)
        base_url = _client_base_url(client)
        description = T("Model: {}").format(model) if model else ""
        if base_url and "://" in base_url:
            description = f"{description}\n{base_url}" if description else base_url
        options.append(
            SessionConfigSelectOption(
                value=name, name=name, description=description or None
            )
        )

    return SessionConfigOptionSelect(
        id=MODEL_CONFIG_ID,
        name=T("Model"),
        description=T("Select the LLM model or provider used by this session"),
        category=MODEL_CONFIG_CATEGORY,
        type="select",
        current_value=current or names[0],
        options=options,
    )


def _bool_state(mcp: Any, attr: str) -> bool:
    """Best-effort boolean state from an MCP manager (False when unavailable)."""
    try:
        value = getattr(mcp, attr, None)
    except Exception:
        return False
    return bool(value)


def build_mcp_config_options(mcp: Any) -> list[Any]:
    """Build the system / user MCP boolean toggles (empty when MCP is absent)."""
    if mcp is None:
        return []
    return [
        SessionConfigOptionBoolean(
            id=MCP_SYS_CONFIG_ID,
            name=T("System MCP"),
            description=T(
                "Enable or disable the built-in system MCP servers for this session"
            ),
            category=MCP_CONFIG_CATEGORY,
            type="boolean",
            current_value=_bool_state(mcp, "is_sys_mcp_enabled"),
        ),
        SessionConfigOptionBoolean(
            id=MCP_USER_CONFIG_ID,
            name=T("User MCP"),
            description=T(
                "Enable or disable the user-configured MCP servers for this session"
            ),
            category=MCP_CONFIG_CATEGORY,
            type="boolean",
            current_value=_bool_state(mcp, "is_user_mcp_enabled"),
        ),
    ]


def _role_names(role_manager: Any) -> list[str]:
    """Return the names of all roles known to a v0.5 ``RoleManager``."""
    roles = getattr(role_manager, "roles", None)
    if isinstance(roles, dict):
        return list(roles.keys())
    if isinstance(roles, (list, tuple)):
        return [getattr(r, "name", str(i)) for i, r in enumerate(roles)]
    return []


def build_agent_config_option(agent_service: Any, task: Any):
    """Build the ``role`` select option from the v0.5 role manager.

    The default value is the current session role (usually the built-in
    ``aipy``); all other available roles are offered as extra options so the
    client can switch between them. Returns ``None`` when no role service /
    roles are available.
    """
    if agent_service is None:
        return None

    current = getattr(task, "role", None)
    current_name = None
    if current is not None:
        name = getattr(current, "name", None)
        if isinstance(name, str) and name:
            current_name = name
    else:
        current_role = getattr(agent_service, "current_role", None)
        if current_role is not None:
            name = getattr(current_role, "name", None)
            if isinstance(name, str) and name:
                current_name = name

    names: list[str] = []
    if current_name:
        names.append(current_name)
    for name in _role_names(agent_service):
        if name and name not in names:
            names.append(name)
    if not names:
        return None

    options = []
    for name in names:
        role = None
        roles = getattr(agent_service, "roles", None)
        if isinstance(roles, dict):
            role = roles.get(name)
        description = getattr(role, "short", "") if role is not None else ""
        description = str(description).strip() if description else ""
        options.append(
            SessionConfigSelectOption(
                value=name, name=name, description=description or None
            )
        )

    return SessionConfigOptionSelect(
        id=AGENT_CONFIG_ID,
        name=T("Role"),
        description=T("Select the agent role used by this session"),
        category=AGENT_CONFIG_CATEGORY,
        type="select",
        current_value=current_name if current_name in names else names[0],
        options=options,
    )


def build_config_options(
    task: Any,
    *,
    boolean_supported: bool = True,
    mcp: Any = None,
    agent_service: Any = None,
) -> list[Any]:
    """Return the full list of session config options for a task.

    ``mcp`` is the :class:`MCPToolManager` (usually ``task.mcp``) used to
    reflect the system / user MCP toggle state; ``agent_service`` is the
    :class:`RoleManager` backing the role selector. Both are passed
    explicitly so callers without them (e.g. tests) stay minimal.
    """
    options: list[Any] = []
    option = build_model_config_option(
        getattr(task, "client_manager", None), task_active_llm_name(task)
    )
    if option is not None:
        options.append(option)
    if boolean_supported:
        options.extend(build_mcp_config_options(mcp))
    agent_option = build_agent_config_option(agent_service, task)
    if agent_option is not None:
        options.append(agent_option)
    return options
