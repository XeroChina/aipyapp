#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""ACP ``mcp_servers`` handling: convert ACP schema to aipy's MCP configuration.

ACP passes ``mcp_servers`` into ``new_session`` / ``load_session``; entries may
be ``HttpMcpServer`` / ``SseMcpServer`` / ``AcpMcpServer`` / ``McpServerStdio``.
This module converts them into the config dicts used by aipy's
``MCPToolManager``, then resets MCP enablement for the ACP session while
preserving already-loaded server registries.
"""

from __future__ import annotations

from typing import Any, Iterable

from acp.schema import AcpMcpServer, HttpMcpServer, McpServerStdio, SseMcpServer
from loguru import logger

from ...aipy.mcp_tool import MCPToolManager

log = logger.bind(src="acp.mcp")


def _headers_to_dict(headers) -> dict[str, str]:
    out: dict[str, str] = {}
    for h in headers or []:
        name = getattr(h, "name", None)
        value = getattr(h, "value", None)
        if name is None:
            continue
        out[str(name)] = "" if value is None else str(value)
    return out


def _env_to_dict(env) -> dict[str, str]:
    out: dict[str, str] = {}
    for e in env or []:
        name = getattr(e, "name", None)
        value = getattr(e, "value", None)
        if name is None:
            continue
        out[str(name)] = "" if value is None else str(value)
    return out


def _to_aipy_config(item: Any) -> tuple[str, dict[str, Any]] | None:
    """Convert a single ACP McpServer to ``(name, config_dict)`` (or None)."""
    name = getattr(item, "name", None)
    if not name:
        return None

    # Note the isinstance order: HttpMcpServer is a subclass of McpServerHttp.
    if isinstance(item, HttpMcpServer):
        return str(name), {
            "url": item.url,
            "headers": _headers_to_dict(item.headers),
            "transport": {"type": "streamable_http"},
        }
    if isinstance(item, SseMcpServer):
        return str(name), {
            "url": item.url,
            "headers": _headers_to_dict(item.headers),
            # No transport.type → aipy's LazyMCPClient treats it as SSE.
        }
    if isinstance(item, McpServerStdio):
        return str(name), {
            "command": item.command,
            "args": list(item.args or []),
            "env": _env_to_dict(item.env) or None,
        }
    if isinstance(item, AcpMcpServer):
        # ACP-backed MCP servers are not supported yet; skip with a warning.
        log.warning(
            "ACP-backed MCP server not supported, skipping: {} (server_id={})",
            str(name),
            getattr(item, "server_id", None),
        )
        return None
    return None


def _ensure_mapping(target, attr: str) -> dict[str, Any]:
    mapping = getattr(target, attr, None)
    if isinstance(mapping, dict):
        return mapping
    mapping = {}
    setattr(target, attr, mapping)
    return mapping


def _disconnect_servers(mcp, server_names: set[str]) -> None:
    if not server_names:
        return

    lazy_client = getattr(mcp, "_lazy_client", None)
    disconnect = getattr(lazy_client, "_disconnect", None)
    run_async = getattr(lazy_client, "_run_async", None)
    if not callable(disconnect) or not callable(run_async):
        log.warning(
            "LazyMCPClient cannot disconnect stale ACP MCP server(s): {}",
            sorted(server_names),
        )
        return

    for name in sorted(server_names):
        try:
            run_async(disconnect(name))
        except Exception:
            log.exception("Failed to disconnect ACP-disabled MCP server: {}", name)


def configure_mcp_servers(task, mcp_servers: Iterable[Any] | None) -> list[str]:
    """Reset the ACP session's MCP to the client-supplied ``mcp_servers``.

    Returns the list of successfully configured server names. Policy:
      * after session init, built-in MCP, mcp.json and dynamically loaded MCP
        are disabled by default;
      * the already-loaded MCP registry and tool cache are preserved; only the
        enabled state is reset;
      * same-name entries overwrite (last write wins) with a warning;
      * servers named in the ACP ``mcp_servers`` argument are registered and
        marked enabled;
      * ``list_tools`` is NOT triggered here — tools are lazily loaded on the
        first prompt so session creation is not blocked.

    Each ACP task owns its manager so enablement, credentials and cached tools
    cannot be overwritten by another session using the same server name.
    """
    items = list(mcp_servers or [])

    mcp = getattr(task, "mcp", None)
    if mcp is None:
        log.warning("Task has no mcp manager; ignore {} mcp_servers", len(items))
        return []

    if (
        isinstance(mcp, MCPToolManager)
        and getattr(task, "_acp_mcp_owned", False) is not True
    ):
        # Session setup must not eagerly connect to built-in servers.
        settings = dict(mcp.settings)
        settings["mcp"] = dict(settings.get("mcp", {}), sys_mcp_enabled=False)
        mcp = MCPToolManager(settings)
        task.mcp = mcp
        task._acp_mcp_owned = True

    mcp_servers_map = _ensure_mapping(mcp, "mcp_servers")
    user_mcp_map = _ensure_mapping(mcp, "user_mcp")
    sys_mcp_map = _ensure_mapping(mcp, "sys_mcp")
    lazy_client = getattr(mcp, "_lazy_client", None)
    lazy_servers = None
    if lazy_client is not None:
        lazy_servers = getattr(lazy_client, "_servers", None)
        if not isinstance(lazy_servers, dict):
            lazy_servers = {}
            setattr(lazy_client, "_servers", lazy_servers)

    old_configs: dict[str, Any] = {}
    for mapping in (mcp_servers_map, user_mcp_map, sys_mcp_map, lazy_servers):
        if isinstance(mapping, dict):
            old_configs.update(mapping)
            for name, cfg in mapping.items():
                mcp_servers_map.setdefault(name, cfg)

    connected = getattr(lazy_client, "_connected", None)
    connected_names = (
        {str(name) for name in connected} if isinstance(connected, dict) else set()
    )

    configured: dict[str, dict[str, Any]] = {}
    registered: list[str] = []
    for item in items:
        converted = _to_aipy_config(item)
        if converted is None:
            log.warning("Unrecognized mcp_server entry: {}", type(item).__name__)
            continue
        name, cfg = converted
        if name in configured or name in old_configs:
            log.warning("MCP server name collision, overriding: {}", name)
        if name not in configured:
            registered.append(name)
        configured[name] = cfg

    enabled_names = set(configured)
    changed_names = {
        name for name, cfg in configured.items() if old_configs.get(name) != cfg
    }
    for name, cfg in configured.items():
        mcp_servers_map[name] = cfg
        if name in sys_mcp_map and name not in user_mcp_map:
            sys_mcp_map[name] = cfg
        else:
            user_mcp_map[name] = cfg
        if lazy_servers is not None:
            lazy_servers[name] = cfg

    tools_dict = getattr(mcp, "_tools_dict", None)
    if isinstance(tools_dict, dict):
        for name in changed_names:
            tools_dict.pop(name, None)

    # Discover newly registered or changed servers lazily on the next prompt.
    mcp._inited = False

    server_status = getattr(mcp, "_server_status", None)
    if not isinstance(server_status, dict):
        server_status = {}
        mcp._server_status = server_status

    known_names = (
        set(server_status) | set(mcp_servers_map) | set(user_mcp_map) | set(sys_mcp_map)
    )
    if isinstance(lazy_servers, dict):
        known_names.update(lazy_servers)
    for name in known_names:
        server_status[name] = False
    for name in enabled_names:
        server_status[name] = True

    mcp._sys_mcp_enabled = any(server_status.get(name, False) for name in sys_mcp_map)
    mcp._user_mcp_enabled = any(server_status.get(name, False) for name in user_mcp_map)

    _disconnect_servers(mcp, connected_names & changed_names)

    disabled = sorted(known_names - enabled_names)
    if disabled:
        log.info(
            "Disabled {} ACP-unselected MCP server(s): {}", len(disabled), disabled
        )

    if registered:
        log.info(
            "Configured {} ACP-supplied MCP server(s): {}", len(registered), registered
        )
    else:
        log.info("ACP MCP disabled; no client-supplied mcp_servers")
    return registered
