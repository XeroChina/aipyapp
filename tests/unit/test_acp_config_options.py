#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Session config options must validate on the public agent-client-protocol SDK.

The private AiPy Pro SDK accepted arbitrary objects for ``category`` (e.g.
``{"kind": "role"}``), so ``build_config_options`` used dicts.  The published
1.1.x schema types ``category`` as a string; returning dicts made
``session/new`` fail response validation and clients received
``Invalid params``.
"""

from types import SimpleNamespace

from acp.schema import NewSessionResponse

from aipyapp.apps.acp.config_options import build_config_options


class _Client:
    def __init__(self, name: str, model: str, base_url: str = "https://example.invalid/v1"):
        self.name = name
        self.model = model
        self.base_url = base_url


def _task_and_roles():
    client = _Client("Trustoken", "deepseek-v4-pro")
    role = SimpleNamespace(name="aipy", short="default role")
    role_manager = SimpleNamespace(roles={"aipy": role}, current_role=role)
    mcp = SimpleNamespace(is_sys_mcp_enabled=True, is_user_mcp_enabled=False)
    task = SimpleNamespace(
        client_manager=SimpleNamespace(clients={"Trustoken": client}),
        client=client,
        data=SimpleNamespace(llm="Trustoken"),
        mcp=mcp,
        role=role,
    )
    return task, role_manager


def test_config_option_categories_are_strings():
    task, role_manager = _task_and_roles()
    options = build_config_options(
        task, boolean_supported=True, mcp=task.mcp, agent_service=role_manager
    )
    assert options, "expected model / mcp / role options"
    for option in options:
        assert isinstance(option.category, str), option


def test_new_session_response_validates_on_public_sdk():
    task, role_manager = _task_and_roles()
    options = build_config_options(
        task, boolean_supported=True, mcp=task.mcp, agent_service=role_manager
    )
    response = NewSessionResponse(session_id="s-1", config_options=options)
    assert response.session_id == "s-1"
    assert len(response.config_options) == len(options)
