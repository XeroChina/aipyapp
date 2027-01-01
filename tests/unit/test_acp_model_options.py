#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ACP model options: catalog-backed list + switch (xero5).

When ``/models`` is reachable the ``model`` config option lists concrete model
ids and ``session/set_config_option`` switches the client's model (persisting
to llm.json).  When the catalog is empty it falls back to the xero4
provider-level behaviour.
"""

import json
from types import SimpleNamespace

import acp
import pytest

from aipyapp.apps.acp import agent as acp_agent
from aipyapp.apps.acp.config_options import build_model_config_option


class _Client:
    def __init__(
        self,
        name: str = "trustoken",
        model: str = "deepseek-v4-pro",
        base_url: str = "https://api.example.test/v1",
        api_key: str = "sk-test",
    ):
        self.name = name
        self.config = SimpleNamespace(model=model, api_key=api_key, base_url=base_url)

    @property
    def model(self):
        return self.config.model

    @property
    def base_url(self):
        return self.config.base_url


def _task(tmp_path):
    client = _Client()
    used = []
    providers = {"trustoken", "deepseek"}

    def use(name):
        used.append(name)
        return name in providers

    task = SimpleNamespace(
        client_manager=SimpleNamespace(clients={"trustoken": client}),
        client=SimpleNamespace(current=client),
        data=SimpleNamespace(llm="trustoken"),
        use=use,
    )
    task.used = used
    return task, client


def _write_llm_json(tmp_path) -> None:
    cfg = tmp_path / "config"
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / "llm.json").write_text(
        json.dumps(
            {
                "Trustoken": {
                    "type": "trust",
                    "api_key": "sk-test",
                    "model": "deepseek-v4-pro",
                    "base_url": "https://api.example.test/v1",
                    "enable": True,
                }
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def test_build_model_config_option_lists_models(monkeypatch) -> None:
    monkeypatch.setattr(
        "aipyapp.apps.acp.config_options.models_for_client",
        lambda c: ["deepseek-flash", "deepseek-v4-pro"],
    )
    task, client = _task(None)
    option = build_model_config_option(task.client_manager, "trustoken")
    values = [o.value for o in option.options]
    assert values == ["deepseek-v4-pro", "deepseek-flash"]  # current first
    assert option.current_value == "deepseek-v4-pro"
    assert option.category == "model"


def test_build_model_config_option_falls_back_to_provider(monkeypatch) -> None:
    monkeypatch.setattr(
        "aipyapp.apps.acp.config_options.models_for_client",
        lambda c: [],
    )
    task, client = _task(None)
    option = build_model_config_option(task.client_manager, "trustoken")
    assert [o.value for o in option.options] == ["trustoken"]
    assert option.current_value == "trustoken"


def test_apply_model_choice_switches_model_and_persists(monkeypatch, tmp_path) -> None:
    _write_llm_json(tmp_path)
    monkeypatch.setattr(
        acp_agent, "models_for_client", lambda c: ["deepseek-flash", "deepseek-v4-pro"]
    )
    task, client = _task(tmp_path)

    kind = acp_agent._apply_model_choice(task, "deepseek-flash", tmp_path)

    assert kind == "model"
    assert client.config.model == "deepseek-flash"
    data = json.loads((tmp_path / "config" / "llm.json").read_text(encoding="utf-8"))
    assert data["Trustoken"]["model"] == "deepseek-flash"
    assert task.used == []  # provider switch not touched


def test_apply_model_choice_provider_compat(monkeypatch, tmp_path) -> None:
    _write_llm_json(tmp_path)
    monkeypatch.setattr(acp_agent, "models_for_client", lambda c: ["deepseek-flash"])
    task, client = _task(tmp_path)

    kind = acp_agent._apply_model_choice(task, "deepseek", tmp_path)

    assert kind == "provider"
    assert task.used == ["deepseek"]
    assert client.config.model == "deepseek-v4-pro"


def test_apply_model_choice_rejects_unknown(monkeypatch, tmp_path) -> None:
    _write_llm_json(tmp_path)
    monkeypatch.setattr(acp_agent, "models_for_client", lambda c: ["deepseek-flash"])
    task, client = _task(tmp_path)

    with pytest.raises(acp.RequestError):
        acp_agent._apply_model_choice(task, "no-such-model", tmp_path)
