#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""``/llm`` command model-level support (xero7).

The slash command used to only switch providers (``/llm use <provider>``).
These tests pin the model-level behaviour:

* ``/llm models`` lists the catalog of the active provider and marks the
  current model;
* ``/llm use <model>`` switches the live client model and persists it to
  ``llm.json``;
* ``/llm use <provider>`` keeps the legacy provider switching;
* unknown names fail without touching the client.
"""

import json
from collections import namedtuple
from types import SimpleNamespace

import pytest

from aipyapp.cli.command.builtin import cmd_llm
from aipyapp.cli.command.common import CommandContext

Record = namedtuple("Record", "Name Model Max_Tokens Base_URL")
ModelRow = namedtuple("ModelRow", "Model Current")


class _Client:
    def __init__(self, name="trustoken", model="auto"):
        self.name = name
        self.base_url = "https://api.example.test/v1"
        self.config = SimpleNamespace(model=model, api_key="sk-test")

    @property
    def model(self):
        return self.config.model or "auto"


class _Console:
    def __init__(self):
        self.items = []

    def print(self, obj, *args, **kwargs):
        self.items.append(obj)

    def text(self):
        out = []
        for item in self.items:
            if hasattr(item, "columns"):
                out.extend(_table_rows(item))
            else:
                out.append(str(item))
        return "\n".join(out)


def _cell_text(cell):
    if hasattr(cell, "plain"):
        return str(cell.plain)
    return str(cell)


def _table_rows(table):
    """Normalise rich's per-column cell storage into rows of text."""
    headers = [_cell_text(col.header) for col in table.columns]
    cols = [getattr(col, "_cells", []) for col in table.columns]
    rows = [" | ".join(headers)]
    count = max((len(c) for c in cols), default=0)
    for i in range(count):
        rows.append(" | ".join(_cell_text(c[i]) if i < len(c) else "" for c in cols))
    return rows


class _ClientManager:
    def __init__(self, client):
        self.clients = {client.name: client}
        self.current = client


class _TaskManager:
    def __init__(self, client):
        self.client_manager = _ClientManager(client)

    def list_llms(self):
        client = self.client_manager.current
        return [Record(client.name, client.model, 8192, client.base_url)]

    def use(self, llm=None, role=None):
        return llm in self.client_manager.clients


class _Task:
    def __init__(self, task_manager):
        self._tm = task_manager
        self.used = []
        self.synced = 0

    def use(self, name):
        self.used.append(name)
        if name in self._tm.client_manager.clients:
            return True
        return False

    def _sync_context_window(self):
        self.synced += 1


@pytest.fixture()
def env(tmp_path):
    client = _Client(model="auto")
    tm = _TaskManager(client)
    task = _Task(tm)
    cfg_dir = tmp_path / "cfg"
    (cfg_dir / "config").mkdir(parents=True)
    (cfg_dir / "config" / "llm.json").write_text(
        json.dumps(
            {
                "Trustoken": {
                    "type": "trust",
                    "api_key": "sk-keep",
                    "model": "auto",
                    "base_url": "https://api.example.test/v1",
                    "enable": True,
                }
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    console = _Console()
    ctx = CommandContext(
        tm=tm,
        task=task,
        console=console,
        settings={"config_dir": str(cfg_dir)},
    )
    return SimpleNamespace(
        client=client,
        tm=tm,
        task=task,
        ctx=ctx,
        console=console,
        cfg_dir=cfg_dir,
    )


def _enable_catalog(monkeypatch, models):
    monkeypatch.setattr(cmd_llm, "_catalog_models", lambda client: list(models))


def test_llm_models_lists_catalog_and_marks_current(env, monkeypatch):
    _enable_catalog(monkeypatch, ["auto", "deepseek-flash", "deepseek-v4-pro"])
    env.client.config.model = "deepseek-flash"

    cmd = cmd_llm.LLMCommand()
    assert cmd.cmd_models(SimpleNamespace(), env.ctx) is True

    text = env.console.text()
    assert "deepseek-flash | *" in text
    assert "deepseek-v4-pro |" in text
    assert "auto |" in text and "auto | *" not in text


def test_llm_models_empty_catalog_reports_failure(env, monkeypatch):
    _enable_catalog(monkeypatch, [])
    cmd = cmd_llm.LLMCommand()

    assert cmd.cmd_models(SimpleNamespace(), env.ctx) is False
    assert env.console.text()


def test_llm_use_model_switches_and_persists(env, monkeypatch):
    _enable_catalog(monkeypatch, ["auto", "deepseek-flash"])
    cmd = cmd_llm.LLMCommand()

    assert cmd.cmd_use(SimpleNamespace(provider="deepseek-flash"), env.ctx) is True

    assert env.client.config.model == "deepseek-flash"
    assert env.task.used == []  # no provider switch happened
    assert env.task.synced == 1  # context window refreshed
    saved = json.loads((env.cfg_dir / "config" / "llm.json").read_text(encoding="utf-8"))
    assert saved["Trustoken"]["model"] == "deepseek-flash"
    assert saved["Trustoken"]["api_key"] == "sk-keep"


def test_llm_use_provider_keeps_legacy_path(env, monkeypatch):
    _enable_catalog(monkeypatch, ["auto", "deepseek-flash"])
    cmd = cmd_llm.LLMCommand()

    assert cmd.cmd_use(SimpleNamespace(provider="trustoken"), env.ctx) is True

    assert env.task.used == ["trustoken"]
    assert env.client.config.model == "auto"  # untouched


def test_llm_use_unknown_name_fails(env, monkeypatch):
    _enable_catalog(monkeypatch, ["auto", "deepseek-flash"])
    cmd = cmd_llm.LLMCommand()

    assert cmd.cmd_use(SimpleNamespace(provider="nope-model"), env.ctx) is False
    assert env.task.used == []
    assert env.client.config.model == "auto"


def test_llm_list_reports_catalog_size(env, monkeypatch):
    _enable_catalog(monkeypatch, ["auto", "deepseek-flash", "deepseek-v4-pro"])
    env.client.config.model = "deepseek-v4-pro"
    cmd = cmd_llm.LLMCommand()

    assert cmd.cmd_list(SimpleNamespace(), env.ctx) is True

    text = env.console.text()
    assert "trustoken" in text
    assert "3" in text and "deepseek-v4-pro" in text
