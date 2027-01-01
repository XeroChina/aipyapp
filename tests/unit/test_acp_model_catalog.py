#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Model catalog helpers for ACP (xero5).

``fetch_models`` queries ``{base_url}/models``; ``ModelCatalog`` caches the
result per base_url; ``models_for_client`` reads base_url / api_key from an
LLM client; ``persist_model`` writes the chosen model back into llm.json.
"""

import json

import pytest

from aipyapp.apps.acp import model_catalog
from aipyapp.apps.acp.model_catalog import (
    ModelCatalog,
    fetch_models,
    models_for_client,
    persist_model,
)


class _Resp:
    def __init__(self, payload=None, raw=None):
        self._raw = raw if raw is not None else json.dumps(payload).encode("utf-8")

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _models_payload(ids):
    return {"data": [{"id": i} for i in ids]}


def test_fetch_models_parses_ids(monkeypatch) -> None:
    calls = []

    def fake_urlopen(req, timeout=None):
        calls.append((req.full_url, req.get_header("Authorization"), timeout))
        return _Resp(_models_payload(["deepseek-flash", "deepseek-v4-pro", "deepseek-flash"]))

    monkeypatch.setattr(model_catalog.urllib.request, "urlopen", fake_urlopen)

    ids = fetch_models("https://api.example.test/v1/", "sk-x", timeout=2.0)
    assert ids == ["deepseek-flash", "deepseek-v4-pro"]  # deduped, order kept
    assert calls[0][0] == "https://api.example.test/v1/models"
    assert calls[0][1] == "Bearer sk-x"
    assert calls[0][2] == 2.0


def test_fetch_models_returns_empty_on_error(monkeypatch) -> None:
    def boom(req, timeout=None):
        raise OSError("network down")

    monkeypatch.setattr(model_catalog.urllib.request, "urlopen", boom)
    assert fetch_models("https://api.example.test/v1", "sk-x") == []

    monkeypatch.setattr(
        model_catalog.urllib.request,
        "urlopen",
        lambda req, timeout=None: _Resp(raw=b"not json"),
    )
    assert fetch_models("https://api.example.test/v1", "sk-x") == []


def test_catalog_caches_and_invalidates(monkeypatch) -> None:
    calls = {"n": 0}

    def fake_urlopen(req, timeout=None):
        calls["n"] += 1
        return _Resp(_models_payload(["m1", "m2"]))

    monkeypatch.setattr(model_catalog.urllib.request, "urlopen", fake_urlopen)

    cat = ModelCatalog(ttl=300.0, fail_ttl=30.0)
    assert cat.get("https://api.example.test/v1", "sk-x") == ["m1", "m2"]
    assert cat.get("https://api.example.test/v1", "sk-x") == ["m1", "m2"]
    assert calls["n"] == 1

    cat.invalidate("https://api.example.test/v1")
    assert cat.get("https://api.example.test/v1", "sk-x") == ["m1", "m2"]
    assert calls["n"] == 2


def test_models_for_client_reads_base_url_and_key(monkeypatch) -> None:
    seen = []

    def fake_fetch(base_url, api_key, timeout=5.0):
        seen.append((base_url, api_key))
        return ["m1"]

    monkeypatch.setattr(model_catalog, "fetch_models", fake_fetch)
    monkeypatch.setattr(model_catalog, "_CATALOG", ModelCatalog())

    client = type(
        "C",
        (),
        {
            "base_url": "https://api.example.test/v1",
            "config": type("Cfg", (), {"api_key": "sk-abc", "model": "m1"})(),
        },
    )()
    assert models_for_client(client) == ["m1"]
    assert seen == [("https://api.example.test/v1", "sk-abc")]

    # a client without api_key must not hit the network
    bare = type("B", (), {"base_url": "https://api.example.test/v1"})()
    assert models_for_client(bare) == []
    assert len(seen) == 1


def test_persist_model_updates_existing_provider_only(tmp_path) -> None:
    cfg_dir = tmp_path / "cfg"
    (cfg_dir / "config").mkdir(parents=True)
    (cfg_dir / "config" / "llm.json").write_text(
        json.dumps(
            {
                "Trustoken": {
                    "type": "trust",
                    "api_key": "sk-keep",
                    "model": "old-model",
                    "base_url": "https://api.trustoken.cn/v1",
                    "enable": True,
                }
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    assert persist_model(cfg_dir, "trustoken", "deepseek-flash") is True
    data = json.loads((cfg_dir / "config" / "llm.json").read_text(encoding="utf-8"))
    assert list(data.keys()) == ["Trustoken"]  # original key casing preserved
    assert data["Trustoken"]["model"] == "deepseek-flash"
    assert data["Trustoken"]["api_key"] == "sk-keep"

    # unknown provider: not added, returns False
    assert persist_model(cfg_dir, "NoSuchProvider", "x") is False
    data2 = json.loads((cfg_dir / "config" / "llm.json").read_text(encoding="utf-8"))
    assert "NoSuchProvider" not in data2
