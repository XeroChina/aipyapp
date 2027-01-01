#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ACP must load llm.json into settings (xero4).

bootstrap.init_settings previously skipped the llm.json branch entirely when
``command == 'acp'`` (``command not in ('acp',)``), so the ACP server started
with an empty settings.llm.  Every prompt then failed with
"No LLM client is active; configure a provider first".
"""

import json
from types import SimpleNamespace

from aipyapp.bootstrap import init_settings


class _Settings(dict):
    """Minimal attribute-friendly settings mapping (dynaconf-like)."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:  # pragma: no cover - attribute errors are bugs here
            raise AttributeError(key)

    def __setattr__(self, key, value):
        self[key] = value


class _Conf:
    def get_config(self):
        return _Settings()

    def check_config(self, gui=False):
        return "TrustToken"


def _write_llm_json(tmp_path):
    cfg = tmp_path / "config"
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / "llm.json").write_text(
        json.dumps(
            {
                "Trustoken": {
                    "type": "trust",
                    "api_key": "sk-test-token",
                    "model": "deepseek-v4-pro",
                    "base_url": "https://api.trustoken.cn/v1",
                    "enable": True,
                }
            }
        ),
        encoding="utf-8",
    )


def test_acp_loads_llm_json_without_wizard(tmp_path) -> None:
    _write_llm_json(tmp_path)
    args = SimpleNamespace(command="acp", debug=False, config_dir=str(tmp_path))

    settings = init_settings(_Conf(), args)

    llm = settings.get("llm")
    assert llm and "Trustoken" in llm, llm
    assert llm["Trustoken"]["api_key"] == "sk-test-token"
    assert llm["Trustoken"]["model"] == "deepseek-v4-pro"
    assert not settings.get("llm_need_config")


def test_acp_without_llm_json_yields_empty_llm_config(tmp_path) -> None:
    args = SimpleNamespace(command="acp", debug=False, config_dir=str(tmp_path))

    settings = init_settings(_Conf(), args)

    # no wizard / no sys.exit in ACP; an empty mapping surfaces as "No LLM client"
    assert settings.get("llm") in (None, {})
    assert not settings.get("llm_need_config")
