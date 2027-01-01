#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Model catalog for the ACP ``model`` config option (xero5).

``fetch_models`` queries ``{base_url}/models`` with the provider credentials
from llm.json.  ``ModelCatalog`` caches results per base_url (a short failure
TTL keeps a broken endpoint from blocking every request).  ``persist_model``
writes the chosen model back into llm.json.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from typing import Any, Optional

DEFAULT_TTL = 300.0
DEFAULT_FAIL_TTL = 30.0
DEFAULT_TIMEOUT = 5.0


def fetch_models(base_url: str, api_key: str, timeout: float = DEFAULT_TIMEOUT) -> list[str]:
    """Return the model ids advertised by ``{base_url}/models`` ([] on failure)."""
    if not base_url or not api_key:
        return []
    url = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception:
        return []
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        return []
    ids: list[str] = []
    for item in data:
        mid = item.get("id") if isinstance(item, dict) else None
        if isinstance(mid, str) and mid and mid not in ids:
            ids.append(mid)
    return ids


class ModelCatalog:
    """Process-wide cache of ``/models`` results keyed by base_url."""

    def __init__(self, ttl: float = DEFAULT_TTL, fail_ttl: float = DEFAULT_FAIL_TTL) -> None:
        self.ttl = ttl
        self.fail_ttl = fail_ttl
        self._lock = threading.Lock()
        self._ok: dict[str, tuple[float, list[str]]] = {}
        self._fail: dict[str, float] = {}

    def get(self, base_url: str, api_key: str, *, force: bool = False) -> list[str]:
        key = (base_url or "").rstrip("/")
        now = time.monotonic()
        with self._lock:
            hit = self._ok.get(key)
            if hit and not force and now - hit[0] < self.ttl:
                return list(hit[1])
            if not force and now - self._fail.get(key, -1e9) < self.fail_ttl:
                return []
        models = fetch_models(key, api_key)
        with self._lock:
            if models:
                self._ok[key] = (now, list(models))
                self._fail.pop(key, None)
            else:
                self._fail[key] = now
        return models

    def invalidate(self, base_url: Optional[str] = None) -> None:
        with self._lock:
            if base_url is None:
                self._ok.clear()
                self._fail.clear()
            else:
                key = base_url.rstrip("/")
                self._ok.pop(key, None)
                self._fail.pop(key, None)


_CATALOG = ModelCatalog()


def get_catalog() -> ModelCatalog:
    return _CATALOG


def models_for_client(client: Any) -> list[str]:
    """Model ids for an LLM client (reads ``base_url`` / ``config.api_key``)."""
    base_url = (getattr(client, "base_url", None) or "").rstrip("/")
    config = getattr(client, "config", None)
    api_key = getattr(config, "api_key", None) or ""
    if not base_url or not api_key:
        return []
    return _CATALOG.get(base_url, api_key)


def persist_model(config_dir: Any, provider_name: str, model: str) -> bool:
    """Write ``model`` into the matching llm.json provider entry.

    Matching is case-insensitive (dynaconf lowercases provider names while
    llm.json keeps its original casing).  Unknown providers are not added.
    """
    if not config_dir or not provider_name or not model:
        return False
    from ...aipy import account

    try:
        cfg = account.load_llm(config_dir)
    except Exception:
        return False
    if not isinstance(cfg, dict) or not cfg:
        return False
    key = next(
        (k for k in cfg if isinstance(k, str) and k.lower() == provider_name.lower()),
        None,
    )
    if key is None or not isinstance(cfg.get(key), dict):
        return False
    cfg[key]["model"] = model
    try:
        account.save_llm(config_dir, cfg)
    except Exception:
        return False
    return True
