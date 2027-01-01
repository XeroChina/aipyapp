"""Manual credential management for llm.json (the file CLI/ACP/GUI actually read).

Note: `aipy sync` writes to aipyapp.toml, which is overridden by llm.json on
startup. These commands intentionally target llm.json instead. Logging out only
clears the local secret; it does NOT revoke the token on the server.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from .trustoken import TrustToken

TRUSTOKEN_PROVIDER = "Trustoken"
TRUSTOKEN_BASE_URL = "https://sapi.trustoken.ai/v1"


def llm_path(config_dir) -> Path:
    return Path(config_dir).expanduser() / "config" / "llm.json"


def load_llm(config_dir) -> Dict[str, Any]:
    path = llm_path(config_dir)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def save_llm(config_dir, data: Dict[str, Any]) -> Path:
    path = llm_path(config_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def mask_key(key: Optional[str]) -> str:
    if not key:
        return "(empty)"
    if len(key) <= 8:
        return "*" * len(key)
    return f"{key[:4]}...{key[-4:]} (len={len(key)})"


def whoami(config_dir) -> Dict[str, Any]:
    cfg = load_llm(config_dir)
    enabled = {
        name: entry for name, entry in cfg.items()
        if isinstance(entry, dict) and entry.get("enable", True)
    }
    if not enabled:
        return {"configured": False, "providers": []}

    name = next(
        (k for k, v in enabled.items() if v.get("default")),
        next(iter(enabled)),
    )
    entry = enabled[name]
    return {
        "configured": True,
        "name": name,
        "type": entry.get("type", "openai"),
        "model": entry.get("model", ""),
        "api_base": entry.get("api_base") or entry.get("base_url") or "",
        "masked_key": mask_key(entry.get("api_key", "")),
        "default": bool(entry.get("default")),
        "providers": list(enabled.keys()),
    }


def login(config_dir, token: Optional[str] = None, provider: str = TRUSTOKEN_PROVIDER) -> Dict[str, Any]:
    """Write a credential into llm.json. When token is None, run TrustToken binding."""
    if token is None:
        if provider.lower() != TRUSTOKEN_PROVIDER.lower():
            raise ValueError("Interactive binding supports Trustoken only; pass --token for other providers")
        captured = []
        if not TrustToken().fetch_token(lambda value: captured.append(value)):
            raise RuntimeError("TrustToken binding failed or timed out")
        token = captured[-1]

    cfg = load_llm(config_dir)
    entry = cfg.get(provider)
    if not isinstance(entry, dict):
        entry = {}
    entry.update({
        "type": entry.get("type", "trust" if provider.lower() == TRUSTOKEN_PROVIDER.lower() else "openai"),
        "api_key": token,
        "enable": True,
    })
    if provider.lower() == TRUSTOKEN_PROVIDER.lower():
        entry.setdefault("model", "auto")
        entry.setdefault("api_base", TRUSTOKEN_BASE_URL)
    cfg[provider] = entry
    path = save_llm(config_dir, cfg)
    return {"provider": provider, "path": str(path), "masked_key": mask_key(token)}


def logout(config_dir, provider: str = TRUSTOKEN_PROVIDER) -> Dict[str, Any]:
    """Clear the local credential without deleting the provider entry."""
    cfg = load_llm(config_dir)
    entry = cfg.get(provider)
    path = llm_path(config_dir)
    if not isinstance(entry, dict):
        return {"provider": provider, "changed": False, "path": str(path)}
    entry["api_key"] = ""
    entry["enable"] = False
    cfg[provider] = entry
    save_llm(config_dir, cfg)
    return {"provider": provider, "changed": True, "path": str(path)}
