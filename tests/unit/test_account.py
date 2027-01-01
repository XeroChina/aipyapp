"""Tests for manual login/logout/whoami against llm.json."""
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aipyapp.aipy import account


def _llm_file(cfg_dir: Path) -> Path:
    return cfg_dir / "config" / "llm.json"


def _write(cfg_dir: Path, data: dict) -> None:
    p = _llm_file(cfg_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data), encoding="utf-8")


def test_whoami_empty(tmp_path: Path) -> None:
    assert account.whoami(tmp_path) == {"configured": False, "providers": []}


def test_mask_key_never_leaks_secret() -> None:
    key = "sk-abcdefghijklmnopqrstuvwxyz123456"
    masked = account.mask_key(key)
    assert key not in masked
    assert masked.startswith("sk-a")
    assert "len=35" in masked
    assert account.mask_key("") == "(empty)"
    assert "*" in account.mask_key("short")


def test_login_writes_llm_json_and_whoami_masks(tmp_path: Path) -> None:
    key = "sk-1234567890abcdefXYZ"
    res = account.login(tmp_path, token=key)
    assert res["provider"] == "Trustoken"
    assert key not in res["masked_key"]

    data = json.loads(_llm_file(tmp_path).read_text(encoding="utf-8"))
    entry = data["Trustoken"]
    assert entry["api_key"] == key
    assert entry["enable"] is True
    assert entry["model"] == "auto"
    assert entry["type"] == "trust"

    info = account.whoami(tmp_path)
    assert info["configured"] is True
    assert info["name"] == "Trustoken"
    assert info["model"] == "auto"
    assert key not in info["masked_key"]
    assert info["providers"] == ["Trustoken"]


def test_login_preserves_other_provider_fields(tmp_path: Path) -> None:
    _write(tmp_path, {"Trustoken": {"type": "trust", "model": "auto", "max_tokens": 4096, "enable": True, "api_key": "old"}})
    account.login(tmp_path, token="new-secret-token")
    entry = json.loads(_llm_file(tmp_path).read_text(encoding="utf-8"))["Trustoken"]
    assert entry["max_tokens"] == 4096
    assert entry["api_key"] == "new-secret-token"


def test_logout_clears_key_and_disables(tmp_path: Path) -> None:
    account.login(tmp_path, token="sk-live-token")
    res = account.logout(tmp_path)
    assert res["changed"] is True
    entry = json.loads(_llm_file(tmp_path).read_text(encoding="utf-8"))["Trustoken"]
    assert entry["api_key"] == ""
    assert entry["enable"] is False
    assert account.whoami(tmp_path) == {"configured": False, "providers": []}


def test_logout_missing_provider_is_noop(tmp_path: Path) -> None:
    assert account.logout(tmp_path, provider="DeepSeek")["changed"] is False
    assert not _llm_file(tmp_path).exists()


def test_whoami_prefers_default_provider(tmp_path: Path) -> None:
    _write(tmp_path, {
        "Trustoken": {"type": "trust", "api_key": "k1", "enable": True},
        "DeepSeek": {"type": "deepseek", "model": "deepseek-chat", "api_key": "k2", "enable": True, "default": True},
    })
    info = account.whoami(tmp_path)
    assert info["name"] == "DeepSeek"
    assert info["model"] == "deepseek-chat"
    assert set(info["providers"]) == {"Trustoken", "DeepSeek"}


def test_parse_args_supports_account_commands() -> None:
    from aipyapp.__main__ import parse_args

    a = parse_args(["-c", "/tmp/cfg", "whoami"])
    assert a.command == "whoami" and a.config_dir == "/tmp/cfg"
    b = parse_args(["login", "--token", "abc"])
    assert b.command == "login" and b.token == "abc" and b.provider == "Trustoken"
    c = parse_args(["logout", "--provider", "DeepSeek"])
    assert c.command == "logout" and c.provider == "DeepSeek"
