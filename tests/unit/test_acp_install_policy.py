#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ACP package-install allowlist policy (P0 follow-up).

ACP's Display.confirm() returns ``auto`` immediately (no human in the loop),
so with ``auto_install = true`` a model could pip-install arbitrary specs,
including URLs / VCS / local paths.  In ACP mode installs are now restricted
to plain package names listed in ``install_allowlist``.
"""

from aipyapp.aipy.runtime import CliPythonRuntime


class _Task:
    def __init__(self, display=None):
        self.display = display
        self.events = []

    def emit(self, event_name, **kwargs):
        self.events.append((event_name, kwargs))


class _Display:
    def confirm(self, prompt, default="n", auto=None):
        return auto if auto is not None else (default == "y")


class _Runtime:
    def __new__(cls, acp_mode=False, allowlist=(), auto_install=True, display=None):
        rt = object.__new__(CliPythonRuntime)
        rt.task = _Task(display if display is not None else (_Display() if acp_mode else None))
        rt._auto_install = auto_install
        rt._acp_mode = acp_mode
        from aipyapp.aipy.runtime import _normalize_pkg_name
        rt._install_allowlist = {_normalize_pkg_name(str(p)) for p in allowlist}
        rt.ensure_calls = []

        def _ensure(*packages):
            rt.ensure_calls.append(packages)
            return True

        rt.ensure_packages = _ensure
        return rt


def test_acp_rejects_packages_outside_allowlist() -> None:
    rt = _Runtime(acp_mode=True, allowlist=(), auto_install=True)
    assert rt.install_packages("requests") is False
    assert rt.ensure_calls == []
    msgs = [kw for name, kw in rt.task.events if name == "runtime_message"]
    assert any("install_allowlist" in str(m.get("message", "")) and m.get("status") == "error" for m in msgs)


def test_acp_allows_allowlisted_plain_name() -> None:
    rt = _Runtime(acp_mode=True, allowlist=("Requests",), auto_install=True)
    assert rt.install_packages("requests") is True
    assert rt.ensure_calls == [("requests",)]


def test_acp_allowlist_normalization() -> None:
    rt = _Runtime(acp_mode=True, allowlist=("my_package",), auto_install=True)
    assert rt.install_packages("My-Package") is True
    assert rt.ensure_calls == [("My-Package",)]


def test_acp_rejects_url_vcs_and_version_specs() -> None:
    rt = _Runtime(acp_mode=True, allowlist=("requests",), auto_install=True)
    for spec in (
        "https://example.org/requests.whl",
        "git+https://github.com/foo/requests.git",
        "requests==2.31.0",
        "requests; python_version >= '3.10'",
        "../local_pkg",
    ):
        assert rt.install_packages(spec) is False, f"should reject: {spec}"
    assert rt.ensure_calls == []


def test_acp_allowlist_still_honours_auto_install_off() -> None:
    rt = _Runtime(acp_mode=True, allowlist=("requests",), auto_install=False)
    assert rt.install_packages("requests") is False
    assert rt.ensure_calls == []


def test_non_acp_headless_behaviour_unchanged() -> None:
    rt = _Runtime(acp_mode=False, allowlist=(), auto_install=True)
    assert rt.install_packages("requests") is True
    assert rt.ensure_calls == [("requests",)]
