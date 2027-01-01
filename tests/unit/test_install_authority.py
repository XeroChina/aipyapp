#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Headless package-install authority (xero4).

``CliPythonRuntime.install_packages`` used to fall back to ``ok = True`` when
no display plugin existed, i.e. in headless hosts (ACP / agent mode) a model
could pip-install anything without any confirmation.  xero4 honours
``auto_install`` instead and reports the decision via a warning event.
"""

import pytest

from aipyapp.aipy.runtime import CliPythonRuntime


class _Task:
    def __init__(self, display=None):
        self.display = display
        self.events = []

    def emit(self, event_name, **kwargs):
        self.events.append((event_name, kwargs))


class _Display:
    def __init__(self, answer):
        self.answer = answer
        self.prompts = []

    def confirm(self, prompt, default="n", auto=None):
        self.prompts.append((prompt, auto))
        return self.answer


class _Runtime:
    """Bare CliPythonRuntime instance with just the bits install_packages uses."""

    def __new__(cls, auto_install, display=None):
        rt = object.__new__(CliPythonRuntime)
        rt.task = _Task(display)
        rt._auto_install = auto_install
        rt._acp_mode = False
        rt._install_allowlist = set()
        rt.ensure_calls = []

        def _ensure(*packages):
            rt.ensure_calls.append(packages)
            return True

        rt.ensure_packages = _ensure
        return rt


def test_headless_honours_auto_install_on() -> None:
    rt = _Runtime(auto_install=True, display=None)
    assert rt.install_packages("requests") is True
    assert rt.ensure_calls == [("requests",)]
    msgs = [kw for name, kw in rt.task.events if name == "runtime_message"]
    assert any("auto_install=on" in str(m.get("message", "")) for m in msgs)
    assert msgs[-1].get("status") == "success"


def test_headless_honours_auto_install_off() -> None:
    rt = _Runtime(auto_install=False, display=None)
    assert rt.install_packages("requests") is False
    assert rt.ensure_calls == [], "no pip call without approval"
    msgs = [kw for name, kw in rt.task.events if name == "runtime_message"]
    assert any("auto_install=off" in str(m.get("message", "")) for m in msgs)


def test_display_path_still_asks_user() -> None:
    display = _Display(answer=False)
    rt = _Runtime(auto_install=True, display=display)
    assert rt.install_packages("requests") is False
    assert rt.ensure_calls == []
    assert display.prompts, "display.confirm must be consulted"

    display2 = _Display(answer=True)
    rt2 = _Runtime(auto_install=False, display=display2)
    assert rt2.install_packages("requests") is True
    assert rt2.ensure_calls == [("requests",)]
