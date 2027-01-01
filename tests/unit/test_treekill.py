#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for aipyapp.exec.treekill (process-tree kill on Windows).

The tree-kill patch replaces the process-wide ``subprocess.Popen`` class, so
the timeout cases run in an isolated subprocess to avoid leaking the patch
into other tests in the same pytest session.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

_CHILD_SCRIPT = r"""
import subprocess, sys, time
sys.path.insert(0, sys.argv[1])
from aipyapp.exec.treekill import install, is_installed, kill_live_children

assert install() is True, "install() must return True on windows"
assert install() is True, "install() must be idempotent"
assert is_installed() is True

# grandchild holds the pipes: direct kill alone would leave communicate() hanging
t = time.time()
try:
    subprocess.run(
        [sys.executable, "-c",
         "import subprocess,sys,time; "
         "subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
         "time.sleep(60)"],
        capture_output=True, timeout=3,
    )
    print("NO_TIMEOUT", flush=True)
    sys.exit(2)
except subprocess.TimeoutExpired:
    elapsed = time.time() - t
    print(f"TIMEOUT_OK {elapsed:.2f}", flush=True)
    assert elapsed < 8, f"timeout fired too late: {elapsed:.2f}s"

print("KILLED_LIVE", kill_live_children(), flush=True)
print("TREEKILL_CHILD_OK", flush=True)
"""


@pytest.mark.skipif(sys.platform != "win32", reason="Job Object is Windows-only")
def test_treekill_timeout_kills_whole_tree(tmp_path: Path) -> None:
    """A grandchild holding the pipes must not keep communicate() hanging."""
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD_SCRIPT, str(REPO_ROOT)],
        capture_output=True, text=True, timeout=60,
    )
    out = proc.stdout
    assert proc.returncode == 0, f"child failed: rc={proc.returncode}\n{out}\n{proc.stderr}"
    assert "TIMEOUT_OK" in out
    assert "TREEKILL_CHILD_OK" in out
    assert "NO_TIMEOUT" not in out


@pytest.mark.skipif(sys.platform != "win32", reason="Job Object is Windows-only")
def test_treekill_install_idempotent_and_kill_live() -> None:
    """install() is safe to call repeatedly; kill_live_children returns a count."""
    script = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from aipyapp.exec.treekill import install, kill_live_children; "
        "a=install(); b=install(); n=kill_live_children(); "
        "print(a, b, n)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, str(REPO_ROOT)],
        capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "True True 0"


def test_treekill_noop_on_non_windows(monkeypatch) -> None:
    """On non-Windows the patch must not be installed and install() returns False."""
    monkeypatch.setattr(sys, "platform", "linux")
    # The patch may already be installed process-wide (prun installs it at
    # import time), which would make is_installed() True regardless of the
    # platform guard.  Verify the guard itself instead: a freshly loaded
    # module on a non-Windows platform must refuse to install.
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "treekill_nonwin", REPO_ROOT / "aipyapp" / "exec" / "treekill.py"
    )
    tk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tk)
    # simulate a process where the patch was never installed
    try:
        delattr(subprocess.Popen, "_aipy_tree_kill")
    except AttributeError:
        pass
    assert tk.install() is False