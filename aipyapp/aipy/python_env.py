#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Environment helpers for Python subprocesses."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _find_tcl_tk_libraries(
    prefix: Path, platform: str | None = None
) -> tuple[Path, Path] | None:
    """Find Tcl/Tk resource directories in a Python installation prefix."""
    platform = platform or sys.platform
    search_roots = (prefix / "tcl", prefix / "lib") if platform == "win32" else (
        prefix / "lib",
        prefix / "tcl",
    )

    for root in search_roots:
        if not root.is_dir():
            continue
        tcl_dirs = sorted(root.glob("tcl[0-9]*"), reverse=True)
        tk_dirs = sorted(root.glob("tk[0-9]*"), reverse=True)
        for tcl_dir in tcl_dirs:
            if not (tcl_dir / "init.tcl").is_file():
                continue
            for tk_dir in tk_dirs:
                if (tk_dir / "tk.tcl").is_file():
                    return tcl_dir, tk_dir
    return None


def python_subprocess_env() -> dict[str, str]:
    """Return inherited environment with standalone Tcl/Tk paths when present.

    Virtual environments created from python-build-standalone can lose the
    base installation's Tcl/Tk resource lookup. Explicit user configuration
    always wins.
    """
    env = os.environ.copy()
    if env.get("TCL_LIBRARY") and env.get("TK_LIBRARY"):
        return env

    prefixes = []
    for raw_prefix in (sys.base_prefix, sys.prefix, Path(sys.executable).parent.parent):
        prefix = Path(raw_prefix).resolve()
        if prefix not in prefixes:
            prefixes.append(prefix)

    for prefix in prefixes:
        libraries = _find_tcl_tk_libraries(prefix)
        if libraries is None:
            continue
        tcl_dir, tk_dir = libraries
        env.setdefault("TCL_LIBRARY", str(tcl_dir))
        env.setdefault("TK_LIBRARY", str(tk_dir))
        break
    return env
