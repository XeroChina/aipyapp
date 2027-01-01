#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Process-tree kill helpers for aipyapp subprocess execution.

On Windows ``subprocess.run(timeout=...)`` only terminates the direct child
(``Popen.kill()``).  When the child is a wrapper (scoop shim, ``cmd`` launcher,
``git`` bootstrap) its own children keep the stdout/stderr pipes open, so the
subsequent ``communicate()`` blocks forever even though the timeout already
fired.  That is the root cause of "git clone hangs for 15 minutes inside an
agent process while git works fine in a terminal".

Fix: put every ``subprocess.Popen`` in its own Job Object with
``JOB_OBJECT_LIMIT_KILL_ON_CLOSE`` and make ``kill()`` / ``terminate()`` call
``TerminateJobObject`` so the whole tree dies at once.  The patch is installed
idempotently via :func:`install` and is a no-op on non-Windows platforms.

Usage::

    from aipyapp.exec.treekill import install, kill_live_children

    install()                      # safe to call repeatedly / from any entry point
    n = kill_live_children()       # terminate all still-running children (cancel path)
"""

from __future__ import annotations

import subprocess
import sys
import weakref
from typing import Any

from loguru import logger

__all__ = ["install", "kill_live_children", "is_installed"]

# Live Popen instances (weak refs) so the cancel path can terminate them.
_LIVE_POPEN: "weakref.WeakSet[Any]" = weakref.WeakSet()


def is_installed() -> bool:
    """Whether the tree-kill patch has been installed in this process."""
    return bool(getattr(subprocess.Popen, "_aipy_tree_kill", False))


def kill_live_children() -> int:
    """Kill every still-running child process; return how many were killed.

    Called from the ACP ``session/cancel`` path (and anywhere else that needs
    to unblock a stuck ``subprocess`` wait) so a blocked pipe read returns
    instead of hanging forever.
    """
    killed = 0
    for proc in list(_LIVE_POPEN):
        try:
            if proc.poll() is None:
                proc.kill()
                killed += 1
        except Exception:
            logger.debug("treekill: failed to kill pid={}", getattr(proc, "pid", "?"))
    return killed


def _install_windows_tree_kill() -> bool:
    """Patch ``subprocess.Popen`` so kills terminate the whole process tree."""
    if is_installed():
        return True
    if sys.platform != "win32":
        logger.debug("treekill: not windows, skipping")
        return False

    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.windll.kernel32

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_ulonglong),
            ("WriteOperationCount", ctypes.c_ulonglong),
            ("OtherOperationCount", ctypes.c_ulonglong),
            ("ReadTransferCount", ctypes.c_ulonglong),
            ("WriteTransferCount", ctypes.c_ulonglong),
            ("OtherTransferCount", ctypes.c_ulonglong),
        ]

    class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong
    ]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.TerminateJobObject.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
    JobObjectExtendedLimitInformation = 9

    def _new_job(proc_handle: int):
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = kernel32.SetInformationJobObject(
            job, JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info)
        )
        if not ok:
            kernel32.CloseHandle(job)
            return None
        if not kernel32.AssignProcessToJobObject(job, proc_handle):
            kernel32.CloseHandle(job)
            return None
        return job

    _BasePopen = subprocess.Popen

    class _TreeKillPopen(_BasePopen):
        """Popen subclass that ties the child (and its descendants) to a Job Object."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._aipy_job = 0
            try:
                handle = int(getattr(self, "_handle", 0) or 0)
                if handle:
                    job = _new_job(handle)
                    if job:
                        self._aipy_job = job
                        # Close the job handle when this Popen is garbage collected.
                        weakref.finalize(self, kernel32.CloseHandle, job)
                        _LIVE_POPEN.add(self)
            except Exception:
                logger.debug("treekill: job setup failed for pid={}", getattr(self, "pid", "?"))

        def kill(self) -> None:
            if self._aipy_job:
                try:
                    kernel32.TerminateJobObject(self._aipy_job, 1)
                    self._aipy_job = 0
                except Exception:
                    logger.debug("treekill: TerminateJobObject failed for pid={}", getattr(self, "pid", "?"))
            super().kill()

        def terminate(self) -> None:
            if self._aipy_job:
                try:
                    kernel32.TerminateJobObject(self._aipy_job, 1)
                    self._aipy_job = 0
                except Exception:
                    logger.debug("treekill: TerminateJobObject failed for pid={}", getattr(self, "pid", "?"))
            super().terminate()

    _TreeKillPopen._aipy_tree_kill = True
    subprocess.Popen = _TreeKillPopen  # type: ignore[misc]
    logger.info("treekill: Job Object process-tree kill installed")
    return True


def install() -> bool:
    """Install the tree-kill patch (idempotent).  Returns True when active."""
    return _install_windows_tree_kill()