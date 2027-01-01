#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ACP stdio stdout routing (xero2).

The published SDK's Windows transport writes JSON-RPC frames through
``sys.stdout.buffer`` at runtime (``acp.stdio._StdoutTransport``).  The old
``_redirect_stdout_to_stderr()`` pointed ``sys.stdout`` at stderr, so every
frame ended up on stderr and clients never saw the initialize response.
The split proxy keeps binary writes on the real stdout while stray text
(``print``, ``os.write(1, ...)``) goes to stderr.
"""

import subprocess
import sys
import textwrap

import pytest

_CODE = textwrap.dedent(
    """
    import os, sys
    from aipyapp.apps.acp.main import _redirect_stdout_to_stderr

    _redirect_stdout_to_stderr()
    os.write(1, b"FD1\\n")
    print("TEXT")
    sys.stdout.buffer.write(b"FRAME\\n")
    sys.stdout.buffer.flush()
    """
)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-specific transport behaviour")
def test_stdout_split_keeps_frames_on_real_stdout() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", _CODE],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "FRAME" in proc.stdout
    assert "FRAME" not in proc.stderr
    assert "TEXT" in proc.stderr
    assert "FD1" in proc.stderr
