#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Subprocess entry point for Python blocks (xero9 / A2 S1).

Reads ``exec`` frames from stdin and writes ``result`` / ``event`` frames to
stdout.  Deliberately dependency-light (no loguru, no numpy/matplotlib) so the
worker starts fast and cannot inherit the agent process's C-level hang state.
User ``print`` output is captured and returned inside the ``result`` frame, so
stdout stays a pure protocol channel.
"""

from __future__ import annotations

import io
import sys
import traceback

from aipyapp.exec.python.ipc import decode_frame, encode_frame, unmarshal_code
from aipyapp.exec.python.mod_dict import DictModuleImporter

_INIT_IMPORTS = (
    "import os\nimport re\nimport sys\nimport json\nimport time\n"
    "import random\nimport traceback\n"
)


class _WorkerUtils:
    """Minimal ``utils`` object exposed to user blocks inside the worker.

    S1 implements the local-state methods and event pass-through; the methods
    that need the main process (input / should_stop / install_packages /
    call_function / persistent state) are stubbed and completed in S2.
    """

    def __init__(self, out, block_states):
        self._out = out
        self.block_states = block_states
        self.current_state = {}

    def _start_block(self, name):
        self.current_state = {}
        self.block_states[name] = self.current_state

    def _emit(self, event, **kwargs):
        self._out.write(encode_frame({"type": "event", "event": event, "kwargs": kwargs}))
        self._out.flush()

    # -- local state ------------------------------------------------------

    def set_state(self, success, **kwargs):
        self.current_state["success"] = success
        self.current_state.update(kwargs)

    def get_block_state(self, name):
        return self.block_states.get(name)

    # -- event pass-through ------------------------------------------------

    def show_image(self, path=None, url=None):
        self._emit("show_image", path=path, url=url)

    # -- S1 stubs (full RPC lands in S2) ------------------------------------

    def set_persistent_state(self, **kwargs):
        self._emit("runtime_message", message="set_persistent_state is unavailable in S1 subprocess mode", status="error")

    def get_persistent_state(self, key):
        return None

    def install_packages(self, *packages):
        self._emit("runtime_message", message="install_packages is unavailable in S1 subprocess mode", status="error")
        return False

    def get_env(self, name, default=None, *, desc=None):
        return default

    def input(self, prompt=""):
        return None

    def get_block_by_name(self, name):
        return None

    def call_function(self, name, **kwargs):
        raise NotImplementedError("call_function is unavailable in S1 subprocess mode")

    def save_shared_data(self, filename, data):
        raise NotImplementedError("save_shared_data is unavailable in S1 subprocess mode")

    def load_shared_data(self, filename):
        raise NotImplementedError("load_shared_data is unavailable in S1 subprocess mode")

    def should_stop(self):
        return False

    def set_operation(self, operation_name, total_items=None):
        pass

    def update_operation(self, current=None, message=""):
        pass

    def finish_operation(self, success=True, message=""):
        pass

    def report_progress(self, progress, message=""):
        pass


def _run_block(msg, gs, importer, utils, out) -> dict:
    name = msg["name"]
    co = unmarshal_code(msg["co_b64"])
    modules = {k: unmarshal_code(v) for k, v in (msg.get("modules") or {}).items()}
    for mod_name, mod_co in modules.items():
        importer.add_module(mod_name, mod_co)

    utils._start_block(name)
    captured_out = io.StringIO()
    captured_err = io.StringIO()
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = captured_out, captured_err
    errstr = None
    tb = None
    try:
        with importer:
            exec(co, gs)
        importer.add_module(name, co)
    except (SystemExit, Exception) as e:
        if isinstance(e, SystemExit) and utils.current_state.get("success") is False and utils.current_state.get("error"):
            pass
        else:
            errstr = str(e)
        tb = traceback.format_exc()
    finally:
        sys.stdout, sys.stderr = old_out, old_err

    return {
        "type": "result",
        "name": name,
        "stdout": captured_out.getvalue().strip() or None,
        "stderr": captured_err.getvalue().strip() or None,
        "errstr": errstr,
        "traceback": tb,
        "states": dict(utils.current_state) or None,
    }


def main(argv=None) -> int:
    stdin = sys.stdin.buffer
    out = sys.stdout.buffer
    block_states = {}
    utils = _WorkerUtils(out, block_states)
    gs = {"__name__": "__main__", "input": lambda prompt="": None}
    exec(_INIT_IMPORTS, gs)
    gs["utils"] = utils
    importer = DictModuleImporter()
    while True:
        line = stdin.readline()
        if not line:
            break
        try:
            msg = decode_frame(line)
        except ValueError:
            continue
        typ = msg.get("type")
        if typ == "shutdown":
            break
        if typ == "exec":
            result = _run_block(msg, gs, importer, utils, out)
            out.write(encode_frame(result))
            out.flush()
        # "stop" is handled by the parent killing the tree in S1; S2 adds async stop.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
