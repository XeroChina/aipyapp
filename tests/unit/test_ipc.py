#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for aipyapp.exec.python.ipc (subprocess Python-worker IPC, xero9/S1).

Test-first: written before aipyapp/exec/python/ipc.py and worker.py exist.
The worker runs the user's Python block in a separate process so a C-level
hang (e.g. numpy LoadLibraryEx) can never freeze the agent's main process.
"""

from __future__ import annotations

import types

import pytest

from aipyapp.exec.python.ipc import (
    decode_frame,
    encode_frame,
    marshal_code,
    unmarshal_code,
)


def test_frame_roundtrip() -> None:
    obj = {"type": "exec", "name": "b", "co_b64": "AAAA", "汉字": "值"}
    raw = encode_frame(obj)
    assert isinstance(raw, bytes)
    assert raw.endswith(b"\n")
    assert decode_frame(raw) == obj


def test_decode_frame_rejects_invalid_json() -> None:
    with pytest.raises(ValueError):
        decode_frame(b"not json\n")
    with pytest.raises(ValueError):
        decode_frame(b"")


def test_code_object_marshal_roundtrip() -> None:
    co = compile("x = 1\ny = x + 1\n", "<test>", "exec")
    assert isinstance(unmarshal_code(marshal_code(co)), types.CodeType)


def test_code_object_marshal_preserves_execution() -> None:
    co = compile("result = 6 * 7\n", "<test>", "exec")
    restored = unmarshal_code(marshal_code(co))
    ns: dict = {}
    exec(restored, ns)
    assert ns["result"] == 42
