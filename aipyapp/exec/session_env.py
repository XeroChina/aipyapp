#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""逐任务的执行环境：safe-delete / sandbox 的会话参数。

这些值属于单个任务（会话），**不能写进进程级的 ``os.environ``**：ACP 的 aipyapp 进程按沙箱会话 ID 复用，
没有沙箱的平台（macOS、Linux）上所有会话共用同一个进程，写进去就会互相覆盖——打开任务 B 之后回到任务 A
执行代码，用的是 B 的 safe-delete 目录和会话 ID，A 的删除请求会被送进 B 的确认流程。

做法：值存在 ``Task.session_env`` 上，执行代码时按任务注入——
- 子进程（bash、node、RunPython……）：``merged_env()`` 把它并进该子进程的 ``env``；
- 进程内执行的 Python 代码：``in_process_scope()`` 把它绑定到当前上下文（safe_delete/request.py 优先读它）。
"""

from __future__ import annotations

import contextlib
import os
import sys
from typing import Any, Iterator, Mapping

# ACP `_meta.aipy.safe_delete` / `sandbox` 的字段 -> 环境变量。字段名同时接受 camelCase 与 snake_case。
_SAFE_DELETE_FIELDS = (
    ("AIPY_SAFE_DELETE_SESSION_DIR", ("sessionDir", "session_dir")),
    ("AIPY_SAFE_DELETE_SESSION_ID", ("sessionId", "session_id")),
    ("AIPY_SAFE_DELETE_CONFIG_PATH", ("configPath", "config_path")),
)
_SANDBOX_FIELDS = (
    ("AIPY_SANDBOX_SESSION_ID", ("sessionId", "session_id")),
    ("AIPY_SANDBOX_POLICY", ("policy",)),
)

# sitecustomize.py 里注册的别名：指向 safe_delete/request.py 这个模块（它在 PYTHONPATH 上叫 `request`，名字太泛，不直接引用）。
_HOOK_MODULE = "aipy_safe_delete_request"


def _collect(source: Mapping[str, Any] | None, fields) -> dict[str, str]:
    env: dict[str, str] = {}
    if not isinstance(source, Mapping):
        return env
    for name, keys in fields:
        for key in keys:
            value = source.get(key)
            if value:
                env[name] = str(value)
                break
    return env


def session_env_from_meta(safe_delete: Mapping[str, Any] | None, sandbox: Mapping[str, Any] | None) -> dict[str, str]:
    """从 ACP 会话元数据取出该任务的 safe-delete / sandbox 环境变量；空值不产生变量。"""
    return {**_collect(safe_delete, _SAFE_DELETE_FIELDS), **_collect(sandbox, _SANDBOX_FIELDS)}


def replace_in_place(target: dict[str, str], new: Mapping[str, str]) -> None:
    """原地把 target 换成 new 的内容：新值写入，不再下发的键删除。

    不能先 clear() 再 update()：BlockExecutor、各执行器和正在执行代码的线程读的是同一个 dict，
    清空到写回之间的一瞬间读到空，safe-delete 就失效了。这里 new 里有的键始终在位，只有被撤销的键才会消失。
    """
    target.update(new)
    for key in [key for key in target if key not in new]:
        target.pop(key, None)


def merged_env(session_env: Mapping[str, str] | None) -> dict[str, str] | None:
    """子进程的环境：进程环境 + 该任务的会话参数。没有会话参数时返回 None（子进程照常继承进程环境）。"""
    if not session_env:
        return None
    return {**os.environ, **session_env}


@contextlib.contextmanager
def in_process_scope(session_env: Mapping[str, str] | None) -> Iterator[None]:
    """进程内执行该任务的代码期间，让 safe-delete 的拦截读取该任务的会话参数而不是进程环境。

    绑定在 contextvars 上：``asyncio.to_thread`` 会带上当前上下文，不同任务的线程互不影响。
    safe-delete 没有安装（模块别名不存在）时什么都不做。
    """
    hook = sys.modules.get(_HOOK_MODULE)
    if not session_env or hook is None or not hasattr(hook, "bind_session"):
        yield
        return
    token = hook.bind_session(session_env)
    try:
        yield
    finally:
        hook.reset_session(token)
