#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations
import builtins
import os
import sys
import json
import traceback
from io import StringIO
import threading
import socket
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from aipyapp.aipy import CodeBlock

from ..session_env import in_process_scope
from ..types import PythonResult
from .mod_dict import DictModuleImporter
from .code_analyzer import fix_and_compile, _code_analyzer

INIT_IMPORTS = """
import os
import re
import sys
import json
import time
import random
import traceback
"""

def is_json_serializable(obj):
    try:
        json.dumps(obj, ensure_ascii=False, default=str)
        return True
    except (TypeError, OverflowError):
        return False

def diff_dicts(dict1, dict2):
    diff = {}
    for key, value in dict1.items():
        if key not in dict2:
            diff[key] = value
            continue

        try:
            if value != dict2[key]:
                diff[key] = value
        except Exception:
            pass
    return diff

class ThreadBoundStreamProxy:
    """Route stdio only for the current execution thread."""

    def __init__(self, fallback):
        self.fallback = fallback
        self._local = threading.local()

    def bind(self, stream):
        self._local.stream = stream

    def unbind(self):
        self._local.stream = None

    @property
    def stream(self):
        return getattr(self._local, "stream", None) or self.fallback

    def write(self, data):
        return self.stream.write(data)

    def flush(self):
        return self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


_STREAM_PROXY_LOCK = threading.Lock()


def bind_thread_stream(name, stream):
    with _STREAM_PROXY_LOCK:
        current = getattr(sys, name)
        if isinstance(current, ThreadBoundStreamProxy):
            proxy = current
        else:
            proxy = ThreadBoundStreamProxy(current)
            setattr(sys, name, proxy)
    proxy.bind(stream)
    return proxy


class TaskLogStream:
    def __init__(self, capture, log, terminal_stream=None):
        self.capture = capture
        self.log = log
        self.terminal_stream = terminal_stream
        self._pending = ""

    def write(self, data):
        self.capture.write(data)
        if self.terminal_stream is not None:
            self.terminal_stream.write(data)
        self._pending += data

        while "\n" in self._pending:
            line, self._pending = self._pending.split("\n", 1)
            text = line.rstrip("\r")
            if text:
                self.log(text)

        return len(data)

    def flush(self):
        if self.terminal_stream is not None:
            self.terminal_stream.flush()
        text = self._pending.rstrip("\r\n")
        if text:
            self.log(text)
        self._pending = ""

    def writelines(self, lines):
        for line in lines:
            self.write(line)

    @property
    def encoding(self):
        return "utf-8"

    def isatty(self):
        return False


class BlockedStdin:
    message = 'Reading from stdin is disabled in Python code blocks'

    def _raise(self, *args, **kwargs):
        raise RuntimeError(self.message)

    read = _raise
    readline = _raise
    readlines = _raise
    __next__ = _raise
    fileno = _raise

    def __iter__(self):
        return self

    def readable(self):
        return True

    @property
    def encoding(self):
        return getattr(sys.__stdin__, 'encoding', None)

    @property
    def errors(self):
        return getattr(sys.__stdin__, 'errors', None)

    @property
    def buffer(self):
        return self


def blocked_input(prompt: str = '') -> str:
    raise RuntimeError(BlockedStdin.message)


class BlockedProcessExit(RuntimeError):
    pass


class ExecutionCancelled(BaseException):
    pass


def format_process_exit_call(name, args=None, kwargs=None):
    args = args or ()
    kwargs = kwargs or {}

    values = []
    if args:
        values.append(repr(args[0]))
    elif 'code' in kwargs:
        values.append(f"code={kwargs['code']!r}")

    return f"{name}({', '.join(values)})"


class ProcessExitGuard:
    message = 'Process exit is disabled in Python code blocks'

    def __init__(self):
        self._restore = []

    def __enter__(self):
        self._replace(sys, 'exit', self._blocked('sys.exit'))
        self._replace(builtins, 'exit', self._blocked('exit'))
        self._replace(builtins, 'quit', self._blocked('quit'))

        self._replace(os, '_exit', self._blocked('os._exit'))
        self._replace(os, 'abort', self._blocked('os.abort'))
        for name in (
            'execl',
            'execle',
            'execlp',
            'execlpe',
            'execv',
            'execve',
            'execvp',
            'execvpe',
        ):
            self._replace(os, name, self._blocked(f'os.{name}'))

        return self

    def __exit__(self, exc_type, exc, tb):
        for obj, name, original in reversed(self._restore):
            setattr(obj, name, original)
        self._restore.clear()
        return False

    def _replace(self, obj, name, value):
        if not hasattr(obj, name):
            return

        self._restore.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    def _blocked(self, name):
        def raise_blocked_exit(*args, **kwargs):
            call = format_process_exit_call(name, args, kwargs)
            raise BlockedProcessExit(f'{self.message}: {call}')

        return raise_blocked_exit


def format_system_exit(e: SystemExit):
    call = format_process_exit_call('SystemExit', (e.code,))
    return f'{ProcessExitGuard.message}: {call}'


class PythonExecutor():
    name = 'python'

    def __init__(self, runtime):
        self.runtime = runtime
        self.session_env = {}  # 该任务的会话参数，由 BlockExecutor 注入（同一个 dict）
        self.log = logger.bind(src='PythonExecutor')
        self._globals = {'__name__': '__main__', 'input': blocked_input}
        self.block_importer = DictModuleImporter()
        self.blocked_stdin = BlockedStdin()
        self._server_resources = {}
        self._server_resources_lock = threading.Lock()
        exec(INIT_IMPORTS, self._globals)

    def __repr__(self):
        return "<PythonExecutor>"

    @property
    def globals(self):
        return self._globals

    def __call__(
        self,
        block: CodeBlock,
        *,
        terminal_stream=None,
        cancel_event=None,
    ) -> PythonResult:
        result = PythonResult()

        try:
            issues = fix_and_compile(block)
        except SyntaxError as e:
            result.errstr = f"Syntax error: {str(e)}"
            result.traceback = traceback.format_exc()
            return result

        if issues is not None:
            issue_list = getattr(issues, "issues", issues)
            syntax = [i for i in issue_list if getattr(i, "issue_type", None) == "syntax_error"]
            if syntax or block.co is None:
                # cannot execute without compiled code: report as an error and
                # skip the analysis feedback (nothing ran)
                result.errstr = (
                    syntax[0].message if syntax else "Syntax error: block could not be compiled"
                )
                return result
            # Static-analysis feedback (auto-fixes + risk warnings) is attached
            # to the result so the LLM sees it in the tool result and can adjust.
            feedback = _code_analyzer.get_feedback_for_llm(issue_list) if issue_list else ""
            if feedback:
                result.feedback = feedback

        runtime = self.runtime
        captured_stdout = StringIO()
        captured_stderr = StringIO()
        task_log = getattr(getattr(runtime, "task", None), "log", None)
        stdout_log = task_log.info if task_log else self.log.info
        stderr_log = task_log.error if task_log else self.log.error
        stdout_stream = TaskLogStream(captured_stdout, stdout_log, terminal_stream)
        stderr_stream = TaskLogStream(captured_stderr, stderr_log, terminal_stream)
        stdout_proxy = bind_thread_stream("stdout", stdout_stream)
        stderr_proxy = bind_thread_stream("stderr", stderr_stream)
        stdin_proxy = bind_thread_stream("stdin", self.blocked_stdin)
        gs = self._globals.copy()
        gs['input'] = blocked_input
        gs['utils'] = runtime
        if block.abs_path:
            gs['__file__'] = str(block.abs_path)
        runtime.start_block(block)
        old_trace = sys.gettrace()

        def cancellation_trace(frame, event, arg):
            if cancel_event is not None and cancel_event.is_set():
                raise ExecutionCancelled("Execution cancelled")
            return cancellation_trace

        try:
            if cancel_event is not None:
                sys.settrace(cancellation_trace)
            with ProcessExitGuard(), self.block_importer, in_process_scope(self.session_env):
                exec(block.co, gs)
            self.block_importer.add_module(block.name, block.co)
        except ExecutionCancelled as e:
            error = str(e)
            self.runtime.set_state(success=False, error=error)
            result.errstr = error
        except (SystemExit, Exception) as e:
            error = format_system_exit(e) if isinstance(e, SystemExit) else str(e)
            # 如果是 SystemExit 且已经设置了错误状态，则保留原有错误信息
            if isinstance(e, SystemExit) and \
               runtime.current_state.get('success') is False and \
               runtime.current_state.get('error'):
                pass
            else:
                self.runtime.set_state(success=False, error=error)

            self.log.error(f"Error in code block {block.name}: {error}")

            # 如果已经有错误信息，优先使用
            if runtime.current_state.get('error'):
                result.errstr = runtime.current_state.get('error')
            else:
                result.errstr = error

            result.traceback = traceback.format_exc()
        finally:
            sys.settrace(old_trace)
            self._remember_server_resources(gs)
            stdout_stream.flush()
            stderr_stream.flush()
            stdout_proxy.unbind()
            stderr_proxy.unbind()
            stdin_proxy.unbind()

        s = captured_stdout.getvalue().strip()
        if s:
            result.stdout = s if is_json_serializable(s) else '<filtered: cannot json-serialize>'
        s = captured_stderr.getvalue().strip()
        if s:
            result.stderr = s if is_json_serializable(s) else '<filtered: cannot json-serialize>'

        vars = runtime.current_state
        if vars:
            result.states = self.filter_result(vars)

        return result

    def _remember_server_resources(self, namespace):
        resources = {}
        for value in namespace.values():
            if isinstance(value, type):
                continue
            try:
                is_server = callable(getattr(value, 'server_close', None))
                is_listener = isinstance(value, socket.socket) and bool(
                    value.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN)
                )
            except (OSError, TypeError, ValueError):
                continue
            if is_server or is_listener:
                resources[id(value)] = value

        if resources:
            with self._server_resources_lock:
                self._server_resources.update(resources)

    def cleanup(self):
        """Close listening resources created by executed Python blocks."""
        with self._server_resources_lock:
            resources = list(self._server_resources.values())
            self._server_resources.clear()

        for resource in resources:
            try:
                if hasattr(resource, 'should_exit'):
                    resource.should_exit = True
                close = getattr(resource, 'server_close', None)
                if not callable(close):
                    close = getattr(resource, 'close', None)
                if callable(close):
                    close()
            except Exception as e:
                self.log.warning(f'Failed to close Exec server resource: {e}')

            shutdown = getattr(resource, 'shutdown', None)
            if callable(shutdown):
                def shutdown_safely():
                    try:
                        shutdown()
                    except Exception as e:
                        self.log.warning(f'Failed to shut down Exec server resource: {e}')

                thread = threading.Thread(target=shutdown_safely, daemon=True)
                thread.start()
                thread.join(timeout=1)

    def filter_result(self, vars):
        if isinstance(vars, dict):
            ret = {}
            for key in vars.keys():
                if key in self.runtime.envs:
                    ret[key] = '<masked>'
                else:
                    ret[key] = self.filter_result(vars[key])
        elif isinstance(vars, list):
            ret = [self.filter_result(v) for v in vars]
        else:
            ret = vars if is_json_serializable(vars) else '<filtered>'
        return ret
