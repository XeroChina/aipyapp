#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations
import sys
import json
import traceback
from io import StringIO
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from aipyapp.aipy import CodeBlock

from ..types import PythonResult
from .mod_dict import DictModuleImporter
from .code_analyzer import fix_and_compile, get_feedback
from .ipc import PythonWorkerClient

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

class PythonExecutor():
    name = 'python'

    def __init__(self, runtime, settings=None):
        self.runtime = runtime
        self.settings = settings
        self.log = logger.bind(src='PythonExecutor')
        self._globals = {'__name__': '__main__', 'input': self.runtime.input}
        self.block_importer = DictModuleImporter()
        exec(INIT_IMPORTS, self._globals)

    def __repr__(self):
        return "<PythonExecutor>"

    @property
    def globals(self):
        return self._globals

    def _prepare(self, block: CodeBlock):
        """Compile (with auto-fixes); return ``(error_result, feedback)``.

        Shared by the in-process and subprocess executors so both paths see the
        same syntax handling, auto-fixes and static-analysis feedback.
        """
        result = PythonResult()

        try:
            issues = fix_and_compile(block)
        except SyntaxError as e:
            result.errstr = f"Syntax error: {str(e)}"
            result.traceback = traceback.format_exc()
            return result, None

        if issues and issues.issues:
            syntax_errors = [i for i in issues.issues if i.issue_type == 'syntax_error']
            if syntax_errors or block.co is None:
                # cannot execute without compiled code: report as an error and
                # skip the analysis feedback (nothing ran)
                result.errstr = (
                    syntax_errors[0].message if syntax_errors else 'Syntax error: block could not be compiled'
                )
                return result, None
            # Static-analysis feedback (auto-fixes + risk warnings) is attached
            # to the result so the LLM sees it in the tool result and can adjust.
            feedback = get_feedback(issues)
            if feedback:
                result.feedback = feedback

        return None, result.feedback

    def __call__(self, block: CodeBlock) -> PythonResult:
        error_result, feedback = self._prepare(block)
        if error_result is not None:
            return error_result
        result = PythonResult()
        if feedback:
            result.feedback = feedback

        runtime = self.runtime
        old_stdout, old_stderr = sys.stdout, sys.stderr
        captured_stdout = StringIO()
        captured_stderr = StringIO()
        sys.stdout, sys.stderr = captured_stdout, captured_stderr
        gs = self._globals.copy()
        gs['utils'] = runtime
        runtime.start_block(block)
        try:
            with self.block_importer:
                exec(block.co, gs)
            self.block_importer.add_module(block.name, block.co)
        except (SystemExit, Exception) as e:
            # 如果是 SystemExit 且已经设置了错误状态，则保留原有错误信息
            if isinstance(e, SystemExit) and \
               runtime.current_state.get('success') is False and \
               runtime.current_state.get('error'):
                pass
            else:
                self.runtime.set_state(success=False, error=str(e))

            self.log.error(f"Error in code block {block.name}: {str(e)}")

            # 如果已经有错误信息，优先使用
            if runtime.current_state.get('error'):
                result.errstr = runtime.current_state.get('error')
            else:
                result.errstr = str(e)

            result.traceback = traceback.format_exc()
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr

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


class SubprocessPythonExecutor(PythonExecutor):
    """Run Python blocks in a separate worker process (xero9 / A2 S1).

    Reuses the parent's compile path (``_prepare``) so syntax handling,
    auto-fixes and feedback are identical, then marshals the compiled code to
    a persistent worker.  A C-level hang inside the worker is bounded by the
    block timeout + tree-kill, and never freezes the agent process.
    """

    name = 'python'

    def __init__(self, runtime, settings=None):
        super().__init__(runtime, settings)
        self._timeout = self._num(settings, 'exec_py_timeout', 120.0)
        self._grace = self._num(settings, 'exec_py_grace', 30.0)
        self._client = None

    @staticmethod
    def _num(settings, key: str, default: float) -> float:
        if settings is not None:
            try:
                return float(settings.get(key, default))
            except (TypeError, ValueError):
                pass
        return default

    def _get_client(self, cwd):
        if self._client is None:
            self._client = PythonWorkerClient(
                cwd=cwd,
                timeout=self._timeout,
                grace=self._grace,
                on_event=self._on_event,
            )
        return self._client

    def _on_event(self, event: str, kwargs: dict) -> None:
        try:
            task = getattr(self.runtime, 'task', None)
            if task is not None and hasattr(task, 'emit'):
                task.emit(event, **kwargs)
        except Exception:
            self.log.debug("subprocess executor: event dispatch failed", event=event)

    def _collect_modules(self, current: CodeBlock) -> dict:
        """Other blocks' compiled code objects, so ``from blocks import x`` works."""
        modules = {}
        task = getattr(self.runtime, 'task', None)
        blocks = getattr(task, 'blocks', None)
        if blocks is None:
            return modules
        try:
            iterator = iter(blocks)
        except TypeError:
            return modules
        for b in iterator:
            if getattr(b, 'name', None) == current.name:
                continue
            if getattr(b, 'co', None) is None:
                try:
                    fix_and_compile(b)
                except Exception:
                    pass
            if getattr(b, 'co', None) is not None:
                modules[b.name] = b.co
        return modules

    def __call__(self, block: CodeBlock) -> PythonResult:
        error_result, feedback = self._prepare(block)
        if error_result is not None:
            return error_result
        result = PythonResult()
        if feedback:
            result.feedback = feedback

        task = getattr(self.runtime, 'task', None)
        cwd = getattr(task, 'cwd', None)
        modules = self._collect_modules(block)
        frame = self._get_client(str(cwd) if cwd else None).execute(
            name=block.name,
            co=block.co,
            filename=str(block.abs_path) if block.abs_path else block.name,
            modules=modules,
        )
        result.stdout = frame.get('stdout')
        result.stderr = frame.get('stderr')
        result.errstr = frame.get('errstr')
        result.traceback = frame.get('traceback')
        states = frame.get('states')
        result.states = self.filter_result(states) if states else None
        return result

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
