#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Code analysis pipeline tests (xero5).

* ``DangerousCallRule`` flags os.system / shutil.rmtree / shell=True as
  unfixable warnings (code still runs).
* ``fix_and_compile`` now returns the ``Issues`` (it used to discard them) and
  ``PythonExecutor`` attaches the feedback to ``PythonResult.feedback`` so the
  LLM actually sees it in the tool result.
"""

import pytest

from aipyapp.aipy.blocks import CodeBlock
from aipyapp.exec.python.code_analyzer import (
    DangerousCallRule,
    fix_and_compile,
    get_feedback,
)
from aipyapp.exec.python.executor import PythonExecutor
from aipyapp.exec.types import PythonResult
from aipyapp.aipy.tools.exec_tool import ExecToolResult


class _Runtime:
    """Minimal runtime surface used by PythonExecutor."""

    def __init__(self):
        self.envs = {}
        self.current_state = {}

    def input(self, prompt=""):
        return ""

    def start_block(self, block):
        self.current_state = {}

    def set_state(self, **kwargs):
        self.current_state.update(kwargs)


def _block(code: str, name: str = "b") -> CodeBlock:
    return CodeBlock(name=name, lang="python", code=code)


DANGEROUS = """import os
import shutil
import subprocess

def risky():
    os.system("echo hi")
    shutil.rmtree("/tmp/does-not-exist")
    subprocess.run("echo hi", shell=True)
"""


def test_dangerous_calls_flagged() -> None:
    block = _block(DANGEROUS)
    issues = fix_and_compile(block)

    danger = [i for i in issues.issues if i.issue_type == DangerousCallRule.ISSUE_TYPE]
    assert len(danger) == 3, [str(i) for i in danger]
    assert all(not i.fixable for i in danger)
    assert "os.system" in " ".join(i.message for i in danger)
    assert "shutil.rmtree" in " ".join(i.message for i in danger)
    assert "shell=True" in " ".join(i.message for i in danger)
    # warning does not block compilation
    assert block.co is not None


def test_safe_code_not_flagged() -> None:
    block = _block('import subprocess\nsubprocess.run(["echo", "hi"], shell=False)\n')
    issues = fix_and_compile(block)
    assert [i for i in issues.issues if i.issue_type == DangerousCallRule.ISSUE_TYPE] == []
    assert get_feedback(issues) == ""


def test_forbidden_import_still_fixed() -> None:
    block = _block("import utils\nx = 1\n")
    issues = fix_and_compile(block)
    assert any(i.issue_type == "import_error" and i.fixable for i in issues.issues)
    feedback = get_feedback(issues)
    assert "已自动修复" in feedback
    assert block.co is not None


def test_issues_returned_only_once_per_compiled_block() -> None:
    block = _block(DANGEROUS)
    first = fix_and_compile(block)
    assert first.issues
    second = fix_and_compile(block)
    assert second.issues == []


def test_feedback_text_mentions_risk_and_runs() -> None:
    issues = fix_and_compile(_block(DANGEROUS))
    feedback = get_feedback(issues)
    assert "风险提示" in feedback
    assert "代码仍会执行" in feedback
    assert "os.system" in feedback


def test_executor_attaches_feedback_and_still_runs() -> None:
    code = "import shutil\n\ndef cleanup(path):\n    shutil.rmtree(path)\n\nvalue = 42\n"
    result = PythonExecutor(_Runtime())(_block(code, name="danger"))
    assert isinstance(result, PythonResult)
    assert result.errstr is None
    assert result.feedback and "shutil.rmtree" in result.feedback

    # feedback must survive serialization into the tool result the LLM sees
    js = ExecToolResult(block_name="danger", result=result).to_json()
    assert "风险提示" in js


def test_executor_clean_code_has_no_feedback() -> None:
    result = PythonExecutor(_Runtime())(_block("value = 1 + 1\n", name="clean"))
    assert result.errstr is None
    assert result.feedback is None


def test_executor_syntax_error_reports_and_skips_feedback() -> None:
    block = _block("def oops(:\n    pass\n", name="bad")
    issues = fix_and_compile(block)
    assert any(i.issue_type == "syntax_error" for i in issues.issues)
    assert block.co is None

    result = PythonExecutor(_Runtime())(block)
    assert result.errstr and result.errstr.startswith("Syntax error")
    assert result.feedback is None
