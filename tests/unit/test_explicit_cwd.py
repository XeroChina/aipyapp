#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Explicit task base_dir instead of relying on process-global os.chdir (A1).

CodeBlock paths and subprocess cwd are resolved from an explicit task directory
so block saving / execution do not drift when process cwd changes.  Task.run's
cwd switch is scoped and always restored.
"""

import os
import sys
from pathlib import Path

from aipyapp.aipy.blocks import CodeBlock, CodeBlocks
from aipyapp.aipy.task import _cwd_scope
from aipyapp.exec.prun import SubprocessExecutor


def test_block_abs_path_uses_base_dir_not_process_cwd(tmp_path: Path, monkeypatch) -> None:
    task_dir = tmp_path / "task"
    other_dir = tmp_path / "other"
    task_dir.mkdir()
    other_dir.mkdir()
    monkeypatch.chdir(other_dir)

    block = CodeBlock(name="probe", lang="python", code="print(1)", path="blocks/probe.py")
    block.base_dir = str(task_dir)
    assert block.abs_path == task_dir / "blocks" / "probe.py"

    # Saving must land under base_dir, not under the process cwd.
    assert block.save() is True
    assert (task_dir / "blocks" / "probe.py").read_text(encoding="utf-8") == "print(1)"
    assert not (other_dir / "blocks").exists()


def test_code_blocks_propagate_base_dir(tmp_path: Path, monkeypatch) -> None:
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    monkeypatch.chdir(other_dir)

    blocks = CodeBlocks(base_dir=str(tmp_path / "task"))
    blocks.add_block(CodeBlock(name="p", lang="powershell", code="Write-Output ok"))
    block = blocks["p"]
    assert block.path == "blocks/p.powershell"
    assert block.base_dir == blocks.base_dir
    assert block.abs_path == tmp_path / "task" / "blocks" / "p.powershell"
    assert block.save() is True
    assert (tmp_path / "task" / "blocks" / "p.powershell").is_file()


def test_subprocess_executor_passes_explicit_cwd(tmp_path: Path, monkeypatch) -> None:
    other_dir = tmp_path / "other"
    task_dir = tmp_path / "task"
    other_dir.mkdir()
    task_dir.mkdir()
    monkeypatch.chdir(other_dir)

    exe = SubprocessExecutor()
    block = CodeBlock(
        name="cwd_probe",
        lang="bash",
        code="pass",
        path="blocks/cwd_probe.bash",
        base_dir=str(tmp_path / "task"),
    )
    assert exe.get_cwd(block) == Path(tmp_path / "task")

    class _PythonProbe(SubprocessExecutor):
        name = "probe"

        def get_cmd(self, blk):
            return [sys.executable, "-c", "import os; print(os.getcwd())"]

    result = _PythonProbe()(block)
    assert result.returncode == 0
    assert result.stdout == str(Path(tmp_path / "task").resolve())


def test_cwd_scope_restores_original_directory(tmp_path: Path, monkeypatch) -> None:
    original = tmp_path / "original"
    task_dir = tmp_path / "taskdir"
    original.mkdir()
    task_dir.mkdir()
    monkeypatch.chdir(original)

    with _cwd_scope(task_dir):
        assert Path.cwd().resolve() == task_dir.resolve()
    assert Path.cwd().resolve() == original.resolve()

    # Restoration must also happen on exception.
    try:
        with _cwd_scope(task_dir):
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert Path.cwd().resolve() == original.resolve()
