#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""subprocess-based bash/powershell code execution"""

import traceback
import subprocess
import threading
import time
import codecs
import os
import signal
from typing import Optional

from loguru import logger

from .session_env import merged_env
from .types import ProcessResult
from .treekill import install as _install_treekill

# Windows: tie every Popen to a Job Object so kill()/terminate() takes the
# whole process tree (grandchildren included), not just the direct child.
_install_treekill()


def _signal_tree(process: subprocess.Popen, *, force: bool) -> None:
    """Signal the process and its children. Windows reaches only the process."""
    if os.name == "nt":
        process.kill() if force else process.terminate()
        return
    try:
        os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        # Nothing is left in the group. macOS reports EPERM for zombies.
        pass


def _stop_tree(process: subprocess.Popen) -> None:
    _signal_tree(process, force=False)
    try:
        process.wait(timeout=1)
    except subprocess.TimeoutExpired:
        pass
    # Children may outlive the main process or ignore SIGTERM.
    _signal_tree(process, force=True)


class SubprocessExecutor:
    """使用 subprocess 执行代码块，支持文件和 stdin 脚本。"""

    name = None
    command = None
    stdin_command = None
    timeout = 300  # 默认超时时间为300秒

    def __init__(self, runtime=None):
        self.runtime = runtime
        self.session_env = {}  # 该任务的会话参数，由 BlockExecutor 注入（同一个 dict）
        self.log = logger.bind(src=f'{self.name}_executor')

    def get_cwd(self, block):
        """Explicit child working directory: the block's task directory."""
        base_dir = getattr(block, "base_dir", None)
        if base_dir:
            from pathlib import Path

            return Path(base_dir)
        return None

    def get_cmd(self, block) -> Optional[str]:
        """获取执行命令"""
        path = block.abs_path
        if path:
            cmd = self.command.copy()
            cmd.append(str(path))
        elif self.stdin_command:
            cmd = self.stdin_command.copy()
        else:
            cmd = None
        return cmd

    def __call__(self, block, *, terminal_stream=None, cancel_event=None) -> ProcessResult:
        """执行代码块"""
        cmd = self.get_cmd(block)
        if not cmd:
            return ProcessResult(errstr='No file to execute')

        self.log.info(f"Exec: {cmd}")

        try:
            use_stdin = not block.abs_path
            cp = subprocess.Popen(
                cmd,
                shell=False,
                stdin=subprocess.PIPE if use_stdin else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=False,
                bufsize=0,
                env=merged_env(self.session_env),
                cwd=self.get_cwd(block),
                start_new_session=os.name != "nt",
            )
            if use_stdin and cp.stdin is not None:
                cp.stdin.write(block.code.encode("utf-8"))
                cp.stdin.close()
            stdout_chunks = []
            stderr_chunks = []

            def drain(stream, chunks):
                if stream is None:
                    return
                decoder = codecs.getincrementaldecoder("utf-8")(errors="ignore")
                try:
                    while True:
                        chunk = stream.read(8192)
                        if not chunk:
                            break
                        text = decoder.decode(chunk)
                        chunks.append(text)
                        if terminal_stream is not None:
                            terminal_stream.write(text)
                finally:
                    text = decoder.decode(b"", final=True)
                    if text:
                        chunks.append(text)
                        if terminal_stream is not None:
                            terminal_stream.write(text)
                    stream.close()

            readers = [
                threading.Thread(target=drain, args=(cp.stdout, stdout_chunks), daemon=True),
                threading.Thread(target=drain, args=(cp.stderr, stderr_chunks), daemon=True),
            ]
            for reader in readers:
                reader.start()

            started_at = time.monotonic()
            cancelled = False
            timed_out = False
            while cp.poll() is None:
                if cancel_event is not None and cancel_event.wait(0.1):
                    cancelled = True
                    _stop_tree(cp)
                    break
                if time.monotonic() - started_at >= self.timeout:
                    timed_out = True
                    _signal_tree(cp, force=True)
                    break
                if cancel_event is None:
                    time.sleep(0.1)

            cp.wait()
            for reader in readers:
                # A background child can hold the pipes after the main process
                # exits, so keep honoring cancellation here.
                while reader.is_alive():
                    reader.join(timeout=0.1)
                    if not cancelled and cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        _stop_tree(cp)

            stdout = "".join(stdout_chunks).strip() or None
            stderr = "".join(stderr_chunks).strip() or None
            errstr = None
            if cancelled:
                errstr = "Execution cancelled"
            elif timed_out:
                errstr = f"Execution timed out after {self.timeout} seconds"
            result = ProcessResult(
                stdout=stdout,
                stderr=stderr,
                errstr=errstr,
                returncode=cp.returncode,
            )
        except Exception as e:
            result = ProcessResult(errstr=str(e), traceback=str(traceback.format_exc()))

        return result


class BashExecutor(SubprocessExecutor):
    name = 'bash'
    command = ['bash']
    stdin_command = ['bash', '-s']


class PowerShellExecutor(SubprocessExecutor):
    name = 'powershell'
    command = ['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-OutputEncoding', 'UTF8', '-File']
    stdin_command = [
        'powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass',
        '-OutputEncoding', 'UTF8', '-Command', '-',
    ]

    def get_cmd(self, block) -> Optional[str]:
        path = block.abs_path
        wrapper = os.environ.get("AIPY_SAFE_DELETE_POWERSHELL_WRAPPER")
        if not path or not wrapper:
            return super().get_cmd(block)
        escaped_wrapper = str(wrapper).replace("'", "''")
        escaped_path = str(path).replace("'", "''")
        return [
            'powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass',
            '-OutputEncoding', 'UTF8', '-Command',
            f"& {{ . '{escaped_wrapper}'; & '{escaped_path}' }}",
        ]


class AppleScriptExecutor(SubprocessExecutor):
    name = 'applescript'
    command = ['osascript']
    stdin_command = ['osascript', '-']


class NodeExecutor(SubprocessExecutor):
    name = 'javascript'
    command = ['node']
    stdin_command = ['node', '-']


class MarkdownExecutor(SubprocessExecutor):
    name = 'markdown'

    def __call__(self, block, *, terminal_stream=None, cancel_event=None) -> ProcessResult:
        """Markdown 不执行，只返回成功"""
        output = "Markdown file created/updated successfully"
        if terminal_stream is not None:
            terminal_stream.write(output + "\n")
        return ProcessResult(returncode=0, stdout=output)
