#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

from rich.console import Console
from rich.markdown import Markdown

from .aipy import CONFIG_DIR, ConfigManager, TaskManager
from .aipy.unified_agent import UnifiedAgent, TaskSwitchRequest
from .bootstrap import init_settings
from .display import DisplayManager
from .plugins.live_display import LiveDisplay

RunMode = Literal['qa', 'task', 'auto']


def _run_task_switch_request(result: TaskSwitchRequest):
    result.task.run(result.instruction)
    if result.goal and result.task.steps:
        result.task.steps[0].data.instruction = result.goal
    result.task.done()
    return result.task


def run_non_interactive(settings, tm, display_manager, console):
    cmd = settings.get('exec_cmd')
    run_json = settings.get('run_json')
    mode = settings.get('mode', 'auto')

    if not (cmd or run_json):
        return None

    if mode in ('auto', 'qa') and cmd and not run_json:
        agent = UnifiedAgent(
            settings,
            display_manager=display_manager,
            enable_task=(mode != 'qa'),
            task_manager=tm,
        )

        _live_ref: list = [None]

        def _on_started(event):
            ld = LiveDisplay()
            ld.__enter__()
            _live_ref[0] = ld

        def _on_stream(event):
            if _live_ref[0] is not None:
                _live_ref[0].update_display(event.chunk, reason=bool(event.reason))

        def _on_completed(event):
            if _live_ref[0] is not None:
                _live_ref[0].__exit__(None, None, None)
                _live_ref[0] = None

        agent.on_event('stream_started', _on_started)
        agent.on_event('stream', _on_stream)
        agent.on_event('stream_completed', _on_completed)

        result = agent.run(cmd)
        if isinstance(result, TaskSwitchRequest):
            return _run_task_switch_request(result)
        if hasattr(result, 'content') and result.content:
            console.print(Markdown(result.content))
        return result

    if run_json:
        task = tm.load_task(run_json)
    else:
        task = tm.new_task()
    cmd = cmd or 'Run the task again'
    task.run(cmd)
    task.done()
    return task


def run(
    instruction: str,
    *,
    workdir: str | Path | None = None,
    mode: RunMode = 'task',
    config_dir: str | Path | None = None,
    role: str | None = None,
    style: str | None = None,
    debug: bool = False,
    quiet: bool = True,
):
    """Run an AiPy instruction from Python code and return the completed task."""
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction must be a non-empty string")
    if mode not in ('qa', 'task', 'auto'):
        raise ValueError("mode must be one of: 'qa', 'task', 'auto'")

    args = SimpleNamespace(
        command='run',
        config_dir=Path(config_dir).expanduser() if config_dir is not None else CONFIG_DIR,
        debug=debug,
        mode=mode,
        role=role,
        style=style,
        instruction=instruction,
        task=None,
    )
    conf = ConfigManager(args.config_dir)
    settings = init_settings(conf, args)
    if workdir is not None:
        settings['workdir'] = str(workdir)
    if quiet:
        display_config = settings.setdefault('display', {})
        display_config['quiet'] = True
    settings['exec_cmd'] = instruction
    settings['run_json'] = None

    console = Console(record=True, quiet=quiet)
    display_manager = DisplayManager(settings.get('display', {}), console=console)
    cwd = os.getcwd()
    try:
        tm = TaskManager(settings, display_manager=display_manager)
        if not tm.client_manager:
            return None
        return run_non_interactive(settings, tm, display_manager, console)
    finally:
        os.chdir(cwd)
