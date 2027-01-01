#!/usr/bin/env python
# -*- coding: utf-8 -*-
from pathlib import Path
from importlib.resources import read_text

from rich.console import Console
from rich.text import Text
from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from prompt_toolkit.styles import Style
from prompt_toolkit.cursor_shapes import CursorShape
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory

from ..aipy import TaskManager
from ..aipy.unified_agent import UnifiedAgent, TaskSwitchRequest
from ..api import _run_task_switch_request

from .. import T, __version__, __respath__
from .command import CommandManager, TaskModeResult, CommandError, CommandResult, CommandManagerConfig, CommandContext
from ..display import DisplayManager
from ..plugins.live_display import LiveDisplay

STYLE_MAIN = {'completion-menu.completion': 'bg:green #ffffff', 'completion-menu.completion.current': 'bg:#444444 #ffffff', 'completion-menu.meta': 'bg:#000000 #999999', 'completion-menu.meta.current': 'bg:#444444 #aaaaaa', 'prompt': 'green', 'bottom-toolbar': 'bg:#FFFFFF green'}

STYLE_TASK = {
    'completion-menu.completion': 'bg:#008080 #ffffff',  # 深蓝背景，白色文本
    'completion-menu.completion.current': 'bg:#005577 #ffffff',  # 当前选中，亮蓝
    'completion-menu.meta': 'bg:#002244 #cccccc',  # 补全项的 meta 信息
    'completion-menu.meta.current': 'bg:#005577 #eeeeee',  # 当前选中的 meta
    'prompt': '#008080',
    'bottom-toolbar': "bg:#880000 #008080",
}


class InteractiveConsole:
    def __init__(self, task_manager, console, settings):
        """
        初始化控制台

        Args:
            settings: 应用设置
            task_manager: TaskManager 实例
            console: Rich Console 实例
        """
        self.settings = settings
        self.tm = task_manager
        self.console = console
        self.task = None
        self.mode = settings.get('mode', 'auto')

        # 创建历史记录
        self.history = FileHistory(str(settings['config_dir'] / ".history"))

        # 创建命令管理器配置
        command_config = self._create_command_config()

        # 创建运行时上下文
        self.command_context = self._create_command_context()

        # 创建命令管理器
        self.command_manager = CommandManager(command_config, self.command_context)

        # 创建提示会话
        self.session = self._create_prompt_session()

        # 样式
        self.style_main = Style.from_dict(STYLE_MAIN)
        self.style_task = Style.from_dict(STYLE_TASK)

    def _create_command_config(self) -> CommandManagerConfig:
        """创建命令管理器配置"""
        return CommandManagerConfig(
            settings=self.settings,
            builtin_command_dir=Path(__respath__ / "commands"),
            custom_command_dirs=[
                Path(self.settings['config_dir']) / "commands"
                # 可以添加更多自定义命令目录
            ],
        )

    def _create_command_context(self) -> CommandContext:
        """创建运行时上下文"""
        return CommandContext(tm=self.tm, task=None, console=self.console, settings=self.settings)

    def _create_prompt_session(self) -> PromptSession:
        """创建提示会话"""
        return PromptSession(
            history=self.history,
            completer=self.command_manager,  # CommandManager 实现了 Completer 接口
            auto_suggest=AutoSuggestFromHistory(),
            bottom_toolbar=self.get_bottom_toolbar,
            key_bindings=self.command_manager.key_bindings,
        )

    def get_main_status(self):
        status = self.tm.get_status()
        try:
            mcp_text = f" | MCP: {T('Enabled') if status['mcp_enabled'] else T('Disabled')}"
        except KeyError:
            mcp_text = ""
        return f"LLM: {status['llm']} | Role: {status['role']} | Display: {status['display']} | Tasks: {status['tasks']}{mcp_text}"

    def get_task_status(self):
        if self.command_context.task:
            status = self.command_context.task.get_status()
            return f"LLM: {status['llm']} | Blocks: {status['blocks']} | Steps: {status['steps']}"
        return ""

    def get_bottom_toolbar(self):
        if self.command_context.is_task_mode():
            status = self.get_task_status()
            text = f"[AI] {status}"
        elif hasattr(self, '_agent') and self._agent is not None:
            mode_label = {'qa': 'Q&A', 'task': 'Task', 'auto': 'Auto'}.get(self._agent.mode, 'Auto')
            status = self.get_main_status()
            text = f"[{mode_label}] {status}"
        else:
            status = self.get_main_status()
            text = f"[Main] {status}"
        return [('class:bottom-toolbar', text)]

    def _input_with_multiline(self, prompt_text, task_mode=False):
        """获取用户输入（支持多行）"""
        style = self.style_task if task_mode else self.style_main
        cursor_shape = CursorShape.BLOCK if task_mode else CursorShape.BEAM

        first_line = self.session.prompt([("class:prompt", prompt_text)], style=style, cursor=cursor_shape)

        if not first_line.endswith("\\"):
            return first_line

        # 多行输入
        lines = [first_line.rstrip("\\")]
        while True:
            next_line = self.session.prompt([("class:prompt", "... ")], style=style)
            if next_line.endswith("\\"):
                lines.append(next_line.rstrip("\\"))
            else:
                lines.append(next_line)
                break

        return "\n".join(lines)

    def run_task(self, task, instruction, title=None):
        try:
            if instruction[0] == '|':
                task.run_subtask(instruction[1:].rstrip(), title=title)
            else:
                task.run(instruction, title=title)
        except (EOFError, KeyboardInterrupt):
            pass
        except Exception as e:
            self.console.print_exception()

    def start_task_mode(self, task, instruction=None, title=None, goal=None):
        self.command_context.set_task_mode(task)
        if instruction:
            self.console.print(f"[AI] {T('Enter Ctrl+d or /done to end current task')}", style="dim color(240)")
            self.run_task(task, instruction, title=title)
            # Patch overall_task to the clean goal immediately after the first run,
            # so subsequent steps don't carry the Q&A history block in <overall_task>.
            if goal and task.steps:
                task.steps[0].data.instruction = goal
        else:
            self.console.print(f"[AI] {T('Resuming task')}: {task.task_id}", style="dim color(240)")

        ctrl_c = False
        while True:
            try:
                user_input = self._input_with_multiline(">>> ", task_mode=True).strip()
                if len(user_input) < 2:
                    continue
            except EOFError:
                break
            except KeyboardInterrupt:
                ctrl_c = True
                break

            if user_input in ('/done', 'done'):
                ctrl_c = True
                break

            if not user_input.startswith('/'):
                self.run_task(task, user_input)
                continue

            try:
                self.command_manager.execute(user_input)
            except CommandError as e:
                self.console.print(f"[red]{e}[/red]")

        try:
            task.done(ctrl_c)
        except Exception as e:
            self.console.print_exception()
        self.console.print(f"[{T('Exit AI mode')}]", style="dim")

    def _run_auto_loop(self, display_manager):
        """Q&A / Auto 模式主循环，使用 UnifiedAgent 自动路由。"""
        from rich.markdown import Markdown

        enable_task = self.mode != 'qa'
        agent = UnifiedAgent(
            self.settings,
            display_manager=display_manager,
            enable_task=enable_task,
            task_manager=self.tm,  # reuse existing TM to avoid nested workdir
        )
        self._agent = agent

        # Q&A 流式输出处理 —— 使用 LiveDisplay
        _live: LiveDisplay | None = None

        def _on_stream_started(event):
            nonlocal _live
            _live = LiveDisplay()
            _live.__enter__()

        def _on_stream(event):
            if _live is not None:
                _live.update_display(event.chunk, reason=bool(event.reason))

        def _on_stream_completed(event):
            nonlocal _live
            if _live is not None:
                _live.__exit__(None, None, None)
                _live = None

        agent.on_event('stream_started', _on_stream_started)
        agent.on_event('stream', _on_stream)
        agent.on_event('stream_completed', _on_stream_completed)

        if enable_task:
            mode_hint = T("auto mode: simple questions are answered directly, complex tasks are executed automatically")
        else:
            mode_hint = T("Q&A mode: direct answers only, no task execution")
        self.console.print(f"[Main] {mode_hint}", style="dim color(240)")

        while True:
            try:
                user_input = self._input_with_multiline(">> ").strip()
                if len(user_input) < 2:
                    continue
            except (EOFError, KeyboardInterrupt):
                break

            if user_input.startswith('/'):
                try:
                    self.command_manager.execute(user_input)
                except CommandError as e:
                    self.console.print(f"[red]{e}[/red]")
                continue

            try:
                result = agent.run(user_input)
            except (KeyboardInterrupt, EOFError):
                break
            except Exception:
                self.console.print_exception()
                continue

            if isinstance(result, TaskSwitchRequest):
                # 通过正常的任务模式入口执行，支持 Ctrl+C / 子命令
                self.start_task_mode(result.task, result.instruction, goal=result.goal)
                # 无论通过 Ctrl+C、/done 还是正常结束任务，都清空上下文并回到 QA/auto 循环
                agent.reset_to_qa(clear_history=True)
                continue
            elif hasattr(result, 'content') and result.content:
                # Q&A 模式返回 AIMessage —— 打印最终内容
                self.console.print(Markdown(result.content))

        return False

    def run(self):
        if self.mode in ('auto', 'qa'):
            # 从 tm 取 display_manager（已在 main() 中传入）
            self._run_auto_loop(self.tm.display_manager)
            return

        self.console.print(f"[Main] {T('Please enter an instruction or `/help` for more information')}", style="dim color(240)")
        tm = self.tm
        while True:
            self.command_context.set_main_mode()
            try:
                user_input = self._input_with_multiline(">> ").strip()
                if len(user_input) < 2:
                    continue

                if not user_input.startswith('/'):
                    task = tm.new_task()
                    self.start_task_mode(task, user_input)
                    continue

                try:
                    ret = self.command_manager.execute(user_input)
                    if isinstance(ret, CommandResult) and isinstance(ret.result, TaskModeResult):
                        result = ret.result
                        if result.instruction:
                            task = tm.new_task()
                            title = result.title
                        else:
                            task = result.task
                            title = None
                        self.start_task_mode(task, result.instruction, title=title)
                        continue
                except CommandError as e:
                    self.console.print(f"[red]{e}[/red]")
            except (EOFError, KeyboardInterrupt):
                break


def get_logo_text(config_dir):
    path = config_dir / "logo.txt"
    if path.exists():
        logo_text = path.read_text()
    else:
        logo_text = Path(__respath__ / "logo.txt").read_text()
    return logo_text


def main(settings):
    console = Console(record=True)
    console.print(f"🚀 Python use - AIPython ({__version__}) [[pink]https://aipy.app[/pink]]", style="bold green")
    logo_text = get_logo_text(settings['config_dir'])
    console.print(Text.from_ansi(logo_text))

    # 初始化显示效果管理器
    display_config = settings.get('display', {})
    display_manager = DisplayManager(display_config, console=console)
    try:
        tm = TaskManager(settings, display_manager=display_manager)
    except Exception as e:
        console.print_exception()
        return

    if not tm.client_manager:
        console.print(f"[bold red]{T('No available LLM, please check the configuration file')}")
        return

    cmd = settings.get('exec_cmd')
    run_json = settings.get('run_json')
    mode = settings.get('mode', 'auto')

    if cmd or run_json:
        if mode in ('auto', 'qa') and cmd and not run_json:
            # non-interactive auto/qa: use UnifiedAgent for a single round
            from rich.markdown import Markdown

            agent = UnifiedAgent(settings, display_manager=display_manager, enable_task=(mode != 'qa'), task_manager=tm)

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
                _run_task_switch_request(result)
            elif hasattr(result, 'content') and result.content:
                console.print(Markdown(result.content))
        else:
            # task mode (default) or run_json
            if run_json:
                task = tm.load_task(run_json)
            else:
                task = tm.new_task()
            cmd = cmd or 'Run the task again'
            task.run(cmd)
            task.done()
        return

    settings['interactive'] = True
    InteractiveConsole(tm, console, settings).run()
