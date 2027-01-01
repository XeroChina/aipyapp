#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
UnifiedAgent — transparent Q&A / task-mode routing.

Default mode: lightweight Q&A with a single `start_complex_task` tool.
When the LLM decides to call that tool, TaskManager is lazily initialized
and all subsequent input is forwarded to task.run().
"""

from __future__ import annotations

import json
from typing import Any, Callable

from jinja2 import Template
from loguru import logger

from dataclasses import dataclass

from .. import __respath__
from ..interface import EventBus
from ..llm import ClientManager, AIMessage, ErrorMessage
from .llm_utils import supports_function_calling
from .taskmgr import TaskManager


@dataclass
class TaskSwitchRequest:
    """Returned by UnifiedAgent.run() when the LLM decides to start a task.

    The caller (e.g. InteractiveConsole._run_auto_loop) should hand this off
    to start_task_mode() so the full task interactive loop — including
    Ctrl+C handling and task subcommands — is properly activated.
    """
    task: object        # Task instance
    instruction: str    # First-step instruction (may include Q&A history)
    goal: str           # Clean goal string (for display / overall_task patch)


# ---------------------------------------------------------------------------
# Q&A stream processor
# ---------------------------------------------------------------------------

class _LineReceiver(list):
    """Minimal line-buffered reader (mirrors aipyapp/aipy/client.py)."""

    def __init__(self):
        super().__init__()
        self.buffer = ""

    @property
    def content(self):
        return '\n'.join(self)

    def feed(self, data: str):
        self.buffer += data
        new_lines = []
        while '\n' in self.buffer:
            line, self.buffer = self.buffer.split('\n', 1)
            if line:
                self.append(line)
                new_lines.append(line)
        return new_lines

    def empty(self):
        return not self and not self.buffer

    def done(self):
        buf = self.buffer
        if buf:
            self.append(buf)
            self.buffer = ""
        return buf


class _QAStreamProcessor:
    """Stream processor for Q&A mode — emits events on the UnifiedAgent's EventBus."""

    def __init__(self, agent: UnifiedAgent, llm_name: str):
        self._agent = agent
        self.name = llm_name
        self.lr = _LineReceiver()
        self.lr_reason = _LineReceiver()

    @property
    def content(self):
        return self.lr.content

    @property
    def reason(self):
        return self.lr_reason.content

    def __enter__(self):
        self._agent.emit('stream_started', llm=self.name)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # chunk 已逐个发出，收尾只把残余 buffer 并入累积内容
        self.lr.done()
        self.lr_reason.done()
        self._agent.emit('stream_completed', llm=self.name)

    def process_chunk(self, content, *, reason=False):
        """chunk 收到即发，不做按行缓冲（与 aipyapp/aipy/client.py 保持一致）。"""
        if not content:
            return

        if not reason and self.lr.empty() and not self.lr_reason.empty():
            if self.lr_reason.done():
                self._agent.emit('stream', llm=self.name, chunk="\n\n----\n\n", reason=True)

        lr = self.lr_reason if reason else self.lr
        lr.feed(content)
        self._agent.emit('stream', llm=self.name, chunk=content, reason=reason)


# ---------------------------------------------------------------------------
# UnifiedAgent
# ---------------------------------------------------------------------------

class UnifiedAgent(EventBus):
    """Transparent Q&A / task routing agent.

    Usage::

        agent = UnifiedAgent(settings)
        agent.on_event('stream', handler)
        result = agent.run(user_input)   # AIMessage | ErrorMessage | Task result

    In Q&A mode ``result`` is an ``AIMessage``.
    Once task mode is triggered ``result`` is whatever ``Task.run()`` returns.
    """

    TOOL_NAME = "start_complex_task"

    _START_TASK_TOOL: dict = {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                "Switch to task-execution mode. Call this when the user's request requires "
                "running code, reading/writing files, making network requests, or any "
                "multi-step automated workflow that needs a computer to produce a result. "
                "Summarize the user's intent concisely as the `goal` argument, and classify "
                "the task using `task_type` and `task_difficulty`."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "goal": {
                        "type": "string",
                        "description": "A clear, concise description of what the user wants to accomplish.",
                    },
                    "task_type": {
                        "type": "string",
                        "enum": [
                            "coding",
                            "analysis",
                            "writing",
                            "multimodal",
                            "chat",
                            "other",
                        ],
                        "description": (
                            "Category of the task. Choose the best match:\n"
                            "- coding: 软件开发与技术实现，编程/代码调试/代码审查/API开发/数据库/脚本编写/自动化运维/系统部署\n"
                            "- analysis: 分析推理与知识研究，知识问答/问题诊断/概念解释/技术咨询/数学推导/金融分析/研究报告/决策支持\n"
                            "- writing: 内容创作与文本处理，文章写作/文案创作/邮件撰写/翻译/摘要/润色/改写/报告生成/PPT内容编写\n"
                            "- multimodal: 多模态内容处理，图像理解/图像生成/OCR识别/视频分析/音频处理/语音相关任务\n"
                            "- chat: 对话交互与娱乐，闲聊/角色扮演/情感陪伴/头脑风暴/开放式讨论\n"
                            "- other: 其他任务，无法明确归类或涉及多个类别且无明显主类别\n\n"
                            "Classification guidelines:\n"
                            "- Focus on the primary user objective rather than the input format.\n"
                            "- If a task spans multiple categories, choose the category that represents the main deliverable.\n"
                            "- Writing code is always \"coding\", even if analysis is involved.\n"
                            "- Producing textual content is usually \"writing\", even if research is required.\n"
                            "- Tasks centered on reasoning, investigation, diagnosis, or answering questions should be classified as \"analysis\".\n"
                            "- Image, audio, video, or mixed-media tasks should be classified as \"multimodal\".\n"
                            "- Casual conversation, roleplay, or companionship should be classified as \"chat\"."
                        ),
                    },
                    "task_difficulty": {
                        "type": "string",
                        "enum": ["low", "medium", "high"],
                        "description": (
                            "Estimated difficulty of the task:\n"
                            "- low: 单步操作，简单查询，格式转换，无需复杂推理或专业知识\n"
                            "- medium: 多步推理，代码生成，内容创作，数据处理，需要一定专业能力\n"
                            "- high: 复杂算法，深度推理，多系统集成，高专业度领域（量化金融/医疗/法律等）"
                        ),
                    },
                },
                "required": ["goal", "task_type", "task_difficulty"],
            },
        },
    }

    def __init__(self, settings, /, display_manager=None, enable_task: bool = True,
                 task_manager: TaskManager | None = None):
        super().__init__()
        self.settings = settings
        self.display_manager = display_manager
        self.enable_task = enable_task
        self.log = logger.bind(src='unified_agent')

        # Shared LLM client manager for Q&A mode
        self.client_manager = ClientManager(
            settings.llm,
            max_tokens=settings.get('max_tokens'),
        )

        # Q&A state
        self._mode: str = 'qa'
        self._qa_messages: list[dict] = []
        self._qa_system_prompt: str = self._load_qa_system_prompt()

        # Task mode — can be pre-supplied to avoid creating a second TaskManager
        self._task_manager: TaskManager | None = task_manager
        self._task = None  # Task instance

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    @property
    def mode(self) -> str:
        """Current mode: ``'qa'`` or ``'task'``."""
        return self._mode

    @property
    def task_manager(self) -> TaskManager | None:
        return self._task_manager

    @property
    def task(self):
        return self._task

    def run(self, user_input: str) -> Any:
        """Main entry point.

        Routes the input to Q&A or task mode and returns the result.

        Returns:
            In Q&A mode: ``AIMessage`` or ``ErrorMessage``.
            In task mode: whatever ``Task.run()`` returns.
        """
        if self._mode == 'task':
            self.log.info("Task mode: forwarding to task.run()")
            return self._task.run(user_input)

        self.log.info("Q&A mode: calling LLM")
        return self._run_qa(user_input)

    # ------------------------------------------------------------------
    # Q&A internals
    # ------------------------------------------------------------------

    def _load_qa_system_prompt(self) -> str:
        import locale as _locale
        from datetime import date as _date
        template_path = __respath__ / "prompts" / "qa.j2"
        content = template_path.read_text(encoding='utf-8')
        loc = _locale.getlocale()[0] or 'unknown'
        workdir = str(self.settings.get('workdir', ''))
        today = _date.today().strftime('%Y-%m-%d')
        return Template(content).render(locale=loc, workdir=workdir, date=today)

    def _supports_function_calling(self) -> bool:
        """Return True if the current LLM client supports function calling.

        Q&A mode does not require the ``openai_call`` feature gate because it
        only exposes the ``start_complex_task`` tool.
        """
        return supports_function_calling(self.client_manager)

    def _run_qa(self, user_input: str) -> Any:
        """Execute one Q&A round. Handles tool-call detection and mode switching."""
        client = self.client_manager.current
        if not client:
            raise RuntimeError("No LLM client available")

        # Build OpenAI-format message list
        messages: list[dict] = [{'role': 'system', 'content': self._qa_system_prompt}]
        messages.extend(self._qa_messages)
        messages.append({'role': 'user', 'content': user_input})

        tools = [self._START_TASK_TOOL] if (self.enable_task and self._supports_function_calling()) else None

        def _make_stream_processor():
            return _QAStreamProcessor(self, client.name)

        result = client(
            messages,
            stream_processor=_make_stream_processor,
            tools=tools,
        )

        if isinstance(result, ErrorMessage):
            self.log.error("LLM returned error in Q&A mode", content=result.content)
            return result

        # A truncated response must never be trusted to execute a tool call:
        # its tool_calls (if any) may carry incomplete/corrupted argument
        # JSON, and the previous fallback (defaulting to `{}` on a parse
        # failure) let start_complex_task fire with guessed/missing
        # task_type and task_difficulty instead of not firing at all. This
        # also covers the plain-text case: a truncated answer must not be
        # appended to _qa_messages as if it were complete.
        if getattr(result, 'finish_reason', None) == 'length':
            self.log.warning("LLM response truncated in Q&A mode; not executing any tool call")
            return ErrorMessage(
                content="模型回复因达到长度上限被截断，请重试或简化问题。",
                metadata={'category': 'response_truncated', 'finish_reason': 'length'},
            )

        # Check if the LLM chose to call start_complex_task
        if result.tool_calls:
            for tc in result.tool_calls:
                if tc.function.name == self.TOOL_NAME:
                    args = tc.function.arguments
                    if not args and tc.function.arguments_text:
                        try:
                            args = json.loads(tc.function.arguments_text)
                        except (json.JSONDecodeError, TypeError):
                            args = {}
                    args = args or {}
                    goal = args.get('goal') or user_input
                    task_type = args.get('task_type')
                    task_difficulty = args.get('task_difficulty')
                    self.log.info("Switching to task mode", goal=goal, task_type=task_type, task_difficulty=task_difficulty)
                    self._switch_to_task_mode(goal, task_type=task_type, task_difficulty=task_difficulty)
                    first_instruction = self._build_task_instruction(goal, user_input)
                    return TaskSwitchRequest(
                        task=self._task,
                        instruction=first_instruction,
                        goal=goal,
                    )

        # Ordinary Q&A response — append to conversation history
        self._qa_messages.append({'role': 'user', 'content': user_input})
        self._qa_messages.append({'role': 'assistant', 'content': result.content or ''})
        return result

    def _build_task_instruction(self, goal: str, latest_user_input: str) -> str:
        """Build the first-step instruction for task mode.

        Embeds Q&A history so the task LLM has full context on the first
        call.  After task.run() returns the caller patches
        steps[0].data.instruction back to the clean ``goal`` so subsequent
        steps don't carry the history block in <overall_task>.
        """
        if not self._qa_messages:
            return goal

        lines = ["## Context from prior conversation\n"]
        for msg in self._qa_messages:
            role = "User" if msg['role'] == 'user' else "Assistant"
            lines.append(f"**{role}:** {msg['content']}\n")
        lines.append(f"\n**User:** {latest_user_input}\n")
        lines.append(f"\n## Task\n\n{goal}")
        return "\n".join(lines)

    def _switch_to_task_mode(self, goal: str, *, task_type: str | None = None, task_difficulty: str | None = None) -> None:
        """Ensure TaskManager + Task exist and switch the agent to task mode.

        Reuses an externally-provided TaskManager (if any) to avoid
        creating a second one that would re-resolve a relative workdir
        against an already-changed CWD.
        """
        if self._task_manager is None:
            self._task_manager = TaskManager(
                self.settings,
                display_manager=self.display_manager,
            )
        if self._task is None:
            self._task = self._task_manager.new_task()
        if task_type is not None:
            self._task.data.task_type = task_type
        if task_difficulty is not None:
            self._task.data.task_difficulty = task_difficulty
        self._mode = 'task'
        self.emit('mode_changed', mode='task', goal=goal)

    def reset_to_qa(self, clear_history: bool = False) -> None:
        """Reset agent back to Q&A mode.

        Clears the task handle so the next TaskSwitchRequest creates a
        fresh task. If clear_history is True, also clears Q&A context.
        """
        self._task = None
        self._mode = 'qa'
        if clear_history:
            self._qa_messages.clear()
        self.emit('mode_changed', mode='qa')
