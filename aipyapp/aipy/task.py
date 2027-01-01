#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import os
import copy
import json
import uuid
import zlib
import base64
import stat
import tempfile
import threading
import weakref
from typing import Any, Dict, List, Union, TYPE_CHECKING
from pathlib import Path
from functools import wraps
from importlib.resources import read_text
from contextlib import contextmanager


@contextmanager
def _cwd_scope(path):
    """Temporarily switch the process cwd and always restore it."""
    prev = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        try:
            os.chdir(prev)
        except OSError:
            pass

from pydantic import BaseModel, Field, ValidationError, field_serializer, field_validator
from loguru import logger

from .. import T, __respkg__, Stoppable, TaskPlugin
from ..exec import BlockExecutor
from ..llm import MessageRole, SystemMessage, UserMessage
from ..llm.usage import ensure_token_usage, empty_token_usage, merge_token_usage
from .runtime import CliPythonRuntime
from .utils import safe_rename, validate_file
from .events import TypedEventBus, BaseEvent
from .journal import AppendOnlyJournal
from .multimodal import MMContent
from .budget import redact_images_for_estimate
from .compaction import (
    CompactionEngine,
    ContextChangedError,
)
from .context import (
    DEFAULT_CONTEXT_LENGTH,
    ContextCompactor,
    ContextData,
    ContextManager,
)
from .result_store import ResultStore, StoredResultRef
from .tool_result_truncation import truncate_tool_result_content
from .tools import ToolRegistry
from .chat import MessageStorage, ChatMessage
from .step import Step, StepData
from .blocks import CodeBlocks
from .client import Client
from .response import Response
from .prompts import Prompts
from .features import PromptFeatures
from .subprocess_manager import SubProcessManager

if TYPE_CHECKING:
    from .taskmgr import TaskManager

MAX_DEPTH = 2
MAX_ROUNDS = 16
MAX_NO_TOOL_CALL_RETRIES = 5
TASK_VERSION = 20260825

CONSOLE_WHITE_HTML = read_text(__respkg__, "console_white.html")
CONSOLE_CODE_HTML = read_text(__respkg__, "console_code.html")


def with_task_context(func):
    @wraps(func)
    def wrapper(self, *args, **kwargs):
        with logger.contextualize(task_id=self.task_id):
            return func(self, *args, **kwargs)

    return wrapper


class TaskError(Exception):
    """Task 异常"""

    pass


class TaskInputError(TaskError):
    """Task 输入异常"""

    def __init__(self, message: str, original_error: Exception = None):
        self.message = message
        self.original_error = original_error
        super().__init__(self.message)


class TaskStateError(TaskError):
    """Task 状态异常"""

    def __init__(self, message: str, **kwargs):
        self.message = message
        self.data = kwargs
        # str(exc) previously dropped `kwargs` entirely (e.g. the actual
        # `error` detail behind "Context compaction failed"), so a bare
        # traceback.print_exc() — the only place most callers ever surface
        # this — gave no way to diagnose which of several possible causes
        # was actually responsible.
        detail = ", ".join(f"{key}={value!r}" for key, value in kwargs.items())
        super().__init__(f"{message} ({detail})" if detail else message)


def token_usage_default() -> Dict[str, int]:
    """新建任务的 token 用量默认值：基础与缓存/推理字段全部为 0。"""
    return empty_token_usage()


class TaskData(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    version: int = Field(default=TASK_VERSION, frozen=True)
    depth: int = Field(default=0)
    task_type: str | None = Field(default=None)
    task_difficulty: str | None = Field(default=None)
    features: PromptFeatures = Field(default_factory=PromptFeatures)
    steps: List[StepData] = Field(default_factory=list)
    blocks: CodeBlocks = Field(default_factory=CodeBlocks)
    context: ContextData = Field(default_factory=ContextData)
    message_storage: MessageStorage = Field(default_factory=MessageStorage)
    result_refs: Dict[str, StoredResultRef] = Field(
        default_factory=dict,
        description="Index of large tool results stored in message_storage. Old archives default to an empty index.",
    )
    events: List[BaseEvent.get_subclasses_union()] = Field(default_factory=list)
    session: Dict[str, Any] = Field(default_factory=dict, exclude=True)
    tools: List[Dict[str, Any]] = Field(default_factory=list)
    token_usage: Dict[str, int] = Field(default_factory=token_usage_default, description="Aggregated token usage across all steps (excluding subtasks): input/output/total plus reasoning and prompt-cache tokens, normalized across providers")

    @field_validator('token_usage', mode='before')
    @classmethod
    def upgrade_token_usage(cls, v):
        """为旧版 task.json 补全缓存/推理 token 字段。"""
        if not isinstance(v, dict):
            return v
        return ensure_token_usage(v)

    @field_serializer('events')
    def serialize_events(self, events: List, _info):
        """序列化时压缩 events 字段"""
        if not events:
            return None
        # 将 events 序列化为 JSON 字符串
        json_str = json.dumps([e.model_dump() for e in events], ensure_ascii=False, default=str)
        # 使用 zlib 压缩
        compressed = zlib.compress(json_str.encode('utf-8'), level=9)
        # Base64 编码以便存储为字符串
        return base64.b64encode(compressed).decode('ascii')

    @field_validator('events', mode='before')
    @classmethod
    def deserialize_events(cls, v):
        """反序列化时解压 events 字段"""
        if v is None or v == []:
            return []
        if isinstance(v, list):
            # 已经是列表，直接返回（可能来自内存中的对象）
            return v
        if isinstance(v, str):
            # 从压缩字符串恢复
            try:
                compressed = base64.b64decode(v.encode('ascii'))
                json_str = zlib.decompress(compressed).decode('utf-8')
                events_data = json.loads(json_str)
                # 需要重新构造事件对象
                return events_data  # Pydantic 会自动验证和构造
            except Exception as e:
                logger.warning(f"Failed to decompress events: {e}")
                return []
        return v

    def add_step(self, step: StepData):
        self.steps.append(step)


class Task(Stoppable):
    def __init__(
        self,
        manager: TaskManager,
        data: TaskData | None = None,
        parent: Task | None = None,
    ):
        super().__init__()
        if not data:
            data = TaskData()
            data.depth = 1 if not parent else parent.depth + 1

        # Phase 1: Initialize basic attributes (no dependencies)
        self.data = data
        self._parent = weakref.ref(parent) if parent else None
        self.task_id = f"{parent.task_id}/{data.id}" if parent else f"{data.id}" 
        self.manager = manager
        self.settings = manager.settings

        if not parent:
            self.cwd = manager.cwd
            self.shared_dir = self.cwd / "shared"
        else:
            self.cwd = parent.cwd / self.task_id
            self.shared_dir = parent.shared_dir
        try:
            self.data.blocks.base_dir = str(self.cwd)
        except Exception:
            pass
        self.log = self.create_logger()

        # safe-delete / sandbox 的会话参数（环境变量名 -> 值），见 aipyapp/exec/session_env.py。
        # 子任务与根任务共用同一个 dict，必须原地更新、不能重新赋值。
        self.session_env: dict[str, str] = parent.session_env if parent else {}

        self.lang = None
        self.gui = self.settings.gui
        self.interactive = self.settings.get('interactive', False)
        self._saved = False
        self._saved_event_count: int | None = None
        self.max_rounds = self.settings.get('max_rounds', MAX_ROUNDS)
        self.max_no_tool_call_retries = self.settings.get('max_no_tool_call_retries', MAX_NO_TOOL_CALL_RETRIES)
        if parent:
            self.role = parent.role
        else:
            self.role = manager.role_manager.current_role

        # Phase 2: Initialize data objects (minimal dependencies)
        self.blocks = data.blocks
        self.context = data.context
        self.message_storage = data.message_storage
        self.result_store = ResultStore(self.message_storage, data.result_refs)
        self.events = data.events

        # Create the journal after the task's final working directory is set.
        self._event_journal: AppendOnlyJournal | None = None
        self._event_journal_dir: tuple[Path, os.stat_result] | None = None
        self._event_journal_lock = threading.Lock()

        # session: 子任务共享父任务的 session 引用，根任务使用 TaskData 中的 session
        if parent:
            self.session = parent.session
        else:
            self.session = data.session

        # Phase 3: Initialize managers and processors (depend on Phase 2)

        self.client_manager = manager.client_manager
        self.context_manager = ContextManager(self.message_storage, self.context, manager.settings.get('context_manager'), task_id=self.task_id)
        # Lets ContextManager recover an archived result's preview when the
        # message that normally carries its result_id is missing (see
        # _make_placeholder_tool_message).
        self.context_manager.result_store = self.result_store
        self.tool_registry = ToolRegistry(self)

        # Phase 5: Initialize execution components (depend on task)
        self.mcp = manager.mcp
        # 如果 data.features 为空则从 role 初始化，否则使用 data.features（从加载的文件恢复）
        if not data.features.root:
            self.features = PromptFeatures(self.role.get_features())
            data.features = self.features
        else:
            self.features = data.features

        if self.depth >= MAX_DEPTH:
            self.log.warning(f"Task depth {self.depth} exceeds maximum of {MAX_DEPTH}")
            self.features.disable('subtask')
        if not self.interactive:
            self.features.disable('survey')
            self.features.disable('askuser')

        # 记忆功能：由配置文件全局开关控制（默认启用），通过注入索引文件实现
        # Todo 任务列表：由配置文件全局开关控制（默认关闭），仅根任务启用
        if getattr(manager, 'todo_enabled', False) and self.parent is None:
            self.features.enable('todo')
        else:
            self.features.disable('todo')

        self.refresh_tools()

        self.prompts = Prompts(features=self.features)
        self.runtime = CliPythonRuntime(self)
        self.runner = BlockExecutor(task_id=self.task_id, session_env=self.session_env)
        self.runner.set_python_runtime(self.runtime)
        self.subprocess_manager = SubProcessManager(self)
        self.client = Client(self)
        self._sync_context_window()
        self.context_compactor = ContextCompactor(self)

        # Phase 6: (Cleaners are now initialized in Step class)

        # Phase 7: Initialize plugins (depend on runtime and event_bus)
        self._initialize_plugins(manager)

        # Phase 8: Initialize steps last (depend on almost everything)
        self.steps: List[Step] = [Step(self, step_data) for step_data in data.steps]

        # Subtasks list (runtime only, not serialized)
        self.subtasks: List['Task'] = []

    def refresh_tools(self):
        """Refresh function tools from the current features and MCP registry."""
        if not self.features.has('openai_call'):
            self.data.tools = []
            return
        tools = list(self.tool_registry.get_openai_tools(self.features))
        if self.mcp:
            tools.extend(self.mcp.get_openai_tools())
        self.data.tools = tools

    def on_stop(self):
        """Clean up background jobs when the task is stopped."""
        self._cleanup_background_jobs()
        super().on_stop()

    def _cleanup_background_jobs(self):
        """Stop Exec threads and managed subprocesses on every task exit path."""
        if hasattr(self, 'runner'):
            self.runner.cleanup_all()
        if hasattr(self, 'subprocess_manager'):
            self.subprocess_manager.cleanup_all()

    @with_task_context
    def _initialize_plugins(self, manager: TaskManager):
        """Separate method to initialize plugins, improving clarity and testability"""
        event_bus = TypedEventBus()
        plugins: dict[str, TaskPlugin] = {}

        # Phase 4: Initialize display (depends on event_bus)
        if manager.display_manager:
            self.display = manager.display_manager.create_display_plugin()
            event_bus.add_listener(self.display)
        else:
            self.display = None

        for plugin_name, plugin_data in self.role.plugins.items():
            plugin = manager.plugin_manager.create_task_plugin(plugin_name, plugin_data)
            if not plugin:
                self.log.warning(f"Create task plugin {plugin_name} failed")
                continue
            self.runtime.register_plugin(plugin)
            event_bus.add_listener(plugin)
            plugins[plugin_name] = plugin
        self.plugins = plugins
        self.event_bus = event_bus

    @property
    def parent(self):
        return self._parent() if self._parent else None

    @property
    def depth(self) -> int:
        return self.data.depth

    @property
    def instruction(self):
        return self.steps[0].data.instruction if self.steps else None

    @property
    def start_time(self) -> Union[float, None]:
        if self.steps:
            return self.steps[0].data.start_time
        return None

    @property
    def tools(self):
        return self.data.tools

    def set_feature(self, name: str, value: bool):
        self.features.set(name, value)

    def has_feature(self, name: str) -> bool:
        return self.features.has(name)

    def set_role(self, role_name: str, features: dict[str, bool] | None = None) -> bool:
        """Bind a role to this task, rebuilding all role-dependent components.

        Looks up the role by name (case-insensitive) in the manager's role
        registry. If found, updates ``self.role`` and re-initializes the
        components that depend on it: features, prompts, runtime envs and
        plugins. If the role is not found, logs a warning and keeps the
        current role.

        Args:
            role_name: Name of the role to bind (e.g. programmer/operator).
            features: Optional feature overrides applied only to this task.

        Returns:
            True if the role was applied, False otherwise.
        """
        role = self.manager.role_manager.roles.get(role_name.lower())
        if not role:
            self.log.warning(f"Role '{role_name}' not found, keeping current role")
            return False

        if features:
            role = copy.deepcopy(role)
            role.features.update(features)

        self.role = role

        # Rebuild features from the new role
        self.features = PromptFeatures(role.get_features())
        self.data.features = self.features

        # Re-apply global feature overrides that were applied in __init__
        if self.depth >= MAX_DEPTH:
            self.features.disable('subtask')
        if not self.interactive:
            self.features.disable('survey')
            self.features.disable('askuser')
        if getattr(self.manager, 'todo_enabled', False) and self.parent is None:
            self.features.enable('todo')
        else:
            self.features.disable('todo')

        # Regenerate openai_call tools if the new role enables it
        self.refresh_tools()

        # Rebuild prompts and runtime envs
        self.prompts = Prompts(features=self.features)
        self.runtime.envs = role.envs

        # Rebuild plugins (depends on runtime and event_bus)
        self._initialize_plugins(self.manager)

        self.log.info(f"Task bound to role: {role.name}")
        return True

    def create_logger(self):
        task_logger = logger.bind(src='task', task_id=self.task_id)
        task_logger.add(self.cwd / "task.log", level="INFO", format="{time:YYYY-MM-DD HH:mm:ss!UTC} | {level} | {message} | {extra}", filter=lambda record: record["extra"].get("task_id") == self.task_id)
        return task_logger

    def get_logger(self, component: str, **kwargs):
        """为子组件提供绑定了 task_id 的 logger

        Args:
            component: 组件名称，如 'Client', 'Runtime' 等

        Returns:
            绑定了 task_id 的 logger 实例
        """
        return logger.bind(src=component, task_id=self.task_id, **kwargs)

    def use(self, llm: str) -> bool:
        """for cmd_llm use"""
        previous = self.client.current
        if not self.client.use(llm):
            return False
        try:
            self._sync_context_window()
        except ValueError as exc:
            self.client.current = previous
            self._sync_context_window()
            self.log.error(f"Invalid context window for LLM '{llm}': {exc}")
            return False
        return True

    def _sync_context_window(self):
        active_client = self.client.current
        context_length, source = self.client_manager.get_context_length(active_client)
        if context_length is None:
            context_length = DEFAULT_CONTEXT_LENGTH
            source = "builtin_fallback"
            self.log.warning(
                "Context length unavailable; using builtin fallback",
                model=active_client.model if active_client else None,
                context_length=context_length,
            )
        key = None
        if active_client is not None:
            name = getattr(active_client, "name", None)
            model = getattr(active_client, "model", None)
            if name or model:
                key = f"{name}/{model}"
        self.context_manager.set_model_context_window(context_length, source, key=key)

    def run_block(self, name: str) -> bool:
        """for cmd_block run"""
        block = self.blocks.get(name)
        if not block:
            return False
        result = self.runner(block)
        self.emit('exec_completed', result=result, block=block)
        return True

    def emit(self, event_name: str, **kwargs):
        if self.parent:
            kwargs.setdefault("parent_task_id", self.parent.task_id)
            kwargs.setdefault("subtask_id", self.task_id)
        event = self.event_bus.emit(event_name, **kwargs)

        # Incremental persistence: write to journal immediately
        with self._event_journal_lock:
            self.events.append(event)
            try:
                journal_data = self._prepare_event_for_journal(event)
                if self._event_journal is None:
                    self.cwd.mkdir(parents=True, exist_ok=True)
                    directory = Path(
                        tempfile.mkdtemp(prefix=".aipy-events-", dir=self.cwd.resolve())
                    )
                    self._event_journal_dir = directory, directory.lstat()
                    self._event_journal = AppendOnlyJournal(
                        directory / "events.journal",
                        flush_interval=1,
                        max_size_bytes=50 * 1024 * 1024,
                    )
                self._event_journal.append(journal_data)
            except Exception:
                self.log.exception("Failed to write event to journal")

        return event

    def _prepare_event_for_journal(self, event: BaseEvent) -> dict:
        """Prepare event data for journal persistence.

        Resolves excluded fields (e.g. ChatMessage.message) so the journal
        record is self-contained and can be recovered without the runtime
        message_storage context.
        """
        data = event.model_dump(mode='json')

        # For ResponseCompletedEvent, resolve ChatMessage.message from storage
        if event.name == "response_completed" and hasattr(event, "msg"):
            chat_msg = event.msg
            if isinstance(chat_msg, ChatMessage):
                msg_id = chat_msg.id
                stored = self.message_storage.get(msg_id)
                if stored is not None:
                    resolved = stored.model_dump(mode="json")
                    resolved["_mid"] = msg_id
                    data["msg"] = resolved

        return data

    def get_system_message(self) -> ChatMessage:
        params = {}
        if not self.client.supports_function_calling():
            if self.mcp:
                params['mcp_tools'] = self.mcp.get_tools_prompt()

        params['util_functions'] = self.runtime.get_builtin_functions()
        params['tool_functions'] = self.runtime.get_plugin_functions()
        params['role'] = self.role
        params['interactive'] = self.interactive
        params['available_skills_prompt'] = self.manager.get_available_skills_prompt()
        params['available_roles_prompt'] = self.manager.get_available_roles_prompt()
        params['interaction_channel'] = self.settings.get('interaction_channel')
        params['channel_response_rules'] = self.settings.get('channel_response_rules')

        # aipy_call mode: inject the entire auto-generated <internal_tools>
        # section so tools.j2 can render it wholesale (openai_call mode relies
        # on the API schema).
        if self.features.has('aipy_call'):
            params['aipy_internal_tools'] = self.tool_registry.get_aipy_internal_tools(
                self.features
            )

        # 注入记忆索引快照（冻结快照，会话开始时捕获，不随写入变化）
        memory_store = getattr(self.manager, 'memory_store', None)
        if memory_store:
            params['memory_block'] = memory_store.format_for_system_prompt()

        system_prompt = self.prompts.get_default_prompt(**params)
        msg = SystemMessage(content=system_prompt)
        return self.message_storage.store(msg)

    def new_step(self, step_data: StepData) -> Step:
        """准备一个新的Step"""
        self.data.add_step(step_data)
        step = Step(self, step_data)
        self.steps.append(step)
        # Reset per-step tool state: processed IDs and the repeat counter
        self.tool_registry.reset_step_state()
        return step

    def delete_step(self, index: int) -> bool:
        """删除指定索引的Step并清理其上下文消息"""
        if index < 0 or index >= len(self.steps):
            self.log.warning(f"Invalid step index: {index}")
            return False

        if index == 0:
            self.log.warning("Cannot delete Step 0")
            return False

        # 获取要删除的Step
        step_to_delete = self.steps[index]
        step_info = step_to_delete.data.instruction[:50] + "..." if len(step_to_delete.data.instruction) > 50 else step_to_delete.data.instruction

        try:
            # 先清理上下文中的相关消息
            cleaned_count, remaining_messages, tokens_saved, tokens_remaining = step_to_delete.delete_cleanup()

            # 然后从步骤列表中删除
            self.steps.pop(index)

            self.log.info(f"Deleted step {index}: {step_info}")
            self.log.info(f"Context cleanup: {cleaned_count} messages deleted, {tokens_saved} tokens saved")
            self.emit('step_deleted', step_index=index, step_info=step_info, cleaned_messages=cleaned_count, tokens_saved=tokens_saved)

            return True

        except Exception as e:
            self.log.error(f"Failed to delete step {index}: {e}")
            return False

    def truncate_steps(self, retain_count: int) -> None:
        """截断任务的Step数量至retain_count，并清理被截断Step的上下文与持久化数据"""
        retain_count = max(0, retain_count)
        if len(self.steps) <= retain_count:
            return

        deleted_message_ids: set[str] = set()
        for step in self.steps[retain_count:]:
            if step.data.initial_instruction:
                deleted_message_ids.add(step.data.initial_instruction.id)
            deleted_message_ids.update(item.message.id for item in step.data.steer_inputs)
            for r in step.data.rounds:
                msg = getattr(getattr(r, "llm_response", None), "message", None)
                if msg is not None and getattr(msg, "id", None):
                    deleted_message_ids.add(msg.id)
                if r.system_feedback:
                    if isinstance(r.system_feedback, list):
                        for fb in r.system_feedback:
                            deleted_message_ids.add(fb.id)
                    else:
                        deleted_message_ids.add(r.system_feedback.id)

        self.log.info(f"Truncating steps from {len(self.steps)} to {retain_count}")
        while len(self.steps) > retain_count:
            step_to_delete = self.steps[-1]
            try:
                step_to_delete.delete_cleanup()
            except Exception as e:
                self.log.warning(f"Error during step delete_cleanup: {e}")
            self.steps.pop()
            if self.data.steps:
                self.data.steps.pop()

        if hasattr(self, "context_manager") and self.context_manager:
            cm = self.context_manager
            summary_invalidated = False
            valid_history = []
            for record in getattr(cm.data, "compression_history", []):
                covered = record.get("covered_message_ids", [])
                if any(mid in deleted_message_ids for mid in covered):
                    summary_invalidated = True
                    sum_id = record.get("summary_message_id")
                    if sum_id:
                        cm.data.messages = [m for m in cm.data.messages if getattr(m, "id", None) != sum_id]
                else:
                    valid_history.append(record)
            cm.data.compression_history = valid_history

            if retain_count == 0:
                system_msgs = [m for m in cm.data.messages if getattr(m, "role", None) in ("system", MessageRole.SYSTEM)]
                cm.data.messages = system_msgs
                cm.data.compression_history.clear()
                cm.data.total_tokens = cm.estimator.estimate_many(system_msgs)
            elif summary_invalidated:
                system_msgs = [m for m in cm.data.messages if getattr(m, "role", None) in ("system", MessageRole.SYSTEM)]
                rebuilt_msgs = list(system_msgs)
                for step in self.steps[:retain_count]:
                    if step.data.initial_instruction and step.data.initial_instruction.id not in deleted_message_ids:
                        rebuilt_msgs.append(step.data.initial_instruction)
                    steering_by_round = {}
                    for item in step.data.steer_inputs:
                        steering_by_round.setdefault(item.before_round, []).append(item.message)
                    for index, r in enumerate(step.data.rounds):
                        rebuilt_msgs.extend(steering_by_round.get(index, ()))
                        if r.context_deleted:
                            continue
                        msg = getattr(getattr(r, "llm_response", None), "message", None)
                        if msg is not None and getattr(msg, "id", None) not in deleted_message_ids:
                            rebuilt_msgs.append(msg)
                        if r.system_feedback:
                            if isinstance(r.system_feedback, list):
                                for fb in r.system_feedback:
                                    if fb.id not in deleted_message_ids:
                                        rebuilt_msgs.append(fb)
                            elif r.system_feedback.id not in deleted_message_ids:
                                rebuilt_msgs.append(r.system_feedback)
                    rebuilt_msgs.extend(steering_by_round.get(len(step.data.rounds), ()))
                cm.data.messages = rebuilt_msgs
                cm.data.total_tokens = cm.estimator.estimate_many(rebuilt_msgs)
            else:
                cm.data.total_tokens = cm.estimator.estimate_many(cm.data.messages)

        self._auto_save()

    def get_status(self):
        return {'llm': self.client.name, 'blocks': len(self.blocks), 'steps': len(self.steps)}

    @classmethod
    def from_file(cls, path: Union[str, Path], manager: TaskManager, parent: Task | None = None) -> 'Task':
        """从文件创建 TaskState 对象"""
        path = Path(path)
        validate_file(path)

        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.loads(f.read())
                try:
                    model_context = {'message_storage': MessageStorage.model_validate(data['message_storage'])}
                except Exception:
                    model_context = None

                task_data = TaskData.model_validate(data, context=model_context)
                task = cls(manager, task_data, parent=parent)
                logger.info('Loaded task state from file', path=str(path), task_id=task.task_id)

                subtasks = []
                subdirs = [p for p in path.parent.iterdir() if p.is_dir()]
                for subdir in subdirs:
                    subjson = subdir / "task.json"
                    if not subjson.exists():
                        continue

                    subtask = cls.from_file(subjson, manager, parent=task)
                    logger.info('Loaded subtask from file', path=str(subjson), task_id=subtask.task_id)
                    subtasks.append(subtask)

                if subtasks:
                    task.subtasks = sorted(subtasks, key=lambda t: t.start_time or 0)
                return task
        except json.JSONDecodeError as e:
            raise TaskError(f'Invalid JSON file: {e}') from e
        except ValidationError as e:
            raise TaskError(f'Invalid task state: {e.errors()}') from e
        except Exception as e:
            raise TaskError(f'Failed to load task state: {e}') from e

    def to_file(self, path: Union[str, Path]) -> None:
        """保存任务状态到文件"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            payload = self.data.model_dump_json(indent=2, exclude_none=True)
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent,
                prefix=".aipy-task-", suffix=".tmp", delete=False,
            ) as f:
                temporary = Path(f.name)
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temporary, path)
            temporary = None
            self.log.info('Saved task state to file', path=str(path))
        except Exception as e:
            self.log.exception('Failed to save task state', path=str(path))
            raise TaskError(f'Failed to save task state: {e}') from e
        finally:
            if temporary is not None:
                # It was created exclusively by this save attempt.
                if os.name == "nt":
                    from nt import unlink
                else:
                    from posix import unlink
                try:
                    unlink(temporary)
                except OSError:
                    self.log.warning("Failed to remove temporary task state", path=str(temporary))

    def save_progress(self):
        """Force an out-of-band save (e.g. right after storing a large tool
        result) so it survives a crash before the step's regular end-of-run save.
        """
        self._auto_save()

    def _auto_save(self):
        """自动保存任务状态"""
        self._saved_event_count = None
        # 如果任务目录不存在，则不保存
        save_dir = getattr(self, "storage_dir", None) or self.cwd
        if not save_dir.exists():
            try:
                save_dir.mkdir(parents=True, exist_ok=True)
            except Exception:
                pass
        if not save_dir.exists():
            self.log.warning('Task directory not found, skipping save')
            return

        try:
            display = self.display
            if display:
                filename = save_dir / "console.html"
                display.save(filename, clear=False, code_format=CONSOLE_WHITE_HTML)

            event_count = len(self.events)
            self.to_file(save_dir / "task.json")
            self._saved_event_count = event_count
            self._saved = True
            self.log.info('Task auto saved')
        except Exception as e:
            self.log.exception('Error saving task')
            self.emit('exception', msg='save_task', exception=e)

    def done(self, interrupted: bool = False, rename: bool = True):
        self._cleanup_background_jobs()

        if not self.steps or not self.cwd.exists():
            self.log.warning('Task not started, skipping save')
            self._close_journal()
            return

        if interrupted:
            for subtask in self.subtasks:
                subtask.done(interrupted=True, rename=rename)

        if not self._saved:
            self.log.warning('Task not saved, trying to save')
            self._auto_save()

        # 只有主任务才重命名目录，子任务保持 task_id 目录名
        # os.chdir(self.cwd.parent)
        # if not self.parent:
        #     # 切换到父目录，避免目录锁定
        #     try:
        #         os.chdir(self.cwd.parent)
        #         newname = safe_rename(self.cwd, self.instruction)
        #     except Exception:
        #         self.log.exception('Failed to rename task directory', path=str(self.cwd))
        #         newname = self.cwd
        # else:
        #     # 子任务保持目录名不变（以便通过 task_id 定位）
        #     newname = self.cwd
        newname = self.cwd

        self.log.info('Task done', path=newname)
        self.emit('task_completed', path=str(newname), task_id=self.task_id, parent_id=self.parent.task_id if self.parent else None)

        self._close_journal(cleanup_saved=True)

    def _close_journal(self, *, cleanup_saved: bool = False):
        """Retire only the journal directory created by this task instance."""
        try:
            with self._event_journal_lock:
                if self._event_journal is None:
                    return
                self._event_journal.close()
                if not cleanup_saved or self._event_journal_dir is None:
                    return
                save_dir = getattr(self, "storage_dir", None) or self.cwd
                # The completion notification is emitted after the snapshot.
                if self._saved_event_count != len(self.events) - 1 or not (
                    save_dir / "task.json"
                ).is_file():
                    return
                directory, created = self._event_journal_dir
                current = directory.lstat()
                if not stat.S_ISDIR(current.st_mode) or not os.path.samestat(created, current):
                    self.log.warning("Task event journal directory changed", path=str(directory))
                    return

                # This fixed pair is internal state, not a general journal clear.
                # Directory removal is non-recursive so other files are preserved.
                if os.name == "nt":
                    from nt import rmdir, unlink
                else:
                    from posix import rmdir, unlink
                for name in ("events.journal", "events.journal.lock"):
                    try:
                        unlink(directory / name)
                    except FileNotFoundError:
                        pass
                rmdir(directory)
                self._event_journal_dir = None
        except Exception:
            self.log.exception("Failed to close event journal")

    def prepare_user_prompt(self, instruction: str, first_run: bool = False) -> ChatMessage:
        """处理多模态内容并验证模型能力"""
        if instruction == "":
            return self.message_storage.store(
                UserMessage(content="", raw_text="", origin="user_turn")
            )
        mmc = MMContent(instruction, base_path=self.cwd.parent)
        try:
            message = mmc.message
        except Exception as e:
            raise TaskInputError(T("Invalid input"), e) from e

        content = message.content
        if isinstance(content, str):
            # Captured before template-wrapping below, for compaction's
            # verbatim user-turn block (see UserMessage.raw_text) to quote
            # instead of the wrapped version, which repeats a fair amount
            # of boilerplate (overall-task banner, date/environment info)
            # on every single turn.
            message.raw_text = content
            if first_run:
                content = self.prompts.get_task_prompt(self, content)
            else:
                content = self.prompts.get_chat_prompt(content, self.instruction)
            message.content = content
        elif not self.client.has_capability(message):
            raise TaskInputError(T("Current model does not support this content"))

        # The human's own ask (possibly template-wrapped above, never
        # rewritten): context compaction protects this from being
        # paraphrased into a summary — see UserMessage.origin and
        # compaction.CompactionEngine.prepare().
        message.origin = "user_turn"
        return self.message_storage.store(message)

    @with_task_context
    def run(self, instruction: str, title: str | None = None, lang: str | None = None) -> Response:
        """
        执行自动处理循环，直到 LLM 不再返回代码消息
        instruction: 用户输入的字符串（可包含@file等多模态标记）
        """
        self.refresh_tools()
        first_run = not self.steps
        self.lang = lang or self.settings.get('lang')
        user_message = self.prepare_user_prompt(instruction, first_run)
        if first_run:
            # 如果上下文已经有消息，说明继承了上下文，不需要重复添加系统消息
            if not self.context_manager.messages:
                print('====== get_system_message ======', file=__import__("sys").stderr)
                self.context_manager.add_message(self.get_system_message())
            self.emit('task_started', instruction=instruction, title=title, task_id=self.task_id, parent_id=self.parent.task_id if self.parent else None)

        self.log.info("Start task with features: {}", self.features.enabled_features)

        # We MUST create the task directory here because it could be a resumed task.
        self.cwd.mkdir(exist_ok=True, parents=True)
        try:
            self.data.blocks.base_dir = str(self.cwd)
        except Exception:
            pass
        self._saved = False

        step_data = StepData(initial_instruction=user_message, instruction=instruction, title=title)
        step = self.new_step(step_data)
        self.emit('step_started', instruction=instruction, step=len(self.steps), title=title)
        with _cwd_scope(self.cwd):
            response = step.run()
        summary = step.get_summary()
        self.emit('step_completed', summary=summary, response=response)

        # 累加当前 Step 的 Token 消耗到任务级统计（不包括子任务）
        merge_token_usage(self.data.token_usage, summary)

        self._auto_save()
        self.log.info('Step done', rounds=len(step.data.rounds))
        return response

    def run_subtask(
        self,
        instruction: str,
        title: str | None = None,
        cli=False,
        client_name: str | None = None,
        role: str | None = None,
    ) -> Response:
        """Run a subtask with an independent context and message store."""
        subtask = Task(self.manager, parent=self)

        # 如果指定了角色，切换subtask的角色
        if role:
            subtask.set_role(role)

        # 如果指定了客户端，切换subtask的客户端
        if client_name:
            subtask.use(client_name)

        # 记录子任务到父任务的 subtasks 列表
        self.subtasks.append(subtask)

        response = subtask.run(instruction, title)
        subtask.done()
        if cli:
            user_message = self.message_storage.store(
                UserMessage(content=instruction)
            )
            response_message = self.message_storage.store(
                response.message.message
            )
            self.context_manager.add_chat(user_message, response_message)
        return response

    def _emit_compaction_completed(self, reason: str, result: Dict[str, Any]) -> Dict[str, Any]:
        """Emit context_compaction_completed from a compress_context() result dict, then return it unchanged."""
        stats_before = result.get("stats_before") or {}
        stats_after = result.get("stats_after")
        self.emit(
            'context_compaction_completed',
            reason=reason,
            success=result["success"],
            changed=result.get("changed", result["success"]),
            tokens_before=stats_before.get("total_tokens"),
            tokens_after=(stats_after or {}).get("total_tokens"),
            tokens_saved=result.get("tokens_saved"),
            context_window_tokens=stats_before.get("context_window_tokens"),
            retained_tokens_before=stats_before.get("retained_tokens"),
            retained_tokens_after=(stats_after or {}).get("retained_tokens"),
            messages_before=stats_before.get("message_count"),
            messages_after=(stats_after or {}).get("message_count"),
            error=result.get("error"),
        )
        return result

    def compress_context(
        self,
        client_name: str | None = None,
        *,
        pending_messages: list[ChatMessage] | None = None,
        force: bool = True,
        reason: str = "manual",
        tool_schema_tokens: int = 0,
        extra_reserved_tokens: int = 0,
        protected_message_ids: set[str] | None = None,
        model_key: str | None = None,
        force_fallback: bool = False,
        temporary_context_window_tokens: int | None = None,
    ) -> Dict[str, Any]:
        """Replace the LLM working set with an LLM-generated summary.

        Keeps the most recent complete turns verbatim (see
        compaction.select_complete_units) instead of discarding everything;
        uses CompactionEngine for an atomic, revision-checked commit so a
        context mutated concurrently with summarization is never overwritten.

        ``tool_schema_tokens``/``extra_reserved_tokens`` let the caller fold
        the *actual upcoming request's* full budget (tool definitions, a new
        user turn not part of ``pending_messages``) into both the retention
        shrink decision and the final "does this really fit now" check, so a
        compaction that still leaves the request too big fails before
        mutating context instead of committing something useless.
        """
        if temporary_context_window_tokens is not None:
            # A length response can suggest a smaller provider limit before
            # it is safe to persist that calibration. Restrict only this
            # recovery compaction; the manager is restored before retrying
            # the real request and is calibrated only after that retry proves
            # the candidate.
            with self.context_manager.temporary_context_window(
                temporary_context_window_tokens
            ):
                return self.compress_context(
                    client_name=client_name,
                    pending_messages=pending_messages,
                    force=force,
                    reason=reason,
                    tool_schema_tokens=tool_schema_tokens,
                    extra_reserved_tokens=extra_reserved_tokens,
                    protected_message_ids=protected_message_ids,
                    model_key=model_key,
                    force_fallback=force_fallback,
                )
        pending_messages = pending_messages or []

        stats_before = self.context_manager.get_stats()
        if not self.context_manager.needs_compaction(
            pending_messages,
            tool_schema_tokens,
            force=force,
            model_key=model_key,
        ):
            return {
                "success": False,
                "error": "Context has not reached the compaction threshold",
                "stats_before": stats_before,
            }

        default_model = (
            f"{self.client.current.name}/{self.client.current.model}"
            if self.client.current is not None
            else None
        )
        model = client_name or default_model

        # Compaction is about to make a (potentially slow) LLM call to
        # summarize the context, so surface it to the UI before starting.
        self.emit(
            'context_compaction_started',
            reason=reason,
            message_count=stats_before.get("message_count", 0),
            tokens=stats_before.get("total_tokens", 0),
            context_window_tokens=stats_before.get("context_window_tokens"),
            retained_tokens=stats_before.get("retained_tokens"),
        )

        engine = CompactionEngine(self)
        candidate = None
        outcome = None
        for attempt in range(3):
            try:
                candidate = engine.prepare(
                    snapshot=self.context_manager.get_messages(),
                    pending=pending_messages,
                    tool_schema_tokens=tool_schema_tokens,
                    extra_reserved_tokens=extra_reserved_tokens,
                    protected_message_ids=protected_message_ids,
                    client_name=client_name,
                    force_fallback=force_fallback,
                )
                if not candidate.fits_final_request and not force_fallback:
                    force_fallback = True
                    continue
                if not candidate.fits_final_request:
                    break
                outcome = engine.commit(candidate, reason=reason, model=model)
                break
            except ContextChangedError:
                # The source changed while an LLM summary was in flight.  A
                # fresh snapshot gets two normal attempts, then uses the
                # no-LLM fallback so concurrent edits never surface to UI.
                force_fallback = force_fallback or attempt >= 1
                continue
        if candidate is None:
            error = "Context changed repeatedly while preparing fallback compaction"
            failure_record = self.context_manager.record_compaction_failure(
                reason=reason, error=error, model=model
            )
            return self._emit_compaction_completed(reason, {
                "success": False, "error": error, "stats_before": stats_before,
                "record": failure_record,
            })
        if not candidate.fits_final_request:
            error = (
                "System prompt, protected protocol messages, and truncated pending "
                "input cannot fit in the model context window"
            )
            failure_record = self.context_manager.record_compaction_failure(
                reason=reason, error=error, model=candidate.model or model
            )
            return self._emit_compaction_completed(reason, {
                "success": False, "error": error, "stats_before": stats_before,
                "record": failure_record,
            })

        if outcome is None:
            error = "Context changed while committing fallback compaction"
            failure_record = self.context_manager.record_compaction_failure(
                reason=reason, error=error, model=candidate.model or model
            )
            return self._emit_compaction_completed(reason, {
                "success": False, "error": error, "stats_before": stats_before,
                "record": failure_record,
            })

        if not outcome["changed"]:
            # Manual compaction with nothing left worth summarizing: report
            # success without fabricating a summary record.
            return self._emit_compaction_completed(reason, {
                "success": True,
                "changed": False,
                "stats_before": stats_before,
                "stats_after": stats_before,
            })

        record = outcome["record"]
        stats_after = self.context_manager.get_stats()
        tokens_saved = stats_before["total_tokens"] - stats_after["total_tokens"]
        messages_saved = stats_before["message_count"] - stats_after["message_count"]
        compression_ratio = (
            tokens_saved / stats_before["total_tokens"]
            if stats_before["total_tokens"]
            else 0
        )
        return self._emit_compaction_completed(reason, {
            "success": True,
            "stats_before": stats_before,
            "stats_after": stats_after,
            "summary_tokens": record["summary_tokens"],
            "messages_saved": messages_saved,
            "tokens_saved": tokens_saved,
            "compression_ratio": compression_ratio,
            "record": record,
        })

    def _shrink_oversized_pending(
        self,
        pending_messages: list[ChatMessage],
        *,
        tool_schema_tokens: int,
    ) -> bool:
        """Archive and preview pending text until the request can fit.

        This operates on the just-built request messages, before they are
        committed as task history.  Full text remains in ResultStore, while
        the preview deliberately tells the model how to retrieve it.
        """
        changed = False
        manager = self.context_manager
        result_store = getattr(self, "result_store", None)
        if result_store is None:
            return False
        window = manager.context_window_tokens
        system = [message for message in manager.messages if message.role == MessageRole.SYSTEM]
        fixed_tokens = (
            manager.estimator.estimate_many(system)
            + tool_schema_tokens
            + manager.reserved_output_tokens
        )
        target_tokens = max(fixed_tokens + 1, window // 2)
        while True:
            minimum = (
                manager.estimator.estimate_many([*system, *pending_messages])
                + tool_schema_tokens
                + manager.reserved_output_tokens
            )
            if not changed and minimum < window:
                return False
            if minimum <= target_tokens:
                return changed
            candidates = [
                (index, message)
                for index, message in enumerate(pending_messages)
                if getattr(message.message, "content", None)
            ]
            if not candidates:
                return changed
            index, message = max(candidates, key=lambda item: manager.estimator.estimate(item[1]))
            content = message.message.content
            archive_text = (
                content
                if isinstance(content, str)
                # Preserve textual multimodal parts but replace image data
                # with a small placeholder, rather than filling ReadResult
                # with an unusable base64 payload.
                else json.dumps(
                    {"content": redact_images_for_estimate(content)},
                    ensure_ascii=False,
                    default=str,
                )
            )
            # Keep a tiny, head/tail preview plus the retrieval instruction.
            preview_budget = max(16, min(128, max(16, window // 32)))
            ref, _created = result_store.put(
                tool_call_id=f"oversized-pending:{message.id}",
                tool_name=getattr(message.message, "name", None) or "pending-input",
                text=archive_text,
            )
            preview = truncate_tool_result_content(archive_text, preview_budget)
            replacement = (
                f"{preview}\n\n[Full input archived as result_id=\"{ref.result_id}\". "
                "Use ReadResult(result_id, offset=0) to read it in pages.]"
            )
            if isinstance(content, str) and len(replacement) >= len(content):
                # A very short non-empty message cannot be improved further.
                return changed
            replacement_message = message.message.model_copy(
                update={"content": replacement}, deep=True
            )
            # The replacement is only a request-local preview. Preserve the
            # original storage entry and its id so Step can discard this
            # failed attempt as one suffix, then retry without duplicating
            # the pending turn in context.
            pending_messages[index] = ChatMessage(
                id=message.id,
                message=replacement_message,
            )
            changed = True

    def ensure_context_capacity(
        self,
        pending_messages: list[ChatMessage],
        *,
        tool_schema_tokens: int = 0,
        model_key: str | None = None,
    ) -> set[str]:
        """Compact before a request and return pending messages consumed by it."""
        self._shrink_oversized_pending(
            pending_messages, tool_schema_tokens=tool_schema_tokens
        )
        if not self.context_manager.needs_compaction(
            pending_messages,
            tool_schema_tokens,
            model_key=model_key,
        ):
            return set()

        protocol_messages = [
            message
            for message in pending_messages
            if message.role == MessageRole.TOOL
        ]
        remaining_pending = [
            message
            for message in pending_messages
            if message.role != MessageRole.TOOL
        ]
        system_messages = [
            message
            for message in self.context_manager.messages
            if message.role == MessageRole.SYSTEM
        ]
        minimum_request_tokens = (
            self.context_manager.estimator.estimate_many(
                [*system_messages, *pending_messages]
            )
            + tool_schema_tokens
            + self.context_manager.reserved_output_tokens
        )
        if minimum_request_tokens >= self.context_manager.context_window_tokens:
            raise TaskStateError(
                "Request cannot fit in the model context window",
                predicted_tokens=minimum_request_tokens,
                context_window_tokens=(
                    self.context_manager.context_window_tokens
                ),
            )
        result = self.compress_context(
            pending_messages=protocol_messages,
            force=True,
            reason="automatic",
            tool_schema_tokens=tool_schema_tokens,
            extra_reserved_tokens=self.context_manager.estimator.estimate_many(
                remaining_pending
            ),
            model_key=model_key,
        )
        if not result["success"]:
            result = self.compress_context(
                pending_messages=protocol_messages,
                force=True,
                reason="automatic",
                tool_schema_tokens=tool_schema_tokens,
                extra_reserved_tokens=self.context_manager.estimator.estimate_many(
                    remaining_pending
                ),
                model_key=model_key,
                force_fallback=True,
            )
        if not result["success"]:
            raise TaskStateError(
                "Request cannot fit after local context fallback",
                error=result.get("error"),
            )
        consumed_ids = {message.id for message in protocol_messages}
        # Belt-and-suspenders: compress_context() already checked
        # candidate.fits_final_request against this same budget before
        # committing, so this should not fire in practice — kept as a
        # final guard against estimator drift between prepare() and now.
        predicted_tokens = self.context_manager.predicted_tokens(
            remaining_pending,
            tool_schema_tokens,
        )
        if predicted_tokens >= self.context_manager.context_window_tokens:
            # A second, more aggressive no-LLM pass handles estimator drift
            # and candidates that did not include the newest pending text.
            result = self.compress_context(
                pending_messages=protocol_messages,
                force=True,
                reason="automatic",
                tool_schema_tokens=tool_schema_tokens,
                extra_reserved_tokens=self.context_manager.estimator.estimate_many(
                    remaining_pending
                ),
                model_key=model_key,
                force_fallback=True,
            )
            if not result["success"]:
                raise TaskStateError(
                    "Request cannot fit after local context fallback",
                    error=result.get("error"),
                )
            predicted_tokens = self.context_manager.predicted_tokens(
                remaining_pending, tool_schema_tokens
            )
        if predicted_tokens >= self.context_manager.context_window_tokens:
            raise TaskStateError(
                "Request does not fit after context compaction",
                predicted_tokens=predicted_tokens,
                context_window_tokens=(
                    self.context_manager.context_window_tokens
                ),
            )
        return consumed_ids
