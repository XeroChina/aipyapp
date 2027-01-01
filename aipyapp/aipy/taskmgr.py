#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
from pathlib import Path
from collections import deque, namedtuple
from typing import Union

from loguru import logger

from .. import __respath__
from ..llm import ClientManager
from .task import Task, TaskData
from .plugins import PluginManager
from .config import CONFIG_DIR, PLUGINS_DIR, ROLES_DIR
from .role import RoleManager
from .mcp_tool import MCPToolManager
from .memory import (
    INDEX_ENTRY_MAX_CHARS,
    INDEX_FILENAME,
    INDEX_MAX_BYTES,
    INDEX_MAX_LINES,
    TOPIC_RECOMMENDED_CHARS,
    MemoryConfig,
    MemoryStore,
)
from .tools import ToolRegistry
from ..objects import SkillRegistry


class TaskManager:
    MAX_TASKS = 16

    def __init__(self, settings, /, display_manager=None):
        # 核心配置
        self.settings = settings
        self.display_manager = display_manager
        self.log = logger.bind(src='taskmgr')

        # 任务管理
        self.tasks = deque(maxlen=self.MAX_TASKS)

        # 工作环境
        self._init_workenv()

        # 初始化各种管理器
        self._init_managers()

    def _init_workenv(self):
        """初始化工作环境"""
        # 环境变量
        envs = self.settings.get('environ', {})
        for name, value in envs.items():
            os.environ[name] = value

        if self.settings.workdir:
            workdir = Path(self.settings.workdir).expanduser().resolve()
            workdir.mkdir(parents=True, exist_ok=True)
            os.chdir(workdir)
            self.cwd = workdir
        else:
            self.cwd = Path.cwd()

    def _init_managers(self):
        """初始化各种管理器"""
        settings = self.settings
        # 插件管理器
        plugin_manager = PluginManager()
        plugin_manager.add_plugin_directory(PLUGINS_DIR)
        plugin_manager.load_all_plugins()
        self.plugin_manager = plugin_manager

        if self.display_manager:
            for plugin in plugin_manager.get_display_plugins():
                self.display_manager.register_plugin(plugin)

        # 客户端管理器
        self.client_manager = ClientManager(settings.llm, max_tokens=settings.get('max_tokens'))

        # 角色管理器
        api_conf = settings.get('api', {})
        self.role_manager = RoleManager(ROLES_DIR, api_conf)
        self.role_manager.load_roles()
        self.role_manager.use(settings.get('role', 'aipy'))

        # MCP 工具管理器
        self.mcp = MCPToolManager(settings)

        # 记忆系统
        memory_conf = settings.get('memory', {}) or {}
        self.memory_enabled = bool(memory_conf.get('enabled', True))
        if self.memory_enabled:
            memory_dir = memory_conf.get('dir')
            if memory_dir:
                memory_dir = Path(str(memory_dir)).expanduser()
            else:
                memory_dir = CONFIG_DIR / "memories"
            config = MemoryConfig(
                memory_dir=memory_dir,
                index_filename=str(
                    memory_conf.get('index_filename', INDEX_FILENAME)
                ),
                index_max_lines=int(
                    memory_conf.get('index_max_lines', INDEX_MAX_LINES)
                ),
                index_max_bytes=int(
                    memory_conf.get('index_max_bytes', INDEX_MAX_BYTES)
                ),
                index_entry_max_chars=int(
                    memory_conf.get('index_entry_max_chars', INDEX_ENTRY_MAX_CHARS)
                ),
                topic_recommended_chars=int(
                    memory_conf.get('topic_recommended_chars', TOPIC_RECOMMENDED_CHARS)
                ),
            )
            self.memory_store = MemoryStore(config)
            self.memory_store.load_from_disk()
        else:
            self.memory_store = None
            self.log.info("Memory system disabled by configuration")

        # Todo 任务列表（由配置文件全局开关控制，默认关闭）
        todo_conf = settings.get('todo', {}) or {}
        self.todo_enabled = bool(todo_conf.get('enabled', False))
        self.todo_filename = str(todo_conf.get('filename', 'TODO.yaml') or 'TODO.yaml')
        if self.todo_enabled:
            self.log.info(f"Todo system enabled, file: {self.todo_filename}")
        else:
            self.log.info("Todo system disabled by configuration")

        # 工具注册表
        self.tool_registry = ToolRegistry()
        self._init_user_tools()
        self._init_skills()

    def _init_user_tools(self):
        """初始化用户工具目录和加载用户工具"""
        # 添加用户工具目录（配置目录下的 tools）
        user_tool_dir = CONFIG_DIR / "tools"
        if user_tool_dir.exists():
            self.tool_registry.add_user_tool_directory(user_tool_dir)
            loaded_count = self.tool_registry.load_user_tools()
            self.log.info(f"Initialized {loaded_count} user tool(s) from {user_tool_dir}")
        else:
            self.log.debug(f"User tool directory not found: {user_tool_dir}")

    def _init_skills(self):
        """初始化 skills 目录与注册表"""
        skills_conf = self.settings.get('skills', {}) or {}
        self.skills_enabled = bool(skills_conf.get('enabled', True))
        if not self.skills_enabled:
            self.skill_registry = None
            self.log.info("Skills disabled by configuration")
            return

        root_dir = skills_conf.get('root_dir', str(CONFIG_DIR / "skills"))
        builtin_skills_dir = Path(__respath__ / "skills").resolve()
        self.skill_registry = SkillRegistry([builtin_skills_dir, root_dir])
        self.log.info(f"Skills enabled, roots: {', '.join(str(p) for p in self.skill_registry.root_dirs)}")

    def get_available_skills_prompt(self) -> str:
        """生成 available_skills 提示片段（不含外层标签）"""
        if not self.skills_enabled or not self.skill_registry:
            return ""
        try:
            return self.skill_registry.render_available_skills()
        except Exception as e:
            self.log.warning(f"Failed to build available_skills prompt: {e}")
            return ""

    def get_available_roles_prompt(self) -> str:
        """生成可用角色清单提示片段（不含外层标签）"""
        roles = self.role_manager.roles
        if not roles:
            return ""
        lines = []
        for name, role in roles.items():
            lines.append(f"- {name}: {role.short}")
        return "\n".join(lines)

    def get_status(self):
        current = self.client_manager.current
        status = {
            'tasks': len(self.tasks),
            'workdir': str(self.cwd),
            'role': self.role_manager.current_role.name,
            'client': repr(current),
            'llm': current.name if current is not None else None,
            'display': None if self.display_manager is None else self.display_manager.style,
            'mcp_enabled': self.mcp.is_mcp_enabled,
            'tools': len(self.tool_registry.list_all()),
            'skills': 0 if not self.skill_registry else len(self.skill_registry.list_skills()),
        }
        return status

    @property
    def workdir(self):
        return str(self.cwd)

    def get_tasks(self):
        return list(self.tasks)

    def list_llms(self):
        return self.client_manager.to_records()

    def list_roles(self):
        RoleRecord = namedtuple('RoleRecord', ['Name', 'Description', 'Tips', 'Current'])
        rows = []
        for name, role in self.role_manager.roles.items():
            current = '*' if role == self.role_manager.current_role else ''
            rows.append(RoleRecord(name, role.short, len(role.tips), current))
        return rows

    def list_envs(self):
        EnvRecord = namedtuple('EnvRecord', ['Name', 'Description', 'Value'])
        rows = []
        for name, (value, desc) in self.role_manager.current_role.envs.items():
            rows.append(EnvRecord(name, desc, value[:32]))
        return rows

    def list_tasks(self):
        rows = []
        TaskRecord = namedtuple('TaskRecord', ['task_id', 'instruction'])
        for task in self.tasks:
            instruction = task.instruction[:32] if task.instruction else '-'
            rows.append(TaskRecord(task.task_id, instruction))
        return rows

    def get_task_by_id(self, task_id):
        for task in self.tasks:
            if task.task_id == task_id:
                return task
        return None

    def use(self, llm=None, role=None):
        rets = {}
        if llm:
            ret = self.client_manager.use(llm)
            rets['llm'] = ret
        if role:
            ret = self.role_manager.use(role)
            rets['role'] = ret
        return rets

    def new_task(self, data: TaskData | None = None):
        """创建新任务"""
        # 创建新任务
        task = Task(self, data=data)
        self.tasks.append(task)
        self.log.info('New task created', task_id=task.task_id)
        return task

    def load_task(self, path: Union[str, Path]):
        """从任务状态加载任务"""
        task = Task.from_file(path, manager=self)
        self.tasks.append(task)
        self.log.info('Task loaded', task_id=task.task_id)
        return task
