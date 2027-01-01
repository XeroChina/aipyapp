#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Skill tool — load a skill from the available skills list."""

from __future__ import annotations

from pydantic import BaseModel, Field

from ..types import Error
from .base import Tool, ToolName, ToolResult, register_tool


class SkillToolArgs(BaseModel):
    """Load a skill from the available skills list."""

    skill: str = Field(title="Skill name", description="Name of the skill to load from <available_skills>", min_length=1, strip_whitespace=True)


class SkillToolResult(ToolResult):
    """Skill tool result"""

    skill: str | None = Field(default=None, title="Skill name")
    description: str | None = Field(default=None, title="Skill description")
    content: str | None = Field(default=None, title="Skill content/instructions")
    location: str | None = Field(default=None, title="Skill file location")
    already_loaded: bool | None = Field(default=None, title="Whether this skill was already loaded")
    checksum: str | None = Field(default=None, title="Skill content checksum")
    truncated: bool | None = Field(default=None, title="Whether content was truncated")


@register_tool
class SkillTool(Tool):
    """Skill tool"""

    name = ToolName.SKILL
    args_schema = SkillToolArgs
    result_schema = SkillToolResult

    def execute(self, task, args) -> SkillToolResult:
        if not isinstance(args, SkillToolArgs):
            return SkillToolResult(error=Error.new("Invalid arguments for Skill tool"))

        # Get the skill registry
        manager = getattr(task, "manager", None)
        registry = getattr(manager, "skill_registry", None) if manager else None

        if not registry:
            return SkillToolResult(error=Error.new("Skill registry is not available"))

        if not getattr(manager, "skills_enabled", False):
            return SkillToolResult(error=Error.new("Skills are disabled"))

        skill_key = args.skill.strip().lower()
        if not skill_key:
            return SkillToolResult(error=Error.new("Skill name is empty"))

        # Find the skill
        skill_doc = registry.get_skill(skill_key)
        if not skill_doc:
            # fallback: try to find by folder name
            for skill_file in registry.list_skill_files():
                if skill_file.parent.name.lower() == skill_key:
                    try:
                        skill_doc = registry.get_object(skill_file.parent.name)
                        break
                    except Exception:
                        continue

        if not skill_doc:
            return SkillToolResult(error=Error.new("Skill not found", skill=args.skill))

        # Check content size limits
        skills_conf = task.settings.get("skills", {}) or {}
        max_skill_bytes = int(skills_conf.get("max_skill_bytes", 131072))
        body_bytes = skill_doc.body.encode("utf-8")
        truncated = False
        content = skill_doc.body

        if len(body_bytes) > max_skill_bytes:
            content = body_bytes[:max_skill_bytes].decode("utf-8", errors="ignore")
            truncated = True

        # Shared session records skills seen globally; task-level records whether
        # the current task has received the body.
        loaded_skills = task.session.setdefault("loaded_skills", {})
        task_loaded_skills = task.session.setdefault("task_loaded_skills", {})
        task_loaded = task_loaded_skills.setdefault(task.task_id, {})
        loaded = task_loaded.get(skill_doc.meta.name)

        if loaded and loaded.get("checksum") == skill_doc.meta.checksum:
            return SkillToolResult(skill=skill_doc.meta.name, location=str(skill_doc.meta.path), already_loaded=True, checksum=skill_doc.meta.checksum)

        # Record loaded: global table for observation, task table for dedup.
        loaded_skills[skill_doc.meta.name] = {"path": str(skill_doc.meta.path), "checksum": skill_doc.meta.checksum}
        task_loaded[skill_doc.meta.name] = {"path": str(skill_doc.meta.path), "checksum": skill_doc.meta.checksum}

        return SkillToolResult(skill=skill_doc.meta.name, description=skill_doc.meta.description, location=str(skill_doc.meta.path), content=content, truncated=truncated, checksum=skill_doc.meta.checksum, already_loaded=False)
