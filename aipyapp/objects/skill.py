#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Skill object types and registry.

This module provides SkillMeta and SkillRegistry for SKILL.md documents.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from pydantic import AliasChoices, Field, field_validator, model_validator

from .base import ObjectDoc, ObjectMeta, ObjectRegistry


class SkillMeta(ObjectMeta):
    """Skill-specific metadata.

    Extends ObjectMeta with Agent Skills specification fields:
    - license: Specifies the license applied to the skill
    - compatibility: Environment requirements (1-500 characters)
    - metadata: Additional properties not defined by the spec
    - allowed-tools: Pre-approved tools (space-delimited list or YAML list)

    All fields are optional.

    Example frontmatter:
        ---
        name: code-reviewer
        description: Code review skill
        license: MIT
        compatibility: Requires Python 3.10+
        metadata:
          author: Your Name
          category: development
        allowed-tools: editor file-browser
        ---

    Note: allowed-tools can be specified as:
        - Space-delimited string: "allowed-tools: editor file-browser"
        - YAML list: "allowed-tools: [editor, file-browser]"
    """

    # Agent Skills specification fields
    license: str | None = Field(default=None, description="License applied to the skill")
    compatibility: str | None = Field(
        default=None,
        description="Environment requirements (1-500 characters if provided)"
    )
    metadata: dict[str, Any] | None = Field(
        default=None,
        description="Additional properties not defined by the Agent Skills spec"
    )
    allowed_tools: list[str] | None = Field(
        default=None,
        alias="allowed-tools",
        description="Pre-approved tools that can run without additional approval",
        # Accept both "allowed-tools" (YAML) and "allowed_tools" (Python)
        validation_alias=AliasChoices("allowed-tools", "allowed_tools")
    )

    @model_validator(mode="before")
    @classmethod
    def collect_extra_fields_into_metadata(cls, data: Any) -> Any:
        """Fold unknown top-level frontmatter keys into metadata."""
        if not isinstance(data, dict):
            return data

        known_fields = {
            "name",
            "description",
            "path",
            "checksum",
            "license",
            "compatibility",
            "metadata",
            "allowed-tools",
            "allowed_tools",
        }
        extras = {key: value for key, value in data.items() if key not in known_fields}
        if not extras:
            return data

        merged = dict(data)
        raw_metadata = merged.get("metadata")
        metadata = dict(raw_metadata) if isinstance(raw_metadata, dict) else {}
        metadata.update(extras)
        merged["metadata"] = metadata

        for key in extras:
            merged.pop(key, None)
        return merged

    @field_validator('compatibility')
    @classmethod
    def validate_compatibility(cls, v: str | None) -> str | None:
        """Validate compatibility field length (1-500 characters if provided)."""
        if v is not None:
            v = v.strip()
            if not (1 <= len(v) <= 500):
                raise ValueError('compatibility must be between 1 and 500 characters')
        return v

    @field_validator('allowed_tools', mode='before')
    @classmethod
    def parse_allowed_tools(cls, v: Any) -> list[str] | None:
        """Parse allowed-tools field from string or list.

        Converts space-delimited string to list of tool names.
        """
        if v is None:
            return None
        if isinstance(v, str):
            # Split by whitespace and filter empty strings
            return [tool for tool in v.split() if tool]
        if isinstance(v, list):
            return v
        return None


class SkillRegistry(ObjectRegistry[SkillMeta]):
    """Filesystem-backed registry for SKILL.md documents.

    This registry provides:
    - Multi-directory support (builtin + user skills)
    - Automatic file discovery (SKILL.md pattern)
    - Cached listing for performance
    - Override semantics (user skills override builtin by name)

    All functionality is inherited from ObjectRegistry.

    Example:
        >>> from aipyapp.objects.skill import SkillRegistry
        >>> registry = SkillRegistry(["/builtin/skills", "/user/skills"])
        >>> skills = registry.list_skills()
        >>> for skill in skills:
        ...     print(f"{skill.name}: {skill.description}")
    """

    file_pattern = "SKILL.md"
    meta_class = SkillMeta

    def list_skill_files(self) -> list[Path]:
        """List all SKILL.md files.

        Returns:
            List of file paths
        """
        return self.list_object_files()

    def list_skills(self, use_cache: bool = True) -> list[SkillMeta]:
        """List all skills.

        Args:
            use_cache: If True, use cached results if available

        Returns:
            List of skill metadata
        """
        return self.list_objects(use_cache)

    def get_skill(self, name: str) -> ObjectDoc[SkillMeta] | None:
        """Get a specific skill by name.

        Args:
            name: Skill name (case-insensitive)

        Returns:
            Skill document if found, None otherwise
        """
        return self.get_object(name)

    def get_cached_skills(self) -> list[SkillMeta] | None:
        """Get cached skills without triggering a load.

        Returns:
            Cached skill list, or None if not cached
        """
        cached = self.get_cached_objects()
        return cached.copy() if cached is not None else None

    def render_available_skills(self) -> str:
        """Render available skills as XML fragments (without wrapper tag)."""
        lines: list[str] = []
        for skill in self.list_skills():
            name = escape(skill.name)
            description = escape(skill.description or "")
            location = escape(str(skill.path))
            lines.extend(["  <skill>", f"    <name>{name}</name>", f"    <description>{description}</description>", f"    <location>{location}</location>", "  </skill>"])
        return "\n".join(lines)
