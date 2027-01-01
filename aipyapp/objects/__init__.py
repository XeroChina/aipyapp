#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Generic object registry system.

This module provides a reusable registry system for managing collections
of filesystem-backed objects. It's designed to be extended for different
object types like skills, templates, roles, etc.

Key Classes:
    ObjectMeta: Base metadata class
    ObjectDoc: Document container (metadata + body)
    ObjectRegistry: Generic registry with multi-directory support
    Parser: Parser interface

Key Functions:
    _split_frontmatter: Extract frontmatter from markdown
    _extract_description: Extract description from body

Example - Creating a new object type:

    from aipyapp.objects import ObjectRegistry, ObjectMeta
    from pydantic import Field

    class MyMeta(ObjectMeta):
        custom_field: str | None = None

    class MyRegistry(ObjectRegistry):
        file_pattern = "MYOBJECT.md"
        meta_class = MyMeta
        # Doc class defaults to ObjectDoc[MyMeta]
"""

from __future__ import annotations

from .base import ObjectDoc, ObjectMeta, ObjectRegistry
from .skill import SkillMeta, SkillRegistry

__all__ = [
    # Base classes
    "ObjectMeta",
    "ObjectDoc",
    "ObjectRegistry",
    # Object types
    "SkillMeta",
    "SkillRegistry",
]
