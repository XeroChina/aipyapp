#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Generic object registry base classes.

This module provides reusable base classes for building registries
for various object types (skills, templates, roles, etc.).

The core abstraction is ObjectRegistry, which provides:
- Multi-directory support (builtin + user directories)
- Caching mechanism
- Override semantics (later directories override earlier ones by name)
- Generic list/reload/get API

Type Parameters:
- M: Metadata type (e.g., SkillMeta, TemplateMeta)
"""

from __future__ import annotations


from abc import ABC
from pathlib import Path
from typing import Generic, Iterable, TypeVar

from loguru import logger
from pydantic import BaseModel

from .parsers import Parser, AutoFrontmatterParser

M = TypeVar("M", bound="ObjectMeta")


class ObjectMeta(BaseModel):
    """Generic metadata base class.

    Attributes:
        name: Object name (defaults to parent directory name if not specified)
        description: Object description
        path: File path to the object definition
        checksum: SHA256 checksum of the full file content
    """

    name: str
    description: str
    path: Path
    checksum: str | None = None

    model_config = {"extra": "ignore"}


class ObjectDoc(BaseModel, Generic[M]):
    """Object document containing metadata and content.

    This class combines parsed metadata with the document body text.

    Type Parameters:
        M: The metadata type (e.g., SkillMeta, TemplateMeta)

    Attributes:
        meta: Parsed metadata object
        body: Document body text (markdown content)
    """

    meta: M
    body: str


class ObjectRegistry(ABC, Generic[M]):
    """Generic object registry base class.

    This class provides common functionality for managing collections
    of filesystem-backed objects:
    - Multi-directory support with override semantics
    - Automatic file discovery by pattern
    - Cached listing for performance
    - Generic retrieval by name

    Type Parameters:
        M: Metadata type (e.g., SkillMeta, TemplateMeta)

    Override semantics:
        Objects from later directories override objects from earlier
        directories when they have the same name (case-insensitive).

    Example:
        >>> class MyRegistry(ObjectRegistry):
        ...     file_pattern = "OBJECT.md"
        ...     meta_class = MyMeta
        >>> registry = MyRegistry(["/builtin", "/user"])
        >>> objects = registry.list_objects()
    """

    # Subclasses must define these
    file_pattern: str
    meta_class: type[M]

    def __init__(self, root_dir: str | Path | Iterable[str | Path], user_root_dir: str | Path | None = None):
        """Initialize the registry.

        Args:
            root_dir: Primary directory or list of directories to search
            user_root_dir: Optional user directory that overrides builtin
        """
        # Normalize directories (reuse existing SkillRegistry logic)
        if user_root_dir is not None:
            roots = [root_dir, user_root_dir]
        elif isinstance(root_dir, (str, Path)):
            roots = [root_dir]
        else:
            roots = list(root_dir)

        normalized_roots: list[Path] = []
        seen: set[Path] = set()
        for item in roots:
            p = Path(item).expanduser().resolve()
            if p in seen:
                continue
            seen.add(p)
            normalized_roots.append(p)

        self.root_dirs = normalized_roots
        self.root_dir = normalized_roots[-1] if normalized_roots else Path.home() / ".aipyapp"
        self.log = logger.bind(src=self.__class__.__name__)
        self._cache: dict[str, M] | None = None
        self._parser: Parser | None = None

    @property
    def parser(self) -> Parser:
        if self._parser is None:
            self._parser = self._get_parser()
        return self._parser

    def _get_parser(self) -> Parser:
        return AutoFrontmatterParser()

    def _parse_file(self, file_path: Path) -> ObjectDoc[M]:
        """Parse a file and create a document object.

        This method:
        1. Uses the parser to extract data and body
        2. Creates the Meta object
        3. Creates and returns the Doc object

        Args:
            file_path: Path to the file to parse

        Returns:
            Document object with metadata and body
        """
        # Use parser to extract raw data and body
        data, body = self.parser.parse(file_path)

        # Create metadata object
        meta = self.meta_class.model_validate(data)

        # Create and return document
        return ObjectDoc(meta=meta, body=body)

    def is_path_allowed(self, obj_file: Path) -> bool:
        """Check if a file path is within one of the registry directories.

        Args:
            obj_file: Path to check

        Returns:
            True if the path is within an allowed directory
        """
        resolved = obj_file.resolve()
        for root in self.root_dirs:
            try:
                resolved.relative_to(root.resolve())
                return True
            except Exception:
                continue
        return False

    def list_object_files(self) -> list[Path]:
        """List all object files in the registry directories.

        Returns:
            Sorted list of file paths matching the file pattern
        """
        files: list[Path] = []
        for root in self.root_dirs:
            if not root.exists() or not root.is_dir():
                continue
            files.extend(sorted(root.rglob(self.file_pattern)))
        return files

    def list_objects(self, use_cache: bool = True) -> list[M]:
        """List all objects, with later directories overriding earlier ones.

        Args:
            use_cache: If True, return cached results if available

        Returns:
            List of object metadata, sorted by name

        Note:
            Objects from later directories override objects from earlier
            directories when they have the same name (case-insensitive).
        """
        if use_cache and self._cache is not None:
            return list(self._cache.values())

        # root_dirs order defines precedence; later override earlier by name
        objects_by_name: dict[str, M] = {}
        for obj_file in self.list_object_files():
            try:
                doc: ObjectDoc[M] = self._parse_file(obj_file)
                objects_by_name[doc.meta.name.strip().lower()] = doc.meta
            except Exception as e:
                self.log.warning(f"Failed to parse {obj_file}: {e}")

        objects = list(objects_by_name.values())
        objects.sort(key=lambda item: item.name.lower())
        self._cache = {o.name.lower(): o for o in objects}
        return objects.copy()

    def reload(self) -> list[M]:
        """Reload all objects, bypassing the cache.

        Returns:
            Fresh list of object metadata
        """
        self._cache = None
        return self.list_objects(use_cache=False)

    def get_cached_objects(self) -> list[M] | None:
        """Get cached objects without triggering a load.

        Returns:
            Cached object list, or None if not cached
        """
        if self._cache is None:
            return None
        return list(self._cache.values())

    def get_object(self, name: str) -> ObjectDoc[M] | None:
        """Get a specific object by name.

        Args:
            name: Object name (case-insensitive)

        Returns:
            Object document if found, None otherwise
        """
        target = name.strip().lower()
        selected: dict[str, Path] = {}
        for obj_file in self.list_object_files():
            try:
                doc: ObjectDoc[M] = self._parse_file(obj_file)
            except Exception:
                continue
            selected[doc.meta.name.strip().lower()] = obj_file

        obj_file = selected.get(target)
        if obj_file:
            try:
                return self._parse_file(obj_file)
            except Exception:
                return None
        return None
