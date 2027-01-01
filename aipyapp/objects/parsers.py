#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Frontmatter parsers for object registry.

This module provides parsers for different frontmatter formats:
- YAMLFrontmatterParser: Standard YAML frontmatter (--- delimited)
- PythonFrontmatterParser: Python code frontmatter
- AutoFrontmatterParser: Auto-detects format (recommended)

All parsers return raw data dictionaries and body strings.
The ObjectRegistry is responsible for constructing Meta and Doc objects.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import yaml


def _split_frontmatter(text: str) -> tuple[str, str]:
    """Extract frontmatter and body from markdown text.

    Frontmatter is the text between the first --- and the next ---.
    The body is everything after the second ---.

    Args:
        text: Full markdown document text

    Returns:
        Tuple of (frontmatter_text, body_text)

    Examples:
        >>> text = "---\\nname: test\\n---\\n\\nBody content"
        >>> fm, body = _split_frontmatter(text)
        >>> fm
        'name: test'
        >>> body
        '\\nBody content'
    """
    if not text.startswith("---\n"):
        return "", text

    end = text.find("\n---\n", 4)
    if end < 0:
        return "", text

    return text[4:end], text[end + 5 :]


class Parser(ABC):
    """Parser abstract interface.

    Parsers are responsible for reading object definition files and
    returning raw data dictionaries and body strings.
    """

    class ParseError(Exception):
        """Frontmatter parsing failed."""

        def __init__(self, message: str, original_error: Exception | None = None):
            super().__init__(message)
            self.original_error = original_error

    @classmethod
    @abstractmethod
    def _parse_meta(cls, frontmatter_text: str) -> dict[str, Any]:
        """Parse frontmatter text into a dictionary."""
        pass

    @classmethod
    def _parse_body(cls, body_text: str) -> str:
        """Parse body text into a string."""
        return body_text

    @classmethod
    def parse(cls, file_path: Path) -> tuple[dict[str, Any], str]:
        """Parse a file and return an ObjectDoc.

        Args:
            file_path: Path to the object definition file

        Returns:
            Tuple of (parsed_data_dict, body_string)

        Raises:
            ValueError: If the file cannot be parsed
            IOError: If the file cannot be read
        """
        try:
            text = file_path.read_text(encoding="utf-8", errors="ignore")
            frontmatter_text, body = _split_frontmatter(text)
            meta, body = cls._parse_meta(frontmatter_text), cls._parse_body(body)
            meta["path"] = file_path
            meta["checksum"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
            return meta, body
        except Exception as e:
            raise cls.ParseError(f"Failed to parse file: {file_path}", e) from e


class YAMLFrontmatterParser(Parser):
    """YAML format frontmatter parser.

    This is the traditional markdown frontmatter format using YAML.

    Example:
        ---
        name: my-skill
        description: Does cool stuff
        ---

        # My Skill

        This skill does cool stuff.
    """

    @classmethod
    def _parse_meta(cls, frontmatter_text: str) -> dict[str, Any]:
        """Parse YAML frontmatter text into a dictionary."""
        return yaml.safe_load(frontmatter_text) or {}


class PythonFrontmatterParser(Parser):
    """Parse Python code format frontmatter.

    Executes the frontmatter as Python code in a restricted
    namespace and returns the defined variables.

    Args:
        text: Python code frontmatter

    Returns:
        Dictionary of defined variables

    Raises:
        SyntaxError: If Python syntax is invalid
        NameError: If undefined names are referenced

    Example:
        Frontmatter:
            name = "my-skill"
            description = "A test skill"

        Returns:
            {"name": "my-skill", "description": "A test skill"}
    """

    @classmethod
    def _parse_meta(cls, frontmatter_text: str) -> dict[str, Any]:
        """Parse Python frontmatter text into a dictionary."""
        namespace: dict[str, Any] = {}
        # Restrict builtins for security
        exec(frontmatter_text, {"__builtins__": {}}, namespace)
        return namespace


class AutoFrontmatterParser(Parser):
    """Auto-detecting frontmatter parser.

    This parser automatically detects whether frontmatter is
    YAML or Python code and parses it accordingly.
    """

    @classmethod
    def _parse_meta(cls, frontmatter_text: str) -> dict[str, Any]:
        """Parse frontmatter text into a dictionary."""
        if frontmatter_text.count("=") >= 2:
            return PythonFrontmatterParser._parse_meta(frontmatter_text)
        else:
            return YAMLFrontmatterParser._parse_meta(frontmatter_text)
