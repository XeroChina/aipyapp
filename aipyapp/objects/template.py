#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Template object types and registry.

This module provides TemplateMeta and TemplateRegistry for TEMPLATE.md documents.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field

from .base import ObjectDoc, ObjectMeta, ObjectRegistry


class TemplateMeta(ObjectMeta):
    """Template-specific metadata.

    Extends ObjectMeta with fields that are specific to templates:
    - variables: List of template variables
    - output_format: Expected output format
    - category: Template category for organization
    """

    # Template-specific fields
    variables: list[str] | None = Field(default=None, description="Template variables")
    output_format: str | None = Field(default=None, description="Expected output format")
    category: str | None = Field(default=None, description="Template category")


class TemplateDoc(ObjectDoc[TemplateMeta]):
    """Parsed TEMPLATE.md document.

    Contains the parsed metadata and the body text.

    Attributes:
        meta: Template metadata with all fields
        body: Markdown body content with template placeholders
    """


class TemplateRegistry(ObjectRegistry[TemplateMeta]):
    """Filesystem-backed registry for TEMPLATE.md documents.

    This registry demonstrates how easy it is to add support for new
    object types - just define the file pattern and the metadata class.

    Example:
        >>> from aipyapp.objects.template import TemplateRegistry
        >>> registry = TemplateRegistry(["~/.aipyapp/templates"])
        >>> templates = registry.list_templates()
        >>> for tmpl in templates:
        ...     print(f"{tmpl.name}: {tmpl.description}")
        ...     if tmpl.variables:
        ...         print(f"  Variables: {', '.join(tmpl.variables)}")

    Example TEMPLATE.md (Python frontmatter):
        ---
        name = "code-review"
        description = "Code review prompt template"
        variables = ["code", "language"]
        output_format = "markdown"
        category = "development"
        ---

        # Code Review Template

        Please review the following {{language}} code:
        {{code}}
    """

    file_pattern = "TEMPLATE.md"
    meta_class = TemplateMeta
    doc_class = TemplateDoc

    # Convenience methods with template-specific naming

    def list_template_files(self) -> list[Path]:
        """List all TEMPLATE.md files.

        Returns:
            List of file paths
        """
        return self.list_object_files()

    def list_templates(self, use_cache: bool = True) -> list[TemplateMeta]:
        """List all templates.

        Args:
            use_cache: If True, use cached results if available

        Returns:
            List of template metadata
        """
        return self.list_objects(use_cache)

    def get_template(self, name: str) -> TemplateDoc | None:
        """Get a specific template by name.

        Args:
            name: Template name (case-insensitive)

        Returns:
            Template document if found, None otherwise
        """
        return self.get_object(name)

    def get_cached_templates(self) -> list[TemplateMeta] | None:
        """Get cached templates without triggering a load.

        Returns:
            Cached template list, or None if not cached
        """
        cached = self.get_cached_objects()
        return cached.copy() if cached is not None else None
