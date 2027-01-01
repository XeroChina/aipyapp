#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Skill operations command"""

import json
from pathlib import Path
from argparse import Namespace

from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown

from aipyapp import T
from ..base import ParserCommand


class SkillCommand(ParserCommand):
    """Skill operations command"""

    name = 'skill'
    description = T('Skill operations')

    def add_subcommands(self, subparsers):
        list_parser = subparsers.add_parser('list', help=T('List available skills'))
        list_parser.add_argument('--json', action='store_true', help=T('Output as JSON'))

        show_parser = subparsers.add_parser('show', help=T('Show skill details'))
        show_parser.add_argument('skill', type=str, help=T('Skill name'))
        show_parser.add_argument('--full', action='store_true', help=T('Show full SKILL.md content'))
        show_parser.add_argument('--raw', action='store_true', help=T('Show raw markdown without rendering'))
        show_parser.add_argument('--json', action='store_true', help=T('Output as JSON'))

        reload_parser = subparsers.add_parser('reload', help=T('Reload skills catalog'))
        reload_parser.add_argument('--json', action='store_true', help=T('Output as JSON'))

        validate_parser = subparsers.add_parser('validate', help=T('Validate skill files'))
        validate_parser.add_argument('skill', type=str, nargs='?', help=T('Skill name'))
        validate_parser.add_argument('--json', action='store_true', help=T('Output as JSON'))

    def get_arg_values(self, name, subcommand=None, partial=None, ctx=None):
        if name == 'skill':
            context = ctx or (self.manager.context if self.manager else None)
            if not context:
                return []
            registry = getattr(context.tm, 'skill_registry', None)
            if not registry:
                return []
            return [(skill.name, skill.description) for skill in registry.list_skills()]
        return None

    def _get_registry(self, ctx):
        if not getattr(ctx.tm, 'skills_enabled', False):
            ctx.console.print("[bold yellow]Skills are disabled[/bold yellow]")
            return None
        registry = getattr(ctx.tm, 'skill_registry', None)
        if not registry:
            ctx.console.print("[bold yellow]Skill registry is not initialized[/bold yellow]")
            return None
        return registry

    def cmd_list(self, args: Namespace, ctx):
        registry = self._get_registry(ctx)
        if not registry:
            return []

        skills = registry.list_skills()
        rows = [
            {
                "name": skill.name,
                "description": skill.description,
                "location": str(skill.path),
            }
            for skill in skills
        ]

        if getattr(args, "json", False):
            ctx.console.print(json.dumps(rows, ensure_ascii=False, indent=2))
            return rows

        table = Table(title=f"Skills ({len(skills)})", show_header=True)
        table.add_column(T('Skill Name'), style="bold cyan", justify="left")
        table.add_column(T('Description'), style="dim", justify="left")
        table.add_column(T('Location'), style="bold green", justify="left")

        for skill in skills:
            table.add_row(skill.name, skill.description[:100], str(skill.path))

        ctx.console.print(table)
        return skills

    def cmd_show(self, args: Namespace, ctx):
        registry = self._get_registry(ctx)
        if not registry:
            return None

        skill_name = args.skill
        doc = registry.get_skill(skill_name)
        if not doc:
            ctx.console.print(f"[bold red]✗ Skill '{skill_name}' not found[/bold red]")
            return None

        payload = {
            "name": doc.meta.name,
            "description": doc.meta.description,
            "location": str(doc.meta.path),
            "license": doc.meta.license,
            "compatibility": doc.meta.compatibility,
            "metadata": doc.meta.metadata,
            "allowed_tools": doc.meta.allowed_tools,
            "content": doc.body if getattr(args, "full", False) else (doc.body[:1200] + "\n..." if len(doc.body) > 1200 else doc.body),
        }
        if getattr(args, "json", False):
            ctx.console.print(json.dumps(payload, ensure_ascii=False, indent=2))
            return payload

        meta_table = Table(title=f"Skill: {doc.meta.name}", show_lines=True)
        meta_table.add_column(T('Property'), style="bold cyan", justify="right")
        meta_table.add_column(T('Value'), style="bold white", justify="left")
        meta_table.add_row(T('Name'), doc.meta.name)
        meta_table.add_row(T('Description'), doc.meta.description or "-")
        meta_table.add_row(T('Location'), str(doc.meta.path))

        # Add new fields if they exist
        if doc.meta.license:
            meta_table.add_row(T('License'), doc.meta.license)

        if doc.meta.compatibility:
            meta_table.add_row(T('Compatibility'), doc.meta.compatibility)

        if doc.meta.metadata:
            # Format metadata as key=value pairs
            metadata_str = ", ".join(f"{k}={v}" for k, v in doc.meta.metadata.items())
            meta_table.add_row(T('Metadata'), metadata_str)

        if doc.meta.allowed_tools:
            # Format as space-separated list
            tools_str = " ".join(doc.meta.allowed_tools)
            meta_table.add_row(T('Allowed Tools'), tools_str)

        ctx.console.print(meta_table)

        preview = doc.body.strip()
        if not getattr(args, "full", False) and len(preview) > 1200:
            preview = preview[:1200] + "\n..."

        if preview:
            if getattr(args, "raw", False):
                # 显示原始 markdown 文本
                ctx.console.print(Panel(preview, title="SKILL.md (Raw Markdown)", border_style="blue"))
            else:
                # 渲染 markdown
                ctx.console.print(Panel(Markdown(preview), title="SKILL.md Preview", border_style="blue"))
        else:
            ctx.console.print(Panel("(empty)", title="SKILL.md Preview", border_style="blue"))

        return doc

    def cmd_reload(self, args: Namespace, ctx):
        registry = self._get_registry(ctx)
        if not registry:
            return []

        before = registry.get_cached_skills()
        if before is None:
            before = registry.list_skills(use_cache=False)
        after = registry.reload()

        before_map = {str(skill.path): skill for skill in before}
        after_map = {str(skill.path): skill for skill in after}

        before_keys = set(before_map.keys())
        after_keys = set(after_map.keys())

        added_keys = sorted(after_keys - before_keys)
        removed_keys = sorted(before_keys - after_keys)
        common_keys = sorted(before_keys & after_keys)

        changed_keys = []
        unchanged_keys = []
        for key in common_keys:
            b = before_map[key]
            a = after_map[key]
            if (
                b.name != a.name
                or b.description != a.description
                or b.checksum != a.checksum
            ):
                changed_keys.append(key)
            else:
                unchanged_keys.append(key)

        added = [after_map[k].name for k in added_keys]
        removed = [before_map[k].name for k in removed_keys]
        changed = [after_map[k].name for k in changed_keys]
        unchanged = [after_map[k].name for k in unchanged_keys]

        summary = {
            "total": len(after),
            "added": added,
            "removed": removed,
            "changed": changed,
            "unchanged": unchanged,
        }

        if getattr(args, "json", False):
            ctx.console.print(json.dumps(summary, ensure_ascii=False, indent=2))
            return summary

        result_table = Table(title="Skill Reload Summary", show_header=True)
        result_table.add_column(T('Category'), style="bold")
        result_table.add_column(T('Count'), justify="right")
        result_table.add_column(T('Skills'), style="dim")
        result_table.add_row("[bold cyan]+ Added[/bold cyan]", str(len(added)), ", ".join(added) if added else "-")
        result_table.add_row("[bold red]- Removed[/bold red]", str(len(removed)), ", ".join(removed) if removed else "-")
        result_table.add_row("[bold yellow]~ Changed[/bold yellow]", str(len(changed)), ", ".join(changed) if changed else "-")
        result_table.add_row("[dim]· Unchanged[/dim]", str(len(unchanged)), ", ".join(unchanged[:8]) + (" ..." if len(unchanged) > 8 else "") if unchanged else "-")
        result_table.add_row("[bold green]✓ Total[/bold green]", str(len(after)), "-")
        ctx.console.print(result_table)
        return summary

    def _validate_doc(self, registry, skill_file: Path, max_skill_bytes: int):
        errors: list[str] = []
        warnings: list[str] = []

        if not registry.is_path_allowed(skill_file):
            errors.append("Path escapes skills root")

        try:
            size = skill_file.stat().st_size
            if size > max_skill_bytes:
                warnings.append(f"File size {size} exceeds configured max {max_skill_bytes}")
        except Exception as e:
            errors.append(f"Cannot stat file: {e}")

        try:
            doc = registry.get_skill(skill_file.parent.name)
            if doc is None:
                errors.append(f"Skill not found: {skill_file.parent.name}")
            else:
                if not doc.meta.name.strip():
                    errors.append("Missing skill name")
                if not doc.meta.description.strip():
                    warnings.append("Missing skill description")
        except Exception as e:
            errors.append(f"Parse failed: {e}")

        return errors, warnings

    def cmd_validate(self, args: Namespace, ctx):
        registry = self._get_registry(ctx)
        if not registry:
            return None

        skills_conf = ctx.tm.settings.get('skills', {}) or {}
        max_skill_bytes = int(skills_conf.get('max_skill_bytes', 131072))

        skill_files = registry.list_skill_files()
        if args.skill:
            skill_name = args.skill.strip().lower()
            skill_files = [f for f in skill_files if f.parent.name.lower() == skill_name]
            if not skill_files:
                doc = registry.get_skill(args.skill)
                if doc:
                    skill_files = [doc.meta.path]

        result_table = Table(title="Skill Validation", show_header=True)
        result_table.add_column(T('Skill'), style="bold cyan")
        result_table.add_column(T('Status'), style="bold white")
        result_table.add_column(T('Issues'), style="dim")

        ok_count = 0
        warn_count = 0
        error_count = 0
        detail_rows = []

        # Duplicate name detection: parse all candidate docs first
        name_to_files = {}
        for skill_file in skill_files:
            try:
                doc = registry._parse_file(skill_file)
                name_to_files.setdefault(doc.meta.name.strip().lower(), []).append(skill_file)
            except Exception:
                # detailed parse error handled in per-file validation
                continue

        duplicate_name_files: dict[Path, list[Path]] = {}
        for _, files in name_to_files.items():
            if len(files) > 1:
                for f in files:
                    duplicate_name_files[f] = [x for x in files if x != f]

        for skill_file in skill_files:
            errors, warnings = self._validate_doc(registry, skill_file, max_skill_bytes)
            if skill_file in duplicate_name_files:
                duplicates = ", ".join(str(p.parent.name) for p in duplicate_name_files[skill_file])
                errors.append(f"Duplicate skill name found in: {duplicates}")
            skill_display = skill_file.parent.name
            if errors:
                error_count += 1
                issues = "; ".join(errors + warnings)
                result_table.add_row(skill_display, "[bold red]Error[/bold red]", issues)
                detail_rows.append({"skill": skill_display, "status": "error", "issues": issues})
            elif warnings:
                warn_count += 1
                issues = "; ".join(warnings)
                result_table.add_row(skill_display, "[bold yellow]Warning[/bold yellow]", issues)
                detail_rows.append({"skill": skill_display, "status": "warning", "issues": issues})
                ok_count += 1
            else:
                ok_count += 1
                result_table.add_row(skill_display, "[bold green]OK[/bold green]", "-")
                detail_rows.append({"skill": skill_display, "status": "ok", "issues": ""})

        if not skill_files:
            ctx.console.print("[bold yellow]No skill files found for validation[/bold yellow]")
            return {"ok": 0, "warnings": 0, "errors": 0}

        summary = {"ok": ok_count, "warnings": warn_count, "errors": error_count}
        if getattr(args, "json", False):
            ctx.console.print(json.dumps({"summary": summary, "results": detail_rows}, ensure_ascii=False, indent=2))
            return summary

        ctx.console.print(result_table)
        ctx.console.print(
            f"[bold]Summary:[/bold] OK={ok_count} Warning={warn_count} Error={error_count}"
        )
        return summary

    def cmd(self, args: Namespace, ctx):
        return self.cmd_list(args, ctx)
