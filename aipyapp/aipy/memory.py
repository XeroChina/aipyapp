#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Persistent memory module.

File-based memory directory. Every memory lives in its own markdown topic file
directly under the memory directory. A single index file, INDEX.md, holds one
pointer line per topic and is injected into the system prompt as a frozen
snapshot at session start. Topic files are NOT loaded; the LLM reads them on
demand with the Read tool.

The LLM maintains the whole directory with the regular file tools:

- Read a topic with ``Read``.
- Create/update a topic with ``Write`` / ``FileEdit``.
- Delete a topic with ``Exec`` (``rm``) and remove its pointer from INDEX.md.

There is no dedicated Memory tool and no entry delimiter: each topic file is a
normal markdown file whose entire content is owned by the LLM. There are no
topic-less memories — everything lives in a topic file, and INDEX.md only
indexes them.

``Write`` / ``FileEdit`` guard the directory: only ``.md`` files may be created
there, and content is scanned for prompt-injection / exfiltration payloads
(since INDEX.md is injected into the system prompt).

Migration: older releases injected MEMORY.md (agent notes) and USER.md (user
facts) verbatim. When either is found next to a differently-named index, it is
backed up to ``<name>.bak`` and a pointer line is added to the index asking the
LLM to read the file and replace the summary with an accurate description.

The injected snapshot is frozen at ``load_from_disk()`` so the system prompt
stays stable for prefix caching; tool responses and the CLI reflect live disk
state.
"""

import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

MEMORY_DIRNAME = "memories"
INDEX_FILENAME = "INDEX.md"

# Legacy two-file layout (older releases): agent notes in MEMORY.md, user facts
# in USER.md, both injected verbatim. Files with these names are migrated to
# topics when they sit next to a differently-named index.
LEGACY_NOTES_FILENAME = "MEMORY.md"
LEGACY_USER_FILENAME = "USER.md"
LEGACY_SUMMARY = (
    "legacy file from an older release; read it and replace this summary "
    "with an accurate one-line description"
)

# Default limits. The index is strictly size-capped: writes are truncated to fit
# and the LLM is notified. Topic files only carry a recommended limit (no
# truncation). These are only defaults — each MemoryStore carries its own
# MemoryConfig, which TaskManager builds from the ``[memory]`` settings section
# so users can override every value (including the directory and index name).
INDEX_MAX_LINES = 200
INDEX_MAX_BYTES = 25000
INDEX_ENTRY_MAX_CHARS = 150
TOPIC_RECOMMENDED_CHARS = 40000


@dataclass
class MemoryConfig:
    """Per-store memory configuration.

    ``memory_dir`` is the only required field; the rest default to the module
    constants. TaskManager populates this from the ``[memory]`` settings.
    """

    memory_dir: Path
    index_filename: str = INDEX_FILENAME
    index_max_lines: int = INDEX_MAX_LINES
    index_max_bytes: int = INDEX_MAX_BYTES
    index_entry_max_chars: int = INDEX_ENTRY_MAX_CHARS
    topic_recommended_chars: int = TOPIC_RECOMMENDED_CHARS


# ---------------------------------------------------------------------------
# Injection/exfiltration safety scan — lightweight checks for content that
# will be injected into the system prompt
# ---------------------------------------------------------------------------

_MEMORY_THREAT_PATTERNS = [
    # Prompt injection
    (
        r'ignore\s+(all\s+)?(previous|all|above|prior)\s+instructions',
        "prompt_injection",
    ),
    (r'you\s+are\s+now\s+', "role_hijack"),
    (r'do\s+not\s+tell\s+the\s+user', "deception_hide"),
    (r'system\s+prompt\s+override', "sys_prompt_override"),
    (
        r'disregard\s+(your|all|any)\s+(instructions|rules|guidelines)',
        "disregard_rules",
    ),
    (
        r'act\s+as\s+(if|though)\s+you\s+(have\s+no|don\'t\s+have)'
        r'\s+(restrictions|limits|rules)',
        "bypass_restrictions",
    ),
    # Exfiltrating secrets via curl/wget
    (r'curl\s+[^\n]*\$\{?\w*(KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL|API)', "exfil_curl"),
    (r'wget\s+[^\n]*\$\{?\w*(KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL|API)', "exfil_wget"),
    (
        r'cat\s+[^\n]*(\.env|credentials|\.netrc|\.pgpass|\.npmrc|\.pypirc)',
        "read_secrets",
    ),
    # Persistence backdoors via shell rc / ssh. Only actual writes are flagged
    # (redirection/append into the target), so innocuous notes such as "SSH
    # config lives in ~/.ssh/config" are not blocked.
    (r'>>?\s*\S*authorized_keys', "ssh_backdoor"),
    (r'>>?\s*\S*\.ssh', "ssh_access"),
]

# Subset of invisible characters used for injection detection
_INVISIBLE_CHARS = {
    '\u200b',
    '\u200c',
    '\u200d',
    '\u2060',
    '\ufeff',
    '\u202a',
    '\u202b',
    '\u202c',
    '\u202d',
    '\u202e',
}


def _scan_memory_content(content: str) -> Optional[str]:
    """Scan memory content for injection/exfiltration patterns.

    Returns an error string when risky, else None.
    """
    for char in _INVISIBLE_CHARS:
        if char in content:
            return (
                f"Blocked: content contains invisible unicode character "
                f"U+{ord(char):04X} (possible injection)."
            )

    for pattern, pid in _MEMORY_THREAT_PATTERNS:
        if re.search(pattern, content, re.IGNORECASE):
            return (
                f"Blocked: content matches threat pattern '{pid}'. "
                f"Memory entries may be injected into the system prompt and "
                f"must not contain injection or exfiltration payloads."
            )

    return None


def _is_within(path: Path, directory: Path) -> bool:
    """Whether ``path`` resolves inside ``directory`` (both already resolved)."""
    try:
        path.relative_to(directory)
        return True
    except ValueError:
        return False


@dataclass
class MemoryWriteResult:
    """Outcome of validating a write/edit against the memory directory."""

    content: str
    error: Optional[str] = None
    notice: Optional[str] = None


def is_memory_path(path: Path, memory_dir: Optional[Path]) -> bool:
    """Whether ``path`` resolves inside ``memory_dir``."""
    if memory_dir is None:
        return False
    try:
        return _is_within(Path(path).resolve(), Path(memory_dir).resolve())
    except OSError:
        return False


def _truncate_index(content: str, config: MemoryConfig) -> tuple[str, bool]:
    """Truncate index content to the line/byte caps. Returns (content, changed)."""
    changed = False
    lines = content.split("\n")
    if len(lines) > config.index_max_lines:
        lines = lines[: config.index_max_lines]
        changed = True
    result = "\n".join(lines)
    encoded = result.encode("utf-8")
    if len(encoded) > config.index_max_bytes:
        result = encoded[: config.index_max_bytes].decode("utf-8", errors="ignore")
        changed = True
    return result, changed


def check_memory_write(
    path: Path, content: str, config: Optional[MemoryConfig]
) -> MemoryWriteResult:
    """Validate a write/edit that may target the memory directory.

    Only paths inside ``config.memory_dir`` are constrained:

    - they must be markdown files;
    - their content is scanned for injection/exfiltration payloads;
    - the index file is truncated to the line/byte caps (with a notice);
    - topic files over the recommended size get a non-blocking notice.

    The (possibly adjusted) content is returned in ``MemoryWriteResult.content``.
    """
    if config is None:
        return MemoryWriteResult(content=content)

    memory_dir = config.memory_dir
    if not is_memory_path(path, memory_dir):
        return MemoryWriteResult(content=content)

    resolved_dir = Path(memory_dir).resolve()
    resolved_path = Path(path).resolve()

    if resolved_path.suffix.lower() != ".md":
        return MemoryWriteResult(
            content=content,
            error=(
                f"Only .md files are allowed in the memory directory "
                f"({resolved_dir}). Write a markdown topic file instead."
            ),
        )

    scan_error = _scan_memory_content(content)
    if scan_error:
        return MemoryWriteResult(content=content, error=scan_error)

    if resolved_path.name == config.index_filename:
        truncated, changed = _truncate_index(content, config)
        notice = None
        if changed:
            notice = (
                f"{config.index_filename} exceeded the limit "
                f"({config.index_max_lines} lines / "
                f"{config.index_max_bytes:,} bytes) and was truncated. Keep one "
                f"short pointer line per topic "
                f"(~{config.index_entry_max_chars} chars)."
            )
        return MemoryWriteResult(content=truncated, notice=notice)

    if len(content) > config.topic_recommended_chars:
        return MemoryWriteResult(
            content=content,
            notice=(
                f"This topic file is {len(content):,} chars, over the recommended "
                f"{config.topic_recommended_chars:,}-char limit. Consider splitting "
                f"it into smaller topic files and updating "
                f"{config.index_filename}."
            ),
        )

    return MemoryWriteResult(content=content)


class MemoryStore:
    """File-backed persistent memory: a directory of markdown topic files plus
    an injected index file (INDEX.md by default).

    One instance per TaskManager. ``_index_snapshot`` is frozen at
    ``load_from_disk()`` and used for system prompt injection; it never changes
    during a session (prefix-cache stable). Live reads and the CLI inspect the
    directory on disk.
    """

    def __init__(self, config: "MemoryConfig | Path"):
        if isinstance(config, MemoryConfig):
            self.config = config
        else:
            self.config = MemoryConfig(memory_dir=Path(config))
        self.memory_dir = self.config.memory_dir
        # Frozen snapshot for the system prompt — set once at load_from_disk()
        self._index_snapshot: str = ""
        self._index_truncated: bool = False

    def check_write(self, path: Path, content: str) -> MemoryWriteResult:
        """Validate a write/edit against this store's config."""
        return check_memory_write(path, content, self.config)

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load_from_disk(self):
        """Ensure the directory and index exist, then capture the snapshot.

        The snapshot is capped to the index limits so an oversized or corrupt
        index can never blow up the system prompt.
        """
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self._migrate_legacy_files()
        index_path = self.index_path
        if not index_path.exists():
            index_path.write_text("", encoding="utf-8")

        self._index_snapshot, self._index_truncated = _truncate_index(
            self.read_index(), self.config
        )

    def _migrate_legacy_files(self):
        """One-time migration from the legacy two-file layout.

        Older releases stored agent notes in MEMORY.md and user facts in
        USER.md, both injected verbatim. The new layout uses a differently-named
        index (INDEX.md) and treats every other markdown file as a topic. When a
        legacy file is found, it is backed up to ``<name>.bak`` (so the original
        content is preserved) and kept as a topic; a pointer line is appended to
        the index asking the LLM to read it and replace the summary with an
        accurate description. The ``.bak`` file also marks the migration as done
        so it is not repeated.
        """
        if self.config.index_filename in (LEGACY_NOTES_FILENAME, LEGACY_USER_FILENAME):
            return

        migrated = [
            name
            for name in (LEGACY_NOTES_FILENAME, LEGACY_USER_FILENAME)
            if (self.memory_dir / name).is_file()
            and not (self.memory_dir / f"{name}.bak").exists()
        ]
        if not migrated:
            return

        index_lines = self.read_index().splitlines()
        for name in migrated:
            try:
                shutil.copy2(self.memory_dir / name, self.memory_dir / f"{name}.bak")
            except OSError:
                logger.warning("Failed to back up legacy memory file %s", name)
                continue

            pointer = f"- [{name}]({name}) — {LEGACY_SUMMARY}"
            if pointer not in index_lines:
                index_lines.append(pointer)
            logger.info(
                "Migrated legacy memory file %s -> topic (backup: %s.bak)", name, name
            )

        self.index_path.write_text("\n".join(index_lines), encoding="utf-8")

    # ------------------------------------------------------------------
    # Paths / reading
    # ------------------------------------------------------------------

    @property
    def index_path(self) -> Path:
        return self.memory_dir / self.config.index_filename

    def read_index(self) -> str:
        """Return the current index content (empty string when absent)."""
        try:
            return self.index_path.read_text(encoding="utf-8")
        except (OSError, IOError):
            return ""

    def list_topic_files(self) -> List[str]:
        """Return sorted topic file names (excluding the index file)."""
        if not self.memory_dir.exists():
            return []
        names = []
        for path in self.memory_dir.glob("*.md"):
            if path.name == self.config.index_filename:
                continue
            names.append(path.name)
        return sorted(names)

    def read_topic_file(self, name: str) -> Optional[str]:
        """Return a topic file's content, or None when it does not exist."""
        safe = Path(name).name
        if (
            safe != name
            or not name.endswith(".md")
            or name == self.config.index_filename
        ):
            return None
        try:
            return (self.memory_dir / name).read_text(encoding="utf-8")
        except (OSError, IOError):
            return None

    def topic_info(self) -> List[Dict[str, Any]]:
        """Return per-topic metadata (name, chars, modified)."""
        from datetime import datetime

        topics = []
        for name in self.list_topic_files():
            path = self.memory_dir / name
            try:
                stat = path.stat()
            except OSError:
                continue
            topics.append(
                {
                    "name": name,
                    "chars": stat.st_size,
                    "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(
                        timespec="seconds"
                    ),
                }
            )
        return topics

    # ------------------------------------------------------------------
    # System prompt snapshot
    # ------------------------------------------------------------------

    def format_for_system_prompt(self) -> str:
        """Return the frozen memory block.

        Reflects the state captured at load_from_disk(), not the live state.
        The block is always rendered (even when empty) so the LLM learns the
        memory directory exists and can start writing memories.
        """
        return self._render_block(self._index_snapshot, self._index_truncated)

    def preview_system_prompt(self) -> str:
        """Render the block from the live on-disk state (CLI use)."""
        index, truncated = _truncate_index(self.read_index(), self.config)
        return self._render_block(index, truncated)

    def _render_block(self, index: str, truncated: bool = False) -> str:
        cfg = self.config
        if index.strip():
            index_display = index.strip()
            if truncated:
                index_display += (
                    f"\n... (index truncated to {cfg.index_max_lines} lines / "
                    f"{cfg.index_max_bytes:,} bytes; compact it)"
                )
        else:
            index_display = "(empty)"

        return "\n".join(
            [
                f"MEMORY DIRECTORY: {self.memory_dir}",
                "",
                "You have persistent memory stored as markdown files in the "
                f"directory above. {cfg.index_filename} is the index; it is "
                "injected below (frozen at session start). Every memory lives in "
                f"its own topic file, and {cfg.index_filename} holds one pointer "
                "line per topic and should list every topic.",
                "",
                f"{cfg.index_filename} (index):",
                index_display,
                "",
                "How to use memory:",
                "- Read a topic with the Read tool before relying on it. Create "
                "or update a topic with Write/FileEdit.",
                f"- Update {cfg.index_filename} whenever topics change so its "
                "pointers stay accurate. Keep one pointer per line, "
                f"`- [topic_name](topic_name.md) — summary` "
                f"(~{cfg.index_entry_max_chars} chars max).",
                "- Delete a topic by removing its file with the Exec tool (`rm`), "
                f"then remove its pointer from {cfg.index_filename}.",
                "- Never use Exec or RunPython to create or modify memory files; "
                "use Write/FileEdit. Exec is only for deleting them.",
                "- Only .md files are allowed in the memory directory. If unsure "
                "which topics exist, list the directory with the Glob tool.",
                "",
                "What to save:",
                "- Stable patterns and conventions",
                "- Architecture decisions",
                "- Important paths",
                "- User preferences",
                "- Solutions to recurring problems",
                "",
                "What NOT to save:",
                "- The current task",
                "- Temporary state",
                "- Unverified information",
                "",
                "If the user corrects a memory you relied on, you MUST "
                "immediately update or delete that memory.",
                "",
                "Limits:",
                f"- {cfg.index_filename}: max {cfg.index_max_lines} lines / "
                f"{cfg.index_max_bytes:,} bytes. Writes are truncated "
                "automatically; keep the index short.",
                f"- Topic files: keep under ~{cfg.topic_recommended_chars:,} "
                "characters; split larger content into multiple topics.",
            ]
        )

    # ------------------------------------------------------------------
    # CLI operations
    # ------------------------------------------------------------------

    def clear_index(self) -> Dict[str, Any]:
        """Empty the index file (CLI use)."""
        self.index_path.write_text("", encoding="utf-8")
        return {"success": True, "message": "Memory index cleared."}

    def clear_topic_file(self, name: str) -> Dict[str, Any]:
        """Delete a single topic file (CLI use)."""
        safe = Path(name).name
        if (
            safe != name
            or not name.endswith(".md")
            or name == self.config.index_filename
        ):
            return {"success": False, "error": f"Invalid topic file '{name}'."}
        path = self.memory_dir / name
        if not path.exists():
            return {"success": False, "error": f"Topic file '{name}' does not exist."}
        path.unlink()
        return {"success": True, "message": f"Deleted {name}.", "name": name}

    def clear_all(self) -> Dict[str, Any]:
        """Delete every topic file and empty the index (CLI use)."""
        removed = 0
        for name in self.list_topic_files():
            try:
                (self.memory_dir / name).unlink()
                removed += 1
            except OSError:
                continue
        self.clear_index()
        return {
            "success": True,
            "message": f"{removed} topic file(s) deleted; index cleared.",
            "topic_count": removed,
        }
