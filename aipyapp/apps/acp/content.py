#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Convert ACP ContentBlock list to an aipy instruction string.

aipy's `MMContent` parser supports `@<path>` style references, so we materialize
non-text blocks (image, embedded resource, resource link) onto disk under the
session workdir and reference them via `@<absolute_path>`.
"""

from __future__ import annotations

import base64
import hashlib
import mimetypes
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse, unquote


_UPLOADS_DIR = ".acp_uploads"


def _ensure_uploads_dir(workdir: Path) -> Path:
    """Return (creating if needed) the upload dir ``<workdir>/.acp_uploads/``."""
    upload_dir = workdir / _UPLOADS_DIR
    upload_dir.mkdir(parents=True, exist_ok=True)
    return upload_dir


def _ext_for_mime(mime_type: str | None, fallback: str = ".bin") -> str:
    """Infer a file extension from a MIME type, falling back to ``fallback``."""
    if not mime_type:
        return fallback
    ext = mimetypes.guess_extension(mime_type) or fallback
    return ext


def _write_b64(data: str, workdir: Path, mime_type: str | None) -> Path:
    """Write base64-encoded binary content to disk and return its path.

    Uses the first 16 hex chars of the content hash as the filename for
    idempotent dedup (same content is only written once).
    """
    raw = base64.b64decode(data)
    digest = hashlib.sha1(raw).hexdigest()[:16]
    ext = _ext_for_mime(mime_type)
    upload_dir = _ensure_uploads_dir(workdir)
    target = upload_dir / f"{digest}{ext}"
    if not target.exists():
        target.write_bytes(raw)
    return target


def _write_text(
    text: str, workdir: Path, mime_type: str | None, hint_name: str | None = None
) -> Path:
    """Write an embedded text resource to the upload directory."""
    digest = hashlib.sha1(text.encode("utf-8", errors="replace")).hexdigest()[:16]
    ext = _ext_for_mime(mime_type, fallback=".txt")
    upload_dir = _ensure_uploads_dir(workdir)
    name = hint_name or f"{digest}{ext}"
    target = upload_dir / name
    if not target.exists():
        target.write_text(text, encoding="utf-8")
    return target


def _file_uri_to_path(uri: str) -> Path | None:
    """Convert a ``file://`` URI to a local :class:`Path`; return ``None`` otherwise."""
    parsed = urlparse(uri)
    if parsed.scheme != "file":
        return None
    return Path(unquote(parsed.path))


def prompt_blocks_to_instruction(blocks: Iterable, workdir: Path) -> str:
    """Convert an ACP ``ContentBlock`` list to a single aipy instruction string.

    aipy's ``MMContent`` parser supports ``@<path>`` local-file references, so:
      * text blocks are concatenated directly;
      * image / audio / binary resources are materialized via ``_write_b64``
        and referenced with ``@<abs_path>``;
      * ``resource_link`` values that are ``file://`` are converted to local
        paths; other URIs are kept verbatim;
      * embedded ``resource`` blocks (text or blob) are written to disk and
        referenced with ``@<path>``.
    """
    parts: list[str] = []
    for block in blocks:
        btype = getattr(block, "type", None)
        if btype == "text":
            text = getattr(block, "text", "") or ""
            if text:
                parts.append(text)
        elif btype == "image":
            data = getattr(block, "data", None)
            mime = getattr(block, "mime_type", None)
            if data:
                path = _write_b64(data, workdir, mime)
                parts.append(f"@{path}")
        elif btype == "audio":
            data = getattr(block, "data", None)
            mime = getattr(block, "mime_type", None)
            if data:
                path = _write_b64(data, workdir, mime)
                parts.append(f"@{path}")
        elif btype == "resource_link":
            uri = getattr(block, "uri", "") or ""
            local = _file_uri_to_path(uri) if uri else None
            if local is not None:
                parts.append(f"@{local}")
            elif uri:
                parts.append(uri)
        elif btype == "resource":
            resource = getattr(block, "resource", None)
            if resource is None:
                continue
            uri = getattr(resource, "uri", "") or ""
            mime = getattr(resource, "mime_type", None)
            text = getattr(resource, "text", None)
            blob = getattr(resource, "blob", None)
            local = _file_uri_to_path(uri) if uri else None
            hint_name = local.name if local else None
            if text is not None:
                path = _write_text(text, workdir, mime, hint_name=hint_name)
                parts.append(f"@{path}")
            elif blob is not None:
                path = _write_b64(blob, workdir, mime)
                parts.append(f"@{path}")
            elif local is not None:
                parts.append(f"@{local}")
        else:
            # Unknown block; skip silently to remain forward-compatible.
            continue

    return "\n\n".join(p for p in parts if p)
