#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""ReadResult tool — page through a large tool result stored by result_store."""

from __future__ import annotations

from pydantic import BaseModel, Field

from ..budget import estimate_text_tokens
from ..result_store import DEFAULT_PAGE_TOKEN_BUDGET
from ..types import Error
from .base import Tool, ToolName, ToolResult, register_tool


class ReadResultArgs(BaseModel):
    """Read a page of a large tool result that was replaced with a preview.

    Notes:
    - Use the `result_id` printed in the truncated tool result's preview note.
    - Call again with `offset=next_offset` from the previous response to continue
      reading until `eof` is true.
    """

    result_id: str = Field(
        title="Result ID",
        description="The result_id printed in the truncated result's preview note",
        min_length=1,
        strip_whitespace=True,
    )
    offset: int = Field(
        default=0, ge=0, title="Offset", description="0-based starting character offset"
    )
    limit: int = Field(
        default=16000,
        ge=1,
        le=32000,
        title="Limit",
        description="Maximum number of characters to return (max 32000)",
    )


class ReadResultResult(ToolResult):
    """ReadResult tool result"""

    result_id: str | None = Field(default=None, title="Result ID")
    content: str | None = Field(default=None, title="Page content")
    next_offset: int | None = Field(default=None, title="Offset to resume from")
    total_chars: int | None = Field(default=None, title="Total characters in the stored result")
    eof: bool | None = Field(default=None, title="Whether this page reached the end")


def _wrapper_overhead_tokens(result_id: str) -> int:
    """Estimated token cost of serializing a ReadResultResult with empty
    content, i.e. everything the JSON wrapper adds on top of `content`
    itself: field names, punctuation, and the other four fields' values.

    next_offset/total_chars use generously large placeholders (the real
    values aren't known until read_page() runs) so their digit count is
    never underestimated. This is only a coarse first pass to avoid running
    the precise (but O(log n) serialize-and-measure) fit below over a
    needlessly huge raw slice; it does not need to be exact, since
    _fit_serialized_budget() verifies and corrects the real answer,
    including the part this estimate cannot see at all: JSON-escaping
    expansion of the content itself (quotes, backslashes, newlines, ...),
    which can make the serialized page meaningfully bigger than
    estimate_text_tokens(raw content) alone would suggest.
    """
    sample = ReadResultResult(
        result_id=result_id,
        content="",
        next_offset=9_999_999_999,
        total_chars=9_999_999_999,
        eof=False,
    )
    return estimate_text_tokens(sample.to_json())


def _fit_serialized_budget(
    result_id: str,
    content: str,
    offset: int,
    total_chars: int,
    token_budget: int,
) -> ReadResultResult | None:
    """Return the largest prefix of ``content`` whose FULLY serialized
    ReadResultResult (the real ``to_json()`` output, escaping and all) fits
    ``token_budget`` — binary search over content length, each step
    measuring the actual serialized string rather than trusting an estimate
    of the raw content alone.

    Returns None when ``token_budget`` cannot fit even one character of new
    content while content remains unread (``offset < total_chars``): no
    prefix length can make that fit, and returning a same-offset, empty
    "success" page in that case would look like a valid page to continue
    from, when calling again with offset=next_offset would just return the
    same empty page forever — a budget too small to make any progress must
    be reported as an error, not disguised as a page. This is not only the
    "even an empty wrapper overshoots" case: the wrapper alone can fit while
    every single-character (or longer) content addition still doesn't, once
    JSON-escaping expansion is counted — the binary search converging to
    lo=0 covers that case too, so the decisive check is made once after it,
    not only as an upfront fast path.
    """

    def _build(candidate_content: str) -> ReadResultResult:
        next_offset = offset + len(candidate_content)
        return ReadResultResult(
            result_id=result_id,
            content=candidate_content,
            next_offset=next_offset,
            total_chars=total_chars,
            eof=next_offset >= total_chars,
        )

    if token_budget <= 0:
        return _build(content)

    full = _build(content)
    if estimate_text_tokens(full.to_json()) <= token_budget:
        return full

    empty = _build("")
    if offset < total_chars and estimate_text_tokens(empty.to_json()) > token_budget:
        # Fast path: not even the wrapper fits, so the search below cannot
        # possibly succeed either — skip straight to reporting it.
        return None

    lo, hi = 0, len(content)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        candidate = _build(content[:mid])
        if estimate_text_tokens(candidate.to_json()) <= token_budget:
            lo = mid
        else:
            hi = mid - 1

    if lo == 0 and offset < total_chars:
        # The wrapper fit (the fast path above didn't trigger), but no
        # content length from 1 character up ever did: still no progress
        # possible at this budget, just discovered the slower way.
        return None
    return _build(content[:lo])


@register_tool
class ReadResultTool(Tool):
    """ReadResult tool"""

    name = ToolName.READRESULT
    args_schema = ReadResultArgs
    result_schema = ReadResultResult

    def execute(self, task, args) -> ReadResultResult:
        if not isinstance(args, ReadResultArgs):
            return ReadResultResult(error=Error.new("Invalid arguments for ReadResult tool"))

        # Crop the page to the smaller of the tool's own default page budget
        # and the task's configured tool_result_max_tokens, so the *fully
        # serialized* result already fits the response budget the caller
        # will bound it to anyway — get_system_feedback never re-truncates
        # ReadResult's own output (see its ToolName.READRESULT exclusion),
        # since a second, generic truncation pass would corrupt next_offset
        # (it would cut content the caller already saw as available and
        # counted into next_offset, silently skipping it on the next page).
        configured_max = getattr(
            getattr(getattr(task, "context_manager", None), "config", None),
            "tool_result_max_tokens",
            None,
        )
        token_budget = (
            min(DEFAULT_PAGE_TOKEN_BUDGET, configured_max)
            if configured_max and configured_max > 0
            else DEFAULT_PAGE_TOKEN_BUDGET
        )
        # Coarse first pass: subtract the wrapper's estimated overhead from
        # the budget so read_page() doesn't hand back a needlessly huge raw
        # slice for the precise pass below to binary-search over.
        content_budget = max(1, token_budget - _wrapper_overhead_tokens(args.result_id))

        page = task.result_store.read_page(
            args.result_id, args.offset, args.limit, token_budget=content_budget
        )
        if page is None:
            return ReadResultResult(
                result_id=args.result_id,
                error=Error.new("Unknown or unavailable result_id", result_id=args.result_id),
            )

        # Precise pass: verify (and, if needed, shrink) against the actual
        # serialized JSON, which the coarse pass above cannot see — content
        # full of quotes/backslashes/newlines expands when escaped, and the
        # coarse pass only budgets for the wrapper, not that expansion.
        fitted = _fit_serialized_budget(
            page.result_id, page.content, args.offset, page.total_chars, token_budget
        )
        if fitted is None:
            return ReadResultResult(
                result_id=page.result_id,
                error=Error.new(
                    "Configured token budget is too small to return any content "
                    "from this offset; increase tool_result_max_tokens or the "
                    "ReadResult limit",
                    result_id=page.result_id,
                    offset=args.offset,
                    token_budget=token_budget,
                ),
            )
        return fitted
