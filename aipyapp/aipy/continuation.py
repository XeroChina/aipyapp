#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Text-continuation stitching for output-truncated responses.

Scope: only the plain-text case. A response that was truncated while
emitting native tool_calls (or a text/tool-call mix) is not handled here —
per the continuation rules, a truncated tool call is never patched together
from fragments; the whole round is regenerated instead (the existing
discard-and-retry path in step.py already does this).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum

# Overlaps shorter than this are not stripped: short exact matches (a
# shared word, a common phrase) are too likely to be coincidental rather
# than genuine repetition across the truncation boundary.
MIN_OVERLAP_CHARS = 32

CONTINUATION_PROMPT = (
    "Your previous response was cut off before it finished (it reached the "
    "output length limit). Continue writing exactly where you left off. "
    "Do not repeat any text you already wrote, do not summarize what came "
    "before, and do not restart the response."
)


class ContinuationOutcome(str, Enum):
    PROGRESS = "progress"
    # The new fragment was empty, or identical to the previous fragment
    # after overlap stripping: the model made no forward progress.
    NO_PROGRESS = "no_progress"
    EXHAUSTED = "exhausted"


@dataclass
class ContinuationState:
    accumulated_text: str = ""
    requests_used: int = 0
    last_fragment_hash: str | None = None


def strip_overlap(previous_text: str, new_fragment: str) -> str:
    """Remove the longest exact overlap between the tail of ``previous_text``
    and the head of ``new_fragment``, ignoring overlaps under
    ``MIN_OVERLAP_CHARS``. Returns ``new_fragment`` with any detected overlap
    trimmed from its start.
    """
    if not previous_text or not new_fragment:
        return new_fragment
    max_check = min(len(previous_text), len(new_fragment))
    separator = "\0"
    combined = new_fragment[:max_check] + separator + previous_text[-max_check:]
    prefix = [0] * len(combined)
    for index in range(1, len(combined)):
        matched = prefix[index - 1]
        while matched and combined[index] != combined[matched]:
            matched = prefix[matched - 1]
        if combined[index] == combined[matched]:
            matched += 1
        prefix[index] = matched
    overlap_len = prefix[-1]
    if overlap_len >= MIN_OVERLAP_CHARS:
        return new_fragment[overlap_len:]
    return new_fragment


def advance_continuation(
    state: ContinuationState,
    new_fragment: str,
    *,
    max_requests: int,
) -> tuple[ContinuationState, ContinuationOutcome]:
    """Fold ``new_fragment`` (the latest continuation reply) into ``state``.

    Returns the (possibly unchanged) state and an outcome: PROGRESS means the
    caller should keep the returned state; NO_PROGRESS/EXHAUSTED mean the
    caller should give up and fall back to discard-and-retry, and the
    returned state is the input state, unchanged.
    """
    if state.requests_used >= max_requests:
        return state, ContinuationOutcome.EXHAUSTED

    trimmed = strip_overlap(state.accumulated_text, new_fragment)
    if not trimmed:
        return state, ContinuationOutcome.NO_PROGRESS

    fragment_hash = hashlib.sha256(trimmed.encode("utf-8")).hexdigest()
    if fragment_hash == state.last_fragment_hash:
        return state, ContinuationOutcome.NO_PROGRESS

    new_state = ContinuationState(
        accumulated_text=state.accumulated_text + trimmed,
        requests_used=state.requests_used + 1,
        last_fragment_hash=fragment_hash,
    )
    return new_state, ContinuationOutcome.PROGRESS
