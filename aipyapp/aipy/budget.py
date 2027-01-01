#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Request budget accounting: capacity snapshots and per-model calibration.

Kept separate from ``context.py`` so the estimation/calibration math can be
tested without constructing a full ``ContextManager``.
"""

from __future__ import annotations

from math import ceil
from typing import Any

from pydantic import BaseModel, Field

# Conservative fallback estimator, used when no provider-specific budget rule
# is available: ASCII text costs ~4 chars/token, non-ASCII text costs ~1
# char/token. Always rounds up so the estimate never under-counts.
ASCII_CHARS_PER_TOKEN = 4
SUMMARY_ASCII_CHARS_PER_TOKEN = 3
# A provider can report a much smaller input after a gateway has silently
# trimmed the request.  Never learn a correction lower than this: otherwise
# calibration would make the client mirror the gateway's truncation and stop
# triggering its own lossless compaction altogether.
MIN_CALIBRATION_FACTOR = 0.5


class RequestBudget(BaseModel):
    """A capacity snapshot for one prepared request."""

    model_key: str
    context_window: int
    estimated_input: int
    # The uncalibrated estimate build_request_budget() computed *before*
    # applying the model's correction_factor. Calibration must be learned
    # from this, not from `estimated_input` (which is already multiplied
    # by the previous factor) — otherwise the factor overwrites itself
    # with actual/(raw*prev_factor) each time instead of actual/raw,
    # oscillating between the true ratio and ~1 every other request. See
    # TokenCalibration.update() and ContextManager.record_actual_input_tokens().
    raw_input: int
    output_reserve: int
    safety_margin: int
    trigger_limit: int

    @property
    def estimated_tokens(self) -> int:
        return self.estimated_input + self.output_reserve

    @property
    def reaches_compaction_threshold(self) -> bool:
        return self.estimated_tokens >= self.trigger_limit

    @property
    def required(self) -> int:
        return self.estimated_tokens + self.safety_margin

    @property
    def fits(self) -> bool:
        return self.required <= self.context_window

    @property
    def should_compact(self) -> bool:
        return self.required >= self.trigger_limit


class TokenCalibration(BaseModel):
    """Runtime-only correction factor between estimated and actual input tokens.

    Not persisted: a resumed task re-estimates from scratch rather than
    trusting stale token counts from a previous run.

    Tracks only the *most recent* sample (like fx's per-model request-token
    calibration): the correction factor can move down as well as up. A
    one-directional "only ever rises" factor never recovers once a single
    outlier (e.g. a request with unusually verbose tool output) inflates it,
    permanently over-triggering compaction for the rest of the session.
    """

    model_key: str = ""
    last_estimated_input: int = 0
    last_actual_input: int = 0
    correction_factor: float = Field(default=1.0, gt=0.0)

    def update(
        self, estimated_input: int, actual_input: int, *, trusted: bool = False
    ) -> None:
        """Replace the correction factor with this sample's ratio.

        Ignores non-positive inputs (nothing to learn from). Otherwise the
        new ratio always wins, even when it is lower than the previous
        factor: the previous factor was itself only ever one sample's
        evidence, not an accumulated floor.
        When trusted is True (e.g. gateway compression is disabled or this is
        an uncompressed summary request), MIN_CALIBRATION_FACTOR is not enforced.
        """
        if estimated_input <= 0 or actual_input <= 0:
            return
        self.last_estimated_input = estimated_input
        self.last_actual_input = actual_input
        ratio = actual_input / estimated_input
        self.correction_factor = ratio if trusted else max(ratio, MIN_CALIBRATION_FACTOR)


def estimate_text_tokens(text: str) -> int:
    """Conservative char-based fallback estimator.

    ASCII text costs ~4 chars/token (ceiling); every non-ASCII character
    costs a full token, since CJK and other multi-byte scripts pack far more
    information per character than the ASCII average.
    """
    if not text:
        return 0
    ascii_chars = 0
    other_chars = 0
    for ch in text:
        if ord(ch) < 128:
            ascii_chars += 1
        else:
            other_chars += 1
    return ceil(ascii_chars / ASCII_CHARS_PER_TOKEN) + other_chars


def estimate_text_tokens_conservative(text: str) -> int:
    """More conservative char-based fallback estimator for summary requests.

    ASCII text costs ~3 chars/token (ceiling); every non-ASCII character
    costs a full token.
    """
    if not text:
        return 0
    ascii_chars = 0
    other_chars = 0
    for ch in text:
        if ord(ch) < 128:
            ascii_chars += 1
        else:
            other_chars += 1
    return ceil(ascii_chars / SUMMARY_ASCII_CHARS_PER_TOKEN) + other_chars


def redact_images_for_estimate(value: Any) -> Any:
    """Recursively convert ``value`` to a plain, JSON-safe structure for
    token estimation, replacing any embedded image payload with a fixed
    placeholder.

    Two independent problems this fixes at once: (1) a multimodal
    UserMessage's ``content`` is a list of pydantic ``TextItem``/
    ``ImageItem`` models (see ``Message.to_llm_dict()``, which returns
    ``self.content`` completely unconverted) — ``json.dumps()`` cannot
    serialize those and raises ``TypeError`` outright, and code that reads
    them with ``dict``-style ``.get()`` (as raw ``to_llm_dict()`` records
    sometimes are, e.g. by summary_chunks._transcript()) raises
    ``AttributeError``; (2) even once made JSON-safe, an image payload's
    base64 character count has no reliable relationship to its actual
    token cost and badly inflates a char-based estimate — a single
    embedded image can look like tens of thousands of tokens of "text".

    Only ever used for *estimating* a request's size; the real request is
    still built and sent from the original, unredacted structures.
    """
    if isinstance(value, BaseModel):
        value = value.model_dump()
    if isinstance(value, dict):
        if value.get("type") == "image_url":
            return {"type": "image_url"}
        return {key: redact_images_for_estimate(item) for key, item in value.items()}
    if isinstance(value, list):
        return [redact_images_for_estimate(item) for item in value]
    return value
