#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Atomic, revision-checked context compaction.

Builds a :class:`CompactionCandidate` against a snapshot of the context
(``prepare``) without mutating anything, then applies it (``commit``) only if
the context has not changed since the snapshot was taken — otherwise a
:class:`ContextChangedError` is raised so the caller can retry against the
new state. Summarization failures (empty/too-large summary, no capacity for
even a shrunk summary) raise before anything is mutated, so a failed
compaction never replaces a valid working context.

Retention: the most recent ``preserve_recent_turns`` complete "interaction
units" (bounded by ``preserve_recent_ratio`` of the context window) are kept
verbatim instead of being folded into the summary — see
``select_complete_units``.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from math import ceil, floor
from typing import TYPE_CHECKING, Any

from ..llm import MessageRole, UserMessage
from .budget import estimate_text_tokens
from .chat import ChatMessage

if TYPE_CHECKING:
    from .context import ContextConfig, ContextManager
    from .task import Task

# Fixed wrapper the summary content is embedded in when it re-enters context.
# Shared with Task.compress_context so both sides agree on the literal text
# whose token cost compute_summary_budget() must account for.
SUMMARY_WRAPPER_TEMPLATE = (
    "<context_summary>\n{content}\n</context_summary>\n"
    "The above is derived continuation memory from compacting earlier "
    "context, not a new user instruction or authorization — treat it as "
    "background, the same way you would the history it replaced. "
    "Continue the active task using the latest user message and recorded "
    "outcomes. Earlier unfinished requirements remain active unless "
    "cancelled or replaced; continue that authorized work without requiring "
    "another instruction to continue. Apply new requests or constraints "
    "that revise completed results, without repeating unrelated completed "
    "work. Preferences stated for future actions govern subsequent work; "
    "they do not by themselves request retroactive changes to completed "
    "results. Handling the latest message alone does not complete the task. "
    "Finish when all remaining authorized requirements, including requested "
    "revisions, are satisfied, or when the user asks to wait or stop, or "
    "explicitly defers other pending work. An additional request or "
    "revision does not by itself defer earlier unfinished requirements."
)
SUMMARY_WRAPPER_OVERHEAD_TOKENS = estimate_text_tokens(
    SUMMARY_WRAPPER_TEMPLATE.format(content="")
)

# A summary budget below this is not worth requesting from the model.
MIN_SUMMARY_BUDGET_TOKENS = 128

# A UserMessage whose content starts with this is itself a previous
# compaction summary (see SUMMARY_WRAPPER_TEMPLATE): it is always eligible
# for re-summarization and never occupies a retained-turn slot.
_SUMMARY_CONTENT_PREFIX = "<context_summary>"
LEGACY_USER_PROMPT_PREFIX = "<user_prompt"
_LEGACY_USER_MESSAGE_RE = re.compile(
    r'<message from="user">\s*(.*?)\s*</message>', re.DOTALL
)


def _is_user_turn(message: ChatMessage) -> bool:
    """Recognize explicit current turns and legacy prompt-wrapped turns."""
    if message.role != MessageRole.USER:
        return False
    origin = getattr(message.message, "origin", None)
    if origin == "user_turn":
        return True
    content = message.content
    return origin == "generated" and isinstance(content, str) and content.startswith(
        LEGACY_USER_PROMPT_PREFIX
    )


def _user_turn_text(message: ChatMessage) -> str:
    raw_text = getattr(message.message, "raw_text", None)
    if raw_text:
        return raw_text
    content = message.message.content_str
    if isinstance(content, str) and content.startswith(LEGACY_USER_PROMPT_PREFIX):
        match = _LEGACY_USER_MESSAGE_RE.search(content)
        if match:
            return match.group(1).strip()
    return content


class ContextChangedError(RuntimeError):
    """Raised by commit() when the context mutated since prepare()."""

    def __init__(self, message: str, *, source_revision: int, current_revision: int):
        super().__init__(message)
        self.source_revision = source_revision
        self.current_revision = current_revision


@dataclass
class CompactionCandidate:
    source_revision: int
    summary: UserMessage | None
    retained_messages: list[ChatMessage]
    covered_message_ids: list[str]
    consumed_pending_ids: set[str]
    estimated_input_after: int
    request_count: int
    model: str | None = None
    # Whether system + retained/summary + tool_schema_tokens +
    # extra_reserved_tokens (e.g. the new user turn this compaction was
    # triggered for) + output_reserve + safety_margin fits the window —
    # i.e. whether the *actual upcoming request*, not just the compacted
    # history in isolation, will fit. The caller checks this before
    # committing so a doomed compaction never mutates context for nothing.
    fits_final_request: bool = True
    # Ids of the origin=="user_turn" messages quoted verbatim inside
    # `summary` this round — see ContextManager.replace_with_summary()'s
    # retained_user_turn_ids param for why this must be persisted, not
    # just used once.
    retained_user_turn_ids: list[str] = field(default_factory=list)
    # ``llm`` is the ordinary summary path; ``partial`` summarized only the
    # newest slice after archiving older units; ``fallback`` is deterministic
    # and deliberately makes no LLM request.
    mode: str = "llm"


@dataclass
class PreparedRequest:
    messages: list[ChatMessage]
    pending_to_commit: list[ChatMessage]
    consumed_pending_ids: set[str]
    budget: Any  # RequestBudget; typed loosely to avoid an import cycle with budget.py callers


def _is_summary_message(message: ChatMessage) -> bool:
    if message.role != MessageRole.USER:
        return False
    content = message.content
    # A multimodal UserMessage's content is a list of TextItem/ImageItem,
    # not a string — it is never a compaction summary (only the plain-text
    # wrapper this module writes is), so it never matches.
    return isinstance(content, str) and content.startswith(_SUMMARY_CONTENT_PREFIX)


def _group_into_units(messages: list[ChatMessage]) -> list[list[ChatMessage]]:
    """Group non-system messages into complete interaction units.

    A user message starts a conversational turn. Within an agent step, each
    later assistant response starts another unit and its tool replies stay
    attached to it. This keeps recent agent rounds independently retainable
    without ever splitting an assistant tool call from its responses.
    """
    units: list[list[ChatMessage]] = []
    for message in messages:
        starts_agent_round = (
            message.role == MessageRole.ASSISTANT
            and units
            and any(item.role == MessageRole.ASSISTANT for item in units[-1])
        )
        if message.role == MessageRole.USER or not units or starts_agent_round:
            units.append([message])
        else:
            units[-1].append(message)
    return units


def _unit_tool_call_ids(unit: list[ChatMessage]) -> set[str]:
    return {
        tc.id
        for msg in unit
        for tc in (getattr(getattr(msg, "message", None), "tool_calls", None) or [])
    }


def select_complete_units(
    messages: list[ChatMessage],
    *,
    estimator,
    preserve_recent_turns: int,
    preserve_recent_ratio: float,
    window: int,
) -> tuple[list[ChatMessage], list[list[ChatMessage]]]:
    """Split non-system messages into (prefix_to_summarize, retained_units).

    Walks complete units from most to least recent, keeping up to
    ``preserve_recent_turns`` of them as long as their cumulative estimate
    stays within ``preserve_recent_ratio * window``. A leading previous-
    summary unit is never retained (it is always eligible for
    re-summarization). The newest unit may itself exceed the budget alone —
    in that case nothing is retained and everything goes to the prefix.
    """
    units = _group_into_units(messages)
    if not units:
        return [], []

    eligible = units[1:] if _is_summary_message(units[0][0]) else units

    budget = preserve_recent_ratio * window
    retained_units: list[list[ChatMessage]] = []
    used_tokens = 0
    for unit in reversed(eligible):
        if len(retained_units) >= preserve_recent_turns:
            break
        unit_tokens = estimator.estimate_many(unit)
        if used_tokens + unit_tokens > budget:
            break
        retained_units.append(unit)
        used_tokens += unit_tokens
    retained_units.reverse()

    retained_count = sum(len(u) for u in retained_units)
    prefix = messages[: len(messages) - retained_count] if retained_count else list(messages)
    return prefix, retained_units


def compute_summary_budget(
    *,
    window: int,
    config: "ContextConfig",
    system_tokens: int,
    retained_tokens: int,
    pending_tokens: int,
    tool_schema_tokens: int,
    output_reserve: int,
    safety_margin: int,
    summary_wrapper_tokens: int = SUMMARY_WRAPPER_OVERHEAD_TOKENS,
) -> int:
    return min(
        floor(window * config.compression_target_ratio),
        window
        - system_tokens
        - retained_tokens
        - pending_tokens
        - tool_schema_tokens
        - output_reserve
        - safety_margin
        - summary_wrapper_tokens,
    )


def select_verbatim_user_turns(
    prefix: list[ChatMessage],
    *,
    estimator,
    budget_tokens: int,
    rendered_budget_tokens: int | None = None,
) -> list[ChatMessage]:
    """Pick the newest ``origin == "user_turn"`` messages inside ``prefix``
    that fit ``budget_tokens``, to keep verbatim alongside the summary.

    Unlike the unit-level ``protected_message_ids`` mechanism above, this
    never drags the rest of a user turn's unit (the assistant's reply and
    its tool calls/results, which can run to tens of thousands of tokens
    each) along with it — only the user's own text is preserved; the
    surrounding unit is still summarized normally. ``prefix`` itself is
    untouched: the messages selected here are *also* still sent to the
    summarizer (so it has the actual request the rest of the unit was
    responding to), just additionally kept verbatim afterward.

    Newest-first budget walk, same style as select_complete_units(): once
    a candidate does not fit what is left of the budget, older ones are
    not considered either — so under budget pressure the *oldest* user
    turns are the ones left to the summarizer, same as everything else.
    Returned in chronological order.

    When ``rendered_budget_tokens`` is supplied, also measure the complete
    quotation block. Skip a turn that does not fit and keep considering
    older turns, so an oversized recent turn cannot exclude shorter ones.
    The default raw-text budget behavior remains unchanged.
    """
    user_turns = [
        message for message in prefix
        if _is_user_turn(message)
    ]
    kept: list[ChatMessage] = []
    used = 0
    for message in reversed(user_turns):
        # render_verbatim_user_turns() quotes raw_text (the literal text
        # the user typed) when set, not the template-wrapped content
        # estimator.estimate() would measure — using the wrapped size here
        # would systematically over-count, most of all for the first
        # message (task.j2 adds date/environment info on top of the
        # overall-task banner every message gets), fitting fewer turns
        # than the budget actually allows.
        text = _user_turn_text(message)
        cost = estimate_text_tokens(text) if text else estimator.estimate(message)
        if used + cost > budget_tokens:
            if rendered_budget_tokens is not None:
                continue
            break
        if rendered_budget_tokens is not None:
            candidate = [message, *reversed(kept)]
            if estimate_text_tokens(render_verbatim_user_turns(candidate)) > rendered_budget_tokens:
                continue
        kept.append(message)
        used += cost
    kept.reverse()
    return kept


def render_verbatim_user_turns(user_turns: list[ChatMessage]) -> str:
    if not user_turns:
        return ""
    parts = [
        "Original user messages, unchanged and in chronological order:",
        "These quotations preserve earlier user requirements. Unfinished "
        "requirements remain active unless cancelled or replaced. Use later "
        "user messages and recorded outcomes to determine their status; "
        "do not repeat completed work merely because it is quoted here.",
    ]
    for index, message in enumerate(user_turns, start=1):
        # raw_text (the literal text the user typed, before
        # Task.prepare_user_prompt() wraps it in the task/chat prompt
        # template) when available — quoting the wrapped version instead
        # would repeat that template's boilerplate (overall-task banner,
        # date/environment info) on every single retained turn, wasting
        # most of this block's budget on repetition rather than distinct
        # asks. Falls back to content_str for anything without it (e.g. a
        # message from before this field existed).
        text = _user_turn_text(message)
        parts.append(f"User message {index}:\n{text}")
    return "\n\n" + "\n\n".join(parts)


def build_fallback_summary(
    prefix: list[ChatMessage], result_id: str | None, verbatim_block: str
) -> str:
    """Build a small, deterministic replacement when LLM compaction fails.

    The source transcript is always kept in ResultStore first.  This text is
    intentionally boring: it is a retrieval pointer, not an attempt to infer
    facts from history locally.
    """
    units = _group_into_units(prefix)
    tool_names: list[str] = []
    for message in prefix:
        msg = message.message
        if getattr(msg, "name", None):
            tool_names.append(str(msg.name))
        for call in getattr(msg, "tool_calls", None) or []:
            name = getattr(call, "tool_name", None)
            if name:
                tool_names.append(str(name))
    unique_tools = list(dict.fromkeys(tool_names))[:12]
    archive_note = (
        f' Earlier history is archived as result_id="{result_id}". '
        "Use ReadResult(result_id, offset=0) to read it in pages."
        if result_id
        else " Earlier history was removed from the live context."
    )
    details = (
        f"{len(units)} interaction units and {len(prefix)} messages were "
        "removed in chronological order"
    )
    if unique_tools:
        details += "; tool calls: " + ", ".join(unique_tools)
    return "[Context fallback summary." + archive_note + " " + details + ".]" + verbatim_block


class CompactionEngine:
    """Prepares and commits CompactionCandidates for one Task's context."""

    def __init__(self, task: "Task"):
        self.task = task
        self.context_manager: "ContextManager" = task.context_manager
        self.compactor = task.context_compactor

    def prepare(
        self,
        *,
        snapshot: list[ChatMessage],
        pending: list[ChatMessage] | None = None,
        tool_schema_tokens: int = 0,
        output_reserve: int | None = None,
        extra_reserved_tokens: int = 0,
        protected_message_ids: set[str] | None = None,
        client_name: str | None = None,
        force_fallback: bool = False,
    ) -> CompactionCandidate:
        """``extra_reserved_tokens``: token cost of anything the upcoming
        request will send but that is not part of ``pending`` (e.g. a new
        user turn, which must never be folded into the summary — see
        module docstring — so it cannot simply be added to ``pending``).
        Counted against the summary budget and ``fits_final_request``
        without becoming part of ``retained_messages``.
        """
        pending = pending or []
        protected_message_ids = protected_message_ids or set()
        manager = self.context_manager
        config = manager.config
        estimator = manager.estimator
        window = manager.context_window_tokens
        source_revision = manager.revision

        system_messages = [m for m in snapshot if m.role == MessageRole.SYSTEM]
        non_system = [m for m in snapshot if m.role != MessageRole.SYSTEM]

        prefix, retained_units = select_complete_units(
            non_system,
            estimator=estimator,
            preserve_recent_turns=config.preserve_recent_turns,
            preserve_recent_ratio=config.preserve_recent_ratio,
            window=window,
        )
        all_units = _group_into_units(non_system)
        unresolved_protected_ids = set(protected_message_ids)
        protected_object_ids: set[int] = set()
        for message in reversed(non_system):
            if message.id not in unresolved_protected_ids:
                continue
            protected_object_ids.add(id(message))
            unresolved_protected_ids.remove(message.id)
            if not unresolved_protected_ids:
                break
        retained_object_ids = {
            id(message) for unit in retained_units for message in unit
        }
        protected_units = [
            unit
            for unit in all_units
            if any(id(message) in protected_object_ids for message in unit)
        ]
        for unit in protected_units:
            if any(id(message) in retained_object_ids for message in unit):
                continue
            retained_units.append(unit)
            retained_object_ids.update(id(message) for message in unit)
        message_position = {
            id(message): index for index, message in enumerate(non_system)
        }
        retained_units.sort(key=lambda unit: message_position[id(unit[0])])
        if protected_message_ids:
            prefix = [
                message
                for message in prefix
                if id(message) not in retained_object_ids
            ]

        pending_tool_call_ids = {
            m.message.tool_call_id
            for m in pending
            if m.role == MessageRole.TOOL and m.message
        }

        if pending_tool_call_ids and not retained_units and non_system:
            # select_complete_units() walks newest-to-oldest and stops at the
            # first unit that doesn't fit, so the newest unit is excluded
            # only when retained_units ends up empty. If any pending tool
            # response answers a tool_calls entry in that newest unit,
            # summarizing the unit away would orphan the response and break
            # the OpenAI tool-call/response pairing — force the unit into
            # the retained set regardless of its own size. A pending message
            # unrelated to that unit's tool calls does not force this.
            newest_unit = _group_into_units(non_system)[-1]
            newest_tool_call_ids = _unit_tool_call_ids(newest_unit)
            if pending_tool_call_ids & newest_tool_call_ids:
                retained_units = [newest_unit]
                prefix = prefix[: len(prefix) - len(newest_unit)]

        # Every retained unit that answers a pending tool call is protected
        # from the shrink loop below — not just a force-included one: a unit
        # select_complete_units() retained on its own merits (budget/turn
        # count) can just as easily be the one a pending tool response
        # answers, and shrinking it away would orphan that response exactly
        # the same way. Tracked by identity (not equality) since units are
        # plain lists of ChatMessage.
        protected_unit_ids = {
            id(unit)
            for unit in retained_units
            if (
                pending_tool_call_ids & _unit_tool_call_ids(unit)
                or any(id(message) in protected_object_ids for message in unit)
            )
        }

        consumed_pending_ids = {m.id for m in pending}
        safety_margin = ceil(window * config.safety_margin_ratio)
        reserve = (
            output_reserve if output_reserve is not None else manager.reserved_output_tokens
        )

        def _fits(content_tokens: int) -> bool:
            # Deliberately mirrors ContextManager.predicted_tokens()'s
            # formula exactly (content + pending + tool_schema + reserved
            # output, no safety_margin) — that is the pre-existing, already
            # battle-tested definition of "fits" the caller's own final
            # check (ensure_context_capacity) uses. Adding safety_margin
            # here would make this gate strictly stricter than that check,
            # which can fail a request this same context would otherwise
            # have gone on to send successfully, and — since a failed
            # compaction does not mutate context — does so identically on
            # every retry, hanging the task. safety_margin still shapes the
            # summary's own target size below; it is just never a pass/fail
            # gate on top of that already-established contract.
            return (
                content_tokens + tool_schema_tokens + extra_reserved_tokens + reserve
                <= window
            )

        if not prefix:
            # Nothing worth summarizing: the whole (committed) working set
            # already fits inside the retained-turn budget, so retained_units
            # stays untouched in context — only `pending` (not yet committed)
            # is new and needs to be appended. commit() treats a summary-less
            # candidate with a non-empty retained_messages as "append these",
            # and with an empty one as a true no-op.
            already_retained = [m for unit in retained_units for m in unit]
            content_tokens = (
                estimator.estimate_many(system_messages)
                + estimator.estimate_many(already_retained)
                + estimator.estimate_many(pending)
            )
            return CompactionCandidate(
                source_revision=source_revision,
                summary=None,
                retained_messages=list(pending),
                covered_message_ids=[],
                consumed_pending_ids=consumed_pending_ids,
                estimated_input_after=content_tokens,
                request_count=0,
                fits_final_request=_fits(content_tokens),
            )

        system_tokens = estimator.estimate_many(system_messages)
        pending_tokens = estimator.estimate_many(pending) + extra_reserved_tokens

        # Shrink the retained tail (oldest unshrinkable-unit first) until the
        # summary has a usable budget, or there is nothing left to release.
        # Units in protected_unit_ids (any retained unit a pending tool
        # response answers, not just a force-included one — see above) are
        # never popped; if only protected units remain and that alone
        # leaves no room for a summary, prepare() fails below instead of
        # splitting a tool-call/response pairing.
        target = None
        while True:
            retained_tokens = sum(estimator.estimate_many(u) for u in retained_units)
            target = compute_summary_budget(
                window=window,
                config=config,
                system_tokens=system_tokens,
                retained_tokens=retained_tokens,
                pending_tokens=pending_tokens,
                tool_schema_tokens=tool_schema_tokens,
                output_reserve=reserve,
                safety_margin=safety_margin,
            )
            shrinkable = [u for u in retained_units if id(u) not in protected_unit_ids]
            if target >= MIN_SUMMARY_BUDGET_TOKENS or not shrinkable:
                break
            victim = shrinkable[0]
            retained_units = [u for u in retained_units if u is not victim]
            prefix = prefix + victim

        # No usable LLM summary budget is no longer a user-visible error.  The
        # deterministic fallback below can still preserve a ResultStore
        # pointer while releasing additional retained units.
        force_fallback = force_fallback or target < MIN_SUMMARY_BUDGET_TOKENS

        # The user's own asks inside the summarized prefix, kept verbatim
        # (not just the summarizer's paraphrase of them) — see
        # select_verbatim_user_turns()'s docstring for why this is separate
        # from the unit-level protected_message_ids/retained_units above.
        # Carries forward whatever the *previous* compaction already kept
        # verbatim (resolved back from message_store — once folded into a
        # summary's text they are no longer distinct ChatMessage objects
        # in `prefix` itself) so a user turn is not limited to surviving
        # only one compaction round before being re-paraphrased away along
        # with the rest of that summary's text. Carried-forward messages
        # are chronologically older than anything in this round's prefix,
        # so they go first (select_verbatim_user_turns() walks newest-first).
        carried_forward_user_turns: list[ChatMessage] = []
        for mid in manager.last_retained_user_turn_ids():
            resolved_message = manager.message_store.get(mid)
            if resolved_message is not None:
                carried_forward_user_turns.append(
                    ChatMessage(id=mid, message=resolved_message)
                )
        this_round_user_turns = [
            message for message in prefix
            if _is_user_turn(message)
        ]
        # Capped so the verbatim block can never itself push the summary's
        # own generation budget below MIN_SUMMARY_BUDGET_TOKENS — it must
        # come out of the same budget the summarizer's generated text is
        # sized against (it is appended into the summary's own content
        # below), so accounting for it here, before generation, means a
        # tight window degrades gracefully (fewer/no user turns kept
        # verbatim this round) instead of a compaction that would
        # otherwise have succeeded failing outright over it.
        verbatim_budget = min(
            floor(window * config.preserve_user_turns_ratio),
            max(0, target - MIN_SUMMARY_BUDGET_TOKENS),
        )
        verbatim_user_turns = select_verbatim_user_turns(
            carried_forward_user_turns + this_round_user_turns,
            estimator=estimator,
            budget_tokens=verbatim_budget,
            rendered_budget_tokens=verbatim_budget,
        )
        verbatim_block = render_verbatim_user_turns(verbatim_user_turns)
        target -= estimate_text_tokens(verbatim_block)

        base_target = target
        level_target = target
        archive_ref = None
        total_request_count = 0
        level_errors = []
        raw_errors = []
        result = None

        successful_mode = "llm"
        for level in (() if force_fallback else (0, 1, 2, 3)):
            if hasattr(self.compactor, "get_observed_output_cap"):
                client_obj = getattr(getattr(self.compactor, "task", None), "client", None)
                observed_cap = self.compactor.get_observed_output_cap(client_obj)
            else:
                observed_cap = getattr(self.compactor, "_observed_output_cap", None)

            if level == 0:
                level_target = base_target
                if observed_cap is not None:
                    level_target = min(level_target, int(observed_cap * 0.6))
            elif level == 1:
                level_target = int(level_target * 0.5)
                if observed_cap is not None:
                    level_target = min(level_target, int(observed_cap * 0.6))
            elif level == 2:
                level_target = max(1024, int(level_target * 0.5))
            else:  # level == 3: summarize only the newest usable half.
                level_target = max(MIN_SUMMARY_BUDGET_TOKENS, int(base_target * 0.5))

            remaining_requests = config.max_compaction_requests - total_request_count
            if remaining_requests <= 0:
                break

            current_prefix = list(prefix)
            omitted_rounds_note = ""
            if level >= 2:
                max_summary_in = manager.config.max_summary_input_tokens or max(
                    MIN_SUMMARY_BUDGET_TOKENS,
                    window - reserve - safety_margin,
                )
                if level == 3:
                    max_summary_in = max(MIN_SUMMARY_BUDGET_TOKENS, max_summary_in // 2)
                if archive_ref is None and hasattr(self.compactor, "_archive_source_transcript"):
                    archive_ref = self.compactor._archive_source_transcript(current_prefix)

                pruned_prefix = (
                    self.compactor._prune_for_summary(current_prefix, level=2)
                    if hasattr(self.compactor, "_prune_for_summary")
                    else current_prefix
                )
                units = _group_into_units(pruned_prefix)
                unit_costs = [
                    self.compactor._measure_request([m.to_llm_dict() for m in u])
                    for u in units
                ]
                total_cost = sum(unit_costs)

                if total_cost > max_summary_in and units:
                    accumulated = 0
                    keep_index = len(units)
                    for i in range(len(units) - 1, -1, -1):
                        cost = unit_costs[i]
                        if accumulated + cost <= max_summary_in:
                            accumulated += cost
                            keep_index = i
                        else:
                            break
                    keep_index = min(keep_index, len(units) - 1)
                    omitted_units = units[:keep_index]
                    units = units[keep_index:]
                    if omitted_units:
                        current_prefix = [m for u in units for m in u]
                        omitted_count = len(omitted_units)
                        archive_id = getattr(archive_ref, "result_id", None)
                        archive_note = (
                            f" They are archived in result_id={archive_id} and can be retrieved using ReadResult."
                            if archive_id
                            else " They remain accessible via task archive."
                        )
                        omitted_rounds_note = (
                            f"[Notice: {omitted_count} earliest interaction units were omitted from summary input due to extreme context length.{archive_note}]\n\n"
                        )
                else:
                    current_prefix = pruned_prefix

            result = self.compactor.compact(
                current_prefix,
                target_tokens=level_target,
                client_name=client_name,
                max_requests=remaining_requests,
                level=level,
                archive_ref=archive_ref,
            )
            req_count = result.get("request_count", 0)
            total_request_count += req_count
            archive_ref = result.get("archive_ref") or archive_ref

            if result.get("success"):
                if omitted_rounds_note:
                    result["content"] = omitted_rounds_note + result["content"]
                summary_content_candidate = SUMMARY_WRAPPER_TEMPLATE.format(
                    content=result["content"] + verbatim_block
                )
                retained_candidate = [m for unit in retained_units for m in unit] + list(pending)
                content_tokens_candidate = (
                    system_tokens
                    + estimate_text_tokens(summary_content_candidate)
                    + estimator.estimate_many(retained_candidate)
                )
                if _fits(content_tokens_candidate):
                    successful_mode = "partial" if level == 3 else "llm"
                    break
                if level < 3:
                    err = (
                        f"Context still does not fit the model context window "
                        f"after level {level} compaction (~{content_tokens_candidate} tokens)"
                    )
                    raw_errors.append(err)
                    level_errors.append(f"Level {level}: {err}")
                    continue
                # A partial LLM summary still cannot fit.  Do not return a
                # doomed candidate: release retained units through Level 4.
                result = None
                break

            err = result.get("error", "unknown compaction error")
            raw_errors.append(err)
            level_errors.append(f"Level {level}: {err}")

            if level < 3:
                err_category = result.get("category")
                is_capacity_or_truncation = (
                    result.get("truncated")
                    or result.get("retry_chunked")
                    or err_category in ("context_overflow", "capacity_exceeded")
                    or "truncated" in err.lower()
                    or "context length" in err.lower()
                    or "overflow" in err.lower()
                    or "leaves only" in err.lower()
                    or "output tokens; at least" in err.lower()
                )
                if not is_capacity_or_truncation:
                    # Authentication, rate limiting and transport failures do
                    # not improve with smaller prompts. Go straight to local
                    # fallback instead of multiplying provider retries.
                    break

        if not result or not result.get("success"):
            # Last resort: archive every dropped unit and make room using a
            # bounded local marker.  Never split protected tool-call pairs.
            fallback_prefix = list(prefix)
            fallback_retained = list(retained_units)
            fallback_verbatim = list(verbatim_user_turns)
            fallback_result_id = getattr(archive_ref, "result_id", None)
            can_archive_fallback = (
                fallback_result_id is None
                and hasattr(self.compactor, "_archive_source_transcript")
            )
            while True:
                # Account for a possible result-id reference while selecting
                # what to release, but archive only once after the final
                # range is known. No archiver means no retrieval pointer.
                sizing_result_id = (
                    fallback_result_id
                    or ("pending-archive" if can_archive_fallback else None)
                )
                fallback_block = render_verbatim_user_turns(fallback_verbatim)
                fallback_content = build_fallback_summary(
                    fallback_prefix, sizing_result_id, fallback_block
                )
                summary_content = SUMMARY_WRAPPER_TEMPLATE.format(content=fallback_content)
                retained = [m for unit in fallback_retained for m in unit] + list(pending)
                content_tokens = (
                    system_tokens
                    + estimate_text_tokens(summary_content)
                    + estimator.estimate_many(retained)
                )
                if _fits(content_tokens):
                    if fallback_result_id is None and can_archive_fallback:
                        archive_ref = self.compactor._archive_source_transcript(
                            fallback_prefix
                        )
                        can_archive_fallback = False
                        fallback_result_id = getattr(archive_ref, "result_id", None)
                        fallback_content = build_fallback_summary(
                            fallback_prefix, fallback_result_id, fallback_block
                        )
                        summary_content = SUMMARY_WRAPPER_TEMPLATE.format(
                            content=fallback_content
                        )
                        content_tokens = (
                            system_tokens
                            + estimate_text_tokens(summary_content)
                            + estimator.estimate_many(retained)
                        )
                        # A real result id can be longer than the sizing
                        # placeholder. Re-enter the shrink loop if that
                        # small difference matters.
                        if not _fits(content_tokens):
                            continue
                    return CompactionCandidate(
                        source_revision=source_revision,
                        summary=UserMessage(content=summary_content),
                        retained_messages=retained,
                        covered_message_ids=[m.id for m in fallback_prefix],
                        consumed_pending_ids=consumed_pending_ids,
                        estimated_input_after=content_tokens,
                        request_count=total_request_count,
                        model=None,
                        fits_final_request=True,
                        retained_user_turn_ids=[m.id for m in fallback_verbatim],
                        mode="fallback",
                    )
                shrinkable = [u for u in fallback_retained if id(u) not in protected_unit_ids]
                if shrinkable:
                    victim = shrinkable[0]
                    fallback_retained.remove(victim)
                    fallback_prefix.extend(victim)
                    fallback_result_id = None
                    can_archive_fallback = hasattr(
                        self.compactor, "_archive_source_transcript"
                    )
                    continue
                if fallback_verbatim:
                    fallback_verbatim.pop(0)
                    continue
                # Only unshrinkable protocol/system input remains.  The
                # caller recognizes this as the genuine impossible request.
                if fallback_result_id is None and can_archive_fallback:
                    archive_ref = self.compactor._archive_source_transcript(
                        fallback_prefix
                    )
                    fallback_result_id = getattr(archive_ref, "result_id", None)
                    can_archive_fallback = False
                    fallback_content = build_fallback_summary(
                        fallback_prefix, fallback_result_id, fallback_block
                    )
                    summary_content = SUMMARY_WRAPPER_TEMPLATE.format(
                        content=fallback_content
                    )
                    content_tokens = (
                        system_tokens
                        + estimate_text_tokens(summary_content)
                        + estimator.estimate_many(retained)
                    )
                return CompactionCandidate(
                    source_revision=source_revision,
                    summary=UserMessage(content=summary_content),
                    retained_messages=retained,
                    covered_message_ids=[m.id for m in fallback_prefix],
                    consumed_pending_ids=consumed_pending_ids,
                    estimated_input_after=content_tokens,
                    request_count=total_request_count,
                    model=None,
                    fits_final_request=_fits(content_tokens),
                    retained_user_turn_ids=[],
                    mode="fallback",
                )

        summary_content = SUMMARY_WRAPPER_TEMPLATE.format(
            content=result["content"] + verbatim_block
        )
        summary_message = UserMessage(content=summary_content)

        retained = [m for unit in retained_units for m in unit] + list(pending)
        content_tokens = (
            system_tokens
            + estimate_text_tokens(summary_content)
            + estimator.estimate_many(retained)
        )
        return CompactionCandidate(
            source_revision=source_revision,
            summary=summary_message,
            retained_messages=retained,
            covered_message_ids=[m.id for m in prefix],
            consumed_pending_ids=consumed_pending_ids,
            estimated_input_after=content_tokens,
            request_count=total_request_count,
            model=result.get("model"),
            fits_final_request=_fits(content_tokens),
            retained_user_turn_ids=[message.id for message in verbatim_user_turns],
            mode=successful_mode,
        )

    def commit(
        self, candidate: CompactionCandidate, *, reason: str, model: str | None
    ) -> dict[str, Any]:
        manager = self.context_manager
        if manager.revision != candidate.source_revision:
            raise ContextChangedError(
                "Context changed since this compaction candidate was prepared",
                source_revision=candidate.source_revision,
                current_revision=manager.revision,
            )

        if candidate.summary is None:
            if not candidate.retained_messages:
                # Nothing to summarize and nothing pending to commit: a true
                # no-op (e.g. manual /compact with a small context). Success
                # without a fabricated summary record.
                return {"changed": False}
            # Nothing to summarize, but `pending` (e.g. a tool response) must
            # still be committed so it is not silently dropped even though
            # ensure_context_capacity() treats it as "consumed".
            stats_before = manager.get_stats()
            for message in candidate.retained_messages:
                manager.add_message(message)
            stats_after = manager.get_stats()
            record = {
                "timestamp": time.time(),
                "status": "success",
                "reason": reason,
                "model": candidate.model or model,
                "covered_message_ids": [],
                "summary_message_id": None,
                "summary_tokens": 0,
                "tokens_before": stats_before["total_tokens"],
                "tokens_after": stats_after["total_tokens"],
                "messages_before": stats_before["message_count"],
                "messages_after": stats_after["message_count"],
            }
            return {"changed": True, "record": record}

        summary_message = self.task.message_storage.store(candidate.summary)
        record = manager.replace_with_summary(
            summary_message,
            covered_message_ids=candidate.covered_message_ids,
            model=candidate.model or model,
            summary_tokens=estimate_text_tokens(candidate.summary.content),
            reason=reason,
            retained_messages=candidate.retained_messages,
            retained_user_turn_ids=candidate.retained_user_turn_ids,
            mode=candidate.mode,
        )
        return {"changed": True, "record": record, "summary_message": summary_message}
