"""Step-scoped call signatures, content similarity and reminder policy."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .base import ToolCall, ToolCallResult, ToolName

if TYPE_CHECKING:
    from ..task import Task

SIMILAR_REMINDER_INTERVAL = 6
REPEAT_REMINDER_COUNTS = (3, 5, 8)

JACCARD_SHINGLE_SIZE = 20
JACCARD_MIN_CHARS = 100
JACCARD_MAX_CHARS = 20_000
JACCARD_THRESHOLD = 0.80
JACCARD_WARN_STREAK = 3
JACCARD_HISTORY_ROUNDS = 6
DSML_ESCALATE_THRESHOLD = 3


def has_dsml_keyword(text: Any) -> bool:
    """Return True when assistant text contains the DSML keyword."""
    return isinstance(text, str) and "DSML" in text


def _normalize_content(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def _content_shingles(norm: str) -> frozenset[str]:
    """Sample evenly spaced windows without forming shingles across gaps."""
    if len(norm) < JACCARD_MIN_CHARS:
        return frozenset()
    k = JACCARD_SHINGLE_SIZE
    if len(norm) <= JACCARD_MAX_CHARS:
        return frozenset(norm[i : i + k] for i in range(len(norm) - k + 1))
    windows = 10
    width = JACCARD_MAX_CHARS // windows
    starts = (i * (len(norm) - width) // (windows - 1) for i in range(windows))
    return frozenset(
        norm[i : i + k] for start in starts for i in range(start, start + width - k + 1)
    )


def jaccard_similarity(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    common = len(a & b)
    return common / (len(a) + len(b) - common)


def extract_in_memory_contents(
    tool_calls: list[ToolCall | ToolCallResult] | None = None,
    code_blocks: list[Any] | None = None,
) -> list[str]:
    """Extract inline content from Write, Exec, and in-memory Block-Start blocks.

    Never reads files from disk and explicitly ignores RunPython calls.
    Deduplicates identical normalized content within the same round.
    """
    items: list[str] = []
    seen: set[str] = set()

    def _add(raw: Any) -> None:
        if not isinstance(raw, str) or not raw:
            return
        norm = _normalize_content(raw)
        if len(norm) < JACCARD_MIN_CHARS:
            return
        if norm not in seen:
            seen.add(norm)
            items.append(norm)

    for block in code_blocks or []:
        _add(getattr(block, "code", None))

    for tc in tool_calls or []:
        if tc.name not in (ToolName.WRITE, ToolName.EXEC):
            continue
        key = "content" if tc.name == ToolName.WRITE else "code"
        args = tc.arguments
        _add(args.get(key) if isinstance(args, dict) else getattr(args, key, None))

    return items


# Numbers and hex ids, such as those in /tmp/check12 or shot_5d67f9.png.
_NUMBERS = re.compile(
    r"(?<![0-9A-Za-z])(?=[a-f]*\d)(?=\d*[a-f])[0-9a-f]{6,}(?![0-9A-Za-z])|\d+"
)


def _digest(value: Any) -> str | None:
    # JSON may contain an unpaired surrogate that fails only at UTF-8 encoding.
    try:
        payload = json.dumps(value, sort_keys=True, ensure_ascii=False)
        encoded = payload.encode("utf-8")
    except (TypeError, ValueError):
        return None
    return hashlib.md5(encoded).hexdigest()


def _exec_content(args: dict, blocks: Any = None) -> dict:
    """What an Exec call runs, without the block name.

    Block names only label the code (one task renamed the same query 440 times:
    explore10, explore11, ...). A call by name alone is resolved to the stored
    block so renaming cannot hide a repeat there either.
    """
    code, lang, path = args.get("code"), args.get("lang"), args.get("path")
    name = args.get("name")
    if not code and name and blocks is not None:
        block = getattr(blocks, "blocks", {}).get(name)
        if block is not None:
            code, lang, path = block.code, block.lang, block.path
    if not code:
        return args
    lang = getattr(lang, "value", lang) or "python"
    content = {"code": code, "lang": lang}
    # A Python block's path only names the saved copy; other languages run it.
    if lang != "python":
        content["path"] = path
    return content


def _call_arguments(tool_call: ToolCall) -> Any:
    args = tool_call.arguments
    if hasattr(args, "model_dump"):
        return args.model_dump(mode="json", exclude_none=True)
    return args


def has_extra_block_writes(
    writes: dict[Path, str], first_call: ToolCall, task: Task
) -> bool:
    """The first call already compares its own script, even after a rename."""
    args = _call_arguments(first_call)
    if not isinstance(args, dict):
        return True
    if first_call.name == ToolName.EXEC:
        code = _exec_content(args, task.blocks).get("code")
        return any(saved != code for saved in writes.values())
    if (
        first_call.name == ToolName.RUNPYTHON
        and task.cwd
        and isinstance(args.get("path"), str)
    ):
        from .runpython_tool import resolve_script_path

        try:
            script = resolve_script_path(args["path"], task.cwd)
            return any(path.resolve() != script for path in writes)
        except (OSError, RuntimeError, ValueError):
            # Leave path errors to the tool and preserve the successful writes.
            return True
    return True



def call_signatures(
    call: ToolCall, blocks=None, task_cwd: Path | None = None
) -> tuple[str | None, str | None]:
    """Derive both keys from one pre-execution snapshot, including file scripts."""
    args = _call_arguments(call)
    variant = None
    if isinstance(args, dict) and call.name in (ToolName.EXEC, ToolName.RUNPYTHON):
        if call.name == ToolName.EXEC and (args.get("code") or not args.get("path")):
            args = _exec_content(args, blocks)
            if args.get("code"):
                variant = args
        elif task_cwd and isinstance(args.get("path"), str):
            from .runpython_tool import resolve_script_path

            if call.name == ToolName.EXEC:
                args = {k: v for k, v in args.items() if k != "name"}
            try:
                path = resolve_script_path(args["path"], task_cwd)
                if path.is_file():
                    raw = path.read_bytes()
                    parent = str(path.parent)
                    args = {**args, "path": [parent, hashlib.md5(raw).hexdigest()]}
                    code = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
                    variant = {k: v for k, v in args.items() if k != "name"}
                    variant.update(path=parent, code=code)
            except (OSError, RuntimeError, ValueError):
                # Preserve the byte fingerprint for non-UTF8 scripts, otherwise use path.
                pass
    exact = _digest((call.name, call.tool_name, args))
    if variant is None:
        return exact, None
    masked = {k: _NUMBERS.sub("#", str(v)) for k, v in variant.items() if v is not None}
    return exact, _digest((call.name, masked))


@dataclass(frozen=True)
class RepeatDecision:
    calls: tuple[ToolCallResult, ...] = ()
    count: int = 0
    strong: bool = False
    escalate: bool = False


class RepeatGuard:
    def __init__(self):
        self._call_counts: Counter[str] = Counter()
        self._similar_counts: Counter[str] = Counter()
        self._content_rounds: deque[dict[str, tuple[frozenset[str], int]]] = deque(
            maxlen=JACCARD_HISTORY_ROUNDS
        )
        self._dsml_count: int = 0

    def reset(self):
        self.reset_calls()
        self._content_rounds.clear()
        self._dsml_count = 0

    def observe_dsml(self, has_dsml: bool) -> bool:
        """Count rounds containing DSML keywords; escalate once count exceeds threshold."""
        if not has_dsml:
            return False
        self._dsml_count += 1
        return self._dsml_count > DSML_ESCALATE_THRESHOLD

    def reset_calls(self):
        """A file change breaks call history but can still be a near-duplicate."""
        self._call_counts.clear()
        self._similar_counts.clear()

    def observe_call(
        self, call: ToolCall, task: Task, similar_in_batch: set[str]
    ) -> tuple[str | None, int, bool, int]:
        call_sig, similar_sig = call_signatures(
            call, getattr(task, "blocks", None), getattr(task, "cwd", None)
        )
        similar_count = 0
        if call_sig is None:
            self.reset_calls()
            repeat_count = 0
            threshold_hit = False
        else:
            repeat_count = self._call_counts[call_sig]
            self._call_counts[call_sig] += 1
            threshold_hit = repeat_count + 1 in REPEAT_REMINDER_COUNTS
            # An identical call is already counted above, and calls in one
            # reply were written before the model saw any of their results.
            if (
                similar_sig is not None
                and repeat_count == 0
                and similar_sig not in similar_in_batch
            ):
                similar_in_batch.add(similar_sig)
                self._similar_counts[similar_sig] += 1
                similar_count = self._similar_counts[similar_sig]

        return call_sig, repeat_count, threshold_hit, similar_count

    def observe_in_memory_contents(self, contents: list[str]) -> tuple[bool, bool, int]:
        current: dict[str, tuple[frozenset[str], int]] = {}
        for content in contents:
            cached = None
            for past_round in reversed(self._content_rounds):
                cached = past_round.get(content)
                if cached is not None:
                    break
            shingles = cached[0] if cached else _content_shingles(content)
            if not shingles:
                continue
            previous = cached[1] if cached else 0
            for past_round in reversed(self._content_rounds):
                for old, count in past_round.values():
                    if count <= previous:
                        continue
                    if min(len(old), len(shingles)) < JACCARD_THRESHOLD * max(len(old), len(shingles)):
                        continue
                    if jaccard_similarity(old, shingles) >= JACCARD_THRESHOLD:
                        previous = count
            current[content] = (shingles, previous + 1)
        if not current:
            return False, False, 0
        self._content_rounds.append(current)
        streak = max(count for _, count in current.values())
        escalate = streak == JACCARD_WARN_STREAK + 1
        return streak in REPEAT_REMINDER_COUNTS or escalate, escalate, streak

    def finish_round(self, results: list[ToolCallResult], saved_blocks) -> RepeatDecision | None:
        accepted = [r for r in results if r.repeat_key is not None]
        contents = extract_in_memory_contents(accepted, saved_blocks)
        warn, escalate, streak = self.observe_in_memory_contents(contents)
        # A single reply can cross several thresholds before any feedback is sent.
        hits: dict[str, ToolCallResult] = {}
        for result in results:
            key = result.repeat_key
            if key is None:
                continue
            previous = hits.get(key)
            if previous is None:
                if result.repeat_threshold_hit:
                    hits[key] = result
            elif result.repeat_count >= previous.repeat_count:
                # A reset within the batch can produce a tie with newer arguments.
                hits[key] = result
        if hits:
            calls = tuple(hits.values())
            strong = any(r.repeat_count + 1 >= REPEAT_REMINDER_COUNTS[-1] for r in calls)
            return RepeatDecision(calls=calls, strong=strong, escalate=escalate)
        interval = SIMILAR_REMINDER_INTERVAL
        due = max((r.similar_count for r in results if r.similar_count % interval == 0), default=0)
        if due:
            return RepeatDecision(count=due, strong=due > interval, escalate=escalate)
        if warn:
            return RepeatDecision(count=streak, strong=streak > JACCARD_WARN_STREAK, escalate=escalate)
        return None
