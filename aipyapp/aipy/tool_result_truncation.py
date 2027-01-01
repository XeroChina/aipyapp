
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""工具结果 JSON 感知截断模块

防止 LLM 生成的工具调用产生超大输出（如 cat 10MB 文件、utils.set_state 传入长 base64 图片）
导致上下文窗口被撑爆。

截断逻辑：
- 若 JSON 字符串在 token 预算以内 → 原样返回
- 若 JSON 可正常解析 → 迭代截断内部最长的字符串值（head+tail 保留关键信息）
- 若 JSON 解析失败 → 退化为字符串级别 head+tail 截断
"""

from __future__ import annotations
import json
from typing import Any

# Token 估算：len(content) // 4，与上下文压缩中的 DefaultTokenEstimator 一致
CHARS_PER_TOKEN = 4

# 截断占位标记
TRUNCATION_MARKER = "[TRUNCATED: {chars:,d} chars / ~{tokens:,d} tokens omitted]"

# 最大迭代轮数
MAX_ITERATIONS = 10

# head:tail 比例（70% 给 head，30% 给 tail）
HEAD_TAIL_RATIO = 0.7


def estimate_tokens(content: str) -> int:
    """估算字符串的 token 数量（与 DefaultTokenEstimator 一致）。"""
    return len(content) // CHARS_PER_TOKEN


def _head_tail_truncate(text: str, target_chars: int) -> str:
    """对单个字符串做 head+tail 截断，保留头部 70%、尾部 30% 的关键信息。

    target_chars 为整个截断结果的字符数预算（含省略标记）。
    返回截断后的字符串，包含截断标记。
    """
    if target_chars <= 0:
        return ""

    # 先算出 marker 的大致长度
    rough_marker = TRUNCATION_MARKER.format(chars=0, tokens=0)
    connector = "\n...\n..."
    reserved = len(rough_marker) + len(connector) + 20  # +20 for number formatting
    available = max(0, target_chars - reserved)

    if available <= 0:
        return TRUNCATION_MARKER.format(chars=len(text), tokens=estimate_tokens(text))

    head_chars = int(available * HEAD_TAIL_RATIO)
    tail_chars = available - head_chars

    head_part = text[:head_chars]
    tail_part = text[-tail_chars:] if tail_chars > 0 else ""

    omitted = len(text) - len(head_part) - len(tail_part)
    marker = TRUNCATION_MARKER.format(
        chars=omitted,
        tokens=estimate_tokens(text) - estimate_tokens(head_part) - estimate_tokens(tail_part),
    )

    result = head_part + connector + marker + connector + (tail_part if tail_part else "")
    return result


def _collect_string_values(obj: Any, path: str = "$") -> list[tuple[str, Any, int]]:
    """DFS 遍历 JSON 对象，收集所有字符串值及其路径和长度。"""
    collected: list[tuple[str, Any, int]] = []

    def _walk(o: Any, path: str) -> None:
        if isinstance(o, dict):
            for key, value in o.items():
                _walk(value, f"{path}.{key}")
        elif isinstance(o, list):
            for idx, value in enumerate(o):
                _walk(value, f"{path}[{idx}]")
        elif isinstance(o, str):
            collected.append((path, o, len(o)))

    _walk(obj, path)
    return collected


def _parse_path_part(part: str) -> tuple[str, int | None]:
    """解析路径部分，返回 (key, index) 元组，index 为 None 表示非数组访问。"""
    if part.endswith("]") and "[" in part:
        key, idx = part.split("[", 1)
        return key, int(idx.rstrip("]"))
    return part, None


def _replace_string(root: Any, path: str, replacement: str) -> None:
    """按路径替换 JSON 对象中的字符串值，原地修改。"""
    parts = path.removeprefix("$").lstrip(".").split(".")
    current = root

    for part in parts[:-1]:
        key, idx = _parse_path_part(part)
        current = current[key][idx] if idx is not None else current[key]

    key, idx = _parse_path_part(parts[-1])
    if idx is not None:
        current[key][idx] = replacement
    else:
        current[key] = replacement


def _json_aware_truncate(json_str: str, max_chars: int) -> str:
    """对 JSON 字符串进行感知型截断。

    迭代截断流程（最多 MAX_ITERATIONS 轮）：
    1. 解析 JSON
    2. DFS 收集所有字符串值及长度
    3. 按长度降序排列
    4. 预算按比例分配给最长的那个字符串
    5. 对最长的字符串做 head+tail 截断
    6. 重新序列化，检查是否在预算内
    """
    try:
        obj = json.loads(json_str)
    except json.JSONDecodeError:
        # 非标准 JSON → 回退到字符串级 head+tail
        return _head_tail_truncate(json_str, max_chars)

    for iteration in range(MAX_ITERATIONS):
        current_len = len(json_str)
        if current_len <= max_chars:
            break

        # 收集所有字符串值
        strings = _collect_string_values(obj)
        if not strings:
            # 没有字符串值可截断 → 回退
            return _head_tail_truncate(json_str, max_chars)

        # 按长度降序
        strings.sort(key=lambda x: x[2], reverse=True)
        longest_path, longest_str, longest_len = strings[0]

        # 计算分配给该字符串的目标长度
        overhead_chars = current_len - longest_len
        target_for_string = max(200, max_chars - overhead_chars)

        if target_for_string <= 0:
            target_for_string = max(0, max_chars - overhead_chars // 2)

        truncated = _head_tail_truncate(longest_str, target_for_string)
        _replace_string(obj, longest_path, truncated)

        # 重新序列化
        json_str = json.dumps(obj, ensure_ascii=False)
        # json.loads can restore lone surrogates from escaped tool feedback.
        if not json_str.isascii():
            json_str = json_str.encode("utf-8", "backslashreplace").decode("utf-8")

    return json_str


def truncate_tool_result_content(content: str, max_tokens: int) -> str:
    """对工具结果内容进行 token 预算截断。

    Args:
        content: 要截断的内容字符串
        max_tokens: token 预算上限（0 表示禁用截断）

    Returns:
        截断后的内容字符串
    """
    if max_tokens <= 0:
        return content

    current_tokens = estimate_tokens(content)
    if current_tokens <= max_tokens:
        return content

    max_chars = max_tokens * CHARS_PER_TOKEN

    # 尝试 JSON 感知截断
    if content.strip().startswith(("{", "[")):
        result = _json_aware_truncate(content, max_chars)
        # 如果 JSON 截断效果不如字符串级（因开销导致反而更长），退化为字符串级
        fallback = _head_tail_truncate(content, max_chars)
        return fallback if len(result) > len(fallback) else result

    # 非 JSON 内容直接用字符串级截断
    return _head_tail_truncate(content, max_chars)
