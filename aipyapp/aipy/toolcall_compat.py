#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""非 aipy 约定的文本工具调用格式（DeepSeek DSML、Qwen、豆包 Seed、MiniMax M3）统一规范化为 ToolCall 标记。"""

import re

from .dsml import ANY_TAG_PATTERN as DSML_TAG_PATTERN, contains_dsml, convert_dsml_tool_calls
from .minimax import NAMESPACE as MINIMAX_NAMESPACE, contains_minimax_tool_call, convert_minimax_tool_calls
from .qwen import FENCE_PATTERN, contains_qwen_tool_call, convert_qwen_tool_calls
from .seed import contains_seed_tool_call, convert_seed_tool_calls

# 定位残留工具调用标记的起点，用于在反馈中展示片段
_MARKUP_START_PATTERN = re.compile(
    r'</?(?:seed:tool_call|tool_call|function|invoke|parameter)\b|' + DSML_TAG_PATTERN.pattern + '|' + re.escape(MINIMAX_NAMESPACE)
)


def needs_normalize(text: str) -> bool:
    return contains_dsml(text) or contains_qwen_tool_call(text) or contains_seed_tool_call(text) or contains_minimax_tool_call(text)


def normalize_tool_calls(text: str) -> str:
    # 豆包的 <function name=..>、MiniMax 的 ]<]minimax[>[<invoke ..> 与 Qwen 变体写法相近，需先于 Qwen 处理
    text = convert_minimax_tool_calls(convert_seed_tool_calls(convert_dsml_tool_calls(text)))
    return convert_qwen_tool_calls(text)


def find_unparsed_tool_call(text: str, max_chars: int = 200) -> str | None:
    """规范化后（代码围栏外）仍残留非 aipy 工具调用标记时，返回标记开头的片段，否则返回 None。

    出现这种残留说明模型想调用工具，但写法残缺（如缺少 ``<function=名称>``），无法转换。
    """
    if not isinstance(text, str):
        return None
    text = FENCE_PATTERN.sub('', text)
    if not needs_normalize(text):
        return None
    match = _MARKUP_START_PATTERN.search(text)
    start = match.start() if match else 0
    snippet = text[start:start + max_chars].strip()
    if len(text) - start > max_chars:
        snippet += ' ...'
    return snippet
