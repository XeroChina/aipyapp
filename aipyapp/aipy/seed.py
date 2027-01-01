#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""豆包 (Seed) 工具调用兼容。

Seed 的工具调用格式::

    <seed:tool_call><function name="Job"><parameter name="action" string="true">poll</parameter>
    <parameter name="wait_seconds" string="false">5</parameter></function></seed:tool_call>

string="true" 取原文，string="false" 按 JSON 解析。入库前规范化为标准 ToolCall 标记。
"""

import re

from .dsml import parse_value, to_marker, toolcall_from_params
from .qwen import FENCE_PATTERN, ORPHAN_CLOSE_PATTERN

TOOL_CALL_PATTERN = re.compile(r'<seed:tool_call>(?P<body>.*?)</seed:tool_call>', re.DOTALL)
FUNCTION_PATTERN = re.compile(r'<function\s+name\s*=\s*"(?P<name>[^"]*)"\s*>(?P<body>.*?)</function>', re.DOTALL)
PARAM_PATTERN = re.compile(
    r'<parameter\s+name\s*=\s*"(?P<name>[^"]*)"(?:\s+string\s*=\s*"(?P<string>true|false)")?\s*>(?P<value>.*?)</parameter>',
    re.DOTALL,
)


def contains_seed_tool_call(text: str) -> bool:
    return isinstance(text, str) and '<seed:tool_call>' in text


def convert_seed_tool_calls(text: str) -> str:
    """把 <seed:tool_call> 块里的每个 function 转换为标准 ToolCall 标记（代码围栏内的不处理）。"""
    if not contains_seed_tool_call(text):
        return text

    fences = [m.span() for m in FENCE_PATTERN.finditer(text)]

    def _replace(match: re.Match) -> str:
        if any(start <= match.start() < end for start, end in fences):
            return match.group(0)
        markers = []
        for function in FUNCTION_PATTERN.finditer(match.group('body')):
            params = {m.group('name'): parse_value(m.group('value'), m.group('string')) for m in PARAM_PATTERN.finditer(function.group('body'))}
            markers.append(to_marker(toolcall_from_params(function.group('name'), params)))
        return '\n'.join(markers) if markers else match.group(0)

    return ORPHAN_CLOSE_PATTERN.sub('', TOOL_CALL_PATTERN.sub(_replace, text))
