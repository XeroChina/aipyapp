#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""MiniMax M3 工具调用兼容（对照 vLLM minimax_m3 parser）。

M3 的每个结构标签都带 ``]<]minimax[>[`` 前缀::

    ]<]minimax[>[<tool_call>
    ]<]minimax[>[<invoke name="create_order">
    ]<]minimax[>[<user_id>42]<]minimax[>[</user_id>
    ]<]minimax[>[<items>
    ]<]minimax[>[<item>]<]minimax[>[<sku>book-001]<]minimax[>[</sku>]<]minimax[>[</item>
    ]<]minimax[>[</items>
    ]<]minimax[>[</invoke>
    ]<]minimax[>[</tool_call>

每个 ``<invoke>`` 是一次调用，参数是以参数名命名的元素，可以嵌套。没有工具 schema 可用，
所以有子元素的元素转成对象（子元素全是 ``item`` 或重名时转成数组），叶子保持字符串
（对象/数组形式的 JSON 文本会还原）。被截断的 invoke（没有 ``</invoke>``）不转换。
"""

import json
import re

from .dsml import to_marker, toolcall_from_params
from .qwen import FENCE_PATTERN
from .utils import repair_json_string

NAMESPACE = ']<]minimax[>['
_NS = re.escape(NAMESPACE)
INVOKE_OPEN_PATTERN = re.compile(
    _NS + r'<invoke\s+name\s*=\s*(?:"(?P<dq>[^"]*)"|\'(?P<sq>[^\']*)\'|(?P<uq>[^>\s]+))\s*>'
)
INVOKE_END = f'{NAMESPACE}</invoke>'
ELEMENT_START = f'{NAMESPACE}<'
ELEMENT_END_START = f'{NAMESPACE}</'
MIXED_TEXT_FIELD = '$text'
MAX_ELEMENT_DEPTH = 128
# 紧邻 invoke 的 tool_call 包装标签，随 invoke 一起消费
TOOL_CALL_OPEN_PATTERN = re.compile(_NS + r'<tool_call>\s*$')
TOOL_CALL_CLOSE_PATTERN = re.compile(r'[ \t]*\n?[ \t]*' + _NS + r'</tool_call>')
# 标准 ToolCall 标记之后残留的 M3 闭合标签
ORPHAN_CLOSE_PATTERN = re.compile(r'(?<=-->)(?:[ \t]*\n?[ \t]*' + _NS + r'</[^>\s]+>)+')


def contains_minimax_tool_call(text: str) -> bool:
    return isinstance(text, str) and NAMESPACE in text


def _parse_element(text: str, pos: int, depth: int):
    """解析 pos 处的元素，返回 (name, value, 结束位置)；格式不对返回 None。value 是文本或 [(name, value)]。"""
    if depth > MAX_ELEMENT_DEPTH:
        return None
    name_start = pos + len(ELEMENT_START)
    name_end = text.find('>', name_start)
    if name_end <= name_start:
        return None
    name = text[name_start:name_end]
    if name.startswith('/') or not name.strip():
        return None

    close_tag = f'{ELEMENT_END_START}{name}>'
    pos = name_end + 1
    text_parts = []
    children = []
    while True:
        marker = text.find(NAMESPACE, pos)
        if marker < 0:
            return None
        text_parts.append(text[pos:marker])
        if text.startswith(close_tag, marker):
            pos = marker + len(close_tag)
            break
        if not text.startswith(ELEMENT_START, marker):
            return None
        child = _parse_element(text, marker, depth + 1)
        if child is None:
            return None
        child_name, child_value, pos = child
        children.append((child_name, child_value))

    body_text = ''.join(text_parts)
    if not children:
        return name, body_text, pos
    if body_text.strip():
        field = MIXED_TEXT_FIELD
        while any(child_name == field for child_name, _ in children):
            field = '$' + field
        children.append((field, body_text))
    return name, children, pos


def _parse_invoke_params(body: str) -> list:
    """解析 invoke 体里的参数元素；遇到第一个格式不对的元素就停，保留它之前的参数。"""
    params = []
    pos = 0
    while True:
        while pos < len(body) and body[pos].isspace():
            pos += 1
        if not body.startswith(ELEMENT_START, pos):
            return params
        element = _parse_element(body, pos, depth=1)
        if element is None:
            return params
        name, value, pos = element
        params.append((name, value))


def _convert_leaf(text: str):
    stripped = text.strip()
    if stripped[:1] in '{[':
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            try:
                return json.loads(repair_json_string(stripped)[0])
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
    return text


def _convert_element(value):
    if isinstance(value, str):
        return _convert_leaf(value)
    if value and all(name == 'item' for name, _ in value):
        # 聊天模板把列表项渲染成 <item>
        return [_convert_element(child) for _, child in value]
    return _convert_object(value)


def _convert_object(elements: list) -> dict:
    """重名的元素收集成列表"""
    result = {}
    repeated = set()
    for name, element in elements:
        converted = _convert_element(element)
        if name not in result:
            result[name] = converted
        elif name in repeated:
            result[name].append(converted)
        else:
            result[name] = [result[name], converted]
            repeated.add(name)
    return result


def convert_minimax_tool_calls(text: str) -> str:
    """把 MiniMax M3 的 invoke 转换为标准 ToolCall 标记（代码围栏内的不处理），并清理 tool_call 包装和残留闭合标签。"""
    if not contains_minimax_tool_call(text):
        return text

    fences = [m.span() for m in FENCE_PATTERN.finditer(text)]
    out = []
    pos = 0
    while True:
        m = INVOKE_OPEN_PATTERN.search(text, pos)
        if m is None:
            out.append(text[pos:])
            break
        if any(start <= m.start() < end for start, end in fences):
            out.append(text[pos:m.end()])
            pos = m.end()
            continue
        end = text.find(INVOKE_END, m.end())
        if end < 0:
            # 被截断的 invoke 连同后面的内容原样保留
            out.append(text[pos:])
            break
        name = next(g for g in (m.group('dq'), m.group('sq'), m.group('uq')) if g is not None)
        params = _convert_object(_parse_invoke_params(text[m.end():end]))
        out.append(TOOL_CALL_OPEN_PATTERN.sub('', text[pos:m.start()]))
        out.append(to_marker(toolcall_from_params(name, params)))
        pos = end + len(INVOKE_END)
        close = TOOL_CALL_CLOSE_PATTERN.match(text, pos)
        if close:
            pos = close.end()

    return ORPHAN_CLOSE_PATTERN.sub('', ''.join(out))
