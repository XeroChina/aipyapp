#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Qwen 工具调用兼容（对照 vLLM qwen3 parser 的容错行为）。

Qwen3 的 XML 工具调用格式::

    <tool_call>
    <function=func_name>
    <parameter=key>value</parameter>
    </function>
    </tool_call>

线上还观察到这些变体，一并兼容：

- ``<function name="x">`` / ``<invoke name="x">`` 代替 ``<function=x>``，``<parameter name="k">`` 代替 ``<parameter=k>``
- 缺少外层 ``<tool_call>`` 或 ``</tool_call>``；缺少 ``</parameter>``（以下一个参数或函数结束为界）
- 缺少 ``<function=...>`` 开头，参数直接就是 ToolCall 的 ``call_id``/``id``、``name``、``input``
- Qwen2.5 的 JSON 写法 ``<tool_call>{"name": ..., "arguments": {...}}</tool_call>``

被截断的调用（没有 ``</function>``/``</invoke>``）不转换，避免执行半截参数。
"""

import json
import re

from .dsml import parse_value as parse_typed_value
from .dsml import to_marker, toolcall_from_params
from .utils import repair_json_string

_FUNC_OPEN = r'(?:<function\s*=\s*(?P<n1>[^>\s]+)\s*>|<(?:function|invoke)\s+name\s*=\s*"(?P<n2>[^"]*)"\s*>)'
_FUNC_CLOSE = r'</(?:function|invoke)\s*>'
_PARAM_START = r'<parameter\s*(?:=|\s+name\s*=)'

# 一个完整的函数调用，连同紧邻的 <tool_call> / </tool_call> 一起消费
UNIT_PATTERN = re.compile(
    r'(?:<tool_call>\s*)?' + _FUNC_OPEN + r'(?P<body>.*?)' + _FUNC_CLOSE + r'(?:[ \t]*\n?[ \t]*</tool_call>)?',
    re.DOTALL,
)
TOOL_CALL_PATTERN = re.compile(r'<tool_call>(?P<body>.*?)</tool_call>', re.DOTALL)
PARAM_PATTERN = re.compile(
    r'<parameter\s*=\s*(?P<p1>[^>]*)>(?P<v1>.*?)(?:</parameter\s*>|(?=' + _PARAM_START + r')|\Z)'
    r'|<parameter\s+name\s*=\s*"(?P<p2>[^"]*)"(?:\s+string\s*=\s*"(?P<s2>true|false)")?\s*>'
    r'(?P<v2>.*?)(?:</parameter\s*>|(?=' + _PARAM_START + r')|\Z)',
    re.DOTALL,
)
FENCE_PATTERN = re.compile(r'^(?P<ticks>`{3,})[^\n]*\n.*?^(?P=ticks)[ \t]*$', re.DOTALL | re.MULTILINE)
# 模型已输出标准 ToolCall 标记后，偶尔仍拖着 Qwen/豆包 的闭合标签
ORPHAN_CLOSE_PATTERN = re.compile(r'(?<=-->)(?:[ \t]*\n?[ \t]*</(?:parameter|function|invoke|tool_call|seed:tool_call)>)+')
_HINT_PATTERN = re.compile(r'<tool_call>|<function\b|<invoke\s')


def contains_qwen_tool_call(text: str) -> bool:
    return isinstance(text, str) and (_HINT_PATTERN.search(text) is not None or ORPHAN_CLOSE_PATTERN.search(text) is not None)


def _trim_wrapping_newlines(raw: str) -> str:
    """去掉 Qwen 模板带来的首尾各一个换行"""
    if raw.startswith('\n'):
        raw = raw[1:]
    if raw.endswith('\n'):
        raw = raw[:-1]
    return raw


def _parse_value(raw: str, is_string: str | None = None):
    if is_string:
        return parse_typed_value(raw, is_string)
    raw = _trim_wrapping_newlines(raw)
    text = raw.strip()
    # 只还原对象/数组；标量保持字符串，交给工具参数校验做宽松转换
    if text[:1] in '{[':
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            try:
                return json.loads(repair_json_string(text)[0])
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
    return raw


def _parse_params(body: str) -> dict:
    params = {}
    for m in PARAM_PATTERN.finditer(body):
        name = (m.group('p1') if m.group('p1') is not None else m.group('p2')).strip().strip('"\'')
        if not name:
            continue
        if m.group('p1') is not None:
            params[name] = _parse_value(m.group('v1'))
        else:
            params[name] = _parse_value(m.group('v2'), m.group('s2'))
    return params


def _load_json(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        try:
            return json.loads(repair_json_string(text)[0])
        except (json.JSONDecodeError, TypeError, ValueError):
            return None


def _tool_call_body_to_data(body: str) -> dict | None:
    """没有函数标签的 <tool_call> 块：JSON 写法，或参数直接是 ToolCall 的字段"""
    text = body.strip()
    if text.startswith('{'):
        data = _load_json(text)
        if not isinstance(data, dict) or not data.get('name'):
            return None
        args = next((data[k] for k in ('arguments', 'input', 'parameters') if k in data), {})
        if isinstance(args, str):
            args = _load_json(args) or {}
        if data['name'] == 'ToolCall':
            return data
        return toolcall_from_params(data['name'], args if isinstance(args, dict) else {})

    params = _parse_params(body)
    if not params.get('name'):
        return None
    ident = params.get('call_id') or params.get('id')
    if 'input' in params:
        tool_input = params['input']
    else:
        tool_input = {k: v for k, v in params.items() if k not in ('name', 'call_id', 'id')}
    data = {'name': params['name'], 'input': tool_input}
    if ident:
        data['id'] = ident
    return data


def convert_qwen_tool_calls(text: str) -> str:
    """把 Qwen 的工具调用转换为标准 ToolCall 标记（代码围栏内的不处理），并清理标准标记后残留的闭合标签。"""
    if not contains_qwen_tool_call(text):
        return text

    def in_fence(fences, pos):
        return any(start <= pos < end for start, end in fences)

    fences = [m.span() for m in FENCE_PATTERN.finditer(text)]

    def _replace_unit(match: re.Match) -> str:
        if in_fence(fences, match.start()):
            return match.group(0)
        name = match.group('n1') or match.group('n2')
        return to_marker(toolcall_from_params(name, _parse_params(match.group('body'))))

    converted = UNIT_PATTERN.sub(_replace_unit, text)

    # 第二遍：剩下的 <tool_call>…</tool_call>（无函数标签）。偏移变了，围栏重新计算
    fences = [m.span() for m in FENCE_PATTERN.finditer(converted)]

    def _replace_block(match: re.Match) -> str:
        if in_fence(fences, match.start()):
            return match.group(0)
        data = _tool_call_body_to_data(match.group('body'))
        return to_marker(data) if data else match.group(0)

    converted = TOOL_CALL_PATTERN.sub(_replace_block, converted)
    return ORPHAN_CLOSE_PATTERN.sub('', converted)
