#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""DeepSeek DSML 工具调用兼容。

DeepSeek 有时不按 aipy 约定输出 ``<!-- ToolCall: {...} -->``，而是退化成自家的 DSML 文本::

    <｜｜DSML｜｜ calls>
    <｜｜DSML｜｜ invoke name="ToolCall">
    <｜｜DSML｜｜ parameter name="id" string="true">search_2</｜｜DSML｜｜ parameter>
    <｜｜DSML｜｜ parameter name="input" string="false">{"a": 1}</｜｜DSML｜｜ parameter>
    </｜｜DSML｜｜ invoke>
    </｜｜DSML｜｜ calls>

这里在消息入库前把它规范化为标准 ToolCall 标记，后续解析/压缩/回放无需感知 DSML。
"""

import json
import re
from typing import Any

from .utils import repair_json_string

_BARS = r'[｜|]+'
_OPEN = rf'<[ \t]*{_BARS}[ \t]*DSML[ \t]*{_BARS}[ \t]*'
_CLOSE = rf'</[ \t]*{_BARS}[ \t]*DSML[ \t]*{_BARS}[ \t]*'
# vLLM deepseek_v4/v4.1: <｜DSML｜tool_calls> / <｜DSML｜ calls>，以及线上出现过的 toolcalls、tool 变体
_CALLS = r'(?:(?:function_|tool_)?calls|toolcalls|tool)'

ANY_TAG_PATTERN = re.compile(_OPEN.replace('<', '</?', 1) + r'[A-Za-z_]+')
INVOKE_OPEN_PATTERN = re.compile(_OPEN + r'invoke\b')
# calls 包装标签可有可无（vLLM 允许直接出现 invoke，也允许缺少结尾标签），转换后统一去掉
WRAPPER_OPEN_PATTERN = re.compile(_OPEN + _CALLS + r'[ \t]*>[ \t]*\n?')
WRAPPER_CLOSE_PATTERN = re.compile(r'\n?[ \t]*' + _CLOSE + _CALLS + r'[ \t]*>')
# 模型已按标准格式输出 ToolCall 标记后，偶尔还会拖着 DSML 的闭合标签尾巴，连同前面的换行一起去掉
ORPHAN_CLOSE_PATTERN = re.compile(r'(?:\n?[ \t]*' + _CLOSE + r'[A-Za-z_]+[ \t]*>)+')
INVOKE_PATTERN = re.compile(
    _OPEN + r'invoke\s+name\s*=\s*"(?P<name>[^"]*)"\s*>(?P<body>.*?)' + _CLOSE + r'invoke\s*>',
    re.DOTALL,
)
# 参数值在闭合标签、下一个参数起始处、或 invoke 结束处结束（模型偶尔漏掉 </parameter>）
PARAM_PATTERN = re.compile(
    _OPEN + r'parameter\s+name\s*=\s*"(?P<name>[^"]*)"(?:\s+string\s*=\s*"(?P<string>true|false)")?\s*>'
    r'(?P<value>.*?)(?:' + _CLOSE + r'parameter\s*>|(?=' + _OPEN + r'parameter\s+name\s*=)|\Z)',
    re.DOTALL,
)


def contains_dsml(text: str) -> bool:
    return isinstance(text, str) and bool(ANY_TAG_PATTERN.search(text))


def parse_value(raw: str, is_string: str | None) -> Any:
    if is_string == 'true':
        return raw
    text = raw.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    try:
        repaired, _, _ = repair_json_string(text)
        return json.loads(repaired)
    except (json.JSONDecodeError, TypeError, ValueError):
        # 无法解析时保留原文，由后续校验报错反馈给模型
        return raw if is_string is None else text


def _unwrap_nested_input(params: dict) -> dict:
    """兼容模型在 <invoke name="Tool"> 内误用 <parameter name="input"> 包裹参数的写法。"""
    if 'input' not in params:
        return params
    raw_input = params['input']
    unwrapped = parse_value(raw_input, None) if isinstance(raw_input, str) else raw_input
    if not isinstance(unwrapped, dict):
        return params
    merged = {k: v for k, v in params.items() if k != 'input'}
    merged.update(unwrapped)
    return merged


def toolcall_from_params(name: str, params: dict) -> dict:
    """invoke/function 名 + 参数 -> ToolCall 数据；名为 ToolCall 时参数就是 id/name/input 本身"""
    if name == 'ToolCall':
        return {key: params[key] for key in ('id', 'name', 'input') if key in params}
    return {'name': name, 'input': _unwrap_nested_input(params)}


def _invoke_to_toolcall(name: str, body: str) -> dict:
    params = {m.group('name'): parse_value(m.group('value'), m.group('string')) for m in PARAM_PATTERN.finditer(body)}
    return toolcall_from_params(name, params)


def to_marker(data: dict) -> str:
    # 避免参数里的 "-->" 提前结束 HTML 注释标记
    payload = json.dumps(data, ensure_ascii=False).replace('-->', '--\\u003e')
    return f'<!-- ToolCall: {payload} -->'


def convert_dsml_tool_calls(text: str) -> str:
    """把完整的 DSML invoke 转换为标准 ToolCall 标记，并清理 calls 包装标签和残留的闭合标签。

    calls 包装标签可缺省；被截断的 invoke（缺少 </invoke>）整体原样保留。
    """
    if not contains_dsml(text):
        return text

    converted = INVOKE_PATTERN.sub(lambda m: to_marker(_invoke_to_toolcall(m.group('name'), m.group('body'))), text)
    if INVOKE_OPEN_PATTERN.search(converted):
        # 仍有未闭合的 invoke（被截断），不动它的内部标签
        return converted
    converted = WRAPPER_CLOSE_PATTERN.sub('', WRAPPER_OPEN_PATTERN.sub('', converted))
    return ORPHAN_CLOSE_PATTERN.sub('', converted)
