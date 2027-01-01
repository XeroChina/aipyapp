#! /usr/bin/env python3
# -*- coding: utf-8 -*-
"""各 LLM 客户端共享的 token 用量归一化模块。

各厂商的用量字段差异很大（OpenAI 的 prompt/completion_tokens 与嵌套
details、Anthropic 的 cache_creation/read_input_tokens、Gemini 的
cached_content/thoughts_token_count、Ollama 的 prompt_eval/eval_count 等）。
本模块把任意厂商的用量统一映射为下列稳定字段，使缓存与推理 token 都能落库：

- input_tokens       — 输入 token
- output_tokens      — 输出 token（含推理 token）
- total_tokens       — 本次请求总 token
- reasoning_tokens   — 推理/思考 token（output_tokens 的子集）
- cache_read_tokens  — 缓存命中输入 token（input_tokens 的子集）
- cache_write_tokens — 写入缓存的输入 token（额外计费输入）
- missing_tokens     — 无法归入输入/输出的 total 差额
"""

from collections import Counter
from typing import Any, Mapping, MutableMapping

# 计入持久化 token_usage 的字段；顺序固定，保证 task.json 输出稳定
TOKEN_USAGE_KEYS = (
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "reasoning_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
)


def _get(source: Any, *names: str) -> int:
    """返回 ``names`` 中第一个存在的整数值，均不存在时返回 0。

    兼容 dict、pydantic 模型与普通对象。
    """
    if source is None:
        return 0
    for name in names:
        if isinstance(source, Mapping):
            value = source.get(name)
        else:
            value = getattr(source, name, None)
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return 0


def normalize_usage(response: Any) -> Counter:
    """把各厂商的用量载荷归一化为统一 token 字段。

    ``response`` 可为 openai usage 对象/dict（含嵌套 prompt_tokens_details /
    completion_tokens_details）、Anthropic Usage、Gemini usage_metadata、
    Ollama 响应 dict 或 None。
    """
    prompt_details = (
        response.get("prompt_tokens_details") if isinstance(response, Mapping)
        else getattr(response, "prompt_tokens_details", None)
    )
    completion_details = (
        response.get("completion_tokens_details") if isinstance(response, Mapping)
        else getattr(response, "completion_tokens_details", None)
    )

    # 输入：OpenAI prompt_tokens / Anthropic input_tokens / Ollama prompt_eval_count
    #       / Gemini prompt_token_count
    input_tokens = _get(
        response, "prompt_tokens", "input_tokens", "prompt_eval_count", "prompt_token_count",
    )
    # 输出：OpenAI completion_tokens / Anthropic output_tokens / Ollama eval_count
    #       / Gemini candidates_token_count
    output_tokens = _get(
        response, "completion_tokens", "output_tokens", "eval_count", "candidates_token_count",
    )

    # 推理 token：先取 OpenAI 嵌套字段，再取扁平字段，最后取 Gemini thoughts
    reasoning_tokens = _get(completion_details, "reasoning_tokens", "thinking_tokens")
    if not reasoning_tokens:
        reasoning_tokens = _get(
            response, "reasoning_tokens", "thinking_tokens", "thoughts_token_count",
        )

    # 缓存读 token：OpenAI 嵌套在 prompt_tokens_details.cached_tokens，其他为扁平字段
    cache_read_tokens = _get(prompt_details, "cached_tokens")
    if not cache_read_tokens:
        cache_read_tokens = _get(
            response,
            "cache_read_input_tokens",     # Anthropic
            "prompt_cache_hit_tokens",     # DeepSeek
            "cached_content_token_count",  # Gemini
            "cache_read_tokens",           # generic
        )

    # 缓存写 token（写入缓存/未命中部分）
    cache_write_tokens = _get(
        response,
        "cache_creation_input_tokens",  # Anthropic
        "prompt_cache_miss_tokens",     # DeepSeek
        "cache_write_input_tokens",     # generic
        "cache_write_tokens",
    )

    total_tokens = _get(response, "total_tokens", "total_token_count")
    if not total_tokens:
        total_tokens = input_tokens + output_tokens

    return Counter({
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "reasoning_tokens": reasoning_tokens,
        "cache_read_tokens": cache_read_tokens,
        "cache_write_tokens": cache_write_tokens,
        "missing_tokens": total_tokens - input_tokens - output_tokens,
    })


def merge_token_usage(target: MutableMapping[str, int], usage: Mapping[str, Any]) -> None:
    """把 ``usage`` 中的 token 字段累加到 ``target``。

    只累加归一化 token 字段，忽略 time/retries 等诊断信息。
    """
    for key in TOKEN_USAGE_KEYS:
        value = usage.get(key, 0)
        if value is None:
            continue
        try:
            target[key] = int(target.get(key, 0) or 0) + int(value)
        except (TypeError, ValueError):
            continue


def empty_token_usage() -> dict[str, int]:
    """返回一份全部字段为 0 的 token 用量记录。"""
    return {key: 0 for key in TOKEN_USAGE_KEYS}


def ensure_token_usage(record: Mapping[str, Any] | None) -> dict[str, int]:
    """返回 ``record`` 的副本，缺失字段补 0（兼容旧版 task.json）。"""
    result = empty_token_usage()
    if not record:
        return result
    for key in TOKEN_USAGE_KEYS:
        try:
            result[key] = int(record.get(key, result[key]) or 0)
        except (TypeError, ValueError):
            result[key] = 0
    return result
