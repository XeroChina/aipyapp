#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Shared LLM capability helpers used across the agent engine."""

from __future__ import annotations

from ..llm import ModelCapability

# Models known not to support function calling.
_UNSUPPORTED_FUNCTION_CALLING_MODELS = {'deepseek-v3.2-speciale'}


def supports_function_calling(client_manager, client=None, model=None) -> bool:
    """Return True if the given LLM client supports function calling.

    Encapsulates the shared capability logic: trust config, model name,
    blacklist, and the ``ModelCapability.FUNCTION_CALLING`` capability.

    Args:
        client_manager: A ``ClientManager`` used to look up model info.
        client: The LLM client to inspect. Defaults to the manager's current
            client when omitted.
        model: Optional explicit model name. Defaults to the client's model.

    Note:
        Feature-gate checks (e.g. the ``openai_call`` feature) are intentionally
        left to the caller, since Q&A mode does not require them.
    """
    client = client or client_manager.current
    if not client:
        return False

    if client.config.type == 'trust':
        return True

    model = model or client.model
    if not model:
        return False

    model_name = model.lower().rsplit('/', 1)[-1]
    if model_name in _UNSUPPORTED_FUNCTION_CALLING_MODELS:
        return False

    model_info = client_manager.get_model_info(model_name)
    if not model_info:
        # Unknown model — optimistically assume support.
        return True

    return ModelCapability.FUNCTION_CALLING in model_info.capabilities
