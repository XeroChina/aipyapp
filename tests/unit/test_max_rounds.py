#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Step.run must emit ``max_rounds_reached`` when it runs out of rounds (xero5).

Before xero5 the ``while len(rounds) < max_rounds`` loop simply stopped when
the budget was exhausted — indistinguishable from "task finished".  The event
is only emitted on exhaustion, not on natural completion or on stop().
"""

import pytest

from aipyapp.aipy.step import Step, StepData
from aipyapp.aipy.response import Response
from aipyapp.aipy.chat import ChatMessage
from aipyapp.aipy.types import Errors
from aipyapp.llm import UserMessage
from aipyapp.interface import Stoppable


class _Storage:
    def store(self, msg):
        return msg if isinstance(msg, ChatMessage) else ChatMessage(id="stored", message=msg)


class _Prompts:
    def get_parse_error_prompt(self, errors):
        return "parse error, retry"


class _FakeTask(Stoppable):
    def __init__(self, max_rounds: int = 2):
        super().__init__()
        self.max_rounds = max_rounds
        self.steps = []
        self.events = []
        self.context_manager = object()
        self.message_storage = _Storage()
        self.prompts = _Prompts()

    def get_logger(self, name):
        from loguru import logger

        return logger.bind(step=name)

    def emit(self, event_name, **kwargs):
        self.events.append((event_name, kwargs))
        return None

    def events_named(self, name):
        return [kw for n, kw in self.events if n == name]


def _parse_error_response():
    errs = Errors()
    errs.add("model reply was not parseable")
    return Response(message=ChatMessage(id="assistant-1"), errors=errs)


def _clean_response():
    return Response(message=ChatMessage(id="assistant-2"), errors=Errors())


def _make_step(task, response, on_request=None):
    initial = ChatMessage(id="inst-1", message=UserMessage(content="do the thing"))
    data = StepData(initial_instruction=initial, instruction="do the thing")
    step = Step(task, data)
    calls = []

    def _request(user_message):
        calls.append(user_message)
        if on_request is not None:
            on_request()
        return response

    step.request = _request
    step.process = lambda resp: None
    return step, calls


def test_max_rounds_exhausted_emits_event() -> None:
    task = _FakeTask(max_rounds=2)
    step, calls = _make_step(task, _parse_error_response())

    step.run()

    assert len(calls) == 2, "ran exactly max_rounds"
    assert len(step["rounds"]) == 2
    events = task.events_named("max_rounds_reached")
    assert len(events) == 1
    assert events[0]["rounds"] == 2
    assert events[0]["max_rounds"] == 2
    assert task.events_named("task_stopped") == []


def test_natural_completion_does_not_emit_max_rounds() -> None:
    task = _FakeTask(max_rounds=5)
    step, calls = _make_step(task, _clean_response())

    step.run()

    assert len(calls) == 1
    assert task.events_named("max_rounds_reached") == []


def test_stop_before_limit_does_not_emit_max_rounds() -> None:
    task = _FakeTask(max_rounds=5)
    step, calls = _make_step(task, _parse_error_response(), on_request=task.stop)

    step.run()

    assert len(calls) == 1
    assert len(task.events_named("task_stopped")) == 1
    assert task.events_named("max_rounds_reached") == []
