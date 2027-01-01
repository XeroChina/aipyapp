#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Step.run must honour Task.stop() between rounds (xero4).

aipy's ``Stoppable.stop()`` only sets an event flag; before xero4 nothing in
task/step/toolcalls checked it, so a cancel request had no effect and clients
(SIGKILL anyway) lost all progress.  These tests pin the new behaviour:
``Step.run`` checks ``task.is_stopped()`` at the top of every round, emits
``task_stopped`` and returns immediately without issuing another LLM request.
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
    max_rounds = 5

    def __init__(self, stopped: bool = False):
        super().__init__()
        if stopped:
            self.stop()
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


def _make_step(task: _FakeTask) -> Step:
    initial = ChatMessage(id="inst-1", message=UserMessage(content="do the thing"))
    data = StepData(initial_instruction=initial, instruction="do the thing")
    step = Step(task, data)
    # Errors has __len__, so an empty Errors is falsy and the round would end
    # naturally; one parse error forces the loop to ask for another round.
    errs = Errors()
    errs.add("model reply was not parseable")
    response = Response(message=ChatMessage(id="assistant-1"), errors=errs)
    calls = []

    def _request(user_message):
        calls.append(user_message)
        return response

    step.request = _request
    step.process = lambda resp: None
    return step, calls, response


def test_step_stops_before_first_round() -> None:
    task = _FakeTask(stopped=True)
    step, calls, _ = _make_step(task)

    result = step.run()

    assert result is None
    assert calls == []
    assert len(step["rounds"]) == 0
    stopped = task.events_named("task_stopped")
    assert len(stopped) == 1
    assert stopped[0]["rounds"] == 0


def test_step_stops_between_rounds() -> None:
    task = _FakeTask(stopped=False)
    step, calls, response = _make_step(task)

    # First round returns a response with parse errors -> system feedback is
    # produced -> the loop wants a second round.  Stop arrives in between.
    original_request = step.request

    def _request(user_message):
        out = original_request(user_message)
        task.stop()
        return out

    step.request = _request

    result = step.run()

    assert result is response
    assert len(calls) == 1, "no further LLM request after stop"
    assert len(step["rounds"]) == 1
    stopped = task.events_named("task_stopped")
    assert len(stopped) == 1
    assert stopped[0]["rounds"] == 1


def test_task_is_usable_again_after_reset() -> None:
    """Stop flag is cleared by reset(), so the next turn runs normally."""
    task = _FakeTask(stopped=True)
    step, calls, _ = _make_step(task)

    assert step.run() is None
    assert calls == []

    task.reset()
    task2 = _FakeTask(stopped=False)
    task2.reset()
    step2, calls2, _ = _make_step(task2)
    step2.run()
    assert len(calls2) >= 1
