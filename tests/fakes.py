"""A scripted stand-in for the chat model, so graph tests need no network."""
from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest


@contextmanager
def use_llm(fake):
    """Make every node (which calls `agent.llm.get_llm()`) get `fake` instead."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("agent.llm.get_llm", lambda: fake)
        yield fake


class FakeLLM:
    """Returns queued outputs per schema name; records every prompt it was sent.

        FakeLLM({"Plan": [Plan(...)], "CodeOutput": [CodeOutput(...), ...]},
                report="## Answer\\n...")

    A queue entry may be an exception instance, which is raised instead.
    """

    def __init__(self, structured: dict[str, list], report: str = "## Answer\nFake."):
        self.structured = {name: list(queue) for name, queue in structured.items()}
        # a string is returned every time; a list is consumed one per call
        self.report = report
        self.calls: list[tuple[str, list]] = []

    def with_structured_output(self, schema, **kwargs):
        fake = self

        class _Runnable:
            def invoke(self, messages):
                fake.calls.append((schema.__name__, messages))
                queue = fake.structured.get(schema.__name__)
                if not queue:
                    raise AssertionError(f"FakeLLM has no more {schema.__name__} outputs")
                item = queue.pop(0)
                if isinstance(item, BaseException):
                    raise item
                return item

        return _Runnable()

    def invoke(self, messages):
        self.calls.append(("report", messages))
        if isinstance(self.report, list):
            if not self.report:
                raise AssertionError("FakeLLM has no more report outputs")
            return SimpleNamespace(content=self.report.pop(0))
        return SimpleNamespace(content=self.report)

    def prompts_for(self, name: str) -> list[str]:
        """The human message of every call made for `name`."""
        return [messages[-1][1] for called, messages in self.calls if called == name]
