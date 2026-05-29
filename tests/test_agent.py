"""Tests for MemoryAgent: it records experience and recall changes its behavior."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_memory import ExperienceMemory, FakeQwenClient, MemoryAgent  # noqa: E402
from qwen_memory.types import Outcome  # noqa: E402


def demo_executor(task, approach):
    if approach.startswith("restart and hope"):
        return Outcome.FAILURE, "restart did not clear it"
    if approach.startswith("Reuse known-good") or "root cause" in approach:
        return Outcome.SUCCESS, "fixed via root cause"
    return Outcome.PARTIAL, "uncertain"


def make_clock():
    n = {"t": 0.0}

    def clock():
        n["t"] += 1.0
        return n["t"]

    return clock


def test_handle_records_experience():
    m = ExperienceMemory()
    agent = MemoryAgent(FakeQwenClient(), m, executor=demo_executor, clock=make_clock())
    ans = agent.handle("checkout 500s", tags=("ops",))
    assert len(m) == 1
    assert ans.used_memory == []  # nothing to recall on the first task


def test_learns_from_failure_then_succeeds():
    m = ExperienceMemory()
    agent = MemoryAgent(FakeQwenClient(), m, executor=demo_executor, clock=make_clock())
    first = agent.handle("checkout 500s", tags=("ops",))
    assert first.outcome is Outcome.FAILURE  # naive "restart and hope"
    second = agent.handle("checkout 500s", tags=("ops",))
    # recalled the failure -> different approach -> success
    assert second.outcome is Outcome.SUCCESS
    assert second.used_memory, "second attempt should have recalled the first"


def test_reuses_success_across_restart(tmp_path):
    p = str(tmp_path / "mem.jsonl")
    m = ExperienceMemory(path=p)
    agent = MemoryAgent(FakeQwenClient(), m, executor=demo_executor, clock=make_clock())
    agent.handle("checkout 500s", tags=("ops",))   # fail
    agent.handle("checkout 500s", tags=("ops",))   # learn -> success recorded

    # Restart: reload memory from disk into fresh objects.
    m2 = ExperienceMemory(path=p)
    agent2 = MemoryAgent(FakeQwenClient(), m2, executor=demo_executor, clock=make_clock())
    ans = agent2.handle("checkout returning 500s again", tags=("ops",))
    assert ans.approach.startswith("Reuse known-good")
    assert ans.outcome is Outcome.SUCCESS
    assert ans.used_memory


def test_unrelated_task_does_not_reuse():
    m = ExperienceMemory()
    agent = MemoryAgent(FakeQwenClient(), m, executor=demo_executor, clock=make_clock())
    agent.handle("checkout 500s", tags=("ops",))
    agent.handle("checkout 500s", tags=("ops",))  # records a success
    ans = agent.handle("translate this document to French", tags=("nlp",))
    # No relevant memory -> should not reuse the checkout fix
    assert not ans.approach.startswith("Reuse known-good")
