"""Tests for MemoryAgent: it records experience and recall changes its behavior.

Uses the standard-library ``unittest`` so the suite runs with zero third-party
dependencies:

    python -m unittest discover -s tests
"""

import sys
import tempfile
import unittest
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


class AgentTests(unittest.TestCase):
    def test_handle_records_experience(self):
        m = ExperienceMemory()
        agent = MemoryAgent(FakeQwenClient(), m, executor=demo_executor, clock=make_clock())
        ans = agent.handle("checkout 500s", tags=("ops",))
        self.assertEqual(len(m), 1)
        self.assertEqual(ans.used_memory, [])  # nothing to recall on the first task

    def test_learns_from_failure_then_succeeds(self):
        m = ExperienceMemory()
        agent = MemoryAgent(FakeQwenClient(), m, executor=demo_executor, clock=make_clock())
        first = agent.handle("checkout 500s", tags=("ops",))
        self.assertIs(first.outcome, Outcome.FAILURE)  # naive "restart and hope"
        second = agent.handle("checkout 500s", tags=("ops",))
        # recalled the failure -> different approach -> success
        self.assertIs(second.outcome, Outcome.SUCCESS)
        self.assertTrue(second.used_memory, "second attempt should have recalled the first")

    def test_reuses_success_across_restart(self):
        with tempfile.TemporaryDirectory() as d:
            p = str(Path(d) / "mem.jsonl")
            m = ExperienceMemory(path=p)
            agent = MemoryAgent(FakeQwenClient(), m, executor=demo_executor, clock=make_clock())
            agent.handle("checkout 500s", tags=("ops",))   # fail
            agent.handle("checkout 500s", tags=("ops",))   # learn -> success recorded

            # Restart: reload memory from disk into fresh objects.
            m2 = ExperienceMemory(path=p)
            agent2 = MemoryAgent(FakeQwenClient(), m2, executor=demo_executor, clock=make_clock())
            ans = agent2.handle("checkout returning 500s again", tags=("ops",))
            self.assertTrue(ans.approach.startswith("Reuse known-good"))
            self.assertIs(ans.outcome, Outcome.SUCCESS)
            self.assertTrue(ans.used_memory)

    def test_unrelated_task_does_not_reuse(self):
        m = ExperienceMemory()
        agent = MemoryAgent(FakeQwenClient(), m, executor=demo_executor, clock=make_clock())
        agent.handle("checkout 500s", tags=("ops",))
        agent.handle("checkout 500s", tags=("ops",))  # records a success
        ans = agent.handle("translate this document to French", tags=("nlp",))
        # No relevant memory -> should not reuse the checkout fix
        self.assertFalse(ans.approach.startswith("Reuse known-good"))

    def test_answer_round_trips_to_dict(self):
        m = ExperienceMemory()
        agent = MemoryAgent(FakeQwenClient(), m, executor=demo_executor, clock=make_clock())
        ans = agent.handle("checkout 500s", tags=("ops",))
        d = ans.to_dict()
        # Outcome is serialized to its string value, not the enum object.
        self.assertEqual(d["outcome"], ans.outcome.value)
        self.assertEqual(d["task"], "checkout 500s")


if __name__ == "__main__":
    unittest.main()
