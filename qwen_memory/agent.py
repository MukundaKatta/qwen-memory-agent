"""MemoryAgent: recall -> propose (Qwen) -> act -> record.

Every task the agent handles becomes a new Experience appended to memory, so the
agent accumulates experience and gets better at recurring problems over time and
across restarts. Execution is an injected callable, so the loop is testable and
you can wire it to real tools.
"""

from __future__ import annotations

import time
from typing import Callable, Optional, Protocol

from .memory import ExperienceMemory
from .types import Experience, MemoryAnswer, Outcome, Recall

# (task, approach) -> (outcome, note)
Executor = Callable[[str, str], "tuple[Outcome, str]"]


class _Proposer(Protocol):
    def propose(self, task: str, recalls: list[Recall]) -> str: ...


def default_executor(task: str, approach: str) -> tuple[Outcome, str]:
    """Optimistic stub: a remembered good approach succeeds; a naive one is partial."""
    if approach.startswith("Reuse known-good"):
        return Outcome.SUCCESS, "applied remembered fix"
    return Outcome.PARTIAL, "first-time approach, outcome uncertain"


class MemoryAgent:
    def __init__(
        self,
        client: _Proposer,
        memory: ExperienceMemory,
        executor: Optional[Executor] = None,
        k: int = 3,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.client = client
        self.memory = memory
        self.executor = executor or default_executor
        self.k = k
        self.clock = clock

    def handle(self, task: str, tags: tuple[str, ...] = ()) -> MemoryAnswer:
        recalls = self.memory.recall(task, self.k, tags=tags)
        approach = self.client.propose(task, recalls).strip()
        outcome, note = self.executor(task, approach)
        self.memory.add(
            Experience(task=task, approach=approach, outcome=outcome, tags=list(tags), note=note, ts=self.clock())
        )
        return MemoryAnswer(
            task=task,
            approach=approach,
            outcome=outcome,
            used_memory=[r.experience.id for r in recalls],
            note=note,
        )
