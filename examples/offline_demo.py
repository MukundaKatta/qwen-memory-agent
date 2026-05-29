"""Offline, credential-free demo of qwen-memory-agent.

Runs the REAL agent + REAL persistent memory against a deterministic, memory-aware
fake Qwen client. No API key, no network.

    python examples/offline_demo.py

It shows the agent on the same incident over time:
  1. cold (no memory): tries a naive fix, which FAILS, and remembers that
  2. again: recalls the failure, tries root cause, which SUCCEEDS, and remembers it
  3. after a simulated RESTART (memory reloaded from disk): recalls the success and
     reuses it immediately
  4. a different incident: low recall, so it does not blindly reuse an unrelated fix
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_memory import ExperienceMemory, FakeQwenClient, MemoryAgent  # noqa: E402
from qwen_memory.types import Outcome  # noqa: E402


def demo_executor(task: str, approach: str):
    if approach.startswith("restart and hope"):
        return Outcome.FAILURE, "restart did not clear it"
    if approach.startswith("Reuse known-good") or "root cause" in approach:
        return Outcome.SUCCESS, "fixed via root-cause remediation"
    return Outcome.PARTIAL, "uncertain"


def make_clock():
    n = {"t": 0.0}

    def clock() -> float:
        n["t"] += 1.0
        return n["t"]

    return clock


def show(round_name: str, agent: MemoryAgent, task: str, tags) -> None:
    recalls = agent.memory.recall(task, agent.k, tags=tags)
    ans = agent.handle(task, tags=tags)
    print(f"\n--- {round_name} ---")
    print(f"task:     {task}")
    rec = ", ".join(f"{r.experience.outcome.value}@{r.score:.2f}" for r in recalls) or "(none)"
    print(f"recalled: {rec}")
    print(f"approach: {ans.approach}")
    print(f"outcome:  {ans.outcome.value}  ({ans.note})")
    print(f"used memory ids: {ans.used_memory or '[]'}")


def main() -> None:
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "experience.jsonl")

        mem = ExperienceMemory(path=path)
        agent = MemoryAgent(FakeQwenClient(), mem, executor=demo_executor, clock=make_clock())

        print("=" * 64)
        print("Same incident over time (memory accumulates and is reused)")
        print("=" * 64)
        show("R1 cold", agent, "checkout service returns 500 errors", ("ops", "checkout"))
        show("R2 learns", agent, "checkout service returns 500 errors", ("ops", "checkout"))

        # Simulate a process restart: brand-new objects, memory reloaded from disk.
        mem2 = ExperienceMemory(path=path)
        agent2 = MemoryAgent(FakeQwenClient(), mem2, executor=demo_executor, clock=make_clock())
        print(f"\n[restart] reloaded {len(mem2)} experiences from disk")
        show("R3 reuses (post-restart)", agent2, "checkout is returning 500s again", ("ops", "checkout"))
        show("R4 unrelated", agent2, "database connection pool exhausted", ("db",))

        removed = mem2.consolidate()
        print(f"\nconsolidate(): dropped {removed} duplicate (task, approach) pairs")
        print(f"stats: {mem2.stats()}")
        print("\nNote: the same naive fix is never repeated once it is known to fail,")
        print("and a known-good fix is reused instantly, even across a restart.")


if __name__ == "__main__":
    main()
