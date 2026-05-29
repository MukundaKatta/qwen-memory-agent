"""Qwen Cloud client plus an offline fake, both exposing `propose(task, recalls)`.

The live client sends the recalled past experiences to a Qwen model through the
DashScope OpenAI-compatible endpoint and returns the proposed approach. The fake
is a deterministic, memory-aware responder so the demo and tests run offline and
visibly show recall changing the agent's behavior.
"""

from __future__ import annotations

import os
from typing import Callable

from .types import Outcome, Recall

DASHSCOPE_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen-plus"

MEMORY_SYSTEM = (
    "You are an agent with long-term memory. You are given relevant past experiences "
    "(task, approach, outcome). Propose the best approach for the new task: reuse what "
    "succeeded before, avoid what failed, and say briefly why. Keep it to one or two lines."
)


def _format_recalls(recalls: list[Recall]) -> str:
    if not recalls:
        return "(no relevant past experience)"
    return "\n".join(
        f"- task: {r.experience.task} | approach: {r.experience.approach} "
        f"| outcome: {r.experience.outcome.value} (similarity {r.score:.2f})"
        for r in recalls
    )


class QwenClient:
    """Live Qwen Cloud client via the DashScope OpenAI-compatible API."""

    def __init__(self, model: str = DEFAULT_MODEL, api_key: str | None = None, base_url: str = DASHSCOPE_BASE_URL) -> None:
        from openai import OpenAI  # optional dependency; only for live runs

        key = api_key or os.environ.get("DASHSCOPE_API_KEY")
        if not key:
            raise RuntimeError("set DASHSCOPE_API_KEY or pass api_key to use the live Qwen client")
        self.model = model
        self._client = OpenAI(api_key=key, base_url=base_url)

    def propose(self, task: str, recalls: list[Recall]) -> str:
        messages = [
            {"role": "system", "content": MEMORY_SYSTEM},
            {
                "role": "user",
                "content": f"Relevant past experience:\n{_format_recalls(recalls)}\n\nNew task: {task}\n\nProposed approach:",
            },
        ]
        resp = self._client.chat.completions.create(model=self.model, messages=messages)
        return (resp.choices[0].message.content or "").strip()


def memory_aware_responder(task: str, recalls: list[Recall]) -> str:
    """Deterministic stand-in for a Qwen model that actually uses memory.

    Reuses a recalled SUCCESS, avoids a recalled FAILURE, otherwise tries a naive
    first attempt. This makes the offline demo show learning over time.
    """
    for r in recalls:
        if r.experience.outcome is Outcome.SUCCESS:
            return f"Reuse known-good approach from memory: {r.experience.approach}"
    if any(r.experience.outcome is Outcome.FAILURE for r in recalls):
        return "A prior attempt failed; investigate root cause, then apply a targeted fix"
    return "restart and hope it clears"


class FakeQwenClient:
    """Offline client. Default responder is memory-aware; pass your own for tests."""

    def __init__(self, responder: Callable[[str, list[Recall]], str] | None = None) -> None:
        self.responder = responder or memory_aware_responder

    def propose(self, task: str, recalls: list[Recall]) -> str:
        return self.responder(task, recalls)
