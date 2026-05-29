"""Typed primitives for the experience memory. Closed enums + dataclasses."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Outcome(str, Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    PARTIAL = "partial"
    UNKNOWN = "unknown"


@dataclass
class Experience:
    """One thing the agent tried and what came of it. The unit of memory."""

    task: str
    approach: str
    outcome: Outcome
    tags: list[str] = field(default_factory=list)
    note: str = ""
    ts: float = 0.0
    id: str = ""

    def __post_init__(self) -> None:
        if not self.id:
            blob = f"{self.task}||{self.approach}||{self.ts}".encode("utf-8")
            self.id = hashlib.sha1(blob).hexdigest()[:12]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["outcome"] = self.outcome.value
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Experience":
        return cls(
            task=d["task"],
            approach=d["approach"],
            outcome=Outcome(d.get("outcome", "unknown")),
            tags=list(d.get("tags", [])),
            note=d.get("note", ""),
            ts=float(d.get("ts", 0.0)),
            id=d.get("id", ""),
        )


@dataclass
class Recall:
    experience: Experience
    score: float


@dataclass
class MemoryAnswer:
    task: str
    approach: str
    outcome: Outcome
    used_memory: list[str] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["outcome"] = self.outcome.value
        return d
