"""ExperienceMemory: a durable, append-only store the agent learns from.

Experiences persist to a JSONL file, so memory survives restarts and accumulates
across runs. `recall` retrieves the most similar past experiences for a new task;
`consolidate` dedups repeated (task, approach) pairs keeping the latest outcome;
`stats` summarizes what the agent has learned.
"""

from __future__ import annotations

import json
import os
from typing import Callable, Optional

from .similarity import similarity
from .types import Experience, Outcome, Recall

Scorer = Callable[[str, Experience], float]


def _default_scorer(task: str, exp: Experience) -> float:
    return similarity(task, exp.task, (), tuple(exp.tags))


class ExperienceMemory:
    def __init__(self, path: Optional[str] = None, scorer: Scorer = _default_scorer) -> None:
        self.path = path
        self.scorer = scorer
        self._items: list[Experience] = []
        if path and os.path.exists(path):
            self._load()

    def _load(self) -> None:
        assert self.path is not None
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self._items.append(Experience.from_dict(json.loads(line)))

    def _rewrite(self) -> None:
        assert self.path is not None
        with open(self.path, "w", encoding="utf-8") as f:
            for e in self._items:
                f.write(json.dumps(e.to_dict()) + "\n")

    def add(self, exp: Experience) -> Experience:
        self._items.append(exp)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(exp.to_dict()) + "\n")
        return exp

    def all(self) -> list[Experience]:
        return list(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def recall(
        self,
        task: str,
        k: int = 3,
        tags: Optional[tuple[str, ...]] = None,
        min_score: float = 0.0,
    ) -> list[Recall]:
        out: list[Recall] = []
        want_tags = {t.lower() for t in (tags or ())}
        for e in self._items:
            score = self.scorer(task, e)
            if want_tags:
                overlap = len(want_tags & {t.lower() for t in e.tags})
                score = min(1.0, score + 0.1 * overlap)
            if score > min_score:
                out.append(Recall(experience=e, score=score))
        out.sort(key=lambda r: r.score, reverse=True)
        return out[:k]

    def consolidate(self) -> int:
        """Dedup repeated (task, approach) pairs, keeping the latest by ts.

        Returns how many duplicates were dropped. This is the 'accumulate, do not
        hoard' step: many identical attempts collapse to the newest verdict.
        """
        best: dict[tuple[str, str], Experience] = {}
        for e in self._items:
            key = (e.task, e.approach)
            cur = best.get(key)
            if cur is None or e.ts >= cur.ts:
                best[key] = e
        removed = len(self._items) - len(best)
        self._items = sorted(best.values(), key=lambda e: e.ts)
        if self.path:
            self._rewrite()
        return removed

    def stats(self) -> dict[str, object]:
        n = len(self._items)
        succ = sum(1 for e in self._items if e.outcome is Outcome.SUCCESS)
        tag_counts: dict[str, int] = {}
        for e in self._items:
            for t in e.tags:
                tag_counts[t] = tag_counts.get(t, 0) + 1
        top = sorted(tag_counts.items(), key=lambda kv: kv[1], reverse=True)[:5]
        return {"count": n, "success_rate": round(succ / n, 3) if n else 0.0, "top_tags": top}
