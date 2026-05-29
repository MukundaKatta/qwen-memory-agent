"""Lightweight, dependency-free similarity for recall.

Token-overlap (Jaccard) on the task text plus a small bonus for shared tags.
Good enough to retrieve relevant past experience without an embedding model;
swap in a real embedding scorer by passing your own callable to ExperienceMemory.
"""

from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9]+")
# Very common words that should not drive similarity.
_STOP = frozenset(
    "the a an is are to of and or in on for with my our your it this that be as at by".split()
)


def tokens(text: str) -> set[str]:
    return {t for t in _WORD.findall(text.lower()) if t not in _STOP}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def similarity(
    task_a: str,
    task_b: str,
    tags_a: tuple[str, ...] = (),
    tags_b: tuple[str, ...] = (),
) -> float:
    base = jaccard(tokens(task_a), tokens(task_b))
    ta = {t.lower() for t in tags_a}
    tb = {t.lower() for t in tags_b}
    tag_bonus = 0.25 * (len(ta & tb) / len(ta | tb)) if (ta and tb) else 0.0
    return min(1.0, base + tag_bonus)
