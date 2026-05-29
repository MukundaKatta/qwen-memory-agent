"""Tests for ExperienceMemory: recall, persistence, consolidation, stats."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_memory import ExperienceMemory  # noqa: E402
from qwen_memory.types import Experience, Outcome  # noqa: E402


def exp(task, approach, outcome=Outcome.SUCCESS, tags=(), ts=0.0):
    return Experience(task=task, approach=approach, outcome=outcome, tags=list(tags), ts=ts)


def test_recall_ranks_by_similarity():
    m = ExperienceMemory()
    m.add(exp("checkout returns 500 errors", "rollback deploy", tags=("ops",), ts=1))
    m.add(exp("payments latency spike", "scale up", tags=("ops",), ts=2))
    m.add(exp("user forgot password", "send reset email", tags=("support",), ts=3))
    hits = m.recall("checkout is throwing 500 errors", k=2)
    assert hits, "expected at least one recall"
    assert hits[0].experience.approach == "rollback deploy"
    assert hits[0].score >= hits[-1].score


def test_recall_respects_k():
    m = ExperienceMemory()
    for i in range(5):
        m.add(exp(f"checkout error variant {i}", f"fix {i}", tags=("ops",), ts=i))
    assert len(m.recall("checkout error", k=3)) == 3


def test_tag_overlap_boosts_score():
    m = ExperienceMemory()
    m.add(exp("disk pressure high", "expand volume", tags=("ops",), ts=1))
    with_tag = m.recall("disk pressure high", k=1, tags=("ops",))[0].score
    without = m.recall("disk pressure high", k=1)[0].score
    assert with_tag >= without


def test_persistence_across_reload(tmp_path):
    p = str(tmp_path / "mem.jsonl")
    m = ExperienceMemory(path=p)
    m.add(exp("checkout 500s", "rollback", outcome=Outcome.SUCCESS, tags=("ops",), ts=1))
    m.add(exp("oom in worker", "raise memory", outcome=Outcome.FAILURE, tags=("ops",), ts=2))
    # Fresh instance from the same file == survives a restart.
    m2 = ExperienceMemory(path=p)
    assert len(m2) == 2
    hits = m2.recall("checkout returning 500s", k=1)
    assert hits[0].experience.approach == "rollback"
    assert hits[0].experience.outcome is Outcome.SUCCESS


def test_consolidate_dedups_keeping_latest(tmp_path):
    p = str(tmp_path / "mem.jsonl")
    m = ExperienceMemory(path=p)
    m.add(exp("checkout 500s", "rollback", outcome=Outcome.FAILURE, ts=1))
    m.add(exp("checkout 500s", "rollback", outcome=Outcome.SUCCESS, ts=2))  # same (task, approach)
    m.add(exp("checkout 500s", "restart", outcome=Outcome.PARTIAL, ts=3))
    removed = m.consolidate()
    assert removed == 1
    assert len(m) == 2
    # latest verdict for (checkout 500s, rollback) is SUCCESS
    rollback = [e for e in m.all() if e.approach == "rollback"][0]
    assert rollback.outcome is Outcome.SUCCESS
    # and it survives reload
    assert len(ExperienceMemory(path=p)) == 2


def test_stats():
    m = ExperienceMemory()
    m.add(exp("a", "x", outcome=Outcome.SUCCESS, tags=("ops",), ts=1))
    m.add(exp("b", "y", outcome=Outcome.FAILURE, tags=("ops", "db"), ts=2))
    s = m.stats()
    assert s["count"] == 2
    assert s["success_rate"] == 0.5
    assert ("ops", 2) in s["top_tags"]
