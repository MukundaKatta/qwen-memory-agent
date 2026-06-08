"""Tests for ExperienceMemory: recall, persistence, consolidation, stats.

Uses the standard-library ``unittest`` so the suite runs with zero third-party
dependencies:

    python -m unittest discover -s tests
"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_memory import ExperienceMemory  # noqa: E402
from qwen_memory.types import Experience, Outcome  # noqa: E402


def exp(task, approach, outcome=Outcome.SUCCESS, tags=(), ts=0.0):
    return Experience(task=task, approach=approach, outcome=outcome, tags=list(tags), ts=ts)


class RecallTests(unittest.TestCase):
    def test_recall_ranks_by_similarity(self):
        m = ExperienceMemory()
        m.add(exp("checkout returns 500 errors", "rollback deploy", tags=("ops",), ts=1))
        m.add(exp("payments latency spike", "scale up", tags=("ops",), ts=2))
        m.add(exp("user forgot password", "send reset email", tags=("support",), ts=3))
        hits = m.recall("checkout is throwing 500 errors", k=2)
        self.assertTrue(hits, "expected at least one recall")
        self.assertEqual(hits[0].experience.approach, "rollback deploy")
        self.assertGreaterEqual(hits[0].score, hits[-1].score)

    def test_recall_respects_k(self):
        m = ExperienceMemory()
        for i in range(5):
            m.add(exp(f"checkout error variant {i}", f"fix {i}", tags=("ops",), ts=i))
        self.assertEqual(len(m.recall("checkout error", k=3)), 3)

    def test_recall_filters_by_min_score(self):
        m = ExperienceMemory()
        m.add(exp("checkout returns 500 errors", "rollback deploy", tags=("ops",), ts=1))
        m.add(exp("completely unrelated topic about gardening", "water plants", ts=2))
        hits = m.recall("checkout 500 errors", k=5, min_score=0.1)
        self.assertTrue(hits)
        self.assertTrue(all(h.score > 0.1 for h in hits))
        self.assertNotIn("water plants", [h.experience.approach for h in hits])

    def test_tag_overlap_boosts_score(self):
        m = ExperienceMemory()
        m.add(exp("disk pressure high", "expand volume", tags=("ops",), ts=1))
        with_tag = m.recall("disk pressure high", k=1, tags=("ops",))[0].score
        without = m.recall("disk pressure high", k=1)[0].score
        self.assertGreaterEqual(with_tag, without)


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.path = str(Path(self._dir.name) / "mem.jsonl")

    def tearDown(self):
        self._dir.cleanup()

    def test_persistence_across_reload(self):
        m = ExperienceMemory(path=self.path)
        m.add(exp("checkout 500s", "rollback", outcome=Outcome.SUCCESS, tags=("ops",), ts=1))
        m.add(exp("oom in worker", "raise memory", outcome=Outcome.FAILURE, tags=("ops",), ts=2))
        # Fresh instance from the same file == survives a restart.
        m2 = ExperienceMemory(path=self.path)
        self.assertEqual(len(m2), 2)
        hits = m2.recall("checkout returning 500s", k=1)
        self.assertEqual(hits[0].experience.approach, "rollback")
        self.assertIs(hits[0].experience.outcome, Outcome.SUCCESS)

    def test_in_memory_store_has_no_file(self):
        m = ExperienceMemory()
        m.add(exp("transient", "noop", ts=1))
        self.assertEqual(len(m), 1)
        self.assertIsNone(m.path)

    def test_consolidate_dedups_keeping_latest(self):
        m = ExperienceMemory(path=self.path)
        m.add(exp("checkout 500s", "rollback", outcome=Outcome.FAILURE, ts=1))
        m.add(exp("checkout 500s", "rollback", outcome=Outcome.SUCCESS, ts=2))  # same (task, approach)
        m.add(exp("checkout 500s", "restart", outcome=Outcome.PARTIAL, ts=3))
        removed = m.consolidate()
        self.assertEqual(removed, 1)
        self.assertEqual(len(m), 2)
        # latest verdict for (checkout 500s, rollback) is SUCCESS
        rollback = [e for e in m.all() if e.approach == "rollback"][0]
        self.assertIs(rollback.outcome, Outcome.SUCCESS)
        # and it survives reload
        self.assertEqual(len(ExperienceMemory(path=self.path)), 2)


class StatsTests(unittest.TestCase):
    def test_stats(self):
        m = ExperienceMemory()
        m.add(exp("a", "x", outcome=Outcome.SUCCESS, tags=("ops",), ts=1))
        m.add(exp("b", "y", outcome=Outcome.FAILURE, tags=("ops", "db"), ts=2))
        s = m.stats()
        self.assertEqual(s["count"], 2)
        self.assertEqual(s["success_rate"], 0.5)
        self.assertIn(("ops", 2), s["top_tags"])

    def test_stats_empty_memory(self):
        m = ExperienceMemory()
        s = m.stats()
        self.assertEqual(s["count"], 0)
        self.assertEqual(s["success_rate"], 0.0)
        self.assertEqual(s["top_tags"], [])


if __name__ == "__main__":
    unittest.main()
