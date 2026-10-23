"""Tests for the dependency-free recall scorer (similarity / jaccard / tokens)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_memory.similarity import jaccard, similarity, tokens  # noqa: E402


class TokenTests(unittest.TestCase):
    def test_tokens_lowercase_and_strip_stopwords(self):
        # "the", "is", "a" are stopwords and should be dropped.
        self.assertEqual(tokens("The Checkout IS a 500"), {"checkout", "500"})

    def test_tokens_ignore_punctuation(self):
        self.assertEqual(tokens("error: 500!! (retry)"), {"error", "500", "retry"})

    def test_tokens_empty(self):
        self.assertEqual(tokens("the a is"), set())


class JaccardTests(unittest.TestCase):
    def test_identical_sets_score_one(self):
        self.assertEqual(jaccard({"a", "b"}, {"a", "b"}), 1.0)

    def test_disjoint_sets_score_zero(self):
        self.assertEqual(jaccard({"a"}, {"b"}), 0.0)

    def test_partial_overlap(self):
        # {a} intersection / {a,b,c} union = 1/3
        self.assertAlmostEqual(jaccard({"a", "b"}, {"a", "c"}), 1 / 3)

    def test_empty_set_is_zero(self):
        self.assertEqual(jaccard(set(), {"a"}), 0.0)
        self.assertEqual(jaccard({"a"}, set()), 0.0)


class SimilarityTests(unittest.TestCase):
    def test_identical_tasks_are_maximally_similar(self):
        self.assertEqual(similarity("checkout 500 errors", "checkout 500 errors"), 1.0)

    def test_shared_tags_add_bonus(self):
        base = similarity("disk full", "memory full")
        boosted = similarity("disk full", "memory full", ("ops",), ("ops",))
        self.assertGreater(boosted, base)

    def test_score_is_clamped_to_one(self):
        score = similarity("checkout 500", "checkout 500", ("ops", "db"), ("ops", "db"))
        self.assertLessEqual(score, 1.0)

    def test_unrelated_tasks_low_score(self):
        self.assertEqual(similarity("checkout errors", "translate document french"), 0.0)


if __name__ == "__main__":
    unittest.main()
