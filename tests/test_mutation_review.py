"""Regression checks for training isolation and the defensive game's dual."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/analyze_mutation_review.py"
SPEC = importlib.util.spec_from_file_location("mutation_analysis", SCRIPT)
ANALYSIS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ANALYSIS)


class MutationReviewTests(unittest.TestCase):
    def test_dual_certifies_mixed_constrained_value(self):
        loss = np.array([[0.0, 1.0], [1.0, 0.0]])
        rejection = np.array([0.0, 1.0])
        fitted = ANALYSIS.optimize(loss, rejection, 0.2)
        self.assertTrue(np.allclose(fitted["probability"], [0.8, 0.2]))
        self.assertAlmostEqual(fitted["dual_value"], 0.8)
        self.assertAlmostEqual(fitted["cap_shadow_price"], 1.0)
        self.assertAlmostEqual(sum(fitted["dual_family"]), 1.0)
        self.assertIsNone(ANALYSIS.optimize(loss, rejection, -0.1))

    def test_cutoff_and_fitting_do_not_use_test_scores(self):
        def row(task, split, family, score, hidden_pass=True):
            return dict(task=task, split=split, family=family, visible_pass=True,
                        hidden_pass=hidden_pass, scores=dict.fromkeys(ANALYSIS.VIEWS, score))

        fixtures = [
            row(str(i), "validation", "reference", 0.09)
            for i in range(5)
        ] + [
            row("train", "train", "reference", 0.05),
            row("train", "train", "arithmetic", 0.0, hidden_pass=False),
            row("train", "train", "arithmetic", 0.0),
        ]
        data = dict(rows=fixtures, families=["arithmetic"], fingerprint="fixture")
        original = ANALYSIS.fit_design(data)
        self.assertAlmostEqual(original["cutoff"], 0.10)
        self.assertTrue(np.allclose(original["train_loss"], 0.5))

        data["rows"].append(row("test", "test", "reference", 1.0))
        data["rows"].append(row("test", "test", "arithmetic", 1.0, hidden_pass=False))
        self.assertEqual(ANALYSIS.fit_design(data), original)


if __name__ == "__main__":
    unittest.main()
