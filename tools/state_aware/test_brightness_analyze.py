"""Conditional-direction, alias and missing-label analysis regressions."""
import unittest

import brightness_analyze as ba


class AnalysisTests(unittest.TestCase):
    def test_oriented_response_survives_ab_randomization(self):
        edge = {"low_candidate": "low", "high_candidate": "high", "trial_id": "p1"}
        trials = {"p1": {"A": "high", "B": "low"}}
        self.assertEqual(ba.edge_direction(edge, trials, {"p1": {"choice": "A"}}), "higher")
        self.assertEqual(ba.edge_direction(edge, trials, {"p1": {"choice": "B"}}), "lower")
        trials["p1"] = {"A": "low", "B": "high"}
        self.assertEqual(ba.edge_direction(edge, trials, {"p1": {"choice": "A"}}), "lower")

    def test_identity_tie_skip_and_missing_remain_distinct(self):
        identical = {"low_candidate": "same", "high_candidate": "same", "trial_id": None}
        self.assertEqual(ba.edge_direction(identical, {}, {}), "identical")
        edge = {"low_candidate": "low", "high_candidate": "high", "trial_id": "p1"}
        trials = {"p1": {"A": "low", "B": "high"}}
        self.assertEqual(ba.edge_direction(edge, trials, {"p1": {"choice": "same"}}), "same")
        self.assertEqual(ba.edge_direction(edge, trials, {"p1": {"choice": "skip"}}), "skipped")
        self.assertEqual(ba.edge_direction(edge, trials, {}), "missing")

    def test_context_change_is_categorical_not_a_cardinal_effect(self):
        self.assertEqual(ba.context_change("higher", "lower"), "observed_reversal")
        self.assertEqual(ba.context_change("lower", "higher"), "observed_reversal")
        self.assertEqual(ba.context_change("higher", "same"), "strict_vs_tie")
        self.assertEqual(ba.context_change("higher", "higher"), "stable_strict_direction")
        self.assertEqual(ba.context_change("same", "same"), "tie_at_both")
        self.assertEqual(ba.context_change("identical", "higher"), "structural_identity")
        self.assertEqual(ba.context_change("skipped", "higher"), "unevaluable")

    def test_uncertain_usability_is_not_coded_as_rejected(self):
        cells = [{"id": name, "verdict": "usable"} for name in ba.CELL_IDS]
        cells[-1]["verdict"] = "reject"
        self.assertEqual(ba.usability_contrast(cells), -1)
        for missing in ("uncertain", "skipped", "unreviewed"):
            cells[-1]["verdict"] = missing
            self.assertIsNone(ba.usability_contrast(cells))

    def test_title_weighting_does_not_pool_unequal_complete_counts(self):
        rows = [{"title_group": "a", "edge_responses": {"e": "higher"}},
                {"title_group": "a", "edge_responses": {"e": "higher"}},
                {"title_group": "b", "edge_responses": {"e": "lower"}},
                {"title_group": "b", "edge_responses": {"e": "skipped"}},
                {"title_group": "c", "edge_responses": {"e": "identical"}}]
        result = ba.equal_title_fractions(rows, "e")
        self.assertEqual(result["evaluable_titles"], 2)
        self.assertEqual(result["fractions"], {"higher": .5, "lower": .5, "same": 0})

    def test_reused_trial_is_one_observation_with_cell_aliases(self):
        manifest = {"experiment": "brightness1", "shots": [{"id": "b01", "candidates": [{"id": "c1"}, {"id": "c2"}]}],
                    "trials": [{"id": "p1", "shot_id": "b01", "A": "c2", "B": "c1"}]}
        cells = [{"id": cid, "candidate_id": "c1" if cid.startswith("b0") else "c2"}
                 for cid in ba.CELL_IDS]
        edges = [{"id": "budget_at_700", "low": "b0a0", "high": "b1a0", "low_candidate": "c1", "high_candidate": "c2", "trial_id": "p1"},
                 {"id": "budget_at_1500", "low": "b0a1", "high": "b1a1", "low_candidate": "c1", "high_candidate": "c2", "trial_id": "p1"},
                 {"id": "amp_at_1.1", "low": "b0a0", "high": "b0a1", "low_candidate": "c1", "high_candidate": "c1", "trial_id": None},
                 {"id": "amp_at_1.6", "low": "b1a0", "high": "b1a1", "low_candidate": "c2", "high_candidate": "c2", "trial_id": None}]
        private = {"shots": [{"id": "b01", "source": {"title_group": "title"}, "cells": cells, "edges": edges}]}
        preferences = {"p1": {"choice": "A"}}
        critic = {("b01", "c1"): {"verdict": "usable", "issues": []},
                  ("b01", "c2"): {"verdict": "reject", "issues": []}}
        result = ba.summarize(manifest, private, preferences, critic)
        self.assertEqual(result["coverage"]["unique_preference_trials"], 1)
        self.assertEqual(result["preferred_but_rejected_trials"], ["p1"])
        self.assertEqual(result["shots"][0]["edge_responses"]["budget_at_700"], "higher")
        self.assertEqual(result["shots"][0]["edge_responses"]["budget_at_1500"], "higher")
        self.assertEqual(result["shots"][0]["binary_usability_difference_in_differences"], 0)
        self.assertEqual(result["shots"][0]["status_counts"], {"usable": 1, "reject": 1})


if __name__ == "__main__":
    unittest.main()
