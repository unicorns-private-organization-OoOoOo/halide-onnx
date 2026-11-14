"""Resume and stimulus-alias behavior for the brightness renderer."""
import json
from pathlib import Path
import random
import tempfile
import unittest

import render_brightness as rb


class RendererTests(unittest.TestCase):
    def edges(self):
        return [{"id": name, "low": low, "high": high} for name, low, high in sorted(rb.EXPECTED_EDGES)]

    def test_identical_edges_do_not_become_human_ties_or_duplicate_trials(self):
        aliases = {"b0a0": "c1", "b0a1": "c1", "b1a0": "c2", "b1a1": "c2"}
        trials, edges = rb.schedule_shot("b01", aliases, self.edges(), random.Random(7), 0)
        self.assertEqual(len(trials), 1)
        by_id = {edge["id"]: tid for edge, tid in edges}
        self.assertIsNone(by_id["amp_at_1.1"])
        self.assertIsNone(by_id["amp_at_1.6"])
        self.assertEqual(by_id["budget_at_700"], trials[0]["id"])
        self.assertEqual(by_id["budget_at_1500"], trials[0]["id"])
        self.assertEqual({trials[0]["A"], trials[0]["B"]}, {"c1", "c2"})
        replay = rb.schedule_shot("b01", aliases, self.edges(), random.Random(7), 0)
        self.assertEqual((trials, edges), replay)

    def test_all_identical_outputs_require_no_preference_trial(self):
        trials, edges = rb.schedule_shot("b01", dict.fromkeys(rb.CELL_IDS, "c1"),
                                        self.edges(), random.Random(7), 0)
        self.assertEqual(trials, [])
        self.assertEqual({edge["id"] for edge, tid in edges if tid is None}, set(ba for ba, _, _ in rb.EXPECTED_EDGES))

    def test_copy_collision_cannot_overwrite_an_existing_candidate(self):
        with tempfile.TemporaryDirectory() as temp:
            source, destination = Path(temp) / "source", Path(temp) / "candidate"
            source.write_bytes(b"new render")
            destination.write_bytes(b"existing different render")
            with self.assertRaises(rb.Failure):
                rb.copy_verified(source, destination)
            self.assertEqual(destination.read_bytes(), b"existing different render")

    def test_wrong_resume_plan_preserves_ready_verification(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            staging, output = base / "work", base / "output"
            staging.mkdir()
            output.mkdir()
            marker = output / "verification.json"
            marker.write_bytes(b"existing ready record")
            tool = base / "tool"
            tool.write_bytes(b"not executed")
            state = {"protocol_sha256": rb.sha_bytes(b"old plan"), "shot_order": ["b01"],
                     "code_sha256": rb.code_hashes(),
                     "tool_sha256": {name: rb.sha_file(tool) for name in ("stream", "ffmpeg", "ffprobe")},
                     "shots": {}}
            rb.atomic_json(staging / "brightness_state.json", state)
            plan = {"seconds": 6, "shots": [{"id": "b01", "source": {}}]}
            with self.assertRaises(rb.Failure):
                rb.build_all(b"different plan", plan, tool, tool, tool, staging, output)
            self.assertEqual(marker.read_bytes(), b"existing ready record")

    def test_cell_labels_cannot_silently_describe_a_different_grid(self):
        plan = {"schema": 1, "experiment": "brightness1", "seed": rb.EXPECTED_SEED,
                "seconds": 6, "width": 1920, "fixed": rb.EXPECTED_FIXED,
                "cells": [{"id": cid, "budget_factor": budget, "amp_max": amp} for cid, budget, amp in rb.CELL_SPECS],
                "edges": self.edges(), "issues": [],
                "shots": [{"id": "b01", "source": {"shot_id": "source", "title": "source",
                           "path": "source.mkv", "start": 0, "crop": [1920, 1080, 0, 0]}}]}
        plan["cells"][0]["budget_factor"] = 2.0
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "plan.json"
            path.write_text(json.dumps(plan), encoding="utf-8")
            with self.assertRaises(rb.Failure):
                rb.load_plan(path)


if __name__ == "__main__":
    unittest.main()
