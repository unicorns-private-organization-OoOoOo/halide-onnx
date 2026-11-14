"""SceneEncoder behavior tests against production functions with temporary fixtures."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import train_scene_encoder as tse

HAS_PIL = importlib.util.find_spec("PIL") is not None
HAS_LOUPE = importlib.util.find_spec("loupe") is not None
HAS_PROGRESS = importlib.util.find_spec("training_progress") is not None
DEPS = HAS_PIL and HAS_LOUPE and HAS_PROGRESS


@unittest.skipUnless(DEPS, "PIL/loupe/training_progress unavailable")
class TestPreprocess(unittest.TestCase):
    def test_dark_uint16_scaled_by_dtype(self):
        arr = np.full((96, 160, 3), 200, dtype=np.uint16)
        out = tse.preprocess_arr(arr)
        tse.check_preprocess_contract(out)
        self.assertEqual(int(out.max()), 1)
        self.assertEqual(int(out.min()), 1)

    def test_white_uint16_maps_to_255(self):
        out = tse.preprocess_arr(np.full((96, 160, 3), 65535, dtype=np.uint16))
        self.assertTrue((out == 255).all())

    def test_uint8_identity_at_target_size(self):
        arr = np.random.default_rng(0).integers(0, 256, (96, 160, 3), dtype=np.uint8)
        out = tse.preprocess_arr(arr)
        np.testing.assert_array_equal(out, arr)

    def test_aspect_fit_black_pad(self):
        out = tse.preprocess_arr(np.full((96, 96, 3), 255, dtype=np.uint8))
        tse.check_preprocess_contract(out)
        self.assertTrue((out[:, :32] == 0).all())
        self.assertTrue((out[:, -32:] == 0).all())
        self.assertTrue((out[:, 40:120] == 255).all())

    def test_rejects_float_and_non_rgb(self):
        with self.assertRaises(ValueError):
            tse.preprocess_arr(np.zeros((96, 160, 3), dtype=np.float32))
        with self.assertRaises(ValueError):
            tse.preprocess_arr(np.zeros((96, 160), dtype=np.uint8))


def _pairs(titles, n_train=30, n_val=5):
    out = []
    for t in titles:
        for i in range(n_train):
            out.append({"title": t, "source": "src", "scene": i, "split": "ssl_train"})
        for i in range(n_val):
            out.append({"title": t, "source": "src", "scene": 1000 + i, "split": "ssl_val"})
    return out


@unittest.skipUnless(DEPS, "PIL/loupe/training_progress unavailable")
class TestLeakage(unittest.TestCase):
    TITLES = ["pretrain_alpha", "pretrain_bravo", "pretrain_charlie", "pretrain_delta"]
    RATED = ["budapest"]
    ALIAS = "The.Grand.Budapest.Hotel.2014.BluRay.1080p.DDP.5.1.x264-hallowed.mkv"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "tools" / "state_aware").mkdir(parents=True)
        (root / "tools" / "state_aware" / "split.json").write_text(
            json.dumps({"validation": ["the_batman"], "test": ["alien_romulus"]}))
        self.out = root / "out"
        self.data = self.out / "encoder-data"
        self.data.mkdir(parents=True)
        (self.out / "contract.json").write_text(
            json.dumps({"canonical_title_groups": self.RATED}))
        self.patches = [mock.patch.object(tse, "REPO", root),
                        mock.patch.object(tse, "OUT", self.out),
                        mock.patch.object(tse, "DATA", self.data)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def _load(self, pairs):
        (self.data / "dataset.json").write_text(json.dumps({"pairs": pairs}))
        return tse.load_pairs()

    def test_rated_canonical_alias_rejected(self):
        ds, contract = self._load(_pairs(self.TITLES + [self.ALIAS]))
        with self.assertRaises(AssertionError):
            tse.validate_leakage(ds, contract)

    def test_validation_title_rejected(self):
        ds, contract = self._load(_pairs(self.TITLES + ["the_batman"]))
        with self.assertRaises(AssertionError):
            tse.validate_leakage(ds, contract)

    def test_test_title_rejected(self):
        ds, contract = self._load(_pairs(self.TITLES + ["alien_romulus"]))
        with self.assertRaises(AssertionError):
            tse.validate_leakage(ds, contract)

    def test_shot_group_overlap_rejected(self):
        pairs = _pairs(self.TITLES)
        pairs.append({"title": "pretrain_alpha", "source": "src", "scene": 0,
                      "split": "ssl_val"})
        ds, contract = self._load(pairs)
        with self.assertRaises(AssertionError):
            tse.validate_leakage(ds, contract)

    def test_too_few_titles_rejected(self):
        ds, contract = self._load(_pairs(self.TITLES[:3], n_train=40))
        with self.assertRaises(AssertionError):
            tse.validate_leakage(ds, contract)


class TestExportReportMerge(unittest.TestCase):
    def test_training_telemetry_and_metadata_preserved(self):
        prior = {"elapsed_s": 98.1, "peak_vram_gb": 0.066, "epochs": 60, "batch": 32,
                 "seed": 20261021, "total_steps": 999, "loss_history": [{"loss": 1.5}],
                 "train_ssl": {"train_loss": 1.0}, "ssl_val": {"ssl_val_loss": 2.0},
                 "environment": {"torch": "2.4"}, "n_params": 1,
                 "matched_view_retrieval_trained": {"top1": 1}}
        fresh = {"elapsed_s": 0.0, "peak_vram_gb": 0.0, "epochs": 1, "batch": 8,
                 "seed": 7, "total_steps": 3, "loss_history": [{"loss": 9.0}],
                 "train_ssl": {"train_loss": 9.0}, "ssl_val": {"ssl_val_loss": 9.0},
                 "environment": {"torch": "9.9"}, "n_params": 2,
                 "matched_view_retrieval_trained": {"top1": 3}}
        rep = tse.merge_export_report(prior, fresh, 12.34)
        for k in prior.keys() - {"n_params", "matched_view_retrieval_trained"}:
            self.assertEqual(rep[k], prior[k], k)
        self.assertEqual(rep["n_params"], 2)
        self.assertEqual(rep["matched_view_retrieval_trained"], {"top1": 3})
        self.assertEqual(rep["export_only_elapsed_s"], 12.3)
        self.assertEqual(prior["n_params"], 1)


if __name__ == "__main__":
    unittest.main()
