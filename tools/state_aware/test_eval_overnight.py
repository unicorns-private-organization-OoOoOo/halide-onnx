"""Offline tests for eval_overnight_loupe (synthetic only; no real fits).

Run from the repository root:
    python -m unittest discover -s tools/state_aware -p test_eval_overnight.py
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    from . import eval_overnight_loupe as abl
except ImportError:
    import eval_overnight_loupe as abl


def _decs(n=4, k=2):
    rng = np.random.default_rng(1)
    return [{"id": f"d{i}", "title": f"t{i % 2}", "kind": "pair", "hard": True,
             "credit": False, "features": rng.normal(size=(k, 17)).tolist(),
             "target": [1.0, 0.0], "weight": 1.0} for i in range(n)]


def _ctx_json(path, decs, kind="trained", pre=("x",), excl=("t0", "t1")):
    Path(path).write_text(json.dumps({
        "feature_names": [f"scene_z{i:02d}" for i in range(8)],
        "embeddings": [{"id": d["id"],
                        "vector": np.random.default_rng(2).normal(size=8).tolist()}
                       for d in decs],
        "provenance": {"kind": kind, "pretraining_titles": list(pre),
                       "excluded_titles": list(excl),
                       "eval_title_overlap": False,
                       "checkpoint_sha256": "0" * 64,
                       "data_sha256": "1" * 64}}))


def _pv_json(path, decs, width=1, candidates=None, target=None):
    rows = []
    for d in decs:
        row = {"id": d["id"],
               "features": np.zeros((len(d["features"]), width)).tolist()}
        if candidates is not None:
            row["candidates"] = list(candidates)
        if target is not None:
            row["target"] = list(target)
        rows.append(row)
    Path(path).write_text(json.dumps(
        {"feature_names": [f"pv{i}" for i in range(width)],
         "provenance": {"src": "test"}, "decisions": rows}))


class JoinContractTests(unittest.TestCase):
    def test_misjoin_unknown_id(self):
        decs = _decs()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "pv.json"
            p.write_text(json.dumps({"feature_names": ["a"],
                                     "provenance": {"s": 1}, "decisions": [
                                         {"id": "ghost", "candidates": ["A", "B"],
                                          "features": [[1.0], [2.0]]}]}))
            with self.assertRaises(ValueError):
                abl.load_psychov(p, decs)

    def test_shuffled_ids_ok(self):
        decs = _decs()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ctx.json"
            _ctx_json(p, decs)
            names, table, _ = abl.load_context(p, decs, "trained")
            self.assertEqual(len(names), 16)
            self.assertEqual(set(table), {d["id"] for d in decs})

    def test_candidate_count_mismatch(self):
        decs = _decs()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "pv.json"
            _pv_json(p, decs, candidates=["A"])
            with self.assertRaises(ValueError):
                abl.load_psychov(p, decs)

    def test_missing_candidates_rejected(self):
        decs = _decs()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "pv.json"
            _pv_json(p, decs)  # no candidates key
            with self.assertRaises(ValueError):
                abl.load_psychov(p, decs)

    def test_swapped_candidate_rows_fail(self):
        # Same length, labels swapped: A/B rows exchanged must fail.
        decs = _decs(n=2)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "pv.json"
            _pv_json(p, decs, candidates=["B", "A"])
            with self.assertRaises(ValueError):
                abl.load_psychov(p, decs)

    def test_correct_labels_accept(self):
        decs = _decs(n=2)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "pv.json"
            _pv_json(p, decs, candidates=["A", "B"])
            names, table, _ = abl.load_psychov(p, decs)
            self.assertEqual(names, ["pv0"])
            self.assertEqual(set(table), {"d0", "d1"})


class ContextGuardTests(unittest.TestCase):
    def test_wrong_kind_rejected(self):
        decs = _decs()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ctx.json"
            _ctx_json(p, decs, kind="random")
            with self.assertRaises(ValueError):
                abl.load_context(p, decs, "trained")

    def test_title_overlap_rejected(self):
        decs = _decs()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ctx.json"
            _ctx_json(p, decs, pre=("t0",))
            with self.assertRaises(ValueError):
                abl.load_context(p, decs, "trained")

    def test_excluded_gap_rejected(self):
        decs = _decs()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ctx.json"
            _ctx_json(p, decs, excl=("t0",))
            with self.assertRaises(ValueError):
                abl.load_context(p, decs, "trained")

    def test_noncancellation(self):
        decs = _decs()
        table = {d["id"]: np.ones(8) for d in decs}
        names = ([f"ctx_trained_{i}_x_colourfulness" for i in range(8)]
                 + [f"ctx_trained_{i}_x_skin" for i in range(8)])
        _, out = abl.build_variant(decs, abl.EXPECTED_BASE_NAMES, None,
                                   (names, table, {"kind": "trained"}))
        inter = np.asarray(out[0]["features"])[:, 17:]
        self.assertGreater(np.ptp(inter, axis=0).max(), 0)


class SerializationTests(unittest.TestCase):
    def test_serialized_model_preserves_probabilities(self):
        from loupe_choice import fit_choice, predict_choice
        rng = np.random.default_rng(7)
        decs = []
        for i in range(12):
            x = rng.normal(size=(2, 3))
            pick = int(x[1].sum() > x[0].sum())
            decs.append({"features": x.tolist(),
                         "target": [float(pick == 0), float(pick == 1)],
                         "weight": 1.0})
        model = fit_choice(decs, basis="linear", l2=0.1, maxiter=50)
        ser = abl.serialize_models({"pl_linear": model})
        entry = ser["pl_linear"]
        # Reloaded model predicts identically (scaler round-trip parity).
        reloaded = {k: (np.asarray(v) if k in ("beta", "mean", "scale") else v)
                    for k, v in entry.items()}
        probe = rng.normal(size=(2, 3)).tolist()
        self.assertEqual(predict_choice(model, probe).tolist(),
                         predict_choice(reloaded, probe).tolist())

    def test_incomplete_model_rejected(self):
        with self.assertRaises(ValueError):
            abl.serialize_models({"pl_linear": {"beta": [0.1]}})


class BootstrapTests(unittest.TestCase):
    @staticmethod
    def payload(predictions):
        rows = [{"id": f"s{i}", "title": f"t{i}", "weight": 1.0,
                 "chosen": 1.0, "pred_top": value, "const": 1.2}
                for i, value in enumerate(predictions)]
        return {"report": {"selected": "pl_linear", "models": {
            "pl_linear": {"slider": {"rows": rows}}}}}

    def test_comparison_independent_of_other_variants(self):
        baseline = self.payload([1.0, 1.1, 1.4, 1.6])
        psychov = self.payload([1.4, 1.3, 1.2, 1.5])
        other = self.payload([1.2, 1.1, 1.1, 1.2])
        subset = abl._title_bootstrap({"base17": baseline, "base17_psychov": psychov})
        expanded = abl._title_bootstrap({"base17_psychov_ctx": other,
                                        "base17": baseline, "base17_psychov": psychov})
        key = "base17_psychov_minus_base17"
        self.assertEqual(subset[key], expanded[key])

    def test_constant_paired_difference_has_degenerate_interval(self):
        baseline = self.payload([1.0, 1.1, 1.2, 1.3])
        shifted = self.payload([1.1, 1.2, 1.3, 1.4])
        result = abl._title_bootstrap({"base17": baseline, "base17_psychov": shifted})
        contrast = result["base17_psychov_minus_base17"]
        np.testing.assert_allclose([contrast["mean"], *contrast["ci95"]], .1,
                                   rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
