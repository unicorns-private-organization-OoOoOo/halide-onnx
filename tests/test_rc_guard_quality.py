import io
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/state_aware"))
from rc_guard_quality_check import measure, paired_frames


def pq(nits):
    p = (np.asarray(nits, dtype=np.float64) / 10000) ** (2610 / 16384)
    return ((3424 / 4096 + (2413 / 128) * p) / (1 + (2392 / 128) * p)) ** (2523 / 32)


class GuardQualityTest(unittest.TestCase):
    def test_luminance_regions_and_temporal_residual_use_nits(self):
        ref = np.broadcast_to(pq([20, 100, 500]), (3, 1, 3))
        out = np.broadcast_to(pq([10, 90, 450]), (3, 1, 3))
        row, previous = measure(ref, out, 0)
        self.assertAlmostEqual(row["shadow_mean_nits"], -10, places=6)
        self.assertAlmostEqual(row["midtone_mean_nits"], -10, places=6)
        self.assertAlmostEqual(row["highlight_mean_nits"], -50, places=6)
        self.assertAlmostEqual(row["mean_nits_guard_minus_ref"], -70 / 3, places=6)
        recovered, _ = measure(ref, ref, 1, previous)
        self.assertAlmostEqual(recovered["temporal_residual_step_nits"], 70 / 3, places=6)

    def test_neutralized_colours_are_not_hue_preservation(self):
        ref_nits = np.array([300, 100, 50], dtype=np.float64).reshape(3, 1, 1)
        out = np.full((3, 1, 1), pq(149.57495045074653))
        row, _ = measure(pq(ref_nits), out, 0)
        self.assertEqual(row["chroma_pixels"], 1)
        self.assertEqual(row["hue_pixels"], 0)
        self.assertEqual(row["neutralized_fraction"], 1)
        self.assertLess(row["chroma_ratio"], 1e-5)

    def test_structure_loss_and_flat_region_artifacts(self):
        y, x = np.indices((32, 32))
        reference_nits = np.full((32, 32), 100.0)
        reference_nits[8:24, 8:24] += 30 * (2 * ((x + y)[8:24, 8:24] % 2) - 1)
        reference = np.broadcast_to(pq(reference_nits), (3, 32, 32))
        identity, _ = measure(reference, reference, 0)
        flattened, _ = measure(reference, np.full_like(reference, pq(100)), 0)
        self.assertAlmostEqual(identity["pq_detail_correlation_gain"], 1, places=6)
        self.assertAlmostEqual(flattened["pq_detail_correlation_gain"], 0, places=6)
        damaged_nits = reference_nits.copy()
        damaged_nits[:4] += 10 * (2 * ((x + y)[:4] % 2) - 1)
        damaged, _ = measure(reference, np.broadcast_to(pq(damaged_nits), reference.shape), 0)
        self.assertGreater(damaged["flat_residual_rms_pq"], identity["flat_residual_rms_pq"] + 1)

    def test_both_partial_streams_are_rejected(self):
        for left, right in ((b"\0" * 23, b"\0" * 23), (b"\0" * 24, b""), (b"", b"\0" * 24)):
            with self.subTest(lengths=(len(left), len(right))):
                with self.assertRaises(RuntimeError):
                    list(paired_frames(io.BytesIO(left), io.BytesIO(right), 2, 2))


if __name__ == "__main__":
    unittest.main()
