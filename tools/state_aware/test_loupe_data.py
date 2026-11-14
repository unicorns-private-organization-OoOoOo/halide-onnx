import copy
import unittest

import numpy as np

import loupe


class ReviewDataContractTests(unittest.TestCase):
    def test_review_key_shapes_preserve_independent_start_times(self):
        legacy = {"source": {"start": 12.88}, "A": {"look": 1.0}, "B": {"look": 1.25}}
        film = {"source": {}, "start": 1056.228,
                "settings": {"A": {"look": 1.45}, "B": {"look": 1.25}}}
        versions = {"source": {}, "start": 71.03, "A": "v4", "B": "v3",
                    "v4": {"order": "D>J>V", "look": 1.5}, "v3": {"order": "D>J>F", "look": 1.5}}
        self.assertEqual([loupe.entry_start(row) for row in (legacy, film, versions)], [12.88, 1056.228, 71.03])
        self.assertEqual(loupe.side_settings(versions)["A"], versions["v4"])
        self.assertEqual(loupe.side_settings(film)["B"]["look"], 1.25)
        with self.assertRaises(ValueError):
            loupe.entry_start({"source": {}})

    def test_same_film_aliases_share_a_fold_but_sequels_do_not(self):
        self.assertEqual(loupe.title_group("a_quiet_place_-_day_one"),
                         loupe.title_group("A.Quiet.Place.Day.One.2024.2160p.SDR.mkv"))
        self.assertEqual(loupe.title_group("Severance (2022) S01E01"),
                         loupe.title_group("Severance (2022) S01E09"))
        self.assertEqual(len({loupe.title_group(title) for title in (
            "The Matrix (1999)", "The Matrix Reloaded (2003)", "The Matrix Revolutions (2003)")}), 3)
        self.assertNotEqual(loupe.title_group("Dune.2021.mkv"), loupe.title_group("dune_part_two"))

    def test_cache_rejects_wrong_source_time_and_crop(self):
        command = ["ffmpeg", "-ss", "12.880", "-i", "original.mkv", "-vf", "crop=10:8:0:0,format=rgb48le"]
        pair = {"raw_title": "Example", "source": "original.mkv", "start": 12.88, "crop": [10, 8, 0, 0],
                "S": {"identity": {"role": "sdr", "command": command}}}
        manifest = {"version": loupe.CACHE_VERSION, "census": [], "pairs": [pair], "sliders": [], "shots": []}
        loupe.validate_manifest(manifest)
        bad = copy.deepcopy(manifest)
        bad["pairs"][0]["S"]["identity"]["command"][2] = "44.560"
        with self.assertRaisesRegex(ValueError, "seek"):
            loupe.validate_manifest(bad)
        bad = copy.deepcopy(manifest)
        bad["pairs"][0]["crop"][0] = 12
        with self.assertRaisesRegex(ValueError, "crop"):
            loupe.validate_manifest(bad)

    def test_fixed_baseline_ties_are_not_a_votes(self):
        self.assertEqual(loupe.fixed_look_probability(1.35, 1.15), .5)
        self.assertEqual(loupe.accuracy(np.array([0., 1.]), np.array([.5, .5])), .5)
        self.assertEqual(loupe.fixed_look_probability(1.1, 1.25), 1.)
        with self.assertRaises(ValueError):
            loupe.logloss(np.array([1.]), np.array([np.nan]))

    def test_weak_and_endpoint_votes_do_not_invent_confidence(self):
        self.assertEqual(loupe.preference_label({"pick": "B", "strength": "slight"}), (.7, 1., False))
        self.assertEqual(loupe.preference_label({"pick": "A-implied"}), (None, 0., False))
        constraints = loupe.slider_constraints({"chosen_level": 1.0, "censored": "at-most"})
        self.assertTrue(all(level > 1.0 and weight == 1.0 for level, weight in constraints))
        with self.assertRaises(ValueError):
            loupe.slider_constraints({"chosen_level": 1.0, "censored": "at-least"})

    def test_missing_damage_fold_id_fails_before_fitting(self):
        with self.assertRaisesRegex(ValueError, "fold identities"):
            loupe.evaluate({"DX": np.zeros((1, len(loupe.FEAT_NAMES))), "damage_names": np.array([], dtype=str)})


if __name__ == "__main__":
    unittest.main()
