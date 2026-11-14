"""Integrity, phase-boundary and explicit-label regression checks."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import brightness_review as br


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "media").mkdir()
        (self.root / "ratings").mkdir()
        candidates = []
        for cid in ("c01", "c02"):
            data = cid.encode()
            (self.root / "media" / f"{cid}.mp4").write_bytes(data)
            candidates.append({"id": cid, "file": f"media/{cid}.mp4",
                               "sha256": hashlib.sha256(data).hexdigest(),
                               "decoded_sha256": hashlib.sha256(data).hexdigest()})
        self.manifest = {
            "schema": 1, "experiment": "brightness1", "protocol_sha256": "a" * 64,
            "issues": [{"kind": "other", "label": "Other", "directions": ["other"], "require_note": True}],
            "shots": [{"id": "b01", "critic_start_index": 0, "candidates": candidates}],
            "trials": [{"id": "p001", "shot_id": "b01", "A": "c01", "B": "c02", "start_index": 0}],
        }
        self.publish()

    def publish(self):
        raw = json.dumps(self.manifest).encode()
        (self.root / "manifest.json").write_bytes(raw)
        self.digest = hashlib.sha256(raw).hexdigest()
        (self.root / "verification.json").write_text(json.dumps({
            "schema": 1, "status": "passed", "manifest_sha256": self.digest,
            "protocol_sha256": self.manifest["protocol_sha256"]}), encoding="utf-8")

    def preference(self, **changes):
        return {"schema": 1, "manifest_sha256": self.digest, "phase": "preference",
                "trial_id": "p001", "shot_id": "b01", "choice": "A", "A": "c01", "B": "c02",
                "start_index": 0, "visited": ["c01", "c02"], "elapsed_seconds": 3.0, **changes}

    def assessment(self, **changes):
        return {"schema": 1, "manifest_sha256": self.digest, "phase": "critic", "shot_id": "b01",
                "candidate_id": "c01", "verdict": "usable", "issues": [], "elapsed_seconds": 2.0, **changes}

    def rows(self, name, records):
        (self.root / "ratings" / name).write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")

    def test_changed_media_rejected(self):
        (self.root / "media/c01.mp4").write_bytes(b"changed")
        with self.assertRaises(br.SessionError):
            br.load_session(self.root)

    def test_unbound_manifest_rejected(self):
        self.manifest["trials"][0]["start_index"] = 1
        (self.root / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")
        with self.assertRaises(br.SessionError):
            br.load_session(self.root)

    def test_outside_media_path_rejected_without_reading_media(self):
        self.manifest["shots"][0]["candidates"][0]["file"] = "../outside.mp4"
        self.publish()
        with self.assertRaises(br.SessionError):
            br.load_session(self.root, verify_media=False)

    def test_invalid_initial_side_rejected_with_valid_ready_hash(self):
        for value in (2, -1, True, 0.5):
            with self.subTest(value=value):
                self.manifest["trials"][0]["start_index"] = value
                self.publish()
                with self.assertRaises(br.SessionError):
                    br.load_session(self.root)

    def test_no_trials_still_requires_explicit_candidate_labels(self):
        self.manifest["trials"] = []
        self.publish()
        manifest, digest = br.load_session(self.root)
        prefs, critic = br.load_ratings(self.root, manifest, digest)
        self.assertFalse(br._shot_complete(critic, manifest["shots"][0]))
        self.rows("critic.jsonl", [self.assessment(verdict="uncertain")])
        _, critic = br.load_ratings(self.root, manifest, digest)
        self.assertEqual(critic[("b01", "c01")]["verdict"], "uncertain")
        self.assertNotIn(("b01", "c02"), critic)
        self.assertFalse(br._shot_complete(critic, manifest["shots"][0]))

    def test_foreign_and_unviewed_preferences_rejected(self):
        cases = ({"manifest_sha256": "0" * 64}, {"trial_id": "foreign"},
                 {"visited": ["c01"]}, {"visited": ["c01", "foreign"]},
                 {"visited": ["c01", "c01", "c02"]}, {"elapsed_seconds": True},
                 {"elapsed_seconds": float("nan")}, {"elapsed_seconds": -1}, {"choice": None})
        for changes in cases:
            with self.subTest(changes=changes):
                self.rows("preferences.jsonl", [self.preference(**changes)])
                with self.assertRaises(br.SessionError):
                    br.load_ratings(self.root, self.manifest, self.digest)

    def test_explicit_skip_is_not_a_tie(self):
        self.rows("preferences.jsonl", [self.preference(choice="skip", visited=[])])
        prefs, critic = br.load_ratings(self.root, self.manifest, self.digest)
        self.assertEqual(prefs["p001"]["choice"], "skip")
        self.assertFalse(br._shot_complete(critic, self.manifest["shots"][0]))

    def test_critic_blocked_until_all_preferences_complete(self):
        with self.assertRaises(SystemExit):
            br.run_critic(self.root, self.manifest, self.digest, "must-not-launch", None, None)
        self.rows("critic.jsonl", [self.assessment()])
        with self.assertRaises(br.SessionError):
            br.load_ratings(self.root, self.manifest, self.digest)

    def test_blank_other_and_null_verdict_rejected(self):
        self.rows("preferences.jsonl", [self.preference()])
        for record in (self.assessment(verdict=None), self.assessment(issues=None),
                       self.assessment(issues=[{"kind": "other", "direction": "other", "note": "  "}])):
            with self.subTest(record=record):
                self.rows("critic.jsonl", [record])
                with self.assertRaises(br.SessionError):
                    br.load_ratings(self.root, self.manifest, self.digest)

    def test_partial_review_and_explicit_revision_preserve_history(self):
        self.rows("preferences.jsonl", [self.preference()])
        original = self.assessment(verdict="reject", issues=[{"kind": "other", "direction": "other", "note": "cast"}])
        self.rows("critic.jsonl", [original])
        _, critic = br.load_ratings(self.root, self.manifest, self.digest)
        self.assertEqual(critic[("b01", "c01")]["issues"][0]["note"], "cast")
        self.assertNotIn(("b01", "c02"), critic)
        revised = self.assessment(verdict="usable")
        self.rows("critic.jsonl", [original, revised])
        _, critic = br.load_ratings(self.root, self.manifest, self.digest)
        self.assertEqual(critic[("b01", "c01")]["verdict"], "usable")
        self.assertEqual(critic[("b01", "c01")]["issues"], [])
        self.assertFalse(br._shot_complete(critic, self.manifest["shots"][0]))

    def test_conflicting_preferences_rejected(self):
        self.rows("preferences.jsonl", [self.preference(), self.preference(choice="B")])
        with self.assertRaises(br.SessionError):
            br.load_ratings(self.root, self.manifest, self.digest)

    def test_writer_lock_released_without_stale_lock(self):
        handle = br._lock_ratings(self.root)
        try:
            with self.assertRaises(br.SessionError):
                br._lock_ratings(self.root)
        finally:
            handle.close()
        br._lock_ratings(self.root).close()


if __name__ == "__main__":
    unittest.main()
