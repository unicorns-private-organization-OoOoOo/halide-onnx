"""Ready-gated, critic-only viewer for the prospective brightness2 panel."""
import argparse
import json
from pathlib import Path

import audit_brightness_loupe as A
import brightness_review as BR

EXPERIMENT = "brightness2-fresh-film-usability"
MODE = "critic_only"
SCRIPT = Path(__file__).with_suffix(".lua")


def load_session(root, verify_media=True):
    root = Path(root)
    manifest = A.load(root / "manifest.json")
    verification = A.load(root / "verification.json")
    digest = A.sha(root / "manifest.json")
    if manifest.get("schema") != 1 or manifest.get("experiment") != EXPERIMENT or manifest.get("mode") != MODE or manifest.get("trials") != []:
        raise BR.SessionError("not a brightness2 critic-only session")
    if verification.get("schema") != 1 or verification.get("status") != "passed" or verification.get("experiment") != EXPERIMENT or verification.get("mode") != MODE:
        raise BR.SessionError("session is not sealed and ready")
    if verification.get("manifest_sha256") != digest or verification.get("problems") != []:
        raise BR.SessionError("manifest verification failed")
    receipt_path = root / "key/freeze-receipt.json"
    if A.sha(receipt_path) != verification.get("freeze_receipt_sha256"):
        raise BR.SessionError("prediction freeze receipt changed")
    receipt = A.load(receipt_path)
    if receipt.get("manifest_sha256") != digest or receipt.get("ratings_rows_at_seal") != 0:
        raise BR.SessionError("invalid pre-review freeze receipt")
    for field in ("protocol_sha256", "amendment_sha256"):
        if not manifest.get(field) or manifest[field] != verification.get(field) or manifest[field] != receipt.get(field):
            raise BR.SessionError(f"{field} binding mismatch")
    for field in ("predictions_sha256", "models_sha256"):
        if not receipt.get(field) or verification.get(field) != receipt[field]:
            raise BR.SessionError(f"{field} public commitment mismatch")
    for filename, field in (("predictions.json", "predictions_sha256"), ("models.json", "models_sha256"),
                            ("features.json", "features_sha256"), ("cohort.json", "cohort_sha256"),
                            ("render.json", "render_sha256"), ("protocol.json", "protocol_sha256"),
                            ("source-colour-amendment.json", "amendment_sha256")):
        if A.sha(root / "key" / filename) != receipt.get(field):
            raise BR.SessionError(f"sealed private artifact changed: {filename}")
    for amendment in receipt.get("review_amendments", []):
        if A.sha(BR._contained(root, amendment["file"])) != amendment["sha256"]:
            raise BR.SessionError("authorized review amendment changed")
    for name in ("brightness2_review.py", "brightness2_review.lua"):
        if A.sha(Path(__file__).with_name(name)) != receipt.get("review_code_sha256", {}).get(name):
            raise BR.SessionError(f"review implementation changed: {name}")
    shots = manifest.get("shots")
    if not isinstance(shots, list) or not shots:
        raise BR.SessionError("no review shots")
    seen_shots, files = set(), set()
    for shot in shots:
        sid = shot.get("id")
        if not isinstance(sid, str) or not sid or sid in seen_shots:
            raise BR.SessionError("invalid/duplicate shot identity")
        seen_shots.add(sid)
        candidates = shot.get("candidates", [])
        if not candidates or type(shot.get("critic_start_index")) is not int or not 0 <= shot["critic_start_index"] < len(candidates):
            raise BR.SessionError("invalid candidate schedule")
        seen_candidates = set()
        for c in candidates:
            if not isinstance(c.get("id"), str) or not c["id"] or c["id"] in seen_candidates:
                raise BR.SessionError("invalid/duplicate candidate ID")
            seen_candidates.add(c["id"])
            path = BR._contained(root, c["file"])
            if c["file"] in files or not isinstance(c.get("sha256"), str) or len(c["sha256"]) != 64:
                raise BR.SessionError("duplicate media or missing media hash")
            files.add(c["file"])
            if verify_media and (not path.is_file() or A.sha(path) != c["sha256"]):
                raise BR.SessionError(f"media identity failed: {c['file']}")
    if not isinstance(manifest.get("issues"), list):
        raise BR.SessionError("missing issue schema")
    expected = {"shots": len(shots), "candidates": len(files), "trials": 0}
    if any(verification.get("counts", {}).get(k) != v for k, v in expected.items()):
        raise BR.SessionError("ready counts differ from manifest")
    return manifest, digest


def load_ratings(root, manifest, digest):
    root = Path(root)
    if manifest.get("experiment") != EXPERIMENT or manifest.get("mode") != MODE or manifest.get("trials") != []:
        raise BR.SessionError("critic-only rating schema mismatch")
    if BR._parse_jsonl(root / "ratings/preferences.jsonl"):
        raise BR.SessionError("preference rows are forbidden for this critic-only study")
    _, critic = BR.load_ratings(root, manifest, digest)
    for _, row in BR._parse_jsonl(root / "ratings/critic.jsonl"):
        if row.get("experiment") != EXPERIMENT or row.get("mode") != MODE:
            raise BR.SessionError("foreign critic experiment/mode")
    return critic


def progress_counts(manifest, critic):
    total = sum(len(s["candidates"]) for s in manifest["shots"])
    counts = {v: sum(r["verdict"] == v for r in critic.values()) for v in BR.CRITIC_VERDICTS}
    return {"total": total, "rated": len(critic), "unreviewed": total - len(critic), **counts}


def run_review(root, mpv, ipc=None):
    root = Path(root)
    manifest, digest = load_session(root)
    lock = BR._lock_ratings(root)
    try:
        critic = load_ratings(root, manifest, digest)
        counts = progress_counts(manifest, critic)
        print(f"Saved progress: {counts['rated']}/{counts['total']} judgments. Completed shots are skipped on resume.", flush=True)
        for index, shot in enumerate(manifest["shots"], 1):
            critic = load_ratings(root, manifest, digest)
            if all((shot["id"], c["id"]) in critic for c in shot["candidates"]):
                continue
            saved = sum((shot["id"], c["id"]) in critic for c in shot["candidates"])
            print(f"Reviewing {shot['id']} ({index}/{len(manifest['shots'])}): {saved}/{len(shot['candidates'])} candidates already saved.", flush=True)
            k = shot["critic_start_index"]
            ordered = shot["candidates"][k:] + shot["candidates"][:k]
            ids = [c["id"] for c in ordered]
            session = {"mode": MODE, "experiment": EXPERIMENT, "shot_id": shot["id"], "candidates": ids,
                       "issues": manifest["issues"], "manifest_sha256": digest,
                       "critic_log": str(root / "ratings/critic.jsonl"),
                       "saved": {cid: critic[(shot["id"], cid)] for cid in ids if (shot["id"], cid) in critic}}
            result = BR._run_mpv(mpv, SCRIPT, f"Usability review — {shot['id']}",
                [str(BR._contained(root, c["file"])) for c in ordered], 0, session, ipc, lock)
            critic = load_ratings(root, manifest, digest)
            saved = sum((shot["id"], c["id"]) in critic for c in shot["candidates"])
            counts = progress_counts(manifest, critic)
            print(f"{shot['id']}: saved {saved}/{len(shot['candidates'])} candidates; total {counts['rated']}/{counts['total']} judgments.", flush=True)
            if result is not None and result.get("status") == "error":
                raise BR.SessionError(f"player exited {result['returncode']}; saved rows retained")
            if result is None or result.get("status") != "complete":
                print("Review paused; confirmed verdicts saved. Relaunch to resume.", flush=True)
                return False
            if saved != len(shot["candidates"]):
                raise BR.SessionError("player reported a completed shot with missing saved verdicts")
        print("All usability judgments saved. No results were unsealed.", flush=True)
        return True
    finally:
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--mpv", default=BR.MPV)
    parser.add_argument("--ipc")
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args()
    if args.progress:
        manifest, digest = load_session(args.root, verify_media=False)
        print(json.dumps(progress_counts(manifest, load_ratings(args.root, manifest, digest))))
        return
    run_review(args.root, BR._resolve_mpv(args.mpv), args.ipc)


if __name__ == "__main__":
    main()
