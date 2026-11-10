"""Self-paced critic-only viewer for the model-free brightness3 default check."""
import argparse
import json
from pathlib import Path

import audit_brightness_loupe as A
import brightness_review as BR

EXPERIMENT = "brightness3-default-check"
MODE = "critic_only"
SCRIPT = Path(__file__).with_suffix(".lua")


def load_session(root, verify_media=True):
    root = Path(root)
    manifest, verification = A.load(root / "manifest.json"), A.load(root / "verification.json")
    digest = A.sha(root / "manifest.json")
    if manifest.get("experiment") != EXPERIMENT or manifest.get("mode") != MODE or manifest.get("trials") != []:
        raise BR.SessionError("not a brightness3 critic-only session")
    if verification.get("status") != "passed" or verification.get("manifest_sha256") != digest or verification.get("problems") != []:
        raise BR.SessionError("session is not sealed and ready")
    for name, path in (("render_sha256", "key/render.json"), ("cohort_sha256", "key/cohort.json")):
        if A.sha(root / path) != verification[name]:
            raise BR.SessionError(f"private artifact changed: {path}")
    for name in ("brightness3_review.py", "brightness3_review.lua"):
        if A.sha(Path(__file__).with_name(name)) != verification["code_sha256"][name]:
            raise BR.SessionError(f"review implementation changed: {name}")
    total = 0
    for shot in manifest["shots"]:
        for c in shot["candidates"]:
            path = BR._contained(root, c["file"])
            if verify_media and A.sha(path) != c["sha256"]:
                raise BR.SessionError(f"media identity failed: {c['file']}")
            total += 1
    if verification["counts"] != {"shots": len(manifest["shots"]), "candidates": total, "trials": 0}:
        raise BR.SessionError("ready counts differ from manifest")
    return manifest, digest


def load_ratings(root, manifest, digest):
    root = Path(root)
    if BR._parse_jsonl(root / "ratings/preferences.jsonl"):
        raise BR.SessionError("preference rows are forbidden")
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
        print("All usability judgments saved.", flush=True)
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
