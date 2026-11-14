"""mpv brightness A/B preference + critic review viewer.

Run: python brightness_review.py --root SESSION [--phase auto|preferences|critic]
     [--mpv PATH] [--ipc NAME]

Session layout (parent-provided):
  <root>/manifest.json  public manifest (schema 1)
  <root>/verification.json  public ready verification (schema 1, status passed)
  <root>/media/...  candidate clips referenced by manifest file paths
  <root>/ratings/preferences.jsonl  append-only terminal preference rows
  <root>/ratings/critic.jsonl  append-only per-verdict critic rows

mpv window keys are bound by brightness_review.lua; this driver launches one
mpv instance per pending item. Lua appends directly to the session log paths
(passed in the session object) per explicit verdict/decision with flush+close;
Python holds the ratings lock for the whole subprocess, then validates the
resulting records on exit. No double-append: on clean exit Python only reads
the result marker (complete vs abort) and revalidates.
"""
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SCHEMA = 1
MPV = "C:/mpv/mpv.exe"
SCRIPT = Path(__file__).with_name("brightness_review.lua")

PREF_CHOICES = ("A", "B", "same", "skip")
CRITIC_VERDICTS = ("usable", "reject", "uncertain", "skipped")


class SessionError(ValueError):
    pass


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _require(cond, msg):
    if not cond:
        raise SessionError(msg)


def _contained(root, rel):
    rp = Path(rel)
    _require(not rp.is_absolute(), f"media path must be relative: {rel!r}")
    full = (root / rp)
    try:
        full.resolve().relative_to(root.resolve())
    except (ValueError, OSError):
        raise SessionError(f"media path escapes root: {rel!r}")
    return full


def _check_elapsed(where, rec):
    v = rec.get("elapsed_seconds")
    _require(isinstance(v, (int, float)) and not isinstance(v, bool)
             and math.isfinite(v) and v >= 0, f"{where} elapsed_seconds must be finite >= 0")


def load_session(root, verify_media=True):
    """Load and validate manifest + ready verification.

    Returns (manifest, digest) where digest is sha256 of exact manifest bytes.
    trials may be [] (structural identities collapsed everywhere).
    start_index is strictly 0 or 1. Media paths must stay contained in root
    even when verify_media is False.
    """
    root = Path(root)
    mpath = root / "manifest.json"
    vpath = root / "verification.json"
    _require(mpath.is_file(), f"manifest.json not found: {mpath}")
    _require(vpath.is_file(), f"verification.json not found: {vpath}")
    raw = mpath.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except ValueError as e:
        raise SessionError(f"manifest.json invalid JSON: {e}")
    try:
        verification = json.loads(vpath.read_text(encoding="utf-8"))
    except ValueError as e:
        raise SessionError(f"verification.json invalid JSON: {e}")
    _require(manifest.get("schema") == 1, "manifest schema must be 1")
    _require(verification.get("schema") == 1, "verification schema must be 1")
    _require(verification.get("status") == "passed", "verification status must be 'passed'")
    _require(verification.get("manifest_sha256") == digest,
              "verification manifest_sha256 mismatch")
    _require("protocol_sha256" in verification, "verification missing protocol_sha256")
    _require(verification.get("protocol_sha256") == manifest.get("protocol_sha256"),
              "protocol_sha256 mismatch manifest vs verification")
    _require(manifest.get("experiment") == "brightness1", "manifest experiment must be brightness1")
    issues = manifest.get("issues")
    _require(isinstance(issues, list), "manifest issues must be a list")
    seen_kinds = set()
    for iss in issues:
        _require(isinstance(iss, dict), "issue entry must be an object")
        _require(isinstance(iss.get("kind"), str) and iss["kind"], "issue kind missing")
        _require(iss["kind"] not in seen_kinds, f"duplicate issue kind: {iss['kind']}")
        seen_kinds.add(iss["kind"])
        _require(isinstance(iss.get("directions"), list) and iss["directions"],
                  f"issue {iss['kind']} needs non-empty directions")
        for d in iss["directions"]:
            _require(isinstance(d, str) and d, f"issue {iss['kind']} bad direction")
    shots = manifest.get("shots")
    _require(isinstance(shots, list) and shots, "manifest shots must be non-empty list")
    cand_index = {}
    seen_shots = set()
    for s in shots:
        _require(isinstance(s, dict), "shot entry must be an object")
        sid = s.get("id")
        _require(isinstance(sid, str) and sid, "shot id missing")
        _require(sid not in seen_shots, f"duplicate shot id: {sid}")
        seen_shots.add(sid)
        cands = s.get("candidates")
        _require(isinstance(cands, list) and cands, f"shot {sid} needs candidates")
        seen_c = set()
        for c in cands:
            _require(isinstance(c, dict), "candidate entry must be an object")
            cid = c.get("id")
            _require(isinstance(cid, str) and cid, f"shot {sid} candidate id missing")
            _require(cid not in seen_c, f"duplicate candidate {sid}/{cid}")
            seen_c.add(cid)
            _require(isinstance(c.get("file"), str) and c["file"], f"candidate {sid}/{cid} file missing")
            _require(isinstance(c.get("sha256"), str) and c["sha256"], f"candidate {sid}/{cid} sha256 missing")
            cand_index[(sid, cid)] = c
            fpath = _contained(root, c["file"])
            if verify_media:
                _require(fpath.is_file(), f"media missing: {fpath}")
                if _sha256_file(fpath) != c["sha256"]:
                    raise SessionError(f"media hash mismatch: {fpath}")
        _require(type(s.get("critic_start_index")) is int, f"shot {sid} critic_start_index must be int")
        _require(0 <= s["critic_start_index"] < len(cands),
                  f"shot {sid} critic_start_index out of range")
    trials = manifest.get("trials")
    _require(isinstance(trials, list), "manifest trials must be a list")
    seen_t = set()
    for t in trials:
        _require(isinstance(t, dict), "trial entry must be an object")
        tid = t.get("id")
        _require(isinstance(tid, str) and tid, "trial id missing")
        _require(tid not in seen_t, f"duplicate trial id: {tid}")
        seen_t.add(tid)
        sid = t.get("shot_id")
        _require(sid in seen_shots, f"trial {tid} unknown shot_id {sid!r}")
        for side in ("A", "B"):
            _require((sid, t.get(side)) in cand_index,
                      f"trial {tid} unknown candidate {side}={t.get(side)!r}")
        _require(t["A"] != t["B"], f"trial {tid} A and B must differ")
        _require(type(t.get("start_index")) is int and t["start_index"] in (0, 1),
                  f"trial {tid} start_index must be 0 or 1")
    return manifest, digest


def _parse_jsonl(path):
    rows = []
    if not path.exists():
        return rows
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError as e:
            raise SessionError(f"{path.name}:{lineno} invalid JSON: {e}")
        if not isinstance(rec, dict):
            raise SessionError(f"{path.name}:{lineno} record must be an object")
        rows.append((lineno, rec))
    return rows


def load_ratings(root, manifest, digest):
    """Validate ratings strictly. Returns (prefs_by_trial, critic_by_pair).

    Later explicit critic revision for the same candidate supersedes earlier
    rows; history stays in the file. Critic rows require all preference trials
    complete (phase barrier). JSON null/empty tables never become labels.
    """
    root = Path(root)
    trials = {t["id"]: t for t in manifest["trials"]}
    shot_cands = {}
    for s in manifest["shots"]:
        for c in s["candidates"]:
            shot_cands[(s["id"], c["id"])] = c
    prefs = {}
    for lineno, rec in _parse_jsonl(root / "ratings" / "preferences.jsonl"):
        where = f"preferences.jsonl:{lineno}"
        _require(rec.get("schema") == 1, f"{where} schema must be 1")
        _require(rec.get("manifest_sha256") == digest, f"{where} foreign manifest_sha256")
        _require(rec.get("phase") == "preference", f"{where} phase must be 'preference'")
        tid = rec.get("trial_id")
        _require(isinstance(tid, str) and tid in trials, f"{where} unknown trial_id {tid!r}")
        t = trials[tid]
        _require(rec.get("shot_id") == t["shot_id"], f"{where} shot_id mismatch trial {tid}")
        _require(rec.get("A") == t["A"] and rec.get("B") == t["B"],
                  f"{where} A/B mismatch trial {tid}")
        choice = rec.get("choice")
        _require(choice in PREF_CHOICES, f"{where} bad choice {choice!r}")
        _require(type(rec.get("start_index")) is int and rec["start_index"] == t["start_index"],
                  f"{where} start_index mismatch trial {tid}")
        _check_elapsed(where, rec)
        visited = rec.get("visited")
        _require(isinstance(visited, list) and all(isinstance(v, str) for v in visited),
                  f"{where} visited must be a list of candidate IDs")
        _require(len(set(visited)) == len(visited), f"{where} visited must be unique")
        for v in visited:
            _require(v in (t["A"], t["B"]), f"{where} foreign visited id {v!r}")
        if choice != "skip":
            _require(set(visited) == {t["A"], t["B"]}, f"{where} non-skip needs both visited")
        if tid in prefs:
            prev = prefs[tid]
            _require(prev["choice"] == choice and prev["A"] == rec["A"] and prev["B"] == rec["B"],
                      f"{where} conflicting duplicate for trial {tid}")
        prefs[tid] = rec
    critic_rows = _parse_jsonl(root / "ratings" / "critic.jsonl")
    if critic_rows:
        missing = [tid for tid in trials if tid not in prefs]
        _require(not missing, f"critic rows present with {len(missing)} preferences pending")
    critic = {}
    for lineno, rec in critic_rows:
        where = f"critic.jsonl:{lineno}"
        _require(rec.get("schema") == 1, f"{where} schema must be 1")
        _require(rec.get("manifest_sha256") == digest, f"{where} foreign manifest_sha256")
        _require(rec.get("phase") == "critic", f"{where} phase must be 'critic'")
        key = (rec.get("shot_id"), rec.get("candidate_id"))
        _require(key in shot_cands, f"{where} unknown candidate {key!r}")
        verdict = rec.get("verdict")
        _require(verdict in CRITIC_VERDICTS, f"{where} bad verdict {verdict!r}")
        issues = rec.get("issues", [])
        _require(isinstance(issues, list), f"{where} issues must be a list")
        for iss in issues:
            _require(isinstance(iss, dict), f"{where} issue must be an object")
            kind = iss.get("kind")
            _require(isinstance(kind, str) and kind, f"{where} issue kind missing")
            spec = next((i for i in manifest["issues"] if i["kind"] == kind), None)
            _require(spec is not None, f"{where} foreign issue kind {kind!r}")
            direction = iss.get("direction")
            _require(isinstance(direction, str) and direction, f"{where} direction missing")
            _require(direction in spec["directions"],
                      f"{where} bad direction {direction!r} for kind {kind!r}")
            _require(isinstance(iss.get("note"), str), f"{where} note must be a string")
            if spec.get("require_note") or kind == "other":
                _require(iss["note"].strip() != "", f"{where} Other issue requires non-blank text")
        _check_elapsed(where, rec)
        critic[key] = rec
    return prefs, critic


def _lock_ratings(root):
    """Exclusive single-writer lock, held for the whole mpv subprocess.

    Raises SessionError if the lock is already held. Windows opens 'a+b',
    writes a byte if empty, seeks to 0 before locking.
    """
    lock_path = Path(root) / "ratings" / ".lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lock_path, "a+b")
    try:
        fh.seek(0, 2)
        if fh.tell() == 0:
            fh.write(b"\x00")
            fh.flush()
        fh.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fh
    except OSError as e:
        try:
            fh.close()
        except OSError:
            pass
        raise SessionError(f"ratings lock held: {e}")


def _resolve_mpv(mpv):
    if Path(mpv).is_file():
        return mpv
    found = shutil.which(mpv) or shutil.which("mpv")
    if not found:
        raise SystemExit(f"mpv not found: {mpv}")
    return found


def _run_mpv(mpv, script, title, files, start_index, session_obj, ipc, lock_fh, extra_args=()):
    with tempfile.TemporaryDirectory(prefix="bright-") as tmp:
        session_path = Path(tmp) / "session.json"
        result_path = Path(tmp) / "result.json"
        session_obj = dict(session_obj)
        session_obj["result_path"] = str(result_path)
        session_path.write_text(json.dumps(session_obj), encoding="utf-8")
        args = [mpv, f"--script={script}", "--loop-file=inf", "--keep-open=yes",
                "--osd-level=1", "--osd-font-size=24", f"--title={title}",
                f"--playlist-start={start_index}"]
        if ipc:
            args.append(f"--input-ipc-server={ipc}")
        args.extend(extra_args)
        args.append("--")
        args.extend(files)
        env = {**os.environ, "BRIGHT_SESSION": str(session_path)}
        code = subprocess.run(args, env=env).returncode
        if code != 0:
            return {"status": "error", "returncode": code}
        # Lua appends rows directly during the session; the marker only says
        # whether the shot/trial finished cleanly (complete) or aborted (q).
        if not result_path.exists():
            return None
        return json.loads(result_path.read_text(encoding="utf-8"))




def run_preferences(root, manifest, digest, mpv, ipc, lock_fh):
    prefs, _ = load_ratings(root, manifest, digest)
    pending = [t for t in manifest["trials"] if t["id"] not in prefs]
    shot_files = {}
    for s in manifest["shots"]:
        shot_files[s["id"]] = {c["id"]: str(Path(root) / c["file"]) for c in s["candidates"]}
    for t in pending:
        files = [shot_files[t["shot_id"]][t["A"]], shot_files[t["shot_id"]][t["B"]]]
        title = f"Brightness review - preferences - {t['shot_id']}/{t['id']}"
        res = _run_mpv(mpv, SCRIPT, title, files, t["start_index"],
                       {"mode": "preference", "trial_id": t["id"], "shot_id": t["shot_id"],
                        "A": t["A"], "B": t["B"], "start_index": t["start_index"],
                        "manifest_sha256": digest,
                        "preference_log": str(Path(root) / "ratings" / "preferences.jsonl")}, ipc, lock_fh)
        load_ratings(root, manifest, digest)  # Lua wrote directly; validate on exit
        if res is not None and res.get("status") == "error":
            raise SessionError(f"mpv exited {res['returncode']}; confirmed rows were retained")
        if res is None or res.get("status") != "complete":
            print(f"{t['id']}: aborted, saved rows kept", flush=True)
            return False
        print(f"{t['id']}: decision saved by viewer", flush=True)
    return True


def _shot_complete(critic, shot):
    return all((shot["id"], c["id"]) in critic for c in shot["candidates"])


def run_critic(root, manifest, digest, mpv, ipc, lock_fh):
    prefs, critic = load_ratings(root, manifest, digest)
    missing = [t["id"] for t in manifest["trials"] if t["id"] not in prefs]
    if missing:
        raise SystemExit(f"critic blocked: {len(missing)} preference trials pending "
                         f"(e.g. {missing[:3]})")
    for s in manifest["shots"]:
        _, critic = load_ratings(root, manifest, digest)
        if _shot_complete(critic, s):
            continue  # resume: skip already-complete shots
        cands = s["candidates"]
        idx = s["critic_start_index"]
        order = cands[idx:] + cands[:idx]
        files = [str(Path(root) / c["file"]) for c in order]
        ids = [c["id"] for c in order]
        saved = {cid: critic[(s["id"], cid)] for cid in ids if (s["id"], cid) in critic}
        title = f"Brightness review - critic - {s['id']}"
        res = _run_mpv(mpv, SCRIPT, title, files, 0,
                       {"mode": "critic", "shot_id": s["id"], "candidates": ids,
                        "issues": manifest["issues"], "manifest_sha256": digest,
                        "critic_log": str(Path(root) / "ratings" / "critic.jsonl"),
                        "saved": saved}, ipc, lock_fh)
        load_ratings(root, manifest, digest)  # per-verdict rows already appended+flushed by Lua
        if res is not None and res.get("status") == "error":
            raise SessionError(f"mpv exited {res['returncode']}; confirmed rows were retained")
        if res is None or res.get("status") != "complete":
            print(f"{s['id']}: shot closed, saved verdicts kept", flush=True)
            return False
        print(f"{s['id']}: shot complete", flush=True)
    return True


def main():
    root = None
    phase = "auto"
    mpv = MPV
    ipc = None
    argv = sys.argv[1:]
    vals = {}
    i = 0
    while i < len(argv):
        a = argv[i]
        key, eq, value = a.partition("=")
        if not eq:
            if key.startswith("--") and i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                value = argv[i + 1]
                i += 1
            else:
                raise SystemExit(f"unknown argument: {a}")
        vals[key] = value
        i += 1
    unknown = set(vals) - {"--root", "--phase", "--mpv", "--ipc"}
    if unknown:
        raise SystemExit(f"unknown argument: {sorted(unknown)}")
    if "--root" not in vals:
        raise SystemExit("usage: python brightness_review.py --root SESSION [--phase auto|preferences|critic]")
    root = Path(vals["--root"])
    phase = vals.get("--phase", "auto")
    mpv = vals.get("--mpv", MPV)
    ipc = vals.get("--ipc")
    if phase not in ("auto", "preferences", "critic"):
        raise SystemExit(f"unknown phase: {phase}")
    mpv = _resolve_mpv(mpv)
    manifest, digest = load_session(root)
    load_ratings(root, manifest, digest)
    lock_fh = _lock_ratings(root)  # held for all subprocesses below
    try:
        if phase == "preferences":
            run_preferences(root, manifest, digest, mpv, ipc, lock_fh)
        elif phase == "critic":
            run_critic(root, manifest, digest, mpv, ipc, lock_fh)
        else:
            prefs, _ = load_ratings(root, manifest, digest)
            pending = [t for t in manifest["trials"] if t["id"] not in prefs]
            if pending:
                if not run_preferences(root, manifest, digest, mpv, ipc, lock_fh):
                    return
            run_critic(root, manifest, digest, mpv, ipc, lock_fh)
        load_ratings(root, manifest, digest)
    finally:
        try:
            lock_fh.close()
        except OSError:
            pass


if __name__ == "__main__":
    main()
