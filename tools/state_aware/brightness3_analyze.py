"""Apply the frozen brightness3 default-setting decision rule once all judgments are terminal."""
import argparse
import json
from pathlib import Path

import audit_brightness_loupe as A
import brightness3_review as V

RULE = {"max_reject": 1, "min_usable": 8, "min_gain_over_current": 4, "max_worst_case_reject": 3, "dark_flag_rejects": 2}


def tally(rows, name):
    verdicts = [r[name] for r in rows]
    return {"usable": verdicts.count("usable"), "reject": verdicts.count("reject"),
            "unknown": sum(v in ("uncertain", "skipped") for v in verdicts),
            "dark_reject": sum(r[name] == "reject" and r["stratum"] == "dark" for r in rows)}


def passes(stats, current):
    return (stats["reject"] <= RULE["max_reject"] and stats["usable"] >= RULE["min_usable"]
            and stats["usable"] - current["usable"] >= RULE["min_gain_over_current"]
            and stats["reject"] + stats["unknown"] <= RULE["max_worst_case_reject"])


def analyze(root):
    root = Path(root)
    manifest, digest = V.load_session(root)
    lock = V.BR._lock_ratings(root)
    try:
        critic = V.load_ratings(root, manifest, digest)
        if len(critic) != sum(len(s["candidates"]) for s in manifest["shots"]):
            raise V.BR.SessionError("review incomplete; decision refused")
        frozen = root / "key/ratings-frozen.jsonl"
        if frozen.exists():
            raise V.BR.SessionError("decision already ran")
        frozen.write_bytes((root / "ratings/critic.jsonl").read_bytes())
        render = A.load(root / "key/render.json")
        rows = [{"shot": s["id"], "stratum": s["stratum"],
                 **{name: critic[(s["id"], cell["candidate_id"])]["verdict"] for name, cell in s["cells"].items()},
                 "issues": {name: critic[(s["id"], cell["candidate_id"])].get("issues", []) for name, cell in s["cells"].items()}}
                for s in render["shots"]]
        stats = {name: tally(rows, name) for name in ("current", "candidate", "intermediate")}
        if passes(stats["candidate"], stats["current"]):
            status, adopted = "ADOPT", "candidate"
        elif passes(stats["intermediate"], stats["current"]):
            status, adopted = "ADOPT", "intermediate"
        elif all(stats[n]["reject"] >= 3 and stats[n]["usable"] - stats["current"]["usable"] < 4 for n in ("candidate", "intermediate")):
            status, adopted = "KEEP", "current"
        else:
            status, adopted = "INCONCLUSIVE", None
        result = {"schema": 1, "experiment": V.EXPERIMENT, "status": status, "adopted_cell": adopted,
                  "dark_flag": bool(adopted) and stats[adopted]["dark_reject"] >= RULE["dark_flag_rejects"],
                  "rule": RULE, "stats": stats, "per_shot": rows,
                  "ratings_frozen_sha256": A.sha(frozen), "manifest_sha256": digest}
        A.atomic_json(root / "key/results.json", result)
        print(json.dumps({k: result[k] for k in ("status", "adopted_cell", "dark_flag", "stats")}, indent=1))
    finally:
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    analyze(parser.parse_args().root)


if __name__ == "__main__":
    main()
