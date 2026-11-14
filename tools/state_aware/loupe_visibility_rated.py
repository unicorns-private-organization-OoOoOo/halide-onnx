"""Does anything visibly change? ColorVideoVDP JOD for every rated pair against what the reviewer said."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loupe_joint as J

ROOT = Path(__file__).resolve().parents[2]
BANDS = (("invisible >=9.8", 9.8, 99), ("faint 9.5-9.8", 9.5, 9.8), ("visible <9.5", -99, 9.5))


def band(jod):
    return next(name for name, lo, hi in BANDS if lo <= jod < hi)


def main():
    work = ROOT / "cmake-build-director/cvvdp-rated"
    rows = json.loads((work / "results.json").read_text())
    verdicts = {}
    for name in J.EXPERIMENTS:
        for (shot, cand), row in J.latest(J.SESSIONS / name / "ratings/critic.jsonl",
                                           lambda r: (r["shot_id"], r["candidate_id"])).items():
            verdicts[f"{name}/{shot}/{cand}"] = row["verdict"]
    table = {}
    for r in rows:
        if r["kind"] == "v5ab":
            label = "tie/weak" if abs(r["y"] - 0.5) < 0.3 else "hard pick"
        else:
            name, shot, pair = r["id"].split("/")
            a, b = (verdicts.get(f"{name}/{shot}/{c}") for c in pair.split("-"))
            definite = {"usable", "reject"}
            label = ("verdicts differ" if a in definite and b in definite and a != b else
                     "verdicts same" if a in definite and a == b else "uncertain/skipped")
        cell = table.setdefault(r["kind"], {}).setdefault(label, {name: 0 for name, *_ in BANDS})
        cell[band(r["jod"])] += 1
    summary = {"pairs": len(rows), "table": table,
               "jod_range": [min(r["jod"] for r in rows), max(r["jod"] for r in rows)]}
    (work / "summary.json").write_text(json.dumps(summary, indent=1))
    for kind, labels in table.items():
        for label, counts in labels.items():
            print(f"{kind:12} {label:18} " + "  ".join(f"{k}: {v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
