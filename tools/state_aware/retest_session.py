"""Pre-registered blinded retest: taste repeatability, plus per-level damage labels for validating Loupe.

plan:     choose 10 slider1 repeats and 12 new film shots; write the new-shot list and the preregistration.
assemble: after rendering, build one shuffled slider session with neutral shot IDs; the key stays in key/.
score:    after rating, apply the pre-registered rules and summarise the damage labels.
"""
import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path

import loupe

SESSION = Path("G:/state-aware/retest1")
SLIDER1 = Path("G:/state-aware/slider1")
INVENTORY = Path("G:/state-aware/inventory-films.json")
CONTRACT = Path(__file__).resolve().parents[2] / "cmake-build-director/overnight-v1/contract.json"
LOOKS = [round(1.0 + 0.1 * i, 1) for i in range(7)]
SEED = 20261107
REPEATS = 10
PER_TITLE = 2
SECONDS = 6.0
MIN_SHOT = 6.5
EDGE = (300.0, 600.0)
GAP = 600.0
REASONS = [{"key": "s", "name": "skin"}, {"key": "k", "name": "blacks"}, {"key": "c", "name": "clipping"},
           {"key": "w", "name": "white_tint"}, {"key": "h", "name": "sky"}, {"key": "v", "name": "colour"},
           {"key": "d", "name": "over_detail"}, {"key": "g", "name": "grain"}, {"key": "x", "name": "blocks"},
           {"key": "p", "name": "flicker"}, {"key": "o", "name": "other"}]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1), encoding="utf-8")


def candidate_shots(source):
    cuts = [source["content_start"], *source["cuts"], source["content_end"]]
    low, high = source["content_start"] + EDGE[0], source["content_end"] - EDGE[1]
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if b - a >= MIN_SHOT and low <= a and b <= high]


def plan(args):
    out = args.session
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; refusing to replace a pre-registered plan")
    rng = random.Random(SEED)
    rated = set(json.loads(CONTRACT.read_text())["canonical_title_groups"])
    sources = [s for s in json.loads(INVENTORY.read_text())["sources"]
               if loupe.title_group(s["title"]) not in rated]
    groups = sorted({loupe.title_group(s["title"]) for s in sources})
    if len(groups) * PER_TITLE < 10:
        raise SystemExit(f"only {len(groups)} unrated titles")
    new = []
    for source in sorted(sources, key=lambda s: s["title"]):
        chosen = []
        for start, end in rng.sample(candidate_shots(source), k=len(candidate_shots(source))):
            if all(abs(start - c[0]) >= GAP for c in chosen):
                chosen.append((start, end))
            if len(chosen) == PER_TITLE:
                break
        if len(chosen) != PER_TITLE:
            raise SystemExit(f"{source['title']}: not enough separated shots")
        for start, end in sorted(chosen):
            new.append({"shot_id": f"new{len(new) + 1:02d}", "title": source["title"],
                        "title_group": loupe.title_group(source["title"]), "series": source.get("series"),
                        "path": source["path"], "start": round(start + 0.25, 3), "seconds": SECONDS,
                        "crop": source["crop"], "shot_end": end})
    old = json.loads((SLIDER1 / "shots.json").read_text())
    repeats = sorted(rng.sample([s["shot_id"] for s in old], REPEATS))
    write_json(out / "new" / "shots.json", new)
    prereg = {
        "seed": SEED, "repeats": repeats, "new_shots": [s["shot_id"] for s in new], "new_titles": groups,
        "selection": (f"Unrated film titles only; uniform random shots of at least {MIN_SHOT} s, at least {EDGE[0]} s "
                      f"after content start and {EDGE[1]} s before content end, {PER_TITLE} per title at least "
                      f"{GAP} s apart. Repeats: uniform random {REPEATS} of the 20 slider1 shots."),
        "task": ("Per shot: the unchanged slider1 single pick (Enter accepts), then a second pass on the same shot "
                 "marking every level that is visibly broken, with one or more reasons. The pick is fixed before "
                 "marking starts. Separate log; never merged into loupe training data."),
        "reasons": REASONS,
        "retest_rule": {"metric": "mean |repeat pick - slider1 pick| over the repeats",
                        "taste_learnable_if_at_most": 0.05, "taste_not_learnable_per_shot_if_at_least": 0.08,
                        "between": "inconclusive",
                        "consequence": ("Below the ceiling, per-shot value must come from correctness (Loupe and "
                                        "the damage weights), not from predicting the exact pick.")},
        "damage_labels": ("Used to validate Loupe's per-failure verdicts on held-out shots. They are not used to "
                          "fit anything before that validation is pre-registered separately."),
        "slider1_sha256": sha256(SLIDER1 / "shots.json"), "inventory_sha256": sha256(INVENTORY),
    }
    write_json(out / "key" / "preregistration.json", prereg)
    print(json.dumps({"new_shots": len(new), "titles": groups, "repeats": len(repeats)}))


def assemble(args):
    out = args.session
    prereg = json.loads((out / "key" / "preregistration.json").read_text())
    session = out / "slider"
    if session.exists():
        raise SystemExit(f"{session} exists; refusing to reshuffle")
    sources = [(SLIDER1, s) for s in prereg["repeats"]] + [(out / "new", s) for s in prereg["new_shots"]]
    rng = random.Random(SEED + 1)
    rng.shuffle(sources)
    key, shots = {}, []
    for index, (root, shot) in enumerate(sources, 1):
        neutral = f"s{index:02d}"
        verification = json.loads((root / shot / "provenance.json").read_text())["files"]
        target = session / neutral
        target.mkdir(parents=True)
        for look in LOOKS:
            name = f"look_{look:.1f}.mp4"
            shutil.copyfile(root / shot / name, target / name)
            if sha256(target / name) != verification[name]["sha256"]:
                raise SystemExit(f"copy digest mismatch: {target / name}")
        key[neutral] = {"origin": "repeat" if root == SLIDER1 else "new", "shot": shot}
        shots.append({"shot_id": neutral})
    write_json(session / "shots.json", shots)
    write_json(session / "reasons.json", REASONS)
    write_json(out / "key" / "slider_key.json", key)
    viewer = Path(__file__).with_name("slider_view.py").as_posix()
    command = (f"& 'C:/Users/samha/AppData/Local/Programs/Python/Python313/python.exe' '{viewer}' "
               f"--root={session.as_posix()} --log={(out / 'slider.jsonl').as_posix()} --condition=retest1")
    keys = "  ".join(f"{r['key']}={r['name']}" for r in REASONS)
    (out / "README.txt").write_text(
        "Blinded retest (about 30-40 minutes). Windows HDR on, same room and brightness as before.\n"
        "Do not open key/ or any provenance.json until scoring is done.\n\n"
        "Run:\n   " + command + "\n\n"
        "Each shot has two steps:\n"
        "1. Pick, exactly as before: 1-7 or Left/Right change the look, Enter accepts your favourite.\n"
        "2. Mark: the pick is now fixed. Move through the levels again and, on any level that looks broken,\n"
        "   toggle one or more reasons. Unmarked levels count as acceptable. Enter finishes the shot.\n"
        "   " + keys + "\n"
        "q/Escape stops without logging the current shot; rerunning resumes.\n",
        encoding="utf-8")
    print(command)


def score(args):
    out = args.session
    prereg = json.loads((out / "key" / "preregistration.json").read_text())
    key = json.loads((out / "key" / "slider_key.json").read_text())
    records = {json.loads(l)["shot"]: json.loads(l)
               for l in (out / "slider.jsonl").read_text().splitlines() if l.strip()}
    first = {json.loads(l)["shot"]: json.loads(l)["chosen_level"]
             for l in Path("G:/state-aware/director/slider.jsonl").read_text().splitlines() if l.strip()}
    missing = sorted(set(key) - set(records))
    if missing:
        raise SystemExit(f"slider picks missing for {missing}")
    retest = [abs(records[n]["chosen_level"] - first[k["shot"]]) for n, k in key.items() if k["origin"] == "repeat"]
    retest_mae = sum(retest) / len(retest)
    rule = prereg["retest_rule"]
    verdict = ("taste not learnable per shot" if retest_mae >= rule["taste_not_learnable_per_shot_if_at_least"] else
               "taste learnable" if retest_mae <= rule["taste_learnable_if_at_most"] else "inconclusive")
    reasons = {r["name"]: 0 for r in REASONS}
    shots_with_damage, picked_broken = 0, 0
    for record in records.values():
        marks = record.get("marks") or {}
        shots_with_damage += bool(marks)
        picked_broken += f"{record['chosen_level']:.1f}" in marks
        for names in marks.values():
            for name in names:
                reasons[name] += 1
    result = {"retest_mae": retest_mae, "retest_n": len(retest), "retest_verdict": verdict,
              "shots": len(records), "shots_with_a_broken_level": shots_with_damage,
              "picks_marked_broken": picked_broken, "broken_level_marks_by_reason": reasons}
    write_json(out / "key" / "result.json", result)
    print(json.dumps(result, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("plan", "assemble", "score"))
    parser.add_argument("--session", type=Path, default=SESSION)
    args = parser.parse_args()
    {"plan": plan, "assemble": assemble, "score": score}[args.step](args)


if __name__ == "__main__":
    main()
