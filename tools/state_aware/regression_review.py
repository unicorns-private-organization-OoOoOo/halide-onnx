"""Blinded HDR viewing and separate human-rating summary for the frozen regression study."""
import argparse
import json
import random
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import pair_view as P
import regression_set as R

HDR_ARGS = ("--no-config", "--load-scripts=no", "--vo=gpu-next", "--gpu-api=d3d11", "--gpu-context=d3d11",
            "--target-colorspace-hint=yes", "--target-trc=pq", "--target-prim=bt.2020",
            "--target-peak=1000", "--hdr-compute-peak=no", "--volume=0", "--audio=no",
            "--title=HDR blind A/B", "--osd-playing-msg=", "--term-playing-msg=")


def clean_player(manifest):
    source = Path(P.MPV).parent
    target = R.work(manifest) / "player"
    receipt = target / "identity.json"
    excluded = {"dxgi.dll", "d3d11.dll", "d3d9.dll", "opengl32.dll", "reshade64.dll"}
    if not receipt.exists():
        target.mkdir(parents=True, exist_ok=True)
        files = [source / "mpv.exe", source / "mpv.com"]
        files += sorted(p for p in source.glob("*.dll") if p.name.lower() not in excluded)
        hashes = {}
        for path in files:
            dest = target / path.name
            shutil.copyfile(path, dest)
            hashes[path.name] = R.digest(dest)
        temporary = receipt.with_suffix(".tmp")
        temporary.write_text(json.dumps({"source": str(source), "files": hashes,
                                        "excluded_hooks": sorted(excluded)}, indent=2), encoding="utf-8")
        temporary.replace(receipt)
    saved = json.loads(receipt.read_text())
    if any(p.name.lower() in excluded for p in target.iterdir()):
        raise ValueError("graphics hook found in the isolated study player directory")
    for name, checksum in saved["files"].items():
        if R.digest(target / name) != checksum:
            raise ValueError(f"study player binary changed: {name}")
    return str(target / "mpv.exe")


def ready(manifest, identity):
    root = R.work(manifest) / "review" / manifest["review"]["set_name"]
    seal = json.loads((root / "ready.json").read_text())
    if seal["manifest_sha256"] != identity or len(seal["files"]) != 60:
        raise ValueError("review set is not sealed for this frozen manifest")
    for name, checksum in seal["files"].items():
        if R.digest(root / name) != checksum:
            raise ValueError(f"review media changed: {name}")
    if R.digest(root / "key.json") != seal["key_sha256"]:
        raise ValueError("blind key changed")
    return root, json.loads((root / "key.json").read_text())


def ratings(path, identity, keys):
    records = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["manifest_sha256"] != identity or row["pair"] not in keys:
                raise ValueError("ratings belong to another study")
            if row["pick"] not in ("A", "B", "same"):
                raise ValueError("unsupported saved judgment")
            records[row["pair"]] = row
    return records


def summarize(manifest, identity, key, rows):
    if len(rows) != len(key):
        print(f"Human review incomplete: {len(rows)}/{len(key)}. No preference conclusion.")
        return
    wins = losses = ties = 0
    titles = {}
    for pair, row in rows.items():
        if row["pick"] == "same":
            delta = 0
            ties += 1
        elif key[pair]["settings"][row["pick"]]["side"] == "candidate":
            delta = 1
            wins += 1
        else:
            delta = -1
            losses += 1
        titles.setdefault(key[pair]["title"], []).append(delta)
    title_means = np.array([np.mean(v) for v in titles.values()])
    rng = np.random.default_rng(manifest["review"]["seed"])
    draws = rng.choice(title_means, size=(10000, len(title_means))).mean(axis=1)
    interval = np.quantile(draws, [0.025, 0.975]).tolist()
    metric_path = R.work(manifest) / "metrics/comparison.json"
    metric = json.loads(metric_path.read_text()) if metric_path.exists() else None
    result = {"manifest_sha256": identity, "rated": len(rows), "candidate_wins": wins,
              "default_wins": losses, "ties": ties, "title_mean_preference": float(title_means.mean()),
              "title_bootstrap_ci95": interval, "per_title": titles,
              "metric_screen_pass": bool(metric and metric.get("manifest_sha256") == identity and metric["pass"]),
              "human_preference_support": interval[0] > 0, "ship_authorized": False,
              "scope": "research-only; same development titles, no automatic default change"}
    out = R.work(manifest) / "review-results.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("check", "review", "results"))
    p.add_argument("--manifest", type=Path, default=R.MANIFEST)
    p.add_argument("--mpv", help="explicit alternate player; default is an isolated copy without local graphics hooks")
    p.add_argument("--condition", default="Windows HDR enabled; same display and ambient light")
    p.add_argument("--preview", action="store_true", help="open one pair without saving any rating")
    p.add_argument("--ipc")
    args = p.parse_args()
    manifest, identity = R.load(args.manifest)
    root, key = ready(manifest, identity)
    log = R.work(manifest) / manifest["review"]["ratings"]
    rows = ratings(log, identity, key)
    if args.stage == "check":
        print(f"Sealed review set: {len(key)} pairs, 60 verified HDR files. Ratings: {len(rows)}/{len(key)}.")
        return
    if args.stage == "results":
        summarize(manifest, identity, key, rows)
        return
    mpv = P.resolve_mpv(args.mpv or clean_player(manifest))
    version = subprocess.run([mpv, "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    print("Enable Windows HDR before viewing. Do not change display or ambient settings during the study.")
    print("Tab or 1/2 switches; a/b clear preference; Shift+A/B slight; s same; x skip; q abort.")
    print("Tags: k skin, w whites, l blacks, c colour, d detail, h brightness, r artefacts.")
    print("No settings or side mapping will be printed. Resume with this same command.")
    for pair in key:
        if pair in rows and not args.preview:
            continue
        files = [str(root / f"{pair}_{label}.mkv") for label in ("A", "B")]
        print(f"{pair}: {len(rows)}/{len(key)} judgments saved", flush=True)
        response = P.view_pair(pair, files, random.SystemRandom().randrange(2), mpv, args.ipc, HDR_ARGS)
        if args.preview:
            print("Preview ended; no rating saved.")
            return
        if response is None:
            print("Paused. Confirmed judgments retained.")
            return
        if response["pick"] == "skip":
            continue
        note = input("Optional reason (Enter to omit): ").strip()
        record = {"manifest_sha256": identity, "pair": pair, "pick": response["pick"],
                  "strength": response["strength"], "tags": response["tags"], "note": note,
                  "condition": args.condition, "player": version, "player_options": list(HDR_ARGS),
                  "timestamp": datetime.now(timezone.utc).isoformat()}
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        rows[pair] = record
        print(f"{pair}: judgment saved", flush=True)
    if len(rows) == len(key):
        print("All 30 judgments saved. Run the results command to unblind the aggregate.")
    else:
        print(f"{len(rows)}/{len(key)} saved; skipped pairs remain available on resume.")


if __name__ == "__main__":
    main()
