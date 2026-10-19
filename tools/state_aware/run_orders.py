"""Run every stage order on a split with analytic stages and record per-frame metrics.

Each scene is one work unit: its mid frame and the following window frames. Every order
uses the same formation amplitude A0, computed from the original frame (common
original-frame budget), so orders differ only in what D and E do and where they sit.
"""
import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import metrics as M
import stages as S

SPLIT_GAIN = math.sqrt(S.DETAIL_GAIN)
ORDERS = ("F", "D>F", "E>F", "F>E", "D>E>F", "E>D>F", "D>F>E", "D>Es>F>Es")


def run_order(order, x0, code, A0, timings):
    def timed(name, fn):
        start = time.perf_counter()
        value = fn()
        timings[name] = timings.get(name, 0.0) + time.perf_counter() - start
        return value

    x = x0
    nits = None
    for stage in order.split(">"):
        if stage == "D":
            x = timed("D", lambda: S.deband(x, code)[0])
        elif stage == "E":
            if nits is None:
                x = timed("E_pre", lambda: S.detail_pre(x, code)[0])
            else:
                nits = timed("E_post", lambda: S.detail_post(nits)[0])
        elif stage == "Es":
            if nits is None:
                x = timed("E_pre", lambda: S.detail_pre(x, code, gain=SPLIT_GAIN)[0])
            else:
                nits = timed("E_post", lambda: S.detail_post(nits, gain=SPLIT_GAIN)[0])
        elif stage == "F":
            nits = timed("F", lambda: S.formation(x, A=A0)[0])
    return nits


def scene_unit(entries, orders):
    frames = sorted(entries, key=lambda e: e["frame"])
    sources, outputs, records = [], {o: [] for o in orders}, []
    for entry in frames:
        x0 = S.load_frame(entry["path"])
        code = S.code_step(entry["bit_depth"])
        A0 = S.formation_amplitude(x0)
        timings = {order: {} for order in orders}
        per_order = {order: run_order(order, x0, code, A0, timings[order]) for order in orders}
        base = per_order["F"]
        sources.append(x0)
        for order in orders:
            outputs[order].append(per_order[order])
            records.append({**{k: entry[k] for k in ("split", "title", "scene", "frame", "kind", "bit_depth")},
                            "source": entry["source"], "order": order, "A0": float(A0),
                            **M.frame_metrics(x0, per_order[order], base, code)})
        for record in records[-len(orders):]:
            record["stage_seconds"] = timings[record["order"]]
    flicker = {order: M.temporal_flicker(sources, outputs[order], outputs["F"]) for order in orders}
    for record in records:
        record.update(flicker[record["order"]])
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--limit-scenes", type=int, default=0)
    args = parser.parse_args()
    manifest = [e for e in json.loads(Path(args.manifest).read_text()) if e["split"] == args.split]
    scenes = {}
    for entry in manifest:
        scenes.setdefault((entry["source"], entry["scene"]), []).append(entry)
    units = []
    for key, entries in sorted(scenes.items()):
        windows = [e["frame"] for e in entries if e["kind"] == "window"]
        if not windows:
            continue
        start = min(windows) - 1
        wanted = set(range(start, start + args.window))
        chosen = sorted((e for e in entries if e["frame"] in wanted), key=lambda e: e["frame"])
        if len(chosen) == args.window:
            units.append(chosen)
    if args.limit_scenes:
        units = units[:args.limit_scenes]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool, open(output / "records.jsonl", "w") as sink:
        futures = [pool.submit(scene_unit, unit, ORDERS) for unit in units]
        for done, future in enumerate(as_completed(futures), 1):
            for record in future.result():
                sink.write(json.dumps(record) + "\n")
            sink.flush()
            print(f"{done}/{len(units)} scenes, {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
