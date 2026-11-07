"""Descriptive brightness1 analysis; refuses unblinding until both rating passes finish."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from brightness_review import SessionError, load_ratings, load_session


EDGE_IDS = ("budget_at_700", "budget_at_1500", "amp_at_1.1", "amp_at_1.6")
CELL_IDS = ("b0a0", "b0a1", "b1a0", "b1a1")
HUMAN_DIRECTIONS = ("higher", "lower", "same")


def edge_direction(edge, trials, preferences):
    low, high, tid = edge["low_candidate"], edge["high_candidate"], edge["trial_id"]
    if low == high:
        if tid is not None:
            raise SessionError("identical endpoints must not have a human trial")
        return "identical"
    if tid not in trials:
        raise SessionError(f"unknown edge trial {tid!r}")
    trial = trials[tid]
    if {trial["A"], trial["B"]} != {low, high}:
        raise SessionError(f"edge endpoints disagree with trial {tid}")
    if tid not in preferences:
        return "missing"
    choice = preferences[tid]["choice"]
    if choice == "skip":
        return "skipped"
    if choice == "same":
        return "same"
    if choice not in ("A", "B"):
        raise SessionError(f"invalid preference {choice!r}")
    return "higher" if trial[choice] == high else "lower"


def context_change(first, second):
    if first in ("missing", "skipped") or second in ("missing", "skipped"):
        return "unevaluable"
    if "identical" in (first, second):
        return "structural_identity"
    if {first, second} == {"higher", "lower"}:
        return "observed_reversal"
    if first == second:
        return "tie_at_both" if first == "same" else "stable_strict_direction"
    if "same" in (first, second):
        return "strict_vs_tie"
    raise SessionError(f"invalid conditional directions: {first}, {second}")


def usability_contrast(cells):
    verdicts = {cell["id"]: cell["verdict"] for cell in cells}
    if set(verdicts) != set(CELL_IDS):
        raise SessionError("expected all four factorial cells")
    if any(value not in ("usable", "reject") for value in verdicts.values()):
        return None
    usable = {key: int(value == "usable") for key, value in verdicts.items()}
    return (usable["b1a1"] - usable["b0a1"]) - (usable["b1a0"] - usable["b0a0"])


def equal_title_fractions(rows, edge_id):
    fractions = []
    for title in sorted({row["title_group"] for row in rows}):
        values = [row["edge_responses"][edge_id] for row in rows if row["title_group"] == title]
        observed = [value for value in values if value in HUMAN_DIRECTIONS]
        if observed:
            fractions.append({value: observed.count(value) / len(observed) for value in HUMAN_DIRECTIONS})
    return {"evaluable_titles": len(fractions),
            "fractions": {value: sum(row[value] for row in fractions) / len(fractions)
                          if fractions else None for value in HUMAN_DIRECTIONS}}


def summarize(manifest, private, preferences, critic):
    public_shots = {shot["id"]: shot for shot in manifest["shots"]}
    private_shots = {shot["id"]: shot for shot in private["shots"]}
    if len(private_shots) != len(private["shots"]) or set(public_shots) != set(private_shots):
        raise SessionError("private/public shot identities differ")
    trials = {trial["id"]: trial for trial in manifest["trials"]}
    rows = []
    for sid, shot in public_shots.items():
        key = private_shots[sid]
        cells = key["cells"]
        if len(cells) != 4 or {cell["id"] for cell in cells} != set(CELL_IDS):
            raise SessionError(f"{sid}: expected four factorial cells")
        candidates = {candidate["id"] for candidate in shot["candidates"]}
        if {cell["candidate_id"] for cell in cells} != candidates:
            raise SessionError(f"{sid}: cell aliases do not cover delivered candidates")
        edges = {edge["id"]: edge for edge in key["edges"]}
        if len(key["edges"]) != 4 or set(edges) != set(EDGE_IDS):
            raise SessionError(f"{sid}: expected four conditional edges")
        by_cell = {cell["id"]: cell for cell in cells}
        responses = {}
        for eid, edge in edges.items():
            if (by_cell[edge["low"]]["candidate_id"] != edge["low_candidate"] or
                    by_cell[edge["high"]]["candidate_id"] != edge["high_candidate"]):
                raise SessionError(f"{sid}/{eid}: inconsistent cell aliases")
            if edge["trial_id"] is not None:
                if edge["trial_id"] not in trials or trials[edge["trial_id"]]["shot_id"] != sid:
                    raise SessionError(f"{sid}/{eid}: missing trial or trial belongs to another shot")
            responses[eid] = edge_direction(edge, trials, preferences)
        statuses = Counter(critic.get((sid, cid), {}).get("verdict", "unreviewed") for cid in candidates)
        cell_rows = []
        for cell in cells:
            assessment = critic.get((sid, cell["candidate_id"]), {})
            cell_rows.append({**cell, "verdict": assessment.get("verdict", "unreviewed"),
                              "issues": assessment.get("issues", [])})
        rows.append({"shot_id": sid, "title_group": key["source"]["title_group"],
                     "unique_candidates": len(candidates), "unique_trials": len({edge["trial_id"] for edge in edges.values()
                                                                                if edge["trial_id"] is not None}),
                     "edge_responses": responses, "cells": cell_rows, "status_counts": dict(statuses),
                     "no_explicitly_usable_candidate": statuses["usable"] == 0,
                     "all_candidates_rejected": statuses["reject"] == len(candidates),
                     "budget_context_change": context_change(responses["budget_at_700"], responses["budget_at_1500"]),
                     "amp_context_change": context_change(responses["amp_at_1.1"], responses["amp_at_1.6"]),
                     "binary_usability_difference_in_differences": usability_contrast(cell_rows)})
    titles = {}
    for title in sorted({row["title_group"] for row in rows}):
        title_rows = [row for row in rows if row["title_group"] == title]
        titles[title] = {"shots": [row["shot_id"] for row in title_rows],
                         "edges": {eid: dict(Counter(row["edge_responses"][eid] for row in title_rows)) for eid in EDGE_IDS},
                         "budget_context_changes": dict(Counter(row["budget_context_change"] for row in title_rows)),
                         "amp_context_changes": dict(Counter(row["amp_context_change"] for row in title_rows))}
    preferred_rejected = []
    for tid, pref in preferences.items():
        if pref["choice"] in ("A", "B"):
            trial = trials[tid]
            winner = trial[pref["choice"]]
            if critic.get((trial["shot_id"], winner), {}).get("verdict") == "reject":
                preferred_rejected.append(tid)
    return {"schema": 1, "experiment": manifest["experiment"],
            "interpretation": "Previously rated calibration shots; descriptive conditional directions, not cardinal utility interaction, generalization or a shipping decision.",
            "coverage": {"shots": len(rows), "title_groups": len(titles),
                         "unique_preference_trials": len(trials), "preference_records": len(preferences),
                         "unique_candidates": sum(len(s["candidates"]) for s in manifest["shots"]),
                         "critic_records": len(critic)},
            "shots": rows, "titles": titles,
            "equal_title_preference_fractions": {eid: equal_title_fractions(rows, eid) for eid in EDGE_IDS},
            "budget_context_changes": dict(Counter(row["budget_context_change"] for row in rows)),
            "amp_context_changes": dict(Counter(row["amp_context_change"] for row in rows)),
            "preferred_but_rejected_trials": preferred_rejected,
            "caveats": ["Exact pixel identity is not a human tie.",
                        "Aliased cells and reused comparisons are not independent observations.",
                        "Uncertain/skipped/unreviewed labels are not usable or rejected.",
                        "Unreported issue annotations are not evidence of absence.",
                        "A pair winner may still require correction; that is not a data error.",
                        "A single observed reversal need not be repeatable; stable directions do not prove no interaction."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args()
    manifest, digest = load_session(args.root, verify_media=not args.progress)
    preferences, critic = load_ratings(args.root, manifest, digest)
    expected_critic = sum(len(s["candidates"]) for s in manifest["shots"])
    progress = {"preference_completed": len(preferences), "preference_total": len(manifest["trials"]),
                "critic_completed": len(critic), "critic_total": expected_critic}
    if args.progress:
        print(json.dumps(progress, indent=1))
        return
    if len(preferences) != len(manifest["trials"]) or len(critic) != expected_critic:
        raise SessionError(f"both passes must finish before unblinding: {progress}")
    private = json.loads((args.root / "key/render.json").read_text(encoding="utf-8"))
    if private.get("manifest_sha256") != digest or private.get("protocol_sha256") != manifest["protocol_sha256"]:
        raise SessionError("private key does not match the frozen manifest")
    protocol_bytes = (args.root / "key/protocol.json").read_bytes()
    if hashlib.sha256(protocol_bytes).hexdigest() != manifest["protocol_sha256"]:
        raise SessionError("frozen protocol bytes changed")
    protocol = json.loads(protocol_bytes)
    planned_shots = {shot["id"]: shot["source"] for shot in protocol["shots"]}
    planned_cells = {cell["id"]: (cell["budget_factor"], cell["amp_max"]) for cell in protocol["cells"]}
    planned_edges = {edge["id"]: (edge["low"], edge["high"]) for edge in protocol["edges"]}
    for shot in private["shots"]:
        if planned_shots.get(shot["id"]) != shot["source"]:
            raise SessionError("private source identity differs from the protocol")
        if {cell["id"]: (cell["budget_factor"], cell["amp_max"]) for cell in shot["cells"]} != planned_cells:
            raise SessionError("private control values differ from the protocol")
        if {edge["id"]: (edge["low"], edge["high"]) for edge in shot["edges"]} != planned_edges:
            raise SessionError("private edge definitions differ from the protocol")
    result = summarize(manifest, private, preferences, critic)
    result["manifest_sha256"] = digest
    result["protocol_sha256"] = manifest["protocol_sha256"]
    path = args.root / "key/results.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(json.dumps({"coverage": result["coverage"], "budget_context_changes": result["budget_context_changes"],
                      "amp_context_changes": result["amp_context_changes"], "results": str(path)}, indent=1))


if __name__ == "__main__":
    try:
        main()
    except (SessionError, OSError, ValueError) as error:
        raise SystemExit(str(error))
