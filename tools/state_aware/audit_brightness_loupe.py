"""Audit frozen Loupe models on existing brightness1 renders without fitting.

Default: prepare exact v5-compatible pixels/features, then score all four models.
--prepare-only stops after extraction; --offline scores verified local artifacts.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
from threadpoolctl import threadpool_limits

import brightness_review as BR
import loupe as L
import loupe_choice as LC

ROOT = Path(__file__).resolve().parents[2]
WIDTH, FRAMES = 640, 3
MODELS = ("gp", "linear_bt", "pl_linear", "pl_quadratic")
TOL = 1e-12


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, value):
    data = json.dumps(value, indent=1, allow_nan=False).encode("utf-8")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def model_inputs(baseline):
    meta, previous = load(baseline / "manifest.json"), load(baseline / "results.json")
    if (meta["width"], meta["frames"]) != (WIDTH, FRAMES):
        raise ValueError("frozen baseline must use width 640 and three frames")
    codes = {name: sha(Path(__file__).with_name(name)) for name in
             ("loupe.py", "loupe_choice.py", "brightness_review.py", "audit_brightness_loupe.py")}
    for name in ("loupe.py", "loupe_choice.py"):
        if codes[name] != previous["code_sha256"][name]:
            raise ValueError(f"{name}: frozen feature/prediction implementation changed")
    choices, data = load(baseline / "choice-models.json"), load(baseline / "choice-data.json")
    if choices["feature_names"] != list(L.FEAT_NAMES) or data["feature_names"] != list(L.FEAT_NAMES):
        raise ValueError("frozen feature order mismatch")
    ffmpeg = str(Path(meta["pairs"][0]["S"]["identity"]["command"][0]))
    ffprobe = str(Path(ffmpeg).with_name("ffprobe.exe"))
    frozen = {"gp": L.load_model(baseline / "model.npz", "gp"),
              "linear_bt": L.load_model(baseline / "model.npz", "linear"), **choices["models"]}
    fingerprints = {"code": codes, "models": {name: sha(baseline / name) for name in
                    ("model.npz", "choice-models.json", "choice-data.json", "manifest.json", "results.json")},
                    "tools": {"ffmpeg": ffmpeg, "ffprobe": ffprobe, "ffmpeg_sha256": sha(ffmpeg),
                              "ffprobe_sha256": sha(ffprobe), "yunet_sha256": sha(L.YUNET)}}
    return frozen, data, fingerprints


def read_session(session):
    manifest, digest = BR.load_session(session)
    preferences, critic = BR.load_ratings(session, manifest, digest)
    if len(preferences) != len(manifest["trials"]) or len(critic) != sum(len(s["candidates"]) for s in manifest["shots"]):
        raise ValueError("both human review passes must be complete")
    private, protocol = load(session / "key/render.json"), load(session / "key/protocol.json")
    if private["manifest_sha256"] != digest or sha(session / "key/protocol.json") != manifest["protocol_sha256"]:
        raise ValueError("private key/protocol mismatch")
    planned = {s["id"]: s["source"] for s in protocol["shots"]}
    source_state = {}
    for shot in private["shots"]:
        if shot["source"] != planned[shot["id"]]:
            raise ValueError("source window differs from frozen protocol")
        stat = Path(shot["source"]["path"]).stat()
        if stat.st_size != shot["provenance"]["source_size"] or stat.st_mtime != shot["provenance"]["source_mtime"]:
            raise ValueError(f"{shot['id']}: original source metadata changed")
        source_state[shot["id"]] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    signature = {name: sha(session / name) for name in ("manifest.json", "verification.json", "key/render.json",
                 "key/protocol.json", "ratings/preferences.jsonl", "ratings/critic.jsonl")}
    return {"manifest": manifest, "digest": digest, "private": private,
            "preferences": preferences, "critic": {f"{s}/{c}": value for (s, c), value in critic.items()}}, signature, source_state


def diagnostics(hdr, ref, masks):
    yh, ys = hdr @ L.LUMA, ref @ L.LUMA
    ch = np.linalg.norm(L.rgb_to_ictcp(hdr)[..., 1:], axis=-1)
    cs = np.linalg.norm(L.rgb_to_ictcp(ref)[..., 1:], axis=-1)
    chromatic = (ch > .002) & (cs > .002)
    coverage = {name: int(masks[name].sum()) for name in ("skin", "sky", "neutral", "white")}
    coverage.update(face_count=int(masks["face_count"]), pixels=int(ys.size),
                    skin_hue_valid=int((masks["skin"] & chromatic).sum()),
                    sky_hue_valid=int((masks["sky"] & chromatic).sum()))
    values = {"output_mean_nits": float(yh.mean()), "source_mean_nits": float(ys.mean()),
              "output_p999_nits": float(np.quantile(yh, .999)), "source_p999_nits": float(np.quantile(ys, .999)),
              "output_fraction_above_203": float((yh > 203).mean()),
              "source_fraction_above_203": float((ys > 203).mean()),
              "output_max_channel_nits": float(hdr.max()), "source_max_channel_nits": float(ref.max()),
              "mean_luminance_ratio": float(yh.mean() / ys.mean()) if ys.mean() > 0 else None}
    for name, mask in (("dark", ys < 1), ("mid", (ys >= 20) & (ys <= 100)), ("bright", ys >= 150)):
        coverage[name] = int(mask.sum())
        values[name + "_output_mean_nits"] = float(yh[mask].mean()) if mask.any() else None
        values[name + "_source_mean_nits"] = float(ys[mask].mean()) if mask.any() else None
    return {"coverage": coverage, "measurements": values}


def prepare(session, output, snapshot, fingerprints, reuse):
    manifest, private = snapshot["manifest"], snapshot["private"]
    private_shots = {s["id"]: s for s in private["shots"]}
    ffmpeg, ffprobe = fingerprints["tools"]["ffmpeg"], fingerprints["tools"]["ffprobe"]
    pixels = output / "pixels"
    pixels.mkdir(exist_ok=True)
    shots, candidates, array_hashes = {}, {}, {}
    for index, public in enumerate(manifest["shots"], 1):
        sid = public["id"]
        key = private_shots[sid]
        source, provenance = key["source"], key["provenance"]
        first_meta = L.probe(session / public["candidates"][0]["file"], ffprobe)
        fps = Fraction(first_meta["avg_frame_rate"])
        if fps != Fraction(provenance["rate"]) or first_meta["height"] != provenance["height"]:
            raise ValueError(f"{sid}: delivered geometry/rate differs from render provenance")
        width, height = WIDTH, 2 * round(first_meta["height"] * WIDTH / first_meta["width"] / 2)
        if 2 * round(source["crop"][1] * first_meta["width"] / source["crop"][0] / 2) != first_meta["height"]:
            raise ValueError(f"{sid}: source crop differs from delivered geometry")
        source_meta = L.probe(source["path"], ffprobe)
        if Fraction(source_meta["avg_frame_rate"]) != fps:
            raise ValueError(f"{sid}: source/delivered frame rates differ")
        s_cached = L.decode_frames(source["path"], pixels, "sdr", width, height, float(fps),
                                   start=source["start"], crop=source["crop"], count=FRAMES,
                                   ffmpeg=ffmpeg, metadata=source_meta, reuse=reuse)
        refs16 = np.load(s_cached["array"], allow_pickle=False)
        refs = [L.sdr_to_linear(s) for s in refs16]
        masks = [L.regions(s) for s in refs]
        array_hashes[s_cached["array"]] = sha(s_cached["array"])
        group = L.title_group(source["title"])
        if group != source["title_group"]:
            raise ValueError(f"{sid}: title-group identity changed")
        shots[sid] = {"source": source, "source_window_sha256": provenance["window_sha"],
                      "title_group": group, "geometry": [width, height], "source_decode": s_cached,
                      "source_array_sha256": array_hashes[s_cached["array"]], "candidate_keys": []}
        for public_candidate in public["candidates"]:
            cid = public_candidate["id"]
            path = session / public_candidate["file"]
            meta = L.probe(path, ffprobe)
            if any(meta.get(k) != first_meta.get(k) for k in ("width", "height", "avg_frame_rate", "color_transfer")):
                raise ValueError(f"{sid}/{cid}: candidate geometry/transfer mismatch")
            cached = L.decode_frames(path, pixels, "hdr", width, height, float(fps), count=FRAMES,
                                     ffmpeg=ffmpeg, metadata=meta, reuse=reuse)
            hdr16 = np.load(cached["array"], allow_pickle=False)
            if hdr16.shape != refs16.shape or cached["offset_frames"] != s_cached["offset_frames"]:
                raise ValueError(f"{sid}/{cid}: misaligned frame arrays")
            vectors, readings = [], []
            for h, ref, mask in zip(hdr16, refs, masks):
                linear = L.hdr_to_linear(h)
                vectors.append(L.feature_vector(linear, ref, mask))
                readings.append(diagnostics(linear, ref, mask))
            vectors = np.asarray(vectors)
            if vectors.shape != (FRAMES, len(L.FEAT_NAMES)) or not np.isfinite(vectors).all():
                raise ValueError("invalid frozen feature matrix")
            token = f"{sid}/{cid}"
            array_hashes[cached["array"]] = sha(cached["array"])
            candidates[token] = {"shot_id": sid, "candidate_id": cid, "title_group": group,
                                 "file": public_candidate["file"], "delivered_sha256": public_candidate["sha256"],
                                 "decoded_pixel_sha256": public_candidate["decoded_sha256"],
                                 "decode": cached, "array_sha256": array_hashes[cached["array"]],
                                 "sample_pixel_sha256": hashlib.sha256(hdr16.tobytes()).hexdigest(),
                                 "aliases": [cell for cell in key["cells"] if cell["candidate_id"] == cid],
                                 "frame_vectors": vectors.tolist(), "mean_vector": vectors.mean(axis=0).tolist(),
                                 "frame_diagnostics": readings}
            shots[sid]["candidate_keys"].append(token)
        print(f"FEATURES {index}/{len(manifest['shots'])}: {sid}, {len(public['candidates'])} candidates", flush=True)
    return {"feature_names": list(L.FEAT_NAMES), "shots": shots, "candidates": candidates,
            "array_hashes": array_hashes,
            "note": "Exact frozen 17-feature values retained, including existing missing-region zeros. Coverage distinguishes unavailable evidence; static 3-frame diagnostics are not full-clip peaks or flicker checks."}


def probability(name, models, a, b):
    if name in ("gp", "linear_bt"):
        return float(L.predict(models[name], np.atleast_2d(np.asarray(b) - np.asarray(a)))[2][0])
    return float(LC.predict_choice(models[name], [a, b])[1])


def accuracy(target, probability_b):
    return .5 if abs(probability_b - .5) <= TOL else float((probability_b > .5) == bool(target))


def loss(target, p):
    p = float(np.clip(p, 1e-12, 1 - 1e-12))
    return -target * math.log(p) - (1 - target) * math.log1p(-p)


def mean(values):
    return float(np.mean(values)) if values else None


def score(features, snapshot, models, training):
    candidates, shots = features["candidates"], features["shots"]
    preferences, verdicts = snapshot["preferences"], snapshot["critic"]
    trials = snapshot["manifest"]["trials"]
    outcomes = {}
    attribution = []
    for name in MODELS:
        rows = []
        for trial in trials:
            pref = preferences[trial["id"]]
            if pref["choice"] == "skip":
                continue
            a, b = (f"{trial['shot_id']}/{trial[s]}" for s in ("A", "B"))
            p = probability(name, models, candidates[a]["mean_vector"], candidates[b]["mean_vector"])
            target = .5 if pref["choice"] == "same" else float(pref["choice"] == "B")
            rows.append({"trial_id": trial["id"], "shot_id": trial["shot_id"], "title_group": shots[trial["shot_id"]]["title_group"],
                         "A": a, "B": b, "choice": pref["choice"], "target": target, "p_B_over_A": p,
                         "correct_credit": accuracy(target, p) if target != .5 else None,
                         "logloss": loss(target, p)})
        hard = [r for r in rows if r["target"] != .5]
        ties = [r for r in rows if r["target"] == .5]
        title_metrics = {}
        for title in sorted({r["title_group"] for r in hard}):
            group = [r for r in hard if r["title_group"] == title]
            title_metrics[title] = {"n": len(group), "accuracy": mean([r["correct_credit"] for r in group]),
                                    "logloss": mean([r["logloss"] for r in group])}
        selections = []
        for sid, shot in shots.items():
            keys = shot["candidate_keys"]
            x = np.array([candidates[key]["mean_vector"] for key in keys])
            if name == "gp":
                values = [mean([probability(name, models, x[j], x[i]) for j in range(len(keys)) if i != j])
                          if len(keys) > 1 else .5 for i in range(len(keys))]
            elif name == "linear_bt":
                values = ((x / models[name]["scale"]) @ models[name]["beta"]).tolist()
            else:
                values = LC.predict_utility(models[name], x).tolist()
            tops = [key for key, value in zip(keys, values) if abs(value - max(values)) <= TOL]
            masses = {verdict: sum(verdicts[key]["verdict"] == verdict for key in tops) / len(tops)
                      for verdict in ("usable", "reject", "uncertain", "skipped")}
            concordance = []
            for i, ki in enumerate(keys):
                if verdicts[ki]["verdict"] != "usable":
                    continue
                for j, kj in enumerate(keys):
                    if verdicts[kj]["verdict"] != "reject":
                        continue
                    p_usable = probability(name, models, x[j], x[i])
                    concordance.append({"usable": ki, "reject": kj, "preference_probability_for_usable": p_usable,
                                        "concordance": accuracy(1, p_usable)})
            selections.append({"shot_id": sid, "title_group": shot["title_group"],
                               "candidate_scores": dict(zip(keys, values)), "top_tied_ids": tops,
                               "top_tied_verdict_mass": masses, "usability_pairs": concordance,
                               "usability_pair_count": len(concordance),
                               "usability_concordance": mean([r["concordance"] for r in concordance])})
        selection_titles = {}
        for title in sorted({s["title_group"] for s in selections}):
            group = [s for s in selections if s["title_group"] == title]
            selection_titles[title] = {"shots": len(group),
                "selection_mass": {v: mean([s["top_tied_verdict_mass"][v] for s in group]) for v in ("usable", "reject", "uncertain", "skipped")},
                "usability_concordance": mean([s["usability_concordance"] for s in group if s["usability_concordance"] is not None])}
        outcomes[name] = {"preference": {"strict_n": len(hard), "strict_correct_credit": sum(r["correct_credit"] for r in hard),
                "strict_accuracy": mean([r["correct_credit"] for r in hard]), "strict_logloss": mean([r["logloss"] for r in hard]),
                "strict_title_macro_accuracy": mean([v["accuracy"] for v in title_metrics.values()]),
                "strict_title_macro_logloss": mean([v["logloss"] for v in title_metrics.values()]),
                "strict_evaluable_titles": len(title_metrics), "per_title": title_metrics, "human_ties_n": len(ties),
                "human_tie_mean_abs_p_minus_half": mean([abs(r["p_B_over_A"] - .5) for r in ties]),
                "human_tie_soft_label_crossentropy": mean([r["logloss"] for r in ties]), "trials": rows},
            "selection": {"method": "mean P(win) against other unique candidates (audit Borda aggregation)" if name == "gp" else "frozen candidate utility",
                "per_shot": selections, "per_title": selection_titles,
                "shot_selection_mass_totals": {v: sum(s["top_tied_verdict_mass"][v] for s in selections) for v in ("usable", "reject", "uncertain", "skipped")},
                "equal_title_selection_mass": {v: mean([g["selection_mass"][v] for g in selection_titles.values()]) for v in ("usable", "reject", "uncertain", "skipped")},
                "title_macro_usability_concordance": mean([g["usability_concordance"] for g in selection_titles.values() if g["usability_concordance"] is not None]),
                "usability_evaluable_titles": sum(g["usability_concordance"] is not None for g in selection_titles.values())}}
        if name != "gp":
            pairs = [(r["A"], r["B"], "strict_preference", r["trial_id"]) for r in hard]
            for selected in selections:
                for top in selected["top_tied_ids"]:
                    if verdicts[top]["verdict"] == "reject":
                        pairs += [(other, top, "selected_reject_vs_usable", selected["shot_id"])
                                  for other in shots[selected["shot_id"]]["candidate_keys"] if verdicts[other]["verdict"] == "usable"]
            for a, b, reason, identity in pairs:
                xa, xb = (np.asarray(candidates[k]["mean_vector"]) for k in (a, b))
                model = models[name]
                if name == "linear_bt":
                    terms = ((xb - xa) / model["scale"]) * model["beta"]
                    margin = float(((xb - xa) / model["scale"]) @ model["beta"])
                else:
                    za, zb = ((x - np.asarray(model["mean"])) / np.asarray(model["scale"]) for x in (xa, xb))
                    beta = np.asarray(model["beta"])
                    terms = (zb - za) * beta[:17]
                    if model["basis"] == "quadratic": terms += (zb ** 2 - za ** 2) * beta[17:]
                    u = LC.predict_utility(model, [xa, xb])
                    margin = float(u[1] - u[0])
                if not math.isclose(float(terms.sum()), margin, rel_tol=1e-9, abs_tol=1e-9):
                    raise ValueError("attribution does not reproduce frozen utility margin")
                attribution.append({"model": name, "reason": reason, "id": identity, "A": a, "B": b,
                    "margin_B_minus_A": margin, "feature_contributions": dict(zip(L.FEAT_NAMES, map(float, terms))),
                    "group_contributions": {group: float(sum(terms[L.FEAT_NAMES.index(f)] for f in names)) for group, names in L.DEFECT_GROUPS.items()}})
    train = np.asarray([f for d in training["decisions"] if not d.get("credit") for f in d["features"]])
    all_keys = list(candidates)
    x = np.asarray([candidates[k]["mean_vector"] for k in all_keys])
    domain = {}
    for name in ("pl_linear", "pl_quadratic"):
        z = np.abs((x - np.asarray(models[name]["mean"])) / np.asarray(models[name]["scale"]))
        domain[name] = {"max_abs_z": float(z.max()), "per_feature": {
            f: {"max_abs_z": float(z[:, i].max()), "n_over_z3": int((z[:, i] > 3).sum()), "n_over_z5": int((z[:, i] > 5).sum()),
                "training_min": float(train[:, i].min()), "training_max": float(train[:, i].max()),
                "candidate_min": float(x[:, i].min()), "candidate_max": float(x[:, i].max()),
                "n_outside_training_range": int(((x[:, i] < train[:, i].min()) | (x[:, i] > train[:, i].max())).sum())}
            for i, f in enumerate(L.FEAT_NAMES)}}
    collisions = []
    for sid, shot in shots.items():
        keys = shot["candidate_keys"]
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                if np.array_equal(candidates[a]["mean_vector"], candidates[b]["mean_vector"]):
                    collisions.append({"shot_id": sid, "A": a, "B": b, "A_verdict": verdicts[a]["verdict"],
                        "B_verdict": verdicts[b]["verdict"], "sampled_pixels_identical": candidates[a]["sample_pixel_sha256"] == candidates[b]["sample_pixel_sha256"],
                        "full_delivered_pixels_identical": candidates[a]["decoded_pixel_sha256"] == candidates[b]["decoded_pixel_sha256"]})
    groups = {s["title_group"] for s in shots.values()}
    return {"models": outcomes, "domain": domain, "attribution": attribution, "feature_collisions": collisions,
            "training_title_overlap": sorted(groups & {d["title"] for d in training["decisions"]}),
            "constant_probability_baseline": {"strict_accuracy": .5, "strict_logloss": math.log(2), "tie_deviation": 0},
            "limitations": ["Frozen rankers have no usability classifier, calibrated P(usable), defect-specific verdict head or abstention policy.",
                            "Selection and usable-vs-reject ranking are diagnostics, not additional human preference votes.",
                            "All model outputs are reported; no model/threshold is selected on these labels.",
                            "This is an already-reviewed calibration transfer diagnostic, not a fresh preregistered holdout claim.",
                            "Empty issue lists do not label defects absent; missing masks are not zero-error evidence.",
                            "Three static sampled frames cannot validate temporal defects or complete-clip peak statistics."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, default=Path("G:/state-aware/brightness1"))
    parser.add_argument("--baseline", type=Path, default=ROOT / "cmake-build-director/loupe-pixels-v5")
    parser.add_argument("--output", type=Path, default=ROOT / "cmake-build-director/brightness1-critic-audit-v1")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--reuse", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.offline and args.prepare_only:
        parser.error("--offline and --prepare-only are mutually exclusive")
    output = args.output.resolve()
    if output.drive.upper() != "C:":
        parser.error("audit output must be on local C:")
    output.mkdir(parents=True, exist_ok=True)
    models, training, fingerprints = model_inputs(args.baseline)
    fingerprints["contract_sha256"] = sha(output / "contract.json") if (output / "contract.json").exists() else None
    cache_path = output / "manifest.json"
    cached = load(cache_path) if cache_path.exists() else None
    with threadpool_limits(limits=1):
        if args.offline:
            if cached is None or cached["fingerprints"] != fingerprints:
                raise ValueError("offline audit requires matching verified local cache and frozen inputs")
            snapshot = load(output / "session_snapshot.json")
        else:
            snapshot, input_hashes, source_state = read_session(args.session)
            signature = {"input_hashes": input_hashes, "source_state": source_state}
            if cached is not None and (cached["signature"] != signature or cached["fingerprints"] != fingerprints):
                raise ValueError("audit inputs changed; use a fresh output directory, not silent reuse")
            if cached is None:
                if any((output / name).exists() for name in ("features.json", "features.npz", "session_snapshot.json", "results.json")):
                    raise ValueError("incomplete output artifacts exist without a verified manifest")
                features = prepare(args.session, output, snapshot, fingerprints, args.reuse)
                atomic_json(output / "features.json", features)
                atomic_json(output / "session_snapshot.json", snapshot)
                keys = sorted(features["candidates"])
                x = np.asarray([features["candidates"][key]["mean_vector"] for key in keys])
                temporary = output / "features.npz.tmp"
                with temporary.open("wb") as stream:
                    np.savez_compressed(stream, candidate_ids=np.asarray(keys), shot_ids=np.asarray([features["candidates"][k]["shot_id"] for k in keys]),
                                        feature_names=np.asarray(L.FEAT_NAMES), features=x)
                temporary.replace(output / "features.npz")
                cached = {"schema": 1, "fingerprints": fingerprints, "signature": signature,
                          "session_digest": snapshot["digest"], "array_hashes": features["array_hashes"],
                          "outputs": {name: sha(output / name) for name in ("features.json", "features.npz", "session_snapshot.json")}}
                atomic_json(cache_path, cached)
        for name, digest in cached["outputs"].items():
            if sha(output / name) != digest:
                raise ValueError(f"local audit artifact changed: {name}")
        for name, digest in cached["array_hashes"].items():
            if sha(name) != digest:
                raise ValueError(f"cached sampled pixels changed: {name}")
        if args.prepare_only:
            print("PREPARED: verified source-relative features, no model scoring", flush=True)
            return
        features = load(output / "features.json")
        result = score(features, snapshot, models, training)
        result.update(schema=1, session_digest=snapshot["digest"], fingerprints=fingerprints,
                      source_manifest_sha256=sha(cache_path), counts={"shots": len(features["shots"]),
                      "unique_candidates": len(features["candidates"]), "unique_trials": len(snapshot["preferences"])})
        atomic_json(output / "results.json", result)
        print(json.dumps({"counts": result["counts"], "models": {name: {
            "strict_accuracy": r["preference"]["strict_accuracy"], "strict_logloss": r["preference"]["strict_logloss"],
            "selection_mass": r["selection"]["shot_selection_mass_totals"]} for name, r in result["models"].items()},
            "feature_collisions": len(result["feature_collisions"]), "output": str(output)}, indent=1), flush=True)


if __name__ == "__main__":
    main()
