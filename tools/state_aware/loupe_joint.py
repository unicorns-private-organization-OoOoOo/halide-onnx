"""Loupe joint model (docs/research/loupe-joint-protocol.md): uniform 12-frame features for every rated render."""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loupe as L

ROOT = Path(__file__).resolve().parents[2]
SESSIONS = Path("G:/state-aware")
FRAMES = tuple(range(0, 144, 12))
WIDTH = 640
SELECT = "select='" + "+".join(f"eq(n,{n})" for n in FRAMES) + "'"
DEFAULT_ARM = {"look": 1.25, "emult": 1.0, "budget_factor": 1.1, "amp_max": 700.0, "order": "D>J>V"}


def arm(settings):
    merged = {**DEFAULT_ARM, **{k: v for k, v in settings.items() if k in DEFAULT_ARM}}
    return json.dumps({k: v if isinstance(v, str) else round(float(v), 4) for k, v in sorted(merged.items())})


def geometry(crop):
    return WIDTH, int(round(WIDTH * crop[1] / crop[0] / 2)) * 2


def repinned(command, height):
    command = list(command)
    vf = command.index("-vf") + 1
    chain = re.sub(r"^select='[^']*'", SELECT, command[vf])
    command[vf] = re.sub(r"scale=\d+:\d+:", f"scale={WIDTH}:{height}:", chain)
    command[command.index("-frames:v") + 1] = str(len(FRAMES))
    return command


def hdr_command(ffmpeg, path, height):
    return [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(path), "-map", "0:v:0",
            "-an", "-sn", "-vf", f"{SELECT},scale={WIDTH}:{height}:flags=lanczos+accurate_rnd+full_chroma_int+"
            "bitexact:in_color_matrix=bt2020:in_range=tv:out_range=pc,format=rgb48le",
            "-frames:v", str(len(FRAMES)), "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"]


def sdr_command(ffmpeg, source, height):
    cw, ch, cx, cy = source["crop"]
    return [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{source['start']:.3f}",
            "-i", source["path"], "-map", "0:v:0", "-an", "-sn", "-vf",
            f"{SELECT},crop={cw}:{ch}:{cx}:{cy},scale={WIDTH}:{height}:flags=lanczos+accurate_rnd+"
            "full_chroma_int+bitexact:in_color_matrix=bt709:in_range=tv:out_range=pc,format=rgb48le",
            "-frames:v", str(len(FRAMES)), "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"]


def frames(command, height):
    raw = subprocess.run(command, capture_output=True, check=True, timeout=1800).stdout
    data = np.frombuffer(raw, "<u2")
    if data.size != len(FRAMES) * height * WIDTH * 3:
        raise RuntimeError(f"decoded {data.size} values, expected {len(FRAMES) * height * WIDTH * 3}")
    return data.reshape(len(FRAMES), height, WIDTH, 3)


def inventory():
    """Every rated render: id, title, arm(s), HDR decode, SDR decode key."""
    v5 = json.loads((ROOT / "cmake-build-director/loupe-pixels-v5/manifest.json").read_text())
    renders, references = {}, {}
    for p in v5["pairs"]:
        height = geometry(p["crop"])[1]
        references[p["id"]] = ("v5", repinned(p["S"]["identity"]["command"], height), height)
        for side in "AB":
            renders[f"{p['id']}/{side}"] = dict(title=L.title_group(p["title"]), ref=p["id"],
                                                arms=[arm(p["settings"][side])],
                                                command=repinned(p[side]["identity"]["command"], height))
    for s in v5["sliders"]:
        sid = s["record"]["shot"]
        height = geometry(s["crop"])[1]
        references[sid] = ("v5", repinned(s["S"]["identity"]["command"], height), height)
        for level, entry in s["levels"].items():
            renders[f"{sid}/{level}"] = dict(title=L.title_group(s["title"]), ref=sid,
                                             arms=[arm({"look": float(level)})],
                                             command=repinned(entry["identity"]["command"], height))
    for name in ("brightness1", "brightness2", "brightness3"):
        key = json.loads((SESSIONS / name / "key/render.json").read_text())
        manifest = json.loads((SESSIONS / name / "manifest.json").read_text())
        files = {(s["id"], c["id"]): c["file"] for s in manifest["shots"] for c in s["candidates"]}
        for shot in key["shots"]:
            source = shot["source"]
            title = L.title_group(source.get("title_group") or source.get("title") or Path(source["path"]).name)
            height = geometry(source["crop"])[1]
            ref = f"{name}/{shot['id']}"
            references[ref] = ("source", source, height)
            cells = shot["cells"] if isinstance(shot["cells"], list) else list(shot["cells"].values())
            for cell in cells:
                setting = cell.get("setting", cell)
                rid = f"{ref}/{cell['candidate_id']}"
                entry = renders.setdefault(rid, dict(title=title, ref=ref, arms=[],
                                                     file=str(SESSIONS / name / files[(shot["id"], cell["candidate_id"])])))
                entry["arms"].append(arm({"budget_factor": setting["budget_factor"], "amp_max": setting["amp_max"]}))
    return renders, references


def extract(args):
    renders, references = inventory()
    out = args.work / "features.json"
    done = json.loads(out.read_text()) if out.exists() else {"renders": {}, "frames": list(FRAMES)}
    by_ref = {}
    for rid, r in renders.items():
        by_ref.setdefault(r["ref"], []).append(rid)
    total = len(renders)
    for ref, rids in by_ref.items():
        todo = [r for r in rids if r not in done["renders"]]
        if not todo:
            continue
        kind, spec, height = references[ref]
        sdr = L.sdr_to_linear(frames(spec if kind == "v5" else sdr_command(args.ffmpeg, spec, height), height))
        masks = [L.regions(f) for f in sdr]
        for rid in todo:
            r = renders[rid]
            cmd = r["command"] if "command" in r else hdr_command(args.ffmpeg, r["file"], height)
            hdr = L.hdr_to_linear(frames(cmd, height))
            per = np.array([L.feature_vector(h, s, m) for h, s, m in zip(hdr, sdr, masks)])
            done["renders"][rid] = dict(title=r["title"], ref=ref, arms=r["arms"],
                                        mean=per.mean(0).tolist(), max=per.max(0).tolist())
            out.write_text(json.dumps(done))
            print(f"EXTRACT {len(done['renders'])}/{total} {rid}", flush=True)
    done["feature_names"] = list(L.FEAT_NAMES)
    out.write_text(json.dumps(done))


def latest(path, key):
    rows = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[key(row)] = row
    return rows


def decisions(features):
    """Every human judgment as one weighted decision over render ids."""
    v5 = json.loads((ROOT / "cmake-build-director/loupe-pixels-v5/manifest.json").read_text())
    title = {rid: r["title"] for rid, r in features.items()}
    out = []
    for p in v5["pairs"]:
        if p["weight"] > 0 and not p["credit"]:
            out.append(dict(kind="pair", ids=[f"{p['id']}/A", f"{p['id']}/B"], target=[1 - p["y"], p["y"]],
                            scale=p["weight"]))
    for s in v5["sliders"]:
        sid, chosen = s["record"]["shot"], float(s["record"]["chosen_level"])
        levels = sorted(s["levels"], key=float)
        out.append(dict(kind="slider", ids=[f"{sid}/{lv}" for lv in levels],
                        target=[float(abs(float(lv) - chosen) < 1e-9) for lv in levels], scale=1.0))
    for name in EXPERIMENTS:
        ratings = SESSIONS / name / "ratings"
        for (shot, cand), row in latest(ratings / "critic.jsonl", lambda r: (r["shot_id"], r["candidate_id"])).items():
            if row["verdict"] in ("usable", "reject"):
                out.append(dict(kind="usable", experiment=name, ids=[f"{name}/{shot}/{cand}"],
                                target=[float(row["verdict"] == "usable")], scale=1.0))
        if (ratings / "preferences.jsonl").exists():
            for row in latest(ratings / "preferences.jsonl", lambda r: r["trial_id"]).values():
                if row["choice"] in ("A", "B"):
                    out.append(dict(kind="pair", ids=[f"{name}/{row['shot_id']}/{row[s]}" for s in "AB"],
                                    target=[float(row["choice"] == "A"), float(row["choice"] == "B")], scale=1.0))
    for d in out:
        titles = {title[i] for i in d["ids"]}
        if len(titles) != 1:
            raise ValueError(f"decision spans titles: {d['ids']}")
        d["title"] = titles.pop()
    counts = {}
    for d in out:
        counts[(d["title"], d["kind"])] = counts.get((d["title"], d["kind"]), 0) + d["scale"]
    for d in out:
        d["weight"] = d["scale"] / counts[(d["title"], d["kind"])]
    return out


MODELS = ("C", "A", "AL", "AQ", "AI", "L")
LAMBDAS = (1.0, 10.0, 100.0, 1000.0, 10000.0)
EXPERIMENTS = ("brightness1", "brightness2", "brightness3")


class Design:
    def __init__(self, features, decs):
        import torch
        self.ids = sorted(features)
        index = {rid: i for i, rid in enumerate(self.ids)}
        self.arms = sorted({a for r in features.values() for a in r["arms"]})
        arm_index = {a: i for i, a in enumerate(self.arms)}
        self.X = torch.tensor([features[r]["mean"] + features[r]["max"] for r in self.ids], dtype=torch.float64)
        self.M = torch.zeros(len(self.ids), len(self.arms), dtype=torch.float64)
        for rid in self.ids:
            for a in features[rid]["arms"]:
                self.M[index[rid], arm_index[a]] += 1 / len(features[rid]["arms"])
        self.decs = [dict(d, rows=[index[i] for i in d["ids"]],
                          arm_informative=d["kind"] == "usable" or
                          len({tuple(features[i]["arms"]) for i in d["ids"]}) > 1) for d in decs]
        jod = {frozenset(r["ids"]): r["jod"] for r in visibility_pairs()}
        for d in self.decs:
            d["jod"] = jod.get(frozenset(d["ids"]))
        self.arm_titles = {a: len({features[r]["title"] for r in self.ids if a in features[r]["arms"]}) for a in self.arms}


def visibility_pairs():
    rows = json.loads((ROOT / "cmake-build-director/cvvdp-rated/results.json").read_text())
    out = []
    for r in rows:
        if r["kind"] == "v5ab":
            out.append(dict(ids=[f"{r['id']}/A", f"{r['id']}/B"], jod=r["jod"]))
        else:
            name, shot, pair = r["id"].split("/")
            out.append(dict(ids=[f"{name}/{shot}/{c}" for c in pair.split("-")], jod=r["jod"]))
    return out


def phi(model, Z):
    import torch
    if model in ("AL", "L", "AI"):
        return Z
    if model == "AQ":
        return torch.cat([Z, Z * Z], 1)
    return Z[:, :0]


def fit(design, train, model, lam, seed=0):
    import torch
    rows = sorted({r for d in train for r in d["rows"]})
    mu, sd = design.X[rows].mean(0), design.X[rows].std(0).clamp_min(1e-9)
    Z = (design.X - mu) / sd
    F = phi(model, Z)
    g = torch.Generator().manual_seed(seed)
    p = {"w": torch.zeros(F.shape[1], dtype=torch.float64, requires_grad=True),
         "arm": torch.zeros(len(design.arms), dtype=torch.float64, requires_grad=model.startswith("A")),
         "tau": torch.zeros(len(EXPERIMENTS), dtype=torch.float64, requires_grad=True),
         "U": (0.01 * torch.randn(Z.shape[1], 2, generator=g, dtype=torch.float64)).requires_grad_(model == "AI"),
         "V": (0.01 * torch.randn(Z.shape[1], 2, generator=g, dtype=torch.float64)).requires_grad_(model == "AI")}
    active = [v for v in p.values() if v.requires_grad]
    total = sum(d["weight"] for d in train)
    groups = {}
    for d in train:
        groups.setdefault((d["kind"], len(d["rows"])), []).append(d)
    batches = [(k, torch.tensor([d["rows"] for d in ds]), torch.tensor([d["target"] for d in ds], dtype=torch.float64),
                torch.tensor([d["weight"] for d in ds], dtype=torch.float64),
                torch.tensor([EXPERIMENTS.index(d.get("experiment", EXPERIMENTS[0])) for d in ds]))
               for k, ds in groups.items()]

    def utility():
        u = design.M @ p["arm"] if model.startswith("A") else torch.zeros(len(design.ids), dtype=torch.float64)
        if model not in ("C", "A"):
            u = u + F @ p["w"]
        if model == "AI":
            u = u + ((Z @ p["U"]) * (Z @ p["V"])).sum(1)
        return u

    def objective():
        u, loss = utility(), 0.0
        for (kind, _), rows, target, weight, exp in batches:
            if kind == "usable":
                z = u[rows[:, 0]] - p["tau"][exp]
                loss = loss + (weight * torch.nn.functional.binary_cross_entropy_with_logits(
                    z, target[:, 0], reduction="none")).sum()
            else:
                loss = loss - (weight * (target * torch.log_softmax(u[rows], 1)).sum(1)).sum()
        reg = lam * (p["w"].square().sum() + p["U"].square().sum() + p["V"].square().sum()) + 0.01 * p["arm"].square().sum()
        return (loss + reg) / total

    optimizer = torch.optim.LBFGS(active, max_iter=500, tolerance_grad=1e-9, tolerance_change=1e-12,
                                  line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = objective()
        loss.backward()
        return loss
    optimizer.step(closure)
    with torch.no_grad():
        return {"u": utility().clone(), "tau": p["tau"].detach().clone()}


def nll(fitted, d):
    import torch
    u = fitted["u"][d["rows"]]
    if d["kind"] == "usable":
        z = float(u[0] - fitted["tau"][EXPERIMENTS.index(d["experiment"])])
        return float(np.logaddexp(0, -z) if d["target"][0] else np.logaddexp(0, z))
    return -float((torch.tensor(d["target"], dtype=torch.float64) * torch.log_softmax(u, 0)).sum())


def title_score(fitted, held):
    by_kind, values, informative = {}, [], []
    for d in held:
        value = nll(fitted, d)
        by_kind.setdefault(d["kind"], []).append(value)
        values.append(value)
        if d["arm_informative"]:
            informative.append(value)
    return {"by_kind": {k: float(np.mean(v)) for k, v in by_kind.items()}, "overall": float(np.mean(values)),
            "arm_informative": float(np.mean(informative)) if informative else None}


def select_lambda(design, train, model):
    if model in ("C", "A"):
        return 1.0
    titles = sorted({d["title"] for d in train})
    best = None
    for lam in LAMBDAS:
        scores = [title_score(fit(design, [d for d in train if d["title"] != t], model, lam),
                              [d for d in train if d["title"] == t])["overall"] for t in titles]
        value = float(np.mean(scores))
        if best is None or value < best[1]:
            best = (lam, value)
    return best[0]


def bootstrap(diff, seed, level):
    rng = np.random.default_rng(seed)
    diff = np.asarray(diff)
    draws = rng.choice(diff, size=(10000, len(diff)), replace=True).mean(1)
    lo, hi = np.quantile(draws, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"mean": float(diff.mean()), "lo": float(lo), "hi": float(hi)}


def analyze(args):
    features = json.loads((args.work / "features.json").read_text())["renders"]
    for rid, r in inventory()[0].items():
        features[rid]["arms"] = r["arms"]
    design = Design(features, decisions(features))
    titles = sorted({d["title"] for d in design.decs})
    import torch
    torch.set_num_threads(1)
    fold_dir = args.work / "folds"
    fold_dir.mkdir(exist_ok=True)
    for i, t in enumerate(titles):
        if i % args.shards != args.shard or (fold_dir / f"{t}.json").exists():
            continue
        train = [d for d in design.decs if d["title"] != t]
        held = [d for d in design.decs if d["title"] == t]
        fold = {"n": len(held), "models": {}, "lambda": {}}
        for model in MODELS:
            lam = select_lambda(design, train, model)
            fold["lambda"][model] = lam
            fold["models"][model] = title_score(fit(design, train, model, lam), held)
        tied = [dict(d, target=[0.5, 0.5]) if d["kind"] == "pair" and d["jod"] is not None and d["jod"] >= 9.8 else d
                for d in design.decs]
        tied_train = [d for d in tied if d["title"] != t]
        tied_held = [d for d in tied if d["title"] == t]
        fold["ties"] = {m: title_score(fit(design, tied_train, m, fold["lambda"][m]), tied_held)["arm_informative"]
                        for m in ("A", "AL")}
        curve = {}
        rng = np.random.default_rng([202611132, i])
        for frac in (0.25, 0.5, 0.75):
            reps = []
            for r in range(30):
                sub = []
                for kind in ("pair", "slider", "usable"):
                    pool = [d for d in train if d["kind"] == kind]
                    if pool:
                        k = max(1, int(round(frac * len(pool))))
                        sub += [pool[j] for j in rng.choice(len(pool), size=k, replace=False)]
                reps.append(title_score(fit(design, sub, "AL", fold["lambda"]["AL"], seed=r), held)["overall"])
            curve[str(frac)] = float(np.mean(reps))
        curve["1.0"] = fold["models"]["AL"]["overall"]
        fold["curve"] = curve
        (fold_dir / f"{t}.json").write_text(json.dumps(fold, indent=1))
        print(f"FOLD {i + 1}/{len(titles)} {t} " +
              " ".join(f"{m}={fold['models'][m]['overall']:.3f}" for m in MODELS), flush=True)
    if len(list(fold_dir.glob("*.json"))) == len(titles):
        results = {"counts": {k: sum(d["kind"] == k for d in design.decs) for k in ("pair", "slider", "usable")},
                   "folds": {t: json.loads((fold_dir / f"{t}.json").read_text()) for t in titles}}
        results["arm_informative_decisions"] = sum(d["arm_informative"] for d in design.decs)
        results["arms_in_2plus_titles"] = sum(n >= 2 for n in design.arm_titles.values())
        results["arms"] = len(design.arms)
        (args.work / "results.json").write_text(json.dumps(results, indent=1))
        summarize(results, args.work)


def summarize(results, work):
    folds = results["folds"]
    titles = sorted(folds)
    summary = {"counts": results["counts"], "titles": len(titles), "macro": {}, "by_kind": {}, "comparisons": {}}
    for m in MODELS:
        summary["macro"][m] = float(np.mean([folds[t]["models"][m]["overall"] for t in titles]))
        for kind in ("pair", "slider", "usable"):
            vals = [folds[t]["models"][m]["by_kind"][kind] for t in titles if kind in folds[t]["models"][m]["by_kind"]]
            summary["by_kind"].setdefault(kind, {})[m] = {"n_titles": len(vals), "mean": float(np.mean(vals))}
    for a, b in (("AL", "A"), ("AQ", "A"), ("AI", "A"), ("L", "A"), ("AQ", "AL"), ("AI", "AL"), ("A", "C")):
        diff = [folds[t]["models"][a]["overall"] - folds[t]["models"][b]["overall"] for t in titles]
        summary["comparisons"][f"{a}-{b}"] = bootstrap(diff, 202611131, 0.95)
    for a in ("AL", "AQ", "AI", "L"):
        cells = [(folds[t]["models"][a]["arm_informative"], folds[t]["models"]["A"]["arm_informative"])
                 for t in titles if folds[t]["models"]["A"]["arm_informative"] is not None]
        summary["comparisons"][f"{a}-A arm-informative"] = dict(
            bootstrap([x - y for x, y in cells], 202611131, 0.95), n_titles=len(cells))
    for key in ("arm_informative_decisions", "arms_in_2plus_titles", "arms"):
        summary[key] = results.get(key)
    gain = [folds[t]["curve"]["0.75"] - folds[t]["curve"]["1.0"] for t in titles]
    ci = bootstrap(gain, 202611133, 0.90)
    summary["curve"] = {f: float(np.mean([folds[t]["curve"][f] for t in titles])) for f in ("0.25", "0.5", "0.75", "1.0")}
    summary["curve_gain_0.75_to_1.0"] = ci
    summary["curve_verdict"] = ("still rising" if ci["lo"] > 0 else
                                "flat" if ci["lo"] <= 0 <= ci["hi"] and ci["hi"] < 0.01 else "undetermined")
    summary["curve_ci90"] = {f: bootstrap([folds[t]["curve"][f] for t in titles], 202611134, 0.90)
                             for f in ("0.25", "0.5", "0.75", "1.0")}
    tie = [folds[t]["ties"]["AL"] - folds[t]["ties"]["A"] for t in titles if folds[t]["ties"]["A"] is not None]
    summary["comparisons"]["AL-A arm-informative, JOD>=9.8 pairs as ties"] = dict(
        bootstrap(tie, 202611131, 0.95), n_titles=len(tie))
    summary["feature_model_adds_value"] = any(summary["comparisons"][f"{k}-A arm-informative"]["hi"] < 0
                                              for k in ("AL", "AQ", "AI"))
    (work / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inventory", "decisions", "extract", "analyze"))
    parser.add_argument("--work", type=Path, default=ROOT / "cmake-build-director/loupe-joint")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--ffmpeg", default=str(ROOT / "cmake-build-director/_deps/ffmpegsdk-src/bin/ffmpeg.exe"))
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    if args.stage == "inventory":
        renders, references = inventory()
        print(len(renders), "renders,", len(references), "references,",
              len({r["title"] for r in renders.values()}), "titles,",
              len({a for r in renders.values() for a in r["arms"]}), "arms")
    elif args.stage == "decisions":
        from collections import Counter
        decs = decisions(inventory()[0])
        print(len(decs), Counter(d["kind"] for d in decs), len({d["title"] for d in decs}), "titles")
    elif args.stage == "extract":
        extract(args)
    else:
        analyze(args)


if __name__ == "__main__":
    main()
