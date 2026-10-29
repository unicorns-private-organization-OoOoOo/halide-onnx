import json, math, random, sys
sys.path.insert(0, "tools/state_aware")
import numpy as np
import sd_preference as P
man = json.load(open("G:/state-aware/sd-labels-films/manifest.json"))
inv = json.load(open("G:/state-aware/inventory-films.json"))
pref = json.load(open("G:/state-aware/sd-labels-v4/preference.json"))
bysrc = {s["key"]: s for s in inv["sources"]}
w = np.array([pref["weights"][n] for n in P.NAMES])
def sig(x):
    return 1.0 / (1.0 + math.exp(-x))
los = [round(x, 2) for x in np.arange(1.10, 1.351, 0.05)]
cands = []
for s in man["shots"]:
    if s["split"] != "train":
        continue
    e = {"looks": s["looks"], "face": s["face"]}
    best = None
    for lo in los:
        hi = round(lo + 0.2, 2)
        d = (P.phi(e, hi, 1.0, True) - P.phi(e, lo, 1.0, True)) @ w
        p = sig(d)
        dev = abs(p - 0.5)
        if best is None or dev < best[0]:
            best = (dev, float(lo), float(hi), float(p))
    cands.append((best[0], best[1], best[2], best[3], s))
cands.sort(key=lambda c: (c[0], c[4]["key"], c[4]["start"]))
def grp(key):
    return "SERIES:Silo" if "Silo" in key else ("SERIES:Severance" if "Severance" in key else key)
quota = {}
starts_by_title = {}
picked = []
for rnd in (0, 1):
    for dev, lo, hi, p, s in cands:
        if len(picked) == 18:
            break
        g = grp(s["key"])
        if quota.get(g, 0) != rnd:
            continue
        prev = starts_by_title.get(s["key"], [])
        if any(abs(s["start"] - q) < 5.0 for q in prev):
            continue
        starts_by_title.setdefault(s["key"], []).append(s["start"])
        picked.append((dev, lo, hi, p, s))
        quota[g] = quota.get(g, 0) + 1
    if len(picked) == 18:
        break
assert len(picked) == 18, quota
rng = random.Random(7)
order = list(range(18))
rng.shuffle(order)
picked = [picked[i] for i in order]
def win6(s):
    src = bysrc[s["key"]]
    a, b = s["seg"]
    cs, ce = float(src["content_start"]), float(src["content_end"])
    if b - a >= 6.0:
        st = max(a, min(b - 6.0, s["start"] - 1.5))
    else:
        st = s["start"] - 1.5 - max(0.0, (6.0 - (b - a)) / 2.0)
        st = min(a, st)
    return src, round(max(cs, min(st, ce - 6.0)), 3)
pairs = []
for i, (dev, lo, hi, p, s) in enumerate(picked, 1):
    src, st = win6(s)
    pairs.append({"id": f"pair{i:02d}",
                  "source": {"path": src["path"], "width": src["width"], "height": src["height"], "fps": src["fps"], "crop": s["crop"]},
                  "start": st, "settings": [{"emult": 1.0, "look": lo}, {"emult": 1.0, "look": hi}],
                  "_meta": {"key": s["key"], "title": s["title"], "shot": s["start"], "p": p, "dev": dev, "crop": s["crop"]}})
src, st = win6(picked[0][4])
s = picked[0][4]
pairs.append({"id": "pair19",
              "source": {"path": src["path"], "width": src["width"], "height": src["height"], "fps": src["fps"], "crop": s["crop"]},
              "start": st, "settings": [{"emult": 1.0, "look": 1.25}, {"emult": 1.0, "look": 1.25}],
              "_meta": {"key": s["key"], "title": s["title"], "shot": s["start"], "p": 0.5, "control": True}})
san = cands[50][4]
src, st = win6(san)
pairs.append({"id": "pair20",
              "source": {"path": src["path"], "width": src["width"], "height": src["height"], "fps": src["fps"], "crop": s["crop"]},
              "start": st, "settings": [{"emult": 1.0, "look": 1.0}, {"emult": 1.0, "look": 1.5}],
              "_meta": {"key": san["key"], "title": san["title"], "shot": san["start"], "sanity": True}})
json.dump({"seed": 7, "seconds": 6.0, "pairs": [{k: v for k, v in pr.items() if k != "_meta"} for pr in pairs]},
          open("G:/state-aware/calib5/plan.json", "w"), indent=1)
json.dump([{"id": pr["id"], "meta": pr["_meta"], "start": pr["start"], "settings": pr["settings"]} for pr in pairs],
          open("G:/state-aware/calib5/pick.json", "w"), indent=1)
for pr in pairs:
    print(pr["id"], pr["_meta"]["key"][:50], pr["start"], pr["settings"], round(pr["_meta"].get("p") or -1, 4))
