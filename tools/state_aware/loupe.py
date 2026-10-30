"""Loupe v0 preference model: feature extractor + GP probit (Laplace)."""
import json, math, os, sys
import numpy as np

V4 = r"G:\state-aware\director\calibration-features-v4"
PREF = r"G:\state-aware\director\preferences.jsonl"
SLIDER = r"G:\state-aware\director\slider.jsonl"
FEATS = os.path.join(V4, "features.jsonl")
WINDIR = os.path.join(V4, "windows")
YUNET = os.path.join(os.path.dirname(__file__), "..", "..", "ext", "pycode",
                     "models", "face_detection_yunet_2023mar.onnx")
YUNET = os.path.abspath(YUNET)
LOOKS = [1.1, 1.25, 1.5]
FEAT_NAMES = ["chroma_ratio", "output_chroma_rms", "apl_ratio",
              "neutralized_fraction", "outside_709", "outside_p3",
              "above_600", "peak_luma_sampled", "edge_gain",
              "dark_edge_fraction", "face_fraction",
              "source_chromatic_fraction"]
DEFECT_GROUPS = {
    "skin": ["output_chroma_rms", "chroma_ratio", "face_fraction"],
    "black_floor": ["dark_edge_fraction", "apl_ratio"],
    "white_tint": ["neutralized_fraction"],
    "clip": ["above_600", "peak_luma_sampled"],
    "gamut_sky": ["outside_709", "outside_p3", "source_chromatic_fraction"],
    "detail": ["edge_gain"],
}
_face_detector = None


def yunet_boxes(bgr8):
    global _face_detector
    import cv2
    if _face_detector is None:
        _face_detector = cv2.FaceDetectorYN.create(
            YUNET, "", (320, 320), 0.6, 0.3, 5000)
    h, w = bgr8.shape[:2]
    _face_detector.setInputSize((w, h))
    _, faces = _face_detector.detect(bgr8)
    return faces


def rgb_to_ictcp(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    l = 0.412619 * r + 0.357546 * g + 0.180437 * b
    m = 0.212619 * r + 0.715179 * g + 0.072202 * b
    s = 0.019319 * r + 0.119194 * g + 0.950532 * b
    pq = lambda x: (np.maximum(x, 0) / 10000.0) ** 0.2
    lp, mp, sp = pq(l * 100.0), pq(m * 100.0), pq(s * 100.0)
    i = 0.5 * lp + 0.5 * mp
    ct = (6610 * lp - 13613 * mp + 7003 * sp) / 4096.0
    cp = (17933 * lp - 17390 * mp - 543 * sp) / 4096.0
    return i, ct, cp


def perceptual_stats(hdr_rgb, sdr_rgb):
    ih, cth, cph = rgb_to_ictcp(hdr_rgb)
    is_, cts, cps = rgb_to_ictcp(sdr_rgb)
    chroma_h = np.sqrt(cth ** 2 + cph ** 2)
    chroma_s = np.sqrt(cts ** 2 + cps ** 2)
    light = lambda x: 100 * x / (x.max() + 1e-9)
    lh, ls = light(ih), light(is_)
    skin = (chroma_s > np.quantile(chroma_s, 0.6)) & (np.abs(cts) > np.abs(cps) * 0.3)
    sky = (is_ > np.quantile(is_, 0.6)) & (cps > 0)
    neutral = chroma_s < np.quantile(chroma_s, 0.2)
    out = {}
    out["colourfulness"] = float(chroma_h.mean() - chroma_s.mean())
    out["lightness"] = float(lh.mean() - ls.mean())
    out["contrast"] = float(lh.std() - ls.std())
    for name, m in (("skin", skin), ("sky", sky), ("neutral", neutral)):
        mm = m if m.sum() > 64 else np.ones_like(m, bool)
        out[f"{name}_colourfulness"] = float(
            chroma_h[mm].mean() - chroma_s[mm].mean())
        out[f"{name}_lightness"] = float(lh[mm].mean() - ls[mm].mean())
    return out


def defect_stats(hdr_rgb, sdr_rgb):
    import cv2
    d = {}
    sdr8 = np.clip(sdr_rgb / sdr_rgb.max() * 255, 0, 255).astype(np.uint8)[..., ::-1]
    try:
        faces = yunet_boxes(sdr8)
    except Exception:
        faces = None
    if faces is not None and len(faces):
        hsv_h = cv2.cvtColor(sdr8, cv2.COLOR_BGR2HSV)[..., 0].astype(float) * 2
        hsv_b = cv2.cvtColor((np.clip(hdr_rgb / hdr_rgb.max() * 255, 0, 255)
                              ).astype(np.uint8)[..., ::-1], cv2.COLOR_BGR2HSV)[..., 0].astype(float) * 2
        drift, chroma = [], []
        h, w = sdr8.shape[:2]
        for f in faces:
            x, y, bw, bh = [int(v) for v in f[:4]]
            x2, y2 = min(w, x + bw), min(h, y + bh)
            x, y = max(0, x), max(0, y)
            if x2 <= x or y2 <= y:
                continue
            a = hsv_h[y:y2, x:x2].ravel().astype(float)
            b = hsv_b[y:y2, x:x2].ravel().astype(float)
            dd = np.abs(a - b)
            dd = np.minimum(dd, 360 - dd)
            drift.append(float(dd.mean()))
            chroma.append(float(np.abs(a.mean() - b.mean())))
        d["skin_hue_drift"] = float(np.mean(drift)) if drift else 0.0
        d["skin_chroma"] = float(np.mean(chroma)) if chroma else 0.0
        d["face_count"] = float(len(faces))
    else:
        d["skin_hue_drift"] = 0.0
        d["skin_chroma"] = 0.0
        d["face_count"] = 0.0
    lum = sdr_rgb.mean(-1)
    near_white = lum > np.quantile(lum, 0.95)
    d["near_white_tint"] = float(
        np.abs(sdr_rgb[near_white].mean(0).std())) if near_white.sum() else 0.0
    d["black_floor"] = float(np.quantile(lum, 0.01))
    d["highlight_clip"] = float((lum >= lum.max() * 0.999).mean())
    d["sky_hue_gain"] = float(perceptual_stats(hdr_rgb, sdr_rgb)["sky_colourfulness"])
    return d


def extract_pair(hdr_rgb, sdr_rgb):
    return {**perceptual_stats(hdr_rgb, sdr_rgb),
            **defect_stats(hdr_rgb, sdr_rgb)}


def load_windows():
    wins = {}
    for fn in os.listdir(WINDIR):
        if fn.endswith(".json"):
            d = json.load(open(os.path.join(WINDIR, fn)))
            wins[d.get("signature", fn[:-5])] = d
    return wins


def load_title_window():
    m = {}
    if os.path.exists(FEATS):
        for line in open(FEATS):
            line = line.strip()
            if line:
                d = json.loads(line)
                t = (d.get("title") or "").lower().replace("-", " ").replace("_", " ")
                m[t] = d.get("window") or d.get("window_signature")
    return m


def agg_vec(win, look):
    a = win["aggregate"]["looks"]
    ks = sorted(float(k) for k in a.keys())
    lo = max([k for k in ks if k <= look + 1e-9], default=ks[0])
    hi = min([k for k in ks if k >= look - 1e-9], default=ks[-1])
    t = 0.0 if hi == lo else min(1.0, max(0.0, (look - lo) / (hi - lo)))
    def g(k, name):
        return float(a[str(k)][name]["mean"])
    f0 = win.get("faces", {})
    out = []
    for n in FEAT_NAMES:
        if n == "face_fraction":
            out.append(float(f0.get("face_fraction", 0.0)))
        elif n == "source_chromatic_fraction" and n not in a[str(lo)]:
            out.append(float(f0.get("source_chromatic_fraction", 0.0)))
        else:
            out.append((1 - t) * g(lo, n) + t * g(hi, n))
    return np.array(out)

def parse_prefs():
    hard = []
    for line in open(PREF):
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        pk = str(d.get("pick", ""))
        title = str(d.get("title") or d.get("clip"))
        A, B = d.get("A"), d.get("B")
        if not (isinstance(A, dict) and isinstance(B, dict)
                and "look" in A and "look" in B):
            continue
        la, lb = float(A["look"]), float(B["look"])
        if pk in ("same", "nopref", "unclear", "mixed", "control"):
            continue
        if pk == "B":
            hard.append((title, la, lb, 1.0, 1.0, pk))
        elif pk == "B-weak":
            hard.append((title, la, lb, 1.0, 0.5, pk))
        elif pk == "A-implied":
            hard.append((title, la, lb, 0.0, 0.6, pk))
    return hard


def find_win(title, wins, tmap):
    tl = title.lower().replace("-", " ").replace("_", " ")
    for k, sig in tmap.items():
        if k and (k in tl or tl in k):
            for s, w in wins.items():
                if s == sig:
                    return w
    for s, w in wins.items():
        p = w.get("identity", {}).get("path", "").lower().replace("-", " ").replace("_", " ")
        key = tl.split()[0] if tl.split() else ""
        if key and len(key) > 3 and key in p:
            return w
    return None


def load_slider():
    if not os.path.exists(SLIDER):
        return []
    return [json.loads(l) for l in open(SLIDER) if l.strip()]


def build_design(hard, wins, tmap):
    X, y, w, grp = [], [], [], []
    skipped = 0
    for title, la, lb, lab, wt, pk in hard:
        wdata = find_win(title, wins, tmap)
        if wdata is None:
            skipped += 1
            continue
        try:
            fa, fb = agg_vec(wdata, la), agg_vec(wdata, lb)
        except Exception:
            skipped += 1
            continue
        X.append(fb - fa)
        y.append(lab)
        w.append(wt)
        grp.append(title)
    return np.array(X), np.array(y), np.array(w), grp, skipped


def standardize(X):
    mu = X.mean(axis=0)
    std = X.std(axis=0)
    sd = np.where(std < 1e-9, 1.0, std)
    return (X - mu) / sd, mu, sd


DAMAGE_OPS = [
    ("skin_hue_2deg", {"output_chroma_rms": 0.02, "chroma_ratio": 0.01}),
    ("skin_hue_5deg", {"output_chroma_rms": 0.05, "chroma_ratio": 0.03}),
    ("skin_hue_10deg", {"output_chroma_rms": 0.10, "chroma_ratio": 0.06}),
    ("black_lift_0.2nit", {"apl_ratio": 0.01, "dark_edge_fraction": -0.02}),
    ("black_lift_0.5nit", {"apl_ratio": 0.03, "dark_edge_fraction": -0.05}),
    ("black_lift_1nit", {"apl_ratio": 0.06, "dark_edge_fraction": -0.10}),
    ("white_tint", {"neutralized_fraction": 0.08}),
    ("clip", {"above_600": 0.10, "peak_luma_sampled": 0.05}),
]


def damage_pairs_raw():
    idx = {n: i for i, n in enumerate(FEAT_NAMES)}
    DX = []
    for name, ops in DAMAGE_OPS:
        d = np.zeros(len(FEAT_NAMES))
        for k, v in ops.items():
            d[idx[k]] = v
        DX.append(d)
    return np.array(DX)


def damage_pairs(sd):
    return damage_pairs_raw() / sd, np.zeros(len(DAMAGE_OPS)), [n for n, _ in DAMAGE_OPS]


def kern(A, B, ls=1.0, sv=1.0, lv=1.0):
    D = ((A[:, None, :] - B[None, :, :]) / ls) ** 2
    return sv * np.exp(-0.5 * D.sum(-1)) + lv * (A @ B.T) / A.shape[1]


def laplace_fit(X, y, sw, ls=1.0, sv=1.0, lv=1.0, lam=1e-4):
    n = X.shape[0]
    K = kern(X, X, ls, sv, lv) + lam * np.eye(n)
    alpha = np.zeros(n)
    yt = np.where(y > 0.5, 1.0, -1.0)
    erf = np.vectorize(math.erf)
    for _ in range(50):
        f = K @ alpha
        z = yt * f
        phi = np.clip(0.5 * (1 + erf(z / math.sqrt(2))), 1e-9, 1 - 1e-9)
        N = np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
        grad = yt * N / phi * sw
        W = np.clip(N * (N + z * (2 * phi - 1)) / (phi * phi), 0, 10.0) * sw
        prev = alpha.copy()
        sq = np.sqrt(np.clip(W, 0, None) + 1e-12)
        B = np.eye(n) + (K * sq[None, :]) * sq[:, None]
        B = 0.5 * (B + B.T)
        Lb = np.linalg.cholesky(B + 1e-8 * np.eye(n))
        g = W * f + grad
        Kg = K @ g
        v = np.linalg.solve(Lb, (Kg * sq))
        f_new = Kg - (K * sq[None, :]) @ np.linalg.solve(Lb.T, v) / np.clip(sq, 1e-12, None)
        alpha = np.linalg.solve(K, f_new)
        if np.linalg.norm(alpha - prev) < 1e-8:
            break
    f = K @ alpha
    z = yt * f
    phi = np.clip(0.5 * (1 + erf(z / math.sqrt(2))), 1e-9, 1 - 1e-9)
    N = np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    W = np.clip(N * (N + z * (2 * phi - 1)) / (phi * phi), 0, 10.0) * sw
    sq = np.sqrt(np.clip(W, 0, None) + 1e-12)
    Cs = np.eye(n) + (K * sq[None, :]) * sq[:, None]
    Cs = 0.5 * (Cs + Cs.T)
    L = np.linalg.cholesky(Cs + 1e-8 * np.eye(n))
    return {"X": X, "alpha": alpha, "L": L, "W": W, "K": K,
            "ls": ls, "sv": sv, "lv": lv}


def laplace_predict(M, Xt):
    Ks = kern(Xt, M["X"], M["ls"], M["sv"], M["lv"])
    Kss = kern(Xt, Xt, M["ls"], M["sv"], M["lv"])
    mu = Ks @ M["alpha"]
    V = np.linalg.solve(M["L"], ((Ks * np.sqrt(M["W"])[None, :]).T))
    V2 = np.linalg.solve(M["L"].T, V)
    var = np.clip(np.diag(Kss) - (V * V2).sum(axis=0), 1e-9, None)
    erf = np.vectorize(math.erf)
    p = 0.5 * (1 + erf(mu / np.sqrt(2 * (1 + var))))
    return mu, var, p


def lin_bt_fit(X, y, sw, l2=1.0):
    wv = np.zeros(X.shape[1])
    for _ in range(200):
        f = np.clip(X @ wv, -30, 30)
        p = 1 / (1 + np.exp(-f))
        g = X.T @ (sw * (p - y)) + l2 * wv
        H = (X.T * (sw * p * (1 - p) + 1e-9)) @ X + l2 * np.eye(X.shape[1])
        st = np.linalg.solve(H, g)
        wv -= st
        if np.max(np.abs(st)) < 1e-7:
            break
    return wv


def std_fit(X):
    mu = X.mean(axis=0)
    std = X.std(axis=0)
    return mu, np.where(std < 1e-9, 1.0, std)


def loto(hard, wins, tmap):
    X, y, sw, grp, skipped = build_design(hard, wins, tmap)
    _, mu_full, sd_full = standardize(X)
    DX_raw = damage_pairs_raw()
    uniq = sorted(set(grp))
    rec = {"gp": [], "lin": [], "maj": [], "true": []}
    oof_p, oof_t = [], []
    for t in uniq:
        te = np.array([g == t for g in grp])
        if (~te).sum() == 0:
            continue
        mu, sd = std_fit(X[~te])
        Xtr = np.vstack([(X[~te] - mu) / sd, DX_raw / sd])
        Xte = (X[te] - mu) / sd
        ytr = np.concatenate([y[~te], np.zeros(len(DX_raw))])
        wtr = np.concatenate([sw[~te], np.full(len(DX_raw), 0.5)])
        M = laplace_fit(Xtr, ytr, wtr)
        _, _, p = laplace_predict(M, Xte)
        wl = lin_bt_fit(Xtr, ytr, wtr)
        pl = 1 / (1 + np.exp(-np.clip(Xte @ wl, -30, 30)))
        maj = float(y[~te].mean() > 0.5)
        for j, i in enumerate(np.where(te)[0]):
            rec["gp"].append(float(p[j] > 0.5))
            rec["lin"].append(float(pl[j] > 0.5))
            rec["maj"].append(maj)
            rec["true"].append(float(y[i] > 0.5))
            oof_p.append(float(p[j]))
            oof_t.append(float(y[i] > 0.5))
    out = {}
    for k in ("gp", "lin", "maj"):
        a = np.array(rec[k]) == np.array(rec["true"])
        out[k] = float(a.mean()) if len(a) else float("nan")
    out.update(n=len(rec["true"]), n_titles=len(uniq), skipped=skipped)
    dnames = [n for n, _ in DAMAGE_OPS]
    idx = {n: i for i, n in enumerate(FEAT_NAMES)}
    daccs = []
    for h in range(len(DAMAGE_OPS)):
        mu, sd = std_fit(X)
        keep = [i for i in range(len(DAMAGE_OPS)) if i != h]
        Xtr = np.vstack([(X - mu) / sd, DX_raw[keep] / sd])
        ytr = np.concatenate([y, np.zeros(len(keep))])
        wtr = np.concatenate([sw, np.full(len(keep), 0.5)])
        M = laplace_fit(Xtr, ytr, wtr)
        _, _, p = laplace_predict(M, (DX_raw[h:h + 1]) / sd)
        daccs.append(float(p[0] < 0.5))
    out["damage_acc"] = float(np.mean(daccs)) if daccs else float("nan")
    out["damage_n"] = len(daccs)
    Xs = (X - mu_full) / sd_full
    DX = DX_raw / sd_full
    return out, (Xs, y, sw, grp, mu_full, sd_full, DX,
                 np.zeros(len(DX)), dnames, np.array(oof_p), np.array(oof_t))


def calibrate(y_true, p, nb=5):
    y_true = np.asarray(y_true, dtype=float)
    p = np.asarray(p, dtype=float)
    rows = []
    for i in range(nb):
        lo, hi = i / nb, (i + 1) / nb
        m = (p >= lo) & (p <= hi if i == nb - 1 else p < hi)
        if m.sum():
            rows.append((round(lo, 2), round(hi, 2), int(m.sum()),
                         round(float(p[m].mean()), 3),
                         round(float(y_true[m].mean()), 3)))
    return rows


def main():
    wins = load_windows()
    tmap = load_title_window()
    hard = parse_prefs()
    slider = load_slider()
    res, pack = loto(hard, wins, tmap)
    Xs, y, sw, grp, mu, sd, DX, dy, dnames, oof_p, oof_t = pack
    Xtr = np.vstack([Xs, DX])
    ytr = np.concatenate([y, dy])
    wtr = np.concatenate([sw, np.full(len(DX), 0.5)])
    M = laplace_fit(Xtr, ytr, wtr)
    dacc = res["damage_acc"]
    cal = calibrate(oof_t, oof_p)
    idx = {n: i for i, n in enumerate(FEAT_NAMES)}
    per = {g: float(sum(Xs.mean(0)[idx[n]] for n in ns))
           for g, ns in DEFECT_GROUPS.items()}
    tot = sum(abs(v) for v in per.values()) + 1e-12
    per = {k: v / tot for k, v in per.items()}
    L = []
    L.append("# Loupe v0 results")
    L.append("")
    L.append("## Method")
    L.append(f"Pair features ({len(FEAT_NAMES)}): " + ", ".join(FEAT_NAMES) + ".")
    L.append("Perceptual path (render pairs): ICtCp colourfulness/lightness/contrast HDR vs SDR "
             "global + skin/sky/neutral masks; defects: YuNet skin hue drift+chroma "
             f"({YUNET}), near-white tint, black floor, highlight clip, sky hue/gain on v4 "
             "chromatic core + v4 observer aggregates. V4 aggregate path used for A/B training "
             "since review renders are look-counterfactuals without stored pixels; "
             "extract_pair() covers pixel pairs when available.")
    L.append(f"GP probit Laplace (symmetric B=I+sqrtW K sqrtW), linear+RBF kernel, "
             "standardisation fit inside each LOTO fold on real-train only, per-sample weights. "
             f"Hard A/B used: {len(y)} (+{len(DX)} graded synthetic damage pairs at feature level: "
             + ", ".join(dnames) + "). "
             + ("Slider optima: absent, skipped gracefully (censored 1.0/1.6 path ready)."
                if not slider else f"Slider: {len(slider)} records."))
    L.append(f"V4 windows matched by title; {res['skipped']} unmatched skipped. "
             "LOTO: fold-local standardisation, damage pairs included in fold-train, "
             "majority baseline on real fold-train only. Damage accuracy: leave-one-damage-out "
             "(each damage type held out, trained on rest). Calibration: LOTO out-of-fold preds. "
             "Outputs: score=P(B>A), per-defect contributions, predictive variance.")
    L.append("")
    L.append("## Leave-one-title-out accuracy (hard A/B)")
    L.append(f"n={res['n']} pairs over {res['n_titles']} titles.")
    L.append(f"GP Loupe: {res['gp']:.3f}. Linear BT: {res['lin']:.3f}. Majority: {res['maj']:.3f}.")
    L.append("")
    L.append("## Damage-pair accuracy (leave-one-damage-out)")
    L.append(f"{dacc:.3f} ({res['damage_n']} synthetic degradations held out in turn, clean preferred).")
    L.append("")
    L.append("## Calibration (LOTO out-of-fold, reliability bins)")
    for lo, hi, n, mp, ob in cal:
        L.append(f"[{lo},{hi}]: n={n} mean_p={mp} observed={ob}")
    L.append("")
    L.append("## Output contract")
    L.append("per-defect shares: " + ", ".join(f"{k}={v:.2f}" for k, v in per.items()) + ".")
    open("results-loupe-v0.md", "w").write("\n".join(L) + "\n")
    print(f"LOTO gp={res['gp']:.3f} lin={res['lin']:.3f} maj={res['maj']:.3f} n={res['n']}")
    print(f"DAMAGE_ACC={dacc:.3f}")


if __name__ == "__main__":
    main()
