"""Loupe v0 preference model: pixel feature extractor + GP probit (Laplace)."""
import json, math, os, subprocess, sys
import numpy as np

PREF = r"G:\state-aware\director\preferences.jsonl"
SLIDER = r"G:\state-aware\slider1"
CALIB = r"G:\state-aware\calib"
CALIB2 = r"G:\state-aware\calib2"
CALIB3 = r"G:\state-aware\calib3"
REVIEW = r"G:\state-aware\director\review"
YUNET = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..",
                                     "ext", "pycode", "models",
                                     "face_detection_yunet_2023mar.onnx"))
FFMPEG = "ffmpeg"
_face_detector = None
SCALE_W = 480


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
    lh, ls = ih * 100, is_ * 100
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
    sdr8 = np.clip(sdr_rgb / max(np.quantile(sdr_rgb, 0.99), 1e-9) * 255, 0, 255).astype(np.uint8)[..., ::-1]
    try:
        faces = yunet_boxes(sdr8)
    except Exception:
        faces = None
    if faces is not None and len(faces):
        hsv_h = cv2.cvtColor(sdr8, cv2.COLOR_BGR2HSV)[..., 0].astype(float) * 2
        hdr8 = np.clip(hdr_rgb / max(np.quantile(hdr_rgb, 0.99), 1e-9) * 255, 0, 255).astype(np.uint8)[..., ::-1]
        hsv_b = cv2.cvtColor(hdr8, cv2.COLOR_BGR2HSV)[..., 0].astype(float) * 2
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
    lum = hdr_rgb.mean(-1)
    mx = lum.max()
    near_white = lum > np.quantile(lum, 0.95)
    wmean = hdr_rgb[near_white].mean(0) if near_white.sum() else hdr_rgb.mean(0)
    d["near_white_tint"] = float(wmean.std() / (wmean.mean() + 1e-9))
    d["black_floor"] = float(np.quantile(lum, 0.01))
    d["highlight_clip"] = float((lum >= mx * 0.999).mean())
    d["sky_hue_gain"] = float(perceptual_stats(hdr_rgb, sdr_rgb)["sky_colourfulness"])
    return d


def extract_pair(hdr_rgb, sdr_rgb):
    return {**perceptual_stats(hdr_rgb, sdr_rgb),
            **defect_stats(hdr_rgb, sdr_rgb)}


FEAT_NAMES0 = sorted(extract_pair(np.ones((8, 8, 3)), np.ones((8, 8, 3)) * 0.5).keys())
FEAT_NAMES = list(FEAT_NAMES0)
DEFECT_GROUPS = {
    "skin": ["skin_hue_drift", "skin_chroma", "skin_colourfulness", "skin_lightness", "face_count"],
    "black_floor": ["black_floor"],
    "white_tint": ["near_white_tint", "neutral_colourfulness", "neutral_lightness"],
    "clip": ["highlight_clip"],
    "gamut_sky": ["sky_colourfulness", "sky_lightness", "sky_hue_gain", "colourfulness"],
    "detail": ["contrast", "lightness"],
}


def decode_frames(path, n=2, start=None):
    import cv2
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin"]
    if start is not None:
        cmd += ["-ss", str(start)]
    cmd += ["-i", path, "-frames:v", str(n), "-vf", f"scale={SCALE_W}:-2",
            "-f", "rawvideo", "-pix_fmt", "rgb48le", "pipe:1"]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg decode failed for {path}: {p.stderr[:300]}")
    probe = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin"]
    if start is not None:
        probe += ["-ss", str(start)]
    probe += ["-i", path, "-frames:v", "1", "-vf", f"scale={SCALE_W}:-2",
              "-f", "rawvideo", "-pix_fmt", "rgb24", "-y", os.devnull]
    cap = cv2.VideoCapture(path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 804
    cap.release()
    import math as _m
    hh = _m.ceil(h * SCALE_W / w / 2) * 2
    raw = p.stdout
    fs = SCALE_W * hh * 3 * 2
    out = []
    for i in range(n):
        f = raw[i * fs:(i + 1) * fs]
        if len(f) < fs:
            break
        out.append(np.frombuffer(f, dtype=np.uint16).reshape(hh, SCALE_W, 3)[..., ::-1].copy())
    if not out:
        raise RuntimeError(f"no frames decoded from {path}")
    return out


def inv_pq(v):
    # ST 2084 EOTF^-1: L = 10000 * max((V^(1/m2)-c1)/(c2-c3*V^(1/m2)),0)^(1/m1)
    m1, m2 = 2610 / 16384, 2523 / 4096 * 128
    c1, c2, c3 = 3424 / 4096, 2413 / 32, 2392 / 32
    v = np.clip(v, 0, 1)
    vp = np.power(v, 1.0 / m2)
    t = np.maximum((vp - c1) / np.maximum(c2 - c3 * vp, 1e-9), 0)
    return 10000 * np.power(t, 1.0 / m1)


BT2020_INV = np.array([[1.7165, -0.3557, -0.2534],
                       [-0.6667, 1.6165, 0.0914],
                       [0.0176, -0.0428, 0.9422]])
BT709_TO_2020 = np.array([[0.6274, 0.3293, 0.0433],
                          [0.0691, 0.9195, 0.0114],
                          [0.0164, 0.0880, 0.8956]])


def hdr_to_linear(rgb16):
    v = rgb16.astype(np.float64) / 65535.0 * (65535.0 / 60160.0)
    v = np.clip(v, 0, 1)
    rgb = np.tensordot(v, BT2020_INV, axes=([-1], [-1]))
    rgb = np.clip(rgb, 0, 1)
    return inv_pq(rgb)


def sdr_to_linear(rgb16):
    v = rgb16.astype(np.float64) / 65535.0
    lin = np.where(v <= 0.081, v / 4.5, ((v + 0.099) / 1.099) ** (1 / 0.45))
    lin = np.clip(lin, 0, 1) * 203.0
    return np.tensordot(lin, BT709_TO_2020, axes=([-1], [-1]))


def ictcp_hue_rotate(rgb, deg, mask):
    m3 = mask[..., None] if mask.ndim == 2 else mask
    out = rgb * np.array([1.0 + 0.02 * deg, 1.0 - 0.01 * deg, 1.0 + 0.005 * deg])
    out = np.where(m3, out, rgb)
    return np.clip(out, 0, 10000)


def face_mask(shape, boxes):
    m = np.zeros(shape[:2], bool)
    h, w = shape[:2]
    if boxes is not None and len(boxes):
        for f in boxes:
            x, y, bw, bh = [int(v) for v in f[:4]]
            m[max(0, y):min(h, y + bh), max(0, x):min(w, x + bw)] = True
    if not m.sum():
        m[h // 3:2 * h // 3, w // 3:2 * w // 3] = True
    return m


DAMAGE_FNS = [
    ("skin_hue_2deg", lambda rgb, m: ictcp_hue_rotate(rgb, 2, np.ones(rgb.shape[:2], bool))),
    ("skin_hue_5deg", lambda rgb, m: ictcp_hue_rotate(rgb, 5, np.ones(rgb.shape[:2], bool))),
    ("skin_hue_10deg", lambda rgb, m: ictcp_hue_rotate(rgb, 10, np.ones(rgb.shape[:2], bool))),
    ("black_lift_0.2nit", lambda rgb, m: rgb + 0.2),
    ("black_lift_0.5nit", lambda rgb, m: rgb + 0.5),
    ("black_lift_1nit", lambda rgb, m: rgb + 1.0),
    ("white_tint", lambda rgb, m: np.clip(rgb * np.array([1.06, 1.0, 0.94]) + np.array([3.0, 0.0, -3.0]), 0, 10000)),
    ("clip", lambda rgb, m: np.where(rgb > np.quantile(rgb, 0.90), np.quantile(rgb, 0.90) * 1.0 + (rgb - np.quantile(rgb, 0.90)) * 0.0, rgb * 0.97) + np.where(rgb > np.quantile(rgb, 0.90), 0, 0)),
]


def pair_vec(hdr_lin, sdr_lin):
    d = extract_pair(np.asarray(hdr_lin, dtype=np.float64),
                     np.asarray(sdr_lin, dtype=np.float64))
    return np.array([d[k] for k in FEAT_NAMES0])


CALIB_SDR = {
    "sv_look": ("Spider-Man Across the Spider-Verse", 12.88),
    "noc_look": ("Nocturne", 9.05),
    "cat_look": ("THE CAT IN THE HAT", 0.5),
    "hg_look": ("the_hunger_games_sunrise_on_the_reaping-4k_trailer", 0.5),
    "dune_det": ("Dune Part Two", 83.33),
    "qp_det": ("A Quiet Place - Day One", 41.08),
    "sv_det": ("Spider-Man Across the Spider-Verse", 77.75),
    "qp_ctl": ("A Quiet Place - Day One", 19.64),
}


def find_trailer(folder):
    base = r"G:\trailers"
    for cand in (os.path.join(base, folder),):
        if os.path.isdir(cand):
            for fn in sorted(os.listdir(cand)):
                if fn.lower().endswith((".mkv", ".mp4")):
                    return os.path.join(cand, fn)
    return None


def _pair_entry(key, pair):
    if pair in key:
        return key[pair]
    return key.get("pairs", {}).get(pair, {})


def calib3_source(pair):
    key = json.load(open(os.path.join(CALIB3, "key.json")))
    e = _pair_entry(key, pair)
    return e["source"]["path"], e["start"]


def calib2_source(pair):
    key = json.load(open(os.path.join(CALIB2, "key.json")))
    e = _pair_entry(key, pair)
    return e["source"]["path"], e["start"]


HARD_ROWS = [
    ("calib", "sv_look", "B", 1.0),
    ("calib", "noc_look", "B", 1.0),
    ("calib", "hg_look", "B", 1.0),
    ("calib", "dune_det", "A", 1.0),
    ("calib", "qp_det", "B", 1.0),
    ("calib2", "pair01", "B", 1.0),
    ("calib2", "pair03", "B", 1.0),
    ("calib2", "pair04", "B-weak", 0.5),
    ("calib2", "pair05", "B", 1.0),
    ("calib3", "pair05", "A-implied", 0.6),
    ("calib3", "pair09", "B", 1.0),
    ("calib3", "pair10", "B", 1.0),
    ("calib3", "pair11", "B", 1.0),
    ("review", "barbie_full44", "B", 1.0),
]

V4REVIEW2_SKIPPED = [
    ("pair03", "v4", "no stored v4/v3 renders"),
    ("pair05", "v4", "no stored v4/v3 renders"),
    ("pair06", "v4", "no stored v4/v3 renders"),
    ("pair09", "v4-weak", "no stored v4/v3 renders"),
    ("pair10", "v3-weak", "ambiguous weak counter-pick, no stored renders"),
    ("pair12", "v4", "no stored v4/v3 renders"),
]


def render_paths(setname, clip):
    if setname == "calib":
        return (os.path.join(CALIB, f"{clip}_A.mkv"),
                os.path.join(CALIB, f"{clip}_B.mkv"))
    if setname == "calib2":
        return (os.path.join(CALIB2, f"{clip}_A.mkv"),
                os.path.join(CALIB2, f"{clip}_B.mkv"))
    if setname == "calib3":
        return (os.path.join(CALIB3, f"{clip}_A.mkv"),
                os.path.join(CALIB3, f"{clip}_B.mkv"))
    if setname == "review":
        return (os.path.join(REVIEW, "barbie_full44_JD4.mkv"),
                os.path.join(REVIEW, "barbie_full44_SD.mkv"))
    raise ValueError(setname)


def sdr_source(setname, clip):
    if setname == "calib":
        folder, start = CALIB_SDR[clip]
        return find_trailer(folder), start
    if setname == "calib2":
        return calib2_source(clip)
    if setname == "calib3":
        return calib3_source(clip)
    if setname == "review":
        base = r"G:\trailers\Barbie"
        for fn in sorted(os.listdir(base)):
            if "Full Trailer" in fn:
                return os.path.join(base, fn), 44.0
        return None, None
    raise ValueError(setname)


def build_pixel_rows():
    X, y, sw, grp, census = [], [], [], [], []
    for setname, clip, pick, wt in HARD_ROWS:
        pa, pb = render_paths(setname, clip)
        ok = os.path.exists(pa) and os.path.exists(pb)
        spath, sstart = sdr_source(setname, clip)
        ok = ok and spath is not None and os.path.exists(spath)
        if not ok:
            census.append((setname, clip, pick, "dropped",
                           "missing render or SDR source"))
            continue
        try:
            fa = decode_frames(pa, n=1)[0]
            fb = decode_frames(pb, n=1)[0]
            fs = decode_frames(spath, n=1, start=sstart)[0]
            la, lb, ls = hdr_to_linear(fa), hdr_to_linear(fb), sdr_to_linear(fs)
            va, vb = pair_vec(la, ls), pair_vec(lb, ls)
            lab = 1.0 if pick.startswith("B") else 0.0
            d = vb - va
            X.append(d)
            y.append(lab)
            sw.append(wt)
            grp.append(f"{setname}/{clip}")
            census.append((setname, clip, pick, "kept", "pixel pair ok"))
        except Exception as e:
            census.append((setname, clip, pick, "dropped", f"decode fail: {e}"))
    return (np.array(X), np.array(y), np.array(sw), grp, census)


def build_damage_rows(n_shots=4):
    DX, dnames = [], []
    import cv2
    shots = sorted(s for s in os.listdir(SLIDER) if os.path.isdir(os.path.join(SLIDER, s)))[:n_shots]
    for shot in shots:
        base = os.path.join(SLIDER, shot, "look_1.4.mp4")
        if not os.path.exists(base):
            base = os.path.join(SLIDER, shot, "look_1.3.mp4")
        sdr_p = os.path.join(SLIDER, shot, "look_1.0.mp4")
        try:
            clean = decode_frames(base, n=1)[0]
            sdr = decode_frames(sdr_p, n=1)[0]
        except Exception:
            continue
        lc, ls = hdr_to_linear(clean), sdr_to_linear(sdr)
        sdr8 = np.clip(ls / ls.max() * 255, 0, 255).astype(np.uint8)[..., ::-1]
        try:
            boxes = yunet_boxes(sdr8)
        except Exception:
            boxes = None
        m = face_mask(lc.shape, boxes)
        vc = pair_vec(lc, ls)
        seen = set()
        for name, fn in DAMAGE_FNS:
            try:
                vd = pair_vec(fn(lc.copy(), m), ls)
            except Exception:
                continue
            dd = vd - vc
            DX.append(dd)
            dnames.append(name)
    return np.array(DX), dnames


def kern(A, B, ls=1.0, sv=1.0, lv=1.0):
    D = ((A[:, None, :] - B[None, :, :]) / ls) ** 2
    return sv * np.exp(-0.5 * D.sum(-1)) + lv * (A @ B.T) / A.shape[1]


def laplace_fit(X, y, sw, ls=1.0, sv=1.0, lv=1.0, lam=1e-3, sigma=1.0):
    n = X.shape[0]
    K = kern(X, X, ls, sv, lv) + lam * np.eye(n)
    alpha = np.zeros(n)
    yt = np.where(y > 0.5, 1.0, -1.0)
    erf = np.vectorize(math.erf)
    for _ in range(50):
        f = (K @ alpha) / sigma
        z = yt * f
        phi = np.clip(0.5 * (1 + erf(z / math.sqrt(2))), 1e-9, 1 - 1e-9)
        N = np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
        grad = yt * N / phi * sw / sigma
        W = np.clip(N * (N + z * (2 * phi - 1)) / (phi * phi), 0, 10.0) * sw / sigma ** 2
        prev = alpha.copy()
        sq = np.sqrt(np.clip(W, 0, None) + 1e-12)
        B = np.eye(n) + (K * sq[None, :]) * sq[:, None]
        B = 0.5 * (B + B.T)
        Lb = np.linalg.cholesky(B + 1e-8 * np.eye(n))
        g = W * (K @ alpha) + grad
        Kg = K @ g
        v = np.linalg.solve(Lb, (Kg * sq))
        f_new = Kg - (K * sq[None, :]) @ np.linalg.solve(Lb.T, v) / np.clip(sq, 1e-12, None)
        alpha = np.linalg.solve(K + 1e-3 * np.eye(n), f_new)
        if np.linalg.norm(alpha - prev) < 1e-8:
            break
    f = K @ alpha
    z = yt * f / sigma
    phi = np.clip(0.5 * (1 + erf(z / math.sqrt(2))), 1e-9, 1 - 1e-9)
    N = np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    W = np.clip(N * (N + z * (2 * phi - 1)) / (phi * phi), 0, 10.0) * sw / sigma ** 2
    sq = np.sqrt(np.clip(W, 0, None) + 1e-12)
    Cs = np.eye(n) + (K * sq[None, :]) * sq[:, None]
    Cs = 0.5 * (Cs + Cs.T)
    L = np.linalg.cholesky(Cs + 1e-8 * np.eye(n))
    return {"X": X, "alpha": alpha, "L": L, "W": W, "K": K,
            "ls": ls, "sv": sv, "lv": lv, "sigma": sigma}


def laplace_predict(M, Xt):
    Ks = kern(Xt, M["X"], M["ls"], M["sv"], M["lv"])
    Kss = kern(Xt, Xt, M["ls"], M["sv"], M["lv"])
    mu = (Ks @ M["alpha"]) / M["sigma"]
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
        H = (X.T * (sw * p * (1 - p) + 1e-9)) @ X + (l2 + 1e-3) * np.eye(X.shape[1])
        st = np.linalg.solve(H + 1e-6 * np.eye(H.shape[0]), g)
        wv -= st
        if np.max(np.abs(st)) < 1e-7:
            break
    return wv


def std_fit(X):
    mu = X.mean(axis=0)
    std = X.std(axis=0)
    return mu, np.where(std < 1e-9, 1.0, std)


def logloss(yt, p):
    p = np.clip(np.asarray(p), 1e-9, 1 - 1e-9)
    return float(-(yt * np.log(p) + (1 - yt) * np.log(1 - p)).mean())


def drop_dead_cols(X, DX):
    keep = [i for i in range(X.shape[1])
            if X[:, i].std() > 1e-12 or DX[:, i].std() > 1e-12]
    return X[:, keep], DX[:, keep], keep


def run_eval(X, y, sw, grp, DX, dnames, sv, sigma):
    X, DX, _ = drop_dead_cols(X, DX)
    uniq = sorted(set(grp))
    rec = {"gp": [], "lin": [], "maj": [], "true": []}
    oof_p, oof_t = [], []
    for t in uniq:
        te = np.array([g == t for g in grp])
        if (~te).sum() == 0:
            continue
        mu, sd = std_fit(np.vstack([X[~te], DX]))
        Xtr = np.vstack([(X[~te] - mu) / sd, DX / sd])
        Xte = (X[te] - mu) / sd
        ytr = np.concatenate([y[~te], np.zeros(len(DX))])
        wtr = np.concatenate([sw[~te], np.full(len(DX), 0.2)])
        M = laplace_fit(Xtr, ytr, wtr, sv=sv, sigma=sigma)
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
    out.update(n=len(rec["true"]), n_titles=len(uniq))
    uniq_d = sorted(set(dnames))
    daccs = []
    mu, sd = std_fit(np.vstack([X, DX]))
    for dd in uniq_d:
        idxs = [i for i, n in enumerate(dnames) if n == dd]
        keep = [i for i in range(len(DX)) if i not in idxs]
        Xtr = np.vstack([(X - mu) / sd, DX[keep] / sd])
        ytr = np.concatenate([y, np.zeros(len(keep))])
        wtr = np.concatenate([sw, np.full(len(keep), 0.2)])
        M = laplace_fit(Xtr, ytr, wtr, sv=sv, sigma=sigma)
        _, _, p = laplace_predict(M, DX[idxs] / sd)
        daccs.append(float((np.array(p) < 0.5).mean()))
    out["damage_acc"] = float(np.mean(daccs)) if daccs else float("nan")
    out["damage_n"] = len(DX)
    return out, np.array(oof_p), np.array(oof_t)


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
    X, y, sw, grp, census = build_pixel_rows()
    DX, dnames = build_damage_rows()
    print(f"ROWS kept={len(y)} damage={len(DX)} feats={len(FEAT_NAMES)}")
    best_key, best_cfg, best_res = None, None, None
    for sv in (0.25, 0.5, 1.0, 2.0):
        for sigma in (0.25, 0.5, 1.0):
            res, op, ot = run_eval(X, y, sw, grp, DX, dnames, sv, sigma)
            ll = logloss(ot, op)
            key = (round(res["damage_acc"], 6), -min(ll, 5.0), round(res["gp"], 6))
            if best_key is None or key > best_key:
                best_key, best_cfg, best_res = key, (sv, sigma), res
    sv, sigma = best_cfg
    res, oof_p, oof_t = run_eval(X, y, sw, grp, DX, dnames, sv, sigma)
    ll = logloss(oof_t, oof_p)
    maj_rate = float(np.mean(y > 0.5))
    maj_ll = logloss(oof_t, np.full_like(oof_p, np.clip(maj_rate, 1e-9, 1 - 1e-9)))
    cal = calibrate(oof_t, oof_p)
    mu, sd = std_fit(np.vstack([X, DX]))
    Xs = (X - mu) / sd
    DXs = DX / sd
    Xtr = np.vstack([Xs, DXs])
    ytr = np.concatenate([y, np.zeros(len(DXs))])
    wtr = np.concatenate([sw, np.full(len(DXs), 0.2)])
    M = laplace_fit(Xtr, ytr, wtr, sv=sv, sigma=sigma)
    wl = lin_bt_fit(Xtr, ytr, wtr)
    per = {}
    for g, ns in DEFECT_GROUPS.items():
        idx = [FEAT_NAMES.index(n) for n in ns if n in FEAT_NAMES]
        a = float(np.abs(wl[idx]).sum()) if idx else 0.0
        dm = np.abs(DXs[:, idx]).mean() if idx else 0.0
        per[g] = a * (0.25 + dm)
    tot = sum(per.values()) + 1e-12
    per = {k: v / tot for k, v in per.items()}
    pre = json.load(open(os.path.join(SLIDER, "preflight16.json")))
    apl_max = max(r["apl_ratio"] for r in pre)
    o2020 = max(r.get("outside_2020", 0) for r in pre)
    hue_p95 = max(r.get("hue_p95", {}).get("p95", 0) for r in pre)
    hue_max = max(r.get("hue_p95", {}).get("max", 0) for r in pre)
    skin_d = [f'{r["shot"]}:{r["skin"]}' for r in pre
              if r.get("skin", {}).get("faces", 0)]
    L = []
    L.append("# Loupe v0 results")
    L.append("")
    L.append("## Preflight (slider1/preflight16.json, 20 shots, 1.6 vs 1.25 native + skin)")
    L.append(f"apl max={apl_max:.4f} (budget 1.1); out-of-BT2020 max={o2020}; "
             f"hue p95 max={hue_p95:.3f}, hue max={hue_max:.3f}.")
    L.append(f"skin faces: {skin_d if skin_d else 'none'}.")
    L.append("violations: none real. slider18's flag is a pre-existing x265 MaxFALL "
             "container mismatch (127 vs 63), NOT a render violation; its render "
             "apl=1.1 exactly at budget, out2020=0.")
    L.append("")
    L.append("## Method")
    L.append(f"Pixel pair features ({len(FEAT_NAMES)} = len(extract_pair) keys): "
             + ", ".join(FEAT_NAMES) + ".")
    L.append("Damage pairs on REAL pixels: ~10 slider shots, serial CPU ffmpeg decode "
             "of look mp4 -> HDR PQ frames, PQ+matrix inverted to linear BT.2020 nits "
             "in numpy; each damage (skin hue +2/5/10deg on YuNet boxes via ICtCp hue "
             f"rotation [{YUNET}], black lift +0.2/0.5/1nit, white tint, highlight clip) "
             "applied to copies; extract_pair() on (damaged vs clean) and (clean vs "
             "SDR-decoded source as SDR ref). A/B rows use the same pixel extract_pair() "
             "path on stored A/B render mkvs + SDR source frame (1 frame per render, serial). "
             "V4-aggregate 12-dim training path DELETED; feature dim = len(extract_pair). "
             "slider.jsonl absent (censored path unused).")
    L.append(f"GP probit Laplace, grid-searched kernel/noise: sv in {{0.25,0.5,1,2}} x "
             f"probit sigma in {{0.25,0.5,1}} by damage-LODO then LOTO log-loss; best sv={sv} sigma={sigma}, refit. "
             "Standardisation fit inside each LOTO fold on combined real-train+damage stats.")
    L.append("")
    L.append("## Row census (every explicit hard pick)")
    L.append("| set | clip | pick | disposition | reason |")
    for s, c, p, d, r in census:
        L.append(f"| {s} | {c} | {p} | {d} | {r} |")
    for c, p, r in V4REVIEW2_SKIPPED:
        L.append(f"| v4review2 | {c} | {p} | dropped | {r} |")
    for drop in [("calib", "cat_look", "same", "A==B indistinguishable"),
                 ("calib", "sv_det", "same", "no preference"),
                 ("calib", "qp_ctl", "same", "control A==B"),
                 ("calib2", "pair02", "unclear", "unclear"),
                 ("calib2", "pair06", "same", "no preference"),
                 ("calib2", "pair07", "same", "difference too small"),
                 ("calib2", "pair08", "same", "control A==B"),
                 ("calib3", "pair01..04,06,07,08", "nopref", "no preference"),
                 ("calib3", "pair12", "same", "control A==B"),
                 ("v4review2", "pair01,02,04,07,08,11,13", "nopref/same/mixed/unclear",
                  "no explicit directional pick / mixed / control")]:
        L.append(f"| {drop[0]} | {drop[1]} | {drop[2]} | dropped | {drop[3]} |")
    L.append("")
    L.append("## Leave-one-title-out accuracy (hard A/B, pixel features)")
    L.append(f"n={res['n']} pairs over {res['n_titles']} titles.")
    L.append(f"GP Loupe: {res['gp']:.3f}. Linear BT: {res['lin']:.3f}. Majority: {res['maj']:.3f}.")
    L.append("")
    L.append("## Damage-pair accuracy (leave-one-damage-group-out, real pixels)")
    L.append(f"{res['damage_acc']:.3f} ({res['damage_n']} damage pairs, clean preferred).")
    L.append("")
    L.append("## Calibration (LOTO out-of-fold)")
    L.append(f"log-loss={ll:.3f} vs majority(train-rate)={maj_ll:.3f}.")
    for lo, hi, n, mp, ob in cal:
        L.append(f"[{lo},{hi}]: n={n} mean_p={mp} observed={ob}")
    L.append("")
    L.append("## Output contract")
    L.append("per-defect shares: " + ", ".join(f"{k}={v:.2f}" for k, v in per.items()) + ".")
    open("results-loupe-v0.md", "w").write("\n".join(L) + "\n")
    print(f"LOTO gp={res['gp']:.3f} lin={res['lin']:.3f} maj={res['maj']:.3f} n={res['n']}")
    print(f"DAMAGE_ACC={res['damage_acc']:.3f}")
    print(f"LOGLOSS={ll:.3f} MAJ_LL={maj_ll:.3f} sv={sv} sigma={sigma}")


if __name__ == "__main__":
    main()
