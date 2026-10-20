import numpy as np


W = 0.2627002120112671
C = 0.6779980715188708
B = 0.0593017164698620

def lum(img):
    return W * img[0] + C * img[1] + B * img[2]

def enc(y):
    return np.maximum(y, 0.0) ** (1.0 / 2.4)

def features(cur, src, gx=120, gy=68):
    h, w = cur.shape[1], cur.shape[2]
    v, s = enc(lum(cur)), enc(lum(src))
    pad = np.pad(v, 1, mode="edge")
    box = sum(pad[i:i + h, j:j + w] for i in range(3) for j in range(3)) / 9.0
    tex = np.abs(v - box)
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)
    ky = kx.T
    p = np.pad(v, 1, mode="edge")
    sx = sum(kx[i, j] * p[i:i + h, j:j + w] for i in range(3) for j in range(3))
    sy = sum(ky[i, j] * p[i:i + h, j:j + w] for i in range(3) for j in range(3))
    sob = np.hypot(sx, sy)
    k = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float64) / 16.0
    g1 = sum(k[i, j] * p[i:i + h, j:j + w] for i in range(3) for j in range(3))
    grain = v - g1
    mx = np.maximum.reduce([cur[0], cur[1], cur[2]])
    sat = mx / np.maximum(lum(cur), 1e-30)
    y5 = np.maximum(lum(cur), 0.0) ** 5
    ys = np.linspace(0, h, gy + 1).astype(int)
    xs = np.linspace(0, w, gx + 1).astype(int)
    out = np.zeros((16, gy, gx), np.float32)
    for j in range(gy):
        for i in range(gx):
            sl = (slice(ys[j] + ys[j] % 2, ys[j + 1], 2), slice(xs[i] + xs[i] % 2, xs[i + 1], 2))
            blk, sblk = v[sl], s[sl]
            out[0, j, i] = blk.mean()
            out[1, j, i] = sblk.mean()
            out[2, j, i] = blk.std()
            out[3, j, i] = tex[sl].mean()
            out[4, j, i] = sob[sl].mean()
            g = grain[sl]
            out[5, j, i] = np.sqrt(max((g * g).mean() - g.mean() ** 2, 0.0))
            out[6, j, i] = blk.max() - blk.min()
            out[7, j, i] = sat[sl].mean()
            out[8, j, i] = y5[sl].mean()
    out[9] = v[::2, ::2].mean()
    out[10] = y5[::2, ::2].mean()
    return out

def forward(weights_path, feat):
    t = np.load(weights_path)
    x = feat[None].astype(np.float64)
    def conv(x, w, b):
        k = w.shape[2]
        r = k // 2
        x = np.pad(x, ((0, 0), (0, 0), (r, r), (r, r)))
        h, wd = x.shape[2] - 2 * r, x.shape[3] - 2 * r
        out = np.zeros((x.shape[0], w.shape[0], h, wd))
        for dy in range(k):
            for dx in range(k):
                out += np.einsum("nihw,oi->nohw", x[:, :, dy:dy + h, dx:dx + wd], w[:, :, dy, dx])
        return out + b[None, :, None, None]
    x = np.maximum(conv(x, t["c1_w"], t["c1_b"]), 0)
    x = np.maximum(conv(x, t["c2_w"], t["c2_b"]), 0)
    x = conv(x, t["c3_w"], t["c3_b"])
    return (1.0 / (1.0 + np.exp(-x)))[0]

def upsample(ctrl, w, h, gmax=2.0):
    xs = (np.arange(w) + 0.5) * 120.0 / w - 0.5
    ys = (np.arange(h) + 0.5) * 68.0 / h - 0.5
    x0 = np.clip(np.floor(xs).astype(int), 0, 119)
    y0 = np.clip(np.floor(ys).astype(int), 0, 67)
    x1 = np.minimum(x0 + 1, 119)
    y1 = np.minimum(y0 + 1, 67)
    tx = np.clip(xs - x0, 0, 1).astype(np.float32)
    ty = np.clip(ys - y0, 0, 1).astype(np.float32)
    c = ctrl[0]
    g = c[y0][:, x0] * (1 - tx)[None, :] * (1 - ty)[:, None] + c[y0][:, x1] * tx[None, :] * (1 - ty)[:, None] + \
        c[y1][:, x0] * (1 - tx)[None, :] * ty[:, None] + c[y1][:, x1] * tx[None, :] * ty[:, None]
    return 1.0 + np.clip(g, 0, 1) * (gmax - 1.0)
