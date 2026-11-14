"""SD-net 1: tiny per-shot look network on v4 labels, compiler op set only (Conv, Relu).

Input: one 16x68x120 sa_features grid (SD2 grids, three per shot). The network outputs a 17x30 logit map; the caller
takes its mean m and look = 1.0 + 0.6 sigmoid(m) (510 floats on the host; a pooled 1x1 tail made the CUDA
autoscheduler fail with "zero parallel tilings").
Graph: Conv3x3/2 16->8, Relu, Conv3x3/2 8->8, Relu, Conv1x1 8->4, Relu, Conv1x1 4->1. Per-channel input scaling is
folded into the first Conv (exact with zero padding). Trained in NumPy (full backprop, Adam). Held-out titles are
never seen in training. Sample weight per shot: the label entry's weight, else its SD2 source record's weight, else 1.0.
The loss is the global weighted MSE objective sum(w (s - t)^2) / sum(w), estimated per batch with the unbiased factor
N / sum(w) / batch size, so relative weights survive between homogeneous batches; Adam trajectories are not claimed to
match an unweighted run on duplicated data, only the objective and its gradient.
Run: python sd_net.py --labels G:/state-aware/sd-labels-v4/manifest.json --output DIR [--epochs 400]
Streams epoch, optimizer step/total, online weighted MSE and elapsed time to stdout and DIR/training-progress.jsonl.
Use --progress-log PATH to choose another log. Held-out metrics are emitted only after training, not used for epoch selection."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

import sample_weights as SW
from training_progress import Progress

SD2 = Path("G:/state-aware/sd-labels")
HELD_OUT = ("dune_part_two", "nocturne", "the_cat_in_the_hat", "ahsoka", "project_hail_mary")
LOOK_MIN, LOOK_SPAN = 1.0, 0.6
C, H, W = 16, 68, 120
H1, W1, H2, W2 = 34, 60, 17, 30
EPOCHS, BATCH, LR, DECAY, SEED = 400, 32, 3e-3, 1e-3, 20261027


def sample_weight(entry, record):
    return SW.explicit(entry, f"label {entry.get('file')}",
                       SW.explicit(record, f"source record {entry.get('file')}", 1.0))


def weighted_loss_grad(s, target, w, norm):
    r = s - target
    return float(norm * (w * r * r).sum() / len(s)), (2.0 * norm * w * r / len(s)).astype(np.float32)


def load(labels_path):
    labels = json.loads(Path(labels_path).read_text())["labels"]
    xs, ys, titles, shots, sw = [], [], [], [], []
    for entry in labels:
        record = json.loads((SD2 / entry["file"]).read_text())
        w = sample_weight(entry, record)
        for grid in record["grids"]:
            xs.append(np.fromfile(SD2 / "grids" / grid["feat"], dtype="<f4").reshape(C, H, W))
            ys.append(entry["look"])
            titles.append(entry["title"])
            shots.append(entry["file"])
            sw.append(w)
    return np.stack(xs), np.array(ys, np.float32), np.array(titles), np.array(shots), np.array(sw, np.float32)


def im2col(x, k, stride, pad):
    n, c, h, w = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    ho, wo = (h + 2 * pad - k) // stride + 1, (w + 2 * pad - k) // stride + 1
    cols = np.empty((n, ho, wo, c, k, k), x.dtype)
    for i in range(k):
        for j in range(k):
            cols[:, :, :, :, i, j] = xp[:, :, i:i + stride * ho:stride, j:j + stride * wo:stride].transpose(0, 2, 3, 1)
    return cols.reshape(n * ho * wo, c * k * k), ho, wo


def col2im(dcols, shape, k, stride, pad, ho, wo):
    n, c, h, w = shape
    dxp = np.zeros((n, c, h + 2 * pad, w + 2 * pad), dcols.dtype)
    d = dcols.reshape(n, ho, wo, c, k, k)
    for i in range(k):
        for j in range(k):
            dxp[:, :, i:i + stride * ho:stride, j:j + stride * wo:stride] += d[:, :, :, :, i, j].transpose(0, 3, 1, 2)
    return dxp[:, :, pad:pad + h, pad:pad + w]


def init(rng):
    def he(shape):
        return (rng.standard_normal(shape) * np.sqrt(2.0 / np.prod(shape[1:]))).astype(np.float32)
    return {"w1": he((8, C, 3, 3)), "b1": np.zeros(8, np.float32), "w2": he((8, 8, 3, 3)), "b2": np.zeros(8, np.float32),
            "w3": he((4, 8)), "b3": np.zeros(4, np.float32), "w4": (rng.standard_normal((1, 4)) * 0.1).astype(np.float32),
            "b4": np.zeros(1, np.float32)}


def forward(p, x, keep=False):
    n = x.shape[0]
    c1, _, _ = im2col(x, 3, 2, 1)
    z1 = c1 @ p["w1"].reshape(8, -1).T + p["b1"]
    a1 = np.maximum(z1, 0).reshape(n, H1, W1, 8).transpose(0, 3, 1, 2)
    c2, _, _ = im2col(a1, 3, 2, 1)
    z2 = c2 @ p["w2"].reshape(8, -1).T + p["b2"]
    a2 = np.maximum(z2, 0).reshape(n, H2 * W2, 8)
    z3 = a2 @ p["w3"].T + p["b3"]
    a3 = np.maximum(z3, 0)
    z4 = (a3 @ p["w4"].T + p["b4"])[:, :, 0]
    s = 1.0 / (1.0 + np.exp(-z4.mean(axis=1)))
    if not keep:
        return s
    return s, (c1, z1, a1, c2, z2, a2, z3, a3)


def backward(p, x, s, cache, ds):
    n = x.shape[0]
    c1, z1, a1, c2, z2, a2, z3, a3 = cache
    g = {}
    dz4 = np.repeat((ds * s * (1 - s))[:, None] / (H2 * W2), H2 * W2, axis=1)
    g["w4"], g["b4"] = (dz4[:, :, None] * a3).sum(axis=(0, 1))[None, :], np.array([dz4.sum()], np.float32)
    dz3 = (dz4[:, :, None] * p["w4"][0]) * (z3 > 0)
    g["w3"], g["b3"] = dz3.reshape(-1, 4).T @ a2.reshape(-1, 8), dz3.sum(axis=(0, 1))
    dz2 = (dz3 @ p["w3"]).reshape(-1, 8) * (z2 > 0)
    g["w2"], g["b2"] = (dz2.T @ c2).reshape(p["w2"].shape), dz2.sum(0)
    dc2 = dz2 @ p["w2"].reshape(8, -1)
    da1 = col2im(dc2, a1.shape, 3, 2, 1, H2, W2)
    dz1 = da1.transpose(0, 2, 3, 1).reshape(-1, 8) * (z1 > 0)
    g["w1"], g["b1"] = (dz1.T @ c1).reshape(p["w1"].shape), dz1.sum(0)
    return g


def train(x, y, sw, rng, *, epochs=EPOCHS, progress=None):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    p = init(rng)
    target = (y - LOOK_MIN) / LOOK_SPAN
    mean = float(np.clip((sw * target).sum() / sw.sum(), 1e-6, 1 - 1e-6))
    p["b4"][:] = np.log(mean / (1 - mean))
    norm = len(x) / float(sw.sum())
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v2 = {k: np.zeros_like(v) for k, v in p.items()}
    step = 0
    total_steps = epochs * ((len(x) + BATCH - 1) // BATCH)
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(x))
        online_loss = 0.0
        for start in range(0, len(x), BATCH):
            idx = order[start:start + BATCH]
            s, cache = forward(p, x[idx], keep=True)
            loss, ds = weighted_loss_grad(s, target[idx], sw[idx], norm)
            online_loss += loss * len(idx)
            grads = backward(p, x[idx], s, cache, ds)
            step += 1
            for k in p:
                gk = grads[k] + DECAY * p[k]
                m[k] = 0.9 * m[k] + 0.1 * gk
                v2[k] = 0.999 * v2[k] + 0.001 * gk * gk
                p[k] -= (LR * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v2[k] / (1 - 0.999 ** step)) + 1e-8)).astype(np.float32)
        if progress is not None:
            progress("train", model="SD_net", epoch=epoch, total_epochs=epochs, iteration=step,
                     total_iterations=total_steps, loss=online_loss / len(x), loss_units="normalized_online_weighted_MSE")
    return p


def shot_looks(s, shots):
    looks = LOOK_MIN + LOOK_SPAN * s
    order = sorted(set(shots))
    return np.array([looks[shots == k].mean() for k in order]), order


def metrics(pred, truth):
    err = np.abs(pred - truth)
    snapped = np.round(np.clip(pred, 1.0, 1.6) / 0.05) * 0.05
    return {"shots": int(len(truth)), "mae": float(err.mean()), "within_0.05": float((err <= 0.05 + 1e-6).mean()),
            "exact_grid": float((np.abs(snapped - truth) < 1e-6).mean())}


def varint(v):
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        out.append(b | (0x80 if v else 0))
        if not v:
            return bytes(out)


def field(number, wire, payload):
    key = varint((number << 3) | wire)
    if wire == 0:
        return key + varint(payload)
    return key + varint(len(payload)) + payload


def text(number, value):
    return field(number, 2, value.encode())


def tensor(name, array):
    a = np.ascontiguousarray(array, np.float32)
    return b"".join(field(1, 0, d) for d in a.shape) + field(2, 0, 1) + text(8, name) + field(9, 2, a.tobytes())


def attr_ints(name, values):
    return text(1, name) + b"".join(field(8, 0, v) for v in values) + field(20, 0, 7)


def node(op, inputs, outputs, attrs=()):
    return (b"".join(text(1, i) for i in inputs) + b"".join(text(2, o) for o in outputs) + text(3, outputs[0])
            + text(4, op) + b"".join(field(5, 2, a) for a in attrs))


def value_info(name, shape):
    dims = b"".join(field(1, 2, field(1, 0, d)) for d in shape)
    return text(1, name) + field(2, 2, field(1, 2, field(1, 0, 1) + field(2, 2, dims)))


def conv(inputs, output, kernel, stride, pad):
    return node("Conv", inputs, [output], [attr_ints("kernel_shape", kernel), attr_ints("strides", [stride, stride]),
                                          attr_ints("pads", [pad] * 4)])


def export(p, scale, path):
    w1 = p["w1"] / scale[None, :, None, None]
    inits = [("w1", w1), ("b1", p["b1"]), ("w2", p["w2"]), ("b2", p["b2"]),
             ("w3", p["w3"].reshape(4, 8, 1, 1)), ("b3", p["b3"]), ("w4", p["w4"].reshape(1, 4, 1, 1)), ("b4", p["b4"])]
    nodes = [conv(["features", "w1", "b1"], "c1", [3, 3], 2, 1), node("Relu", ["c1"], ["r1"]),
             conv(["r1", "w2", "b2"], "c2", [3, 3], 2, 1), node("Relu", ["c2"], ["r2"]),
             conv(["r2", "w3", "b3"], "c3", [1, 1], 1, 0), node("Relu", ["c3"], ["r3"]),
             conv(["r3", "w4", "b4"], "look_logit", [1, 1], 1, 0)]
    graph = (b"".join(field(1, 2, n) for n in nodes) + text(2, "sd_net")
             + b"".join(field(5, 2, tensor(n, a)) for n, a in inits)
             + field(11, 2, value_info("features", [1, C, H, W]))
             + field(12, 2, value_info("look_logit", [1, 1, H2, W2])))
    model = field(1, 0, 6) + text(2, "halide-onnx-scene-director") + field(7, 2, graph) + field(8, 2, field(2, 0, 11))
    Path(path).write_bytes(model)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--progress-log", type=Path)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    progress = Progress("SD_net", args.progress_log or out / "training-progress.jsonl")
    progress("loading", total_epochs=args.epochs)
    x, y, titles, shots, sw = load(args.labels)
    held = np.isin(titles, HELD_OUT)
    scale = np.maximum(x[~held].reshape(-1, C, H * W).std(axis=(0, 2)), 1e-6).astype(np.float32)
    xs = x / scale[None, :, None, None]
    rng = np.random.default_rng(SEED)
    p = train(xs[~held], y[~held], sw[~held], rng, epochs=args.epochs, progress=progress)
    s_held = np.concatenate([forward(p, xs[held][i:i + 64]) for i in range(0, held.sum(), 64)])
    s_train = np.concatenate([forward(p, xs[~held][i:i + 64]) for i in range(0, (~held).sum(), 64)])
    pred_held, held_shots = shot_looks(s_held, shots[held])
    pred_train, train_shots = shot_looks(s_train, shots[~held])
    by_shot = dict(zip(shots, y))
    truth_held = np.array([by_shot[k] for k in held_shots])
    truth_train = np.array([by_shot[k] for k in train_shots])
    constant = float(np.mean(truth_train))
    result = {"held_out_titles": HELD_OUT, "grids_train": int((~held).sum()), "grids_held": int(held.sum()),
              "epochs": args.epochs, "batch": BATCH, "lr": LR, "decay": DECAY, "seed": SEED,
              "params": int(sum(v.size for v in p.values())),
              "train": metrics(pred_train, truth_train), "held_out": metrics(pred_held, truth_held),
              "constant_baseline": {"look": constant, **metrics(np.full_like(truth_held, constant), truth_held)},
              "held_out_per_title": {}, "scale": scale.tolist()}
    title_of = dict(zip(shots, titles))
    for t in HELD_OUT:
        mask = np.array([title_of[k] == t for k in held_shots])
        result["held_out_per_title"][t] = {"pred_mean": float(pred_held[mask].mean()),
                                           "label_mean": float(truth_held[mask].mean()),
                                           **metrics(pred_held[mask], truth_held[mask])}
    np.savez(out / "sd_net.npz", scale=scale, **p)
    export(p, scale, out / "sd_net.onnx")
    session = ort.InferenceSession(str(out / "sd_net.onnx"), providers=["CPUExecutionProvider"])
    ref = forward(p, xs[held][:16])
    maps = [session.run(None, {"features": x[held][i:i + 1]})[0] for i in range(16)]
    got = np.array([1.0 / (1.0 + np.exp(-m.mean())) for m in maps])
    result["onnxruntime_max_abs_diff"] = float(np.abs(got - ref).max())
    np.save(out / "fixture_input.npy", x[held][:1])
    np.save(out / "fixture_output.npy", maps[0])
    (out / "sd_net.json").write_text(json.dumps(result, indent=1))
    progress("validation", model="SD_net", completed=1, total=1,
             validation_mae=result["held_out"]["mae"], constant_mae=result["constant_baseline"]["mae"],
             onnxruntime_max_abs_diff=result["onnxruntime_max_abs_diff"])
    print(json.dumps({k: v for k, v in result.items() if k != "scale"}, indent=1))


def toy_check():
    s = np.array([0.3, 0.7, 0.5])
    t = np.array([0.4, 0.6, 0.5])
    one_loss, one_ds = weighted_loss_grad(s, t, np.ones(3), 3 / 3.0)
    dup_loss, dup_ds = weighted_loss_grad(np.r_[s, s], np.r_[t, t], np.full(6, 0.5), 6 / 3.0)
    print(f"toy dup0.5_loss={dup_loss:.6f} one1.0_loss={one_loss:.6f} diff={abs(dup_loss - one_loss):.3e}")
    assert abs(dup_loss - one_loss) < 1e-9, (dup_loss, one_loss)
    assert np.allclose(dup_ds[:3] + dup_ds[3:], one_ds, atol=1e-7)
    rng = np.random.default_rng(0)
    p = init(rng)
    x = rng.standard_normal((3, C, H, W)).astype(np.float32)
    y = np.array([0.4, 0.6, 0.5], np.float32)
    s1, cache1 = forward(p, x, keep=True)
    g1 = backward(p, x, s1, cache1, weighted_loss_grad(s1, y, np.ones(3, np.float32), 1.0)[1])
    xd = np.concatenate([x, x])
    s2, cache2 = forward(p, xd, keep=True)
    g2 = backward(p, xd, s2, cache2, weighted_loss_grad(s2, np.r_[y, y], np.full(6, 0.5, np.float32), 2.0)[1])
    gdiff = max(float(np.abs(g1[k] - g2[k]).max() / (np.abs(g1[k]).max() + 1e-12)) for k in g1)
    print(f"toy backward relative maxdiff={gdiff:.3e}")
    assert gdiff < 1e-4, gdiff
    print("TOY PASS")


if __name__ == "__main__":
    sys.exit(main())
