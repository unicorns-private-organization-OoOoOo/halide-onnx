"""Accuracy of abcurve.dll (Halide CPU and CUDA) and ONNX Runtime float32 (CPU, and CUDA when its EP loads) against
ONNX Runtime float64 on the same random inputs, plus the share of outputs bit-identical to ONNX Runtime CPU.

usage: python tools/abcurve/compare.py [--trials N] [--dll path/to/abcurve.dll]
needs: numpy, onnx, onnxruntime (or onnxruntime-gpu)
"""
import argparse

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, numpy_helper, shape_inference

import abcurve_dll

EPS = float(np.finfo(np.float32).eps)
DISTS = ("small", "normal", "uniform3")


def make_inputs(rng, inputs, dist):
    feeds = {}
    for name, shape in inputs:
        if name == "previous_valid":
            feeds[name] = rng.integers(0, 2, size=shape).astype(np.float32)
        elif dist == "normal":
            feeds[name] = rng.standard_normal(shape).astype(np.float32)
        elif dist == "uniform3":
            feeds[name] = rng.uniform(-3.0, 3.0, size=shape).astype(np.float32)
        else:
            feeds[name] = (0.1 * rng.standard_normal(shape)).astype(np.float32)
    return feeds


def to_float64(model):
    g = model.graph
    for i, init in enumerate(g.initializer):
        if init.data_type == TensorProto.FLOAT:
            g.initializer[i].CopyFrom(numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float64), init.name))
    for vi in list(g.input) + list(g.output):
        if vi.type.tensor_type.elem_type == TensorProto.FLOAT:
            vi.type.tensor_type.elem_type = TensorProto.DOUBLE
    del g.value_info[:]
    for node in g.node:
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.TENSOR and attr.t.data_type == TensorProto.FLOAT:
                attr.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(attr.t).astype(np.float64), attr.t.name))
            if node.op_type == "Cast" and attr.name == "to" and attr.i == TensorProto.FLOAT:
                attr.i = TensorProto.DOUBLE
    return model


def unroll_gru(model):
    """ORT has no float64 GRU: replace each forward GRU with its ONNX-spec recurrence in primitive ops."""
    g = model.graph
    inits = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in shape_inference.infer_shapes(model).graph.value_info}
    make = onnx.helper.make_node
    nodes = []
    for node in g.node:
        if node.op_type != "GRU":
            nodes.append(node)
            continue
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        assert attrs.get("direction", b"forward") == b"forward" and "clip" not in attrs and "activations" not in attrs
        assert len(node.input) < 5 or node.input[4] == ""
        x, w, r, b = node.input[:4]
        steps = shapes[x][0]
        hidden = attrs["hidden_size"]
        lbr = attrs.get("linear_before_reset", 0)
        W, R, B = inits[w][0], inits[r][0], inits[b][0]
        p = node.name.replace("/", "_") + "_u"
        consts = {
            "Wz": W[:hidden].T, "Wr": W[hidden:2 * hidden].T, "Wh": W[2 * hidden:].T,
            "Rz": R[:hidden].T, "Rr": R[hidden:2 * hidden].T, "Rh": R[2 * hidden:].T,
            "bz": B[:hidden] + B[3 * hidden:4 * hidden], "br": B[hidden:2 * hidden] + B[4 * hidden:5 * hidden],
            "wbh": B[2 * hidden:3 * hidden], "rbh": B[5 * hidden:], "one": np.ones(1),
        }
        for k, v in consts.items():
            g.initializer.append(numpy_helper.from_array(np.ascontiguousarray(v, dtype=np.float64), p + k))
        for k, v in {"hshape": [1, hidden], "yshape": [1, 1, 1, hidden], "hhshape": [1, 1, hidden]}.items():
            g.initializer.append(numpy_helper.from_array(np.array(v, dtype=np.int64), p + k))
        h = p + "h0"
        if len(node.input) > 5 and node.input[5]:
            nodes.append(make("Reshape", [node.input[5], p + "hshape"], [h]))
        else:
            g.initializer.append(numpy_helper.from_array(np.zeros((1, hidden)), h))
        ys = []
        for t in range(steps):
            s = f"{p}{t}_"
            g.initializer.append(numpy_helper.from_array(np.array(t, dtype=np.int64), s + "idx"))
            nodes += [
                make("Gather", [x, s + "idx"], [s + "x"], axis=0),
                make("MatMul", [s + "x", p + "Wz"], [s + "xz"]), make("MatMul", [h, p + "Rz"], [s + "hz"]),
                make("Add", [s + "xz", s + "hz"], [s + "z0"]), make("Add", [s + "z0", p + "bz"], [s + "z1"]),
                make("Sigmoid", [s + "z1"], [s + "z"]),
                make("MatMul", [s + "x", p + "Wr"], [s + "xr"]), make("MatMul", [h, p + "Rr"], [s + "hr"]),
                make("Add", [s + "xr", s + "hr"], [s + "r0"]), make("Add", [s + "r0", p + "br"], [s + "r1"]),
                make("Sigmoid", [s + "r1"], [s + "r"]),
                make("MatMul", [s + "x", p + "Wh"], [s + "xh"]), make("Add", [s + "xh", p + "wbh"], [s + "xh1"]),
            ]
            if lbr:
                nodes += [make("MatMul", [h, p + "Rh"], [s + "hh0"]), make("Add", [s + "hh0", p + "rbh"], [s + "hh1"]),
                          make("Mul", [s + "r", s + "hh1"], [s + "hh2"])]
            else:
                nodes += [make("Mul", [s + "r", h], [s + "rh"]), make("MatMul", [s + "rh", p + "Rh"], [s + "hh0"]),
                          make("Add", [s + "hh0", p + "rbh"], [s + "hh2"])]
            nodes += [
                make("Add", [s + "xh1", s + "hh2"], [s + "n0"]), make("Tanh", [s + "n0"], [s + "n"]),
                make("Sub", [p + "one", s + "z"], [s + "omz"]), make("Mul", [s + "omz", s + "n"], [s + "a"]),
                make("Mul", [s + "z", h], [s + "b"]), make("Add", [s + "a", s + "b"], [s + "h"]),
                make("Reshape", [s + "h", p + "yshape"], [s + "y"]),
            ]
            h = s + "h"
            ys.append(s + "y")
        if node.output[0]:
            nodes.append(make("Concat", ys, [node.output[0]], axis=0))
        if len(node.output) > 1 and node.output[1]:
            nodes.append(make("Reshape", [h, p + "hhshape"], [node.output[1]]))
    del g.node[:]
    g.node.extend(nodes)
    return model


def session(model_bytes, providers):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = 1
    options.log_severity_level = 3
    return ort.InferenceSession(model_bytes, options, providers=providers)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=50, help="random inputs per distribution (default 50)")
    parser.add_argument("--dll", default=abcurve_dll.DEFAULT_DLL, help="abcurve.dll (default build/bin/abcurve.dll)")
    args = parser.parse_args()
    dll = abcurve_dll.load(args.dll)

    worst = {}  # (model, output, impl, dist) -> [err_eps, max_abs_vs_f64, max_abs_vs_ort, exact, total, argmax_mismatch]
    for name, model_id in abcurve_dll.MODELS:
        path = abcurve_dll.ROOT / "models" / "abcurve" / f"{name}.onnx"
        f32 = onnx.load(path).SerializeToString()
        ref64 = session(unroll_gru(to_float64(onnx.load(path))).SerializeToString(), ["CPUExecutionProvider"])
        impls = {"ort-cpu": session(f32, ["CPUExecutionProvider"])}
        try:
            impls["ort-cuda"] = session(f32, ["CUDAExecutionProvider"])
        except Exception:  # GRU on ORT's CUDA EP needs cuDNN
            print(f"{name}: ORT CUDA EP unavailable")
        halide = {"halide-cpu": abcurve_dll.Session(dll, model_id, abcurve_dll.CPU)}
        try:
            halide["halide-cuda"] = abcurve_dll.Session(dll, model_id, abcurve_dll.CUDA)
        except RuntimeError as error:
            print(f"{name}: Halide CUDA unavailable ({error})")
        out_names = [n for n, _ in halide["halide-cpu"].outputs]
        for dist in DISTS:
            rng = np.random.default_rng(1234 + model_id)
            for _ in range(args.trials):
                feeds = make_inputs(rng, halide["halide-cpu"].inputs, dist)
                truth = ref64.run(None, {k: v.astype(np.float64) for k, v in feeds.items()})
                got = {k: s.run(None, feeds) for k, s in impls.items()}
                got.update({k: s.run(feeds) for k, s in halide.items()})
                for impl, outs in got.items():
                    for o, t, g, base in zip(out_names, truth, outs, got["ort-cpu"]):
                        err = np.abs(g.astype(np.float64) - t)
                        w = worst.setdefault((name, o, impl, dist), [0.0, 0.0, 0.0, 0, 0, 0])
                        w[0] = max(w[0], err.max() / (np.abs(t).max() * EPS))
                        w[1] = max(w[1], err.max())
                        w[2] = max(w[2], float(np.abs(g - base).max()))
                        w[3] += int(np.sum(g.view(np.uint32) == base.view(np.uint32)))
                        w[4] += g.size
                        w[5] += int(o == "logits" and np.argmax(g) != np.argmax(t))
        for s in halide.values():
            s.close()

    print(f"\ntruth: ONNX Runtime {ort.__version__} CPU in float64 (GRUs unrolled); {args.trials} trials per distribution")
    print("err_eps: worst |x - truth| / (max|truth| * float32 eps); exact_vs_ort: bit-identical to ONNX Runtime CPU\n")
    header = f"{'model':13} {'output':13} {'impl':18} {'err_eps':>8} {'abs_vs_f64':>11} {'abs_vs_ort':>11} {'exact_vs_ort':>12}"

    def table(keys_filter, by_dist):
        print(header if not by_dist else header.replace("impl      ", "impl:dist ", 1))
        merged = {}
        for (m, o, impl, dist), w in worst.items():
            if not keys_filter(m):
                continue
            key = (m, o, impl + (":" + dist if by_dist else ""))
            acc = merged.setdefault(key, [0.0, 0.0, 0.0, 0, 0, 0])
            acc[0], acc[1], acc[2] = max(acc[0], w[0]), max(acc[1], w[1]), max(acc[2], w[2])
            acc[3], acc[4], acc[5] = acc[3] + w[3], acc[4] + w[4], acc[5] + w[5]
        for (m, o, impl), (e, a64, a32, ex, tot, am) in merged.items():
            extra = f"  argmax_mismatch={am}" if o == "logits" else ""
            print(f"{m:13} {o:13} {impl:18} {e:8.2f} {a64:11.3e} {a32:11.3e} {100.0 * ex / tot:11.1f}%{extra}")

    table(lambda m: True, False)
    print("\nmotor by input distribution:")
    table(lambda m: m == "motor", True)


if __name__ == "__main__":
    main()
