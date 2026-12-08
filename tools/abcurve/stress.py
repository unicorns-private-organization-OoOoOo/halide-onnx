"""Bit-for-bit check of abcurve.dll's CPU backend against ONNX Runtime's CPU execution provider, both with graph
optimizations off on one thread and fully optimized on default threads. Inputs span scales 0.01..1e4 plus special
values (NaN, +-inf, +-3e38, a subnormal, -0, and the exp/logistic clamp edges). Exits 1 on any differing bit.

usage: python tools/abcurve/stress.py [--trials N] [--dll path/to/abcurve.dll]
needs: numpy, onnxruntime 1.30 (the CPU backend follows its arithmetic), an x86-64 CPU with AVX2 and FMA
"""
import argparse
import sys

import numpy as np
import onnxruntime as ort

import abcurve_dll

SPECIALS = np.array([np.nan, np.inf, -np.inf, 3.0e38, -3.0e38, 1e-40, -0.0, 88.9, -104.5, 18.5, -18.5], np.float32)
SCALES = (0.01, 1.0, 10.0, 100.0, 1e4, "special")


def session(path, level, threads):
    options = ort.SessionOptions()
    options.graph_optimization_level = level
    options.intra_op_num_threads = threads
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=40, help="random inputs per scale (default 40)")
    parser.add_argument("--dll", default=abcurve_dll.DEFAULT_DLL, help="abcurve.dll (default build/bin/abcurve.dll)")
    args = parser.parse_args()
    dll = abcurve_dll.load(args.dll)

    all_identical = True
    for name, model_id in abcurve_dll.MODELS:
        path = abcurve_dll.ROOT / "models" / "abcurve" / f"{name}.onnx"
        references = {"disable_all/1 thread": session(path, ort.GraphOptimizationLevel.ORT_DISABLE_ALL, 1),
                      "enable_all/default": session(path, ort.GraphOptimizationLevel.ORT_ENABLE_ALL, 0)}
        halide = abcurve_dll.Session(dll, model_id, abcurve_dll.CPU)
        rng = np.random.default_rng(99 + model_id)
        for scale in SCALES:
            same = dict.fromkeys(references, 0)
            total = 0
            for _ in range(args.trials):
                feeds = {}
                for input_name, shape in halide.inputs:
                    if input_name == "previous_valid":
                        feeds[input_name] = rng.integers(0, 2, size=shape).astype(np.float32)
                    elif scale == "special":
                        values = rng.standard_normal(shape).astype(np.float32) * 5
                        mask = rng.random(shape) < 0.05
                        values[mask] = rng.choice(SPECIALS, size=int(mask.sum()))
                        feeds[input_name] = values
                    else:
                        feeds[input_name] = (rng.standard_normal(shape) * scale).astype(np.float32)
                got = halide.run(feeds)
                for label, reference in references.items():
                    for ours, theirs in zip(got, reference.run(None, feeds)):
                        same[label] += int(np.sum(ours.view(np.uint32) == theirs.view(np.uint32)))
                total += sum(array.size for array in got)
            for label in references:
                all_identical &= same[label] == total
                print(f"{name:13} {str(scale):8} vs ORT {label:21} bit-identical {100 * same[label] / total:8.3f}%"
                      f"  of {total}")
        halide.close()
    print(f"ONNX Runtime {ort.__version__}: " + ("ALL BIT-IDENTICAL" if all_identical else "MISMATCHES PRESENT"))
    return 0 if all_identical else 1


if __name__ == "__main__":
    sys.exit(main())
