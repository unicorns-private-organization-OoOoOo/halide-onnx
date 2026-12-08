# abcurve models: inputs and outputs

`abcurve.dll` holds four models: hazard, brake, choice_split and motor, each for the CPU and CUDA backends. The
tables below follow the ONNX graphs in `models/abcurve/` that the DLL was compiled from.

Conventions for every model:

- Every tensor is FP32, contiguous and row-major (last axis fastest), with a static shape and batch size 1.
- `abcurve_run` / `Session::run` take the inputs and outputs in the order listed here. Each buffer holds exactly the
  tensor's element count, and outputs must not overlap inputs.
- `abcurve_input_info` / `abcurve_output_info` (`Session::input(i)` / `output(i)` in C++) return the same names,
  shapes and element counts at run time. Checking them at startup turns a model update into an error instead of a
  buffer overrun; `examples/abcurve/abcurve_models.h` does this.
- The models take prepared features. Building those features (normalisation, geometry, history windows) happens in
  the upstream reference runtime (`reference/runtime.py` in `manifest.json`) and is not part of this package.
- SiLU(x) = x · sigmoid(x). "Linear(a→b)" is a dense layer with bias: `y = W x + b`, W of shape [b, a].
- No output has a softmax or sigmoid applied unless its row says so.

## Summary

| Model | Inputs (in order) | Outputs (in order) |
|---|---|---|
| hazard | `context` [1, 32] | `hazard` [1, 2] |
| brake | `context` [1, 32] | `duration` [1, 16], `coefficients` [1, 16, 5, 2], `frequency` [1, 16] |
| choice_split | `encoded` [1, 96], `unary_geometry` [1, 16, 16], `pairs` [1, 16, 20], `previous_valid` [1, 1] | `logits` [1, 16] |
| motor | `coarse` [1, 70, 9], `fine` [1, 54], `dynamics` [1, 8] | `encoded` [1, 96], `coefficients` [1, 16, 21, 2] |

Axis 1 of every 16-wide tensor (brake's outputs, choice_split's `unary_geometry`, `pairs` and `logits`, motor's
`coefficients`) is a per-candidate axis of 16 entries. In the graphs, each candidate's values depend only on that
candidate's own inputs, apart from inputs shared by all candidates (`encoded`, `context`, `previous_valid`).

motor's `encoded` output is choice_split's `encoded` input. `AbcurveModels::plan` in `examples/abcurve` runs motor and
then choice_split on that buffer in place. hazard and brake are independent of both.

## hazard

| # | Input | Shape | Floats | Meaning |
|---|---|---|---|---|
| 0 | `context` | [1, 32] | 32 | context feature vector |

| # | Output | Shape | Floats | Meaning |
|---|---|---|---|---|
| 0 | `hazard` | [1, 2] | 2 | raw outputs of the last linear layer, unbounded (no sigmoid or softmax) |

Graph: `context → Linear(32→64) → SiLU → Linear(64→32) → SiLU → Linear(32→2) → hazard`.

## brake

| # | Input | Shape | Floats | Meaning |
|---|---|---|---|---|
| 0 | `context` | [1, 32] | 32 | context feature vector |

| # | Output | Shape | Floats | Meaning |
|---|---|---|---|---|
| 0 | `duration` | [1, 16] | 16 | per candidate, `exp(clip(r, ln 4, ln 192))`: always within [4, 192] |
| 1 | `coefficients` | [1, 16, 5, 2] | 160 | per candidate, 5 × 2 values: `64 · r`, unbounded |
| 2 | `frequency` | [1, 16] | 16 | per candidate, raw linear output, unbounded (no softmax) |

Graph: an encoder `context → Linear(32→96) → SiLU → Linear(96→96) → SiLU` feeds two heads.

- The brake head, `Linear(96→176)`, is viewed as [16, 11]: one row `r[c][0..10]` per candidate c.
  `duration[c] = exp(clip(r[c][0], ln 4, ln 192))`.
  `coefficients[c][i][d] = 64 · r[c][1 + 2i + d]` (i in 0..4, d in 0..1).
- The frequency head is `Linear(96→16)`, used as is.

Flat index of `coefficients[c][i][d]`: `(c · 5 + i) · 2 + d`.

## choice_split

| # | Input | Shape | Floats | Meaning |
|---|---|---|---|---|
| 0 | `encoded` | [1, 96] | 96 | motor's `encoded` output |
| 1 | `unary_geometry` | [1, 16, 16] | 256 | 16 features per candidate; flat index `c · 16 + f` |
| 2 | `pairs` | [1, 16, 20] | 320 | 20 pair features per candidate; flat index `c · 20 + f` |
| 3 | `previous_valid` | [1, 1] | 1 | weight of the pair term: 0 drops it, 1 includes it (the graph multiplies by it) |

| # | Output | Shape | Floats | Meaning |
|---|---|---|---|---|
| 0 | `logits` | [1, 16] | 16 | one unnormalised score per candidate (no softmax; argmax or softmax is the caller's) |

Graph, for each candidate c:

```
unary[c]  = Linear(64→1)( SiLU( Linear(96→64)(encoded) + unary_geometry[c] · U ) )      U: [16, 64], no bias
context   = SiLU( Linear(96→16)(encoded) )
pair[c]   = Linear(32→1)( SiLU( Linear(16→32)(context) + pairs[c] · P ) )               P: [20, 32], no bias
logits[c] = unary[c] + previous_valid · pair[c]
```

## motor

| # | Input | Shape | Floats | Meaning |
|---|---|---|---|---|
| 0 | `coarse` | [1, 70, 9] | 630 | a sequence of 70 steps × 9 features; flat index `t · 9 + f`; the GRU reads step 0 first and step 69 last |
| 1 | `fine` | [1, 54] | 54 | feature vector joined to the sequence summary |
| 2 | `dynamics` | [1, 8] | 8 | feature vector joined to the sequence summary |

| # | Output | Shape | Floats | Meaning |
|---|---|---|---|---|
| 0 | `encoded` | [1, 96] | 96 | trunk features after SiLU; choice_split's first input |
| 1 | `coefficients` | [1, 16, 21, 2] | 672 | per candidate, 21 × 2 raw linear outputs; flat index `(c · 21 + i) · 2 + d` |

Graph:

```
x[t]         = SiLU( Linear(9→96)(coarse[t]) )                    t = 0 .. 69
h            = GRU(hidden 96, linear_before_reset = 1, initial state 0) over x[0..69]; final state only
encoded      = SiLU( Linear(158→96)( concat(h, fine, dynamics) ) )
coefficients = reshape( Linear(96→672)(encoded), [1, 16, 21, 2] )
```

The manifest's `motor_config` names a ProDMP decoder (`decoder: prodmp`, `forecast: 128`, `commit: 32`, `history: 640`,
`position_scale`, `velocity_scale`), so `coefficients` are presumably that decoder's per-candidate weights over 2 axes.
The decoder itself is not in the graph or this package.

## Numerics

- CPU backend: on an x86-64 CPU with AVX2 and FMA, every output is bit-identical to ONNX Runtime 1.30's CPU execution
  provider. This includes NaN, ±infinity, ±3e38 and subnormal inputs. `tools/abcurve/stress.py` in the source tree
  checks this.
- CUDA backend: not bit-identical. On motor, outputs differ from ONNX Runtime by up to about 2e-5 absolute
  (`tools/abcurve/compare.py`), about as far from a float64 reference as the CPU outputs are.

## Provenance

The DLL is built from these files; their hashes match `models/abcurve/manifest.json`:

| File | sha256 |
|---|---|
| hazard.onnx | `ebd385e53ca15bb5ec5609018bdd93f2213875a41b3c78912986b00dfda12e53` |
| brake.onnx | `ec511415341b72284498ae0333cb12da6bf26e1f9c06562bc468766bfa636c24` |
| choice_split.onnx | `7a8d36ab01e719423854051a6b1a4f35536e5688e2eaf3e9e154f32e5e174bf1` |
| motor.onnx | `116126ef8a6dc7aae027de596158d51e44a06fa30dcfd7058dfcde463106542c` |

The manifest also lists `choice.onnx`, `events.onnx` and `weights.npz`. Those are not in this tree and not in the DLL.
