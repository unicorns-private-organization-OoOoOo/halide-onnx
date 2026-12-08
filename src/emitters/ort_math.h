#pragma once

// ONNX Runtime 1.30 CPU arithmetic, replicated op by op so the CPU backend's outputs are bit-identical to ORT's CPU
// execution provider on x86-64 with AVX2 + FMA3. There MLAS dispatches its FMA3 kernels
// (onnxruntime/core/mlas/lib/amd64/*Fma3.asm), and the RNN gate helpers (providers/cpu/rnn/rnn_helpers.cc) are
// scalar SSE2 code that rounds every * and + separately.
//
// fused() is a * b + c under fast-math flags, which LLVM contracts into one FMA (Halide has no FMA intrinsic), so its
// product must stay single-use. Every other float op here is a strict intrinsic that neither Halide's simplifier nor
// LLVM may reassociate, contract or rewrite. Strictness is per op: Halide::strict_float(e) would strictify the whole
// tree, the operands' fused steps included.

#include <Halide.h>

#include <limits>

namespace halide_onnx::compiler::ort {

// MLAS SGEMM walks K in blocks of this many: each block sums its products from zero (one fused multiply-add per k,
// ascending) and is then added onto the output, which starts from the bias (C) when there is one.
constexpr int gemm_k_block = 256;

namespace detail {

inline Halide::Expr strict(Halide::Internal::Call::IntrinsicOp op, const Halide::Type& type, const Halide::Expr& a,
                           const Halide::Expr& b) {
    return Halide::Internal::Call::make(type, op, {a, b}, Halide::Internal::Call::PureIntrinsic);
}

}

inline Halide::Expr add(const Halide::Expr& a, const Halide::Expr& b) {
    return detail::strict(Halide::Internal::Call::strict_add, a.type(), a, b);
}

inline Halide::Expr sub(const Halide::Expr& a, const Halide::Expr& b) {
    return detail::strict(Halide::Internal::Call::strict_sub, a.type(), a, b);
}

inline Halide::Expr mul(const Halide::Expr& a, const Halide::Expr& b) {
    return detail::strict(Halide::Internal::Call::strict_mul, a.type(), a, b);
}

inline Halide::Expr div(const Halide::Expr& a, const Halide::Expr& b) {
    return detail::strict(Halide::Internal::Call::strict_div, a.type(), a, b);
}

inline Halide::Expr less(const Halide::Expr& a, const Halide::Expr& b) {
    return detail::strict(Halide::Internal::Call::strict_lt, Halide::Bool(a.type().lanes()), a, b);
}

inline Halide::Expr fused(const Halide::Expr& a, const Halide::Expr& b, const Halide::Expr& c) {
    return a * b + c;
}

// vmaxps a, b and vminps a, b: the second operand whenever the comparison fails, so NaN in either yields b.
inline Halide::Expr vmax(const Halide::Expr& a, const Halide::Expr& b) {
    return Halide::select(less(b, a), a, b);
}

inline Halide::Expr vmin(const Halide::Expr& a, const Halide::Expr& b) {
    return Halide::select(less(a, b), a, b);
}

// MlasComputeLogisticF32KernelFma3: x clamped to [-18, 18], odd rational p(x)/q(x) + 0.5, floored at 0 (no upper
// clamp).
inline Halide::Expr logistic(const Halide::Expr& x) {
    const Halide::Expr v = vmin(18.0f, vmax(-18.0f, x));
    const Halide::Expr x2 = mul(v, v);
    Halide::Expr p = fused(x2, 4.37031012579801e-11f, 1.15627324459942e-07f);
    for (const float c : {6.08574864600143e-05f, 8.51377133304701e-03f, 2.48287947061529e-01f}) {
        p = fused(x2, p, c);
    }
    Halide::Expr q = fused(x2, 6.10247389755681e-13f, 5.76102136993427e-09f);
    for (const float c : {6.29106785017040e-06f, 1.70198817374094e-03f, 1.16817656904453e-01f, 9.93151921023180e-01f}) {
        q = fused(x2, q, c);
    }
    return vmax(0.0f, add(div(mul(v, p), q), 0.5f));
}

// MlasComputeExpF32KernelFma3: x clamped to [-103.97, 88.78]; m = round(x / ln 2) through the 1.5 * 2^23 rounding
// bias; two-step ln 2 reduction; degree-5 polynomial; 2^m applied as a normal scale (exponent clamped to
// [-126, 127]) times an overflow scale, so results below FLT_MIN come out subnormal.
inline Halide::Expr exp(const Halide::Expr& x) {
    constexpr float rounding_bias = 12582912.0f;
    constexpr int exponent_one = 0x3F800000;  // 127 << 23
    const Halide::Expr v = vmin(88.7762626647950f, vmax(-103.9720840454f, x));
    const Halide::Expr biased = fused(v, 1.44269504088896341f, rounding_bias);
    const Halide::Expr m = sub(biased, rounding_bias);
    Halide::Expr r = fused(m, -6.93145752e-1f, v);
    r = fused(m, -1.42860677e-6f, r);
    Halide::Expr p = fused(Halide::Expr(0x1.694000p-10f), r, 0x1.125edcp-7f);
    for (const float c : {0x1.555b5ap-5f, 0x1.555450p-3f, 0x1.fffff6p-2f, 1.0f}) {
        p = fused(p, r, c);
    }
    // The low mantissa bits of `biased` hold m; shifted into the exponent field they give m << 23.
    const Halide::Expr exponent =
        Halide::reinterpret(Halide::Int(32), Halide::reinterpret(Halide::UInt(32), biased) << 23);
    const Halide::Expr normal = Halide::clamp(exponent, -0x3F000000, exponent_one);
    const Halide::Expr normal_scale = Halide::reinterpret(Halide::Float(32), normal + exponent_one);
    const Halide::Expr overflow_scale = Halide::reinterpret(Halide::Float(32), exponent - normal + exponent_one);
    return mul(fused(p, mul(r, overflow_scale), overflow_scale), normal_scale);
}

// rnn_helpers.cc's rational tanh of an already clipped x (the GRU reset gate uses it as 0.5 (1 + tanh(x / 2))).
inline Halide::Expr rnn_tanh(const Halide::Expr& x) {
    const Halide::Expr x2 = mul(x, x);
    Halide::Expr p = add(mul(x2, -2.76076847742355e-16f), 2.00018790482477e-13f);
    for (const float c : {-8.60467152213735e-11f, 5.12229709037114e-08f, 1.48572235717979e-05f,
                          6.37261928875436e-04f, 4.89352455891786e-03f}) {
        p = add(mul(x2, p), c);
    }
    Halide::Expr q = add(mul(x2, 1.19825839466702e-06f), 1.18534705686654e-04f);
    for (const float c : {2.26843463243900e-03f, 4.89352518554385e-03f}) {
        q = add(mul(x2, q), c);
    }
    return div(mul(x, p), q);
}

// clip_for_sigmoid_in_place (bound 20) / clip_for_tanh_in_place (bound 10): NaN passes through.
inline Halide::Expr rnn_clip(const Halide::Expr& x, float bound) {
    return Halide::select(less(x, -bound), Halide::Expr(-bound),
                          Halide::select(less(bound, x), Halide::Expr(bound), x));
}

// clip_add_bias at the default clip (FLT_MAX): std::min(clip, x + bias) then std::max(-clip, .), so NaN becomes
// FLT_MAX.
inline Halide::Expr rnn_add_bias(const Halide::Expr& x, const Halide::Expr& bias) {
    constexpr float bound = std::numeric_limits<float>::max();
    const Halide::Expr sum = add(x, bias);
    const Halide::Expr upper = Halide::select(less(sum, bound), sum, Halide::Expr(bound));
    return Halide::select(less(-bound, upper), upper, Halide::Expr(-bound));
}

// clip_ignore_bias at the default clip (GRU without B): NaN passes through.
inline Halide::Expr rnn_clip_no_bias(const Halide::Expr& x) {
    constexpr float bound = std::numeric_limits<float>::max();
    return Halide::select(less(bound, x), Halide::Expr(bound), Halide::select(less(x, -bound), Halide::Expr(-bound), x));
}

}
