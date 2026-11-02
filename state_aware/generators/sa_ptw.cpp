#include <Halide.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <string>
#include <vector>

#include "smooth_chroma.h"

using namespace Halide;

namespace {
using Mat3 = std::array<std::array<double, 3>, 3>;
using Vec3 = std::array<double, 3>;
using Exprs3 = std::array<Expr, 3>;

constexpr Mat3 kM2020Xyz{{{0.636958, 0.144617, 0.168881}, {0.262700, 0.677998, 0.059302}, {0.0, 0.028073, 1.060985}}};
constexpr Mat3 kM16{{{0.401288, 0.650173, -0.051461}, {-0.250268, 1.204414, 0.045854}, {-0.002079, 0.048952, 0.953127}}};
constexpr Mat3 kOk1{{{0.8189330101, 0.3618667424, -0.1288597137},
                     {0.0329845436, 0.9293118715, 0.0361456387},
                     {0.0482003018, 0.2643662691, 0.6338517070}}};
constexpr Mat3 kOk2{{{0.2104542553, 0.7936177850, -0.0040720468},
                     {1.9779984951, -2.4285922050, 0.4505937099},
                     {0.0259040371, 0.7827717662, -0.8086757660}}};
constexpr Mat3 kJzLms{{{0.41478972, 0.579999, 0.014648}, {-0.20151, 1.120649, 0.0531008}, {-0.0166008, 0.2648, 0.6684799}}};
constexpr Mat3 kIz{{{0.0, 1.0, 0.0}, {3.524, -4.066708, 0.542708}, {0.199076, 1.096799, -1.295875}}};
constexpr Vec3 kLuma{0.2627002120112671, 0.6779980715188708, 0.059301716469862};
constexpr double kPqM1 = 0.1593017578125;
constexpr double kPqM2 = 134.03437499999998;
constexpr double kPqC1 = 0.8359375;
constexpr double kPqC2 = 18.8515625;
constexpr double kPqC3 = 18.6875;
constexpr double kWhiteNits = 203.0;
constexpr double kPeakNits = 1000.0;
constexpr double kTheta0Degrees = 89.038;
constexpr double kPi = 3.14159265358979323846;
constexpr int kLaneCount = 128;
constexpr int kBandRows = 30;
constexpr int kTermsPerLane = 256;
constexpr int kCoarseBins = 1024;
constexpr int kFineBins = 1024;
constexpr int kWhiteSlots = 16;
constexpr int kPremapChannels = 5;
constexpr float kHistLoLog2 = -16.0f;
constexpr float kHistHiLog2 = 8.0f;

Mat3 inverse(const Mat3 &m) {
    const double det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
                       m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
                       m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    Mat3 r{};
    r[0][0] = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) / det;
    r[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / det;
    r[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / det;
    r[1][0] = (m[1][2] * m[2][0] - m[1][0] * m[2][2]) / det;
    r[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / det;
    r[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) / det;
    r[2][0] = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) / det;
    r[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / det;
    r[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / det;
    return r;
}

Vec3 mul3(const Mat3 &m, const Vec3 &v) {
    return {m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2], m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2]};
}

Exprs3 mul3(const Mat3 &m, const Exprs3 &v) {
    Exprs3 r;
    for (int i = 0; i < 3; ++i)
        r[i] = static_cast<float>(m[i][0]) * v[0] + static_cast<float>(m[i][1]) * v[1] +
               static_cast<float>(m[i][2]) * v[2];
    return r;
}

Exprs3 mul3(const std::array<Exprs3, 3> &m, const Exprs3 &v) {
    Exprs3 r;
    for (int i = 0; i < 3; ++i) r[i] = m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2];
    return r;
}

double signedPow(double a, double p) { return std::copysign(std::pow(std::abs(a), p), a); }

Expr signedPow(const Expr &a, double p) {
    return select(a < 0.0f, -1.0f, 1.0f) * pow(abs(a), static_cast<float>(p));
}

template <typename T>
std::array<T, 2> opponent(const std::array<T, 3> &xyz) {
    const std::array<T, 3> pre{xyz[0] * 1.15 - xyz[2] * 0.15, xyz[1] * 0.66 + xyz[0] * 0.34, xyz[2]};
    std::array<T, 3> lp;
    for (int i = 0; i < 3; ++i) {
        const T lms = pre[0] * kJzLms[i][0] + pre[1] * kJzLms[i][1] + pre[2] * kJzLms[i][2];
        const T yp = signedPow(lms / 10000.0, kPqM1);
        lp[i] = signedPow((yp * kPqC2 + kPqC1) / (yp * kPqC3 + 1.0), kPqM2);
    }
    return {lp[0] * kIz[1][0] + lp[1] * kIz[1][1] + lp[2] * kIz[1][2],
            lp[0] * kIz[2][0] + lp[1] * kIz[2][1] + lp[2] * kIz[2][2]};
}

Exprs3 jzLms(const Exprs3 &xyz) {
    const Exprs3 pre{1.15f * xyz[0] - 0.15f * xyz[2], 0.66f * xyz[1] + 0.34f * xyz[0], xyz[2]};
    Exprs3 lms;
    for (int i = 0; i < 3; ++i)
        lms[i] = static_cast<float>(kJzLms[i][0]) * pre[0] + static_cast<float>(kJzLms[i][1]) * pre[1] +
                 static_cast<float>(kJzLms[i][2]) * pre[2];
    return lms;
}

Expr hwLog2(const Expr &x) {
    return Internal::Call::make(Float(32), "__nv_fast_log2f", {x}, Internal::Call::PureExtern);
}

Expr hwExp2(const Expr &x) {
    return Internal::Call::make(Float(32), "__nv_exp2f", {x}, Internal::Call::PureExtern);
}

Expr hwRcp(const Expr &x) {
    return Internal::Call::make(Float(32), "__nv_fast_fdividef", {Expr(1.0f), x}, Internal::Call::PureExtern);
}

Expr hwLog(const Expr &x) { return hwLog2(x) * static_cast<float>(std::log(2.0)); }

Expr hwExp(const Expr &u) { return hwExp2(u * static_cast<float>(1.0 / std::log(2.0))); }

Expr pqBase(const Expr &yp) {
    return (static_cast<float>(kPqC1) + static_cast<float>(kPqC2) * yp) * hwRcp(static_cast<float>(kPqC3) * yp + 1.0f);
}

Expr expm1Small(const Expr &u) {
    double factorial = 40320.0;
    Expr p = static_cast<float>(1.0 / factorial);
    for (int k = 7; k >= 2; --k) {
        factorial /= k + 1;
        p = static_cast<float>(1.0 / factorial) + u * p;
    }
    return u + u * u * p;
}

Expr log1pSmall(const Expr &r) {
    const Expr s = r * hwRcp(2.0f + r);
    const Expr s2 = s * s;
    Expr p = 1.0f / 13.0f;
    for (int k = 11; k >= 1; k -= 2) p = 1.0f / static_cast<float>(k) + s2 * p;
    return 2.0f * s * p;
}

struct OpponentWhite {
    Exprs3 lms;
    Exprs3 yp;
    Exprs3 lp;
    Exprs3 invLms;
    Exprs3 invBase;
};

OpponentWhite opponentWhite(const Exprs3 &xyz) {
    OpponentWhite w;
    w.lms = jzLms(xyz);
    for (int i = 0; i < 3; ++i) {
        w.yp[i] = signedPow(w.lms[i] * 1e-4f, kPqM1);
        w.lp[i] = signedPow(pqBase(w.yp[i]), kPqM2);
        w.invLms[i] = 1.0f / select(w.lms[i] > 0.0f, w.lms[i], 1.0f);
        w.invBase[i] = 1.0f / (static_cast<float>(kPqC1) + static_cast<float>(kPqC2) * w.yp[i]);
    }
    return w;
}

std::array<Expr, 2> opponentDelta(const Exprs3 &xyz, const OpponentWhite &w) {
    constexpr float spread = static_cast<float>(kPqC2 - kPqC1 * kPqC3);
    const Exprs3 lms = jzLms(xyz);
    Exprs3 d;
    for (int i = 0; i < 3; ++i) {
        const Expr a = lms[i] * 1e-4f;
        const Expr valid = lms[i] > 0.0f && w.lms[i] > 0.0f;
        const Expr ratio = select(valid, lms[i] * w.invLms[i], 1.0f);
        const Expr near = valid && abs(ratio - 1.0f) < 0.5f;
        const Expr u1 = static_cast<float>(kPqM1) *
                        select(near, log1pSmall(ratio - 1.0f), hwLog(select(valid, ratio, abs(a))));
        const Expr e1 = hwExp(u1);
        const Expr dy = w.yp[i] * select(abs(u1) < 0.5f, expm1Small(u1), e1 - 1.0f);
        const Expr baseDirect = pqBase(select(a < 0.0f, -e1, e1));
        const Expr r =
            spread * dy * w.invBase[i] * hwRcp(static_cast<float>(kPqC3) * (w.yp[i] + dy) + 1.0f);
        const Expr l2 = hwLog(select(valid, 1.0f + r, abs(baseDirect)));
        const Expr u2 = static_cast<float>(kPqM2) * select(valid && abs(r) < 0.5f, log1pSmall(r), l2);
        const Expr e2 = hwExp(u2);
        d[i] = select(valid, w.lp[i] * select(abs(u2) < 0.5f, expm1Small(u2), e2 - 1.0f),
                      select(baseDirect < 0.0f, -e2, e2) - w.lp[i]);
    }
    return {static_cast<float>(kIz[1][0]) * d[0] + static_cast<float>(kIz[1][1]) * d[1] +
                static_cast<float>(kIz[1][2]) * d[2],
            static_cast<float>(kIz[2][0]) * d[0] + static_cast<float>(kIz[2][1]) * d[1] +
                static_cast<float>(kIz[2][2]) * d[2]};
}

double hueFactor(double v0, double v1) {
    const double n = std::hypot(v0, v1);
    const double theta = kTheta0Degrees * kPi / 180.0;
    const double c = n > 0.0 ? (std::cos(theta) * v0 - std::sin(theta) * v1) / n : 0.0;
    return std::pow(1.015 + c, 0.068);
}

Vec3 d65Xyz() { return {0.3127 / 0.3290, 1.0, (1.0 - 0.3127 - 0.3290) / 0.3290}; }

struct PtwConstants {
    Mat3 x2020;
    Mat3 m16i;
    Vec3 lms65;
    Vec3 d65;
    double dMax;
    double aJ;
    double eJ;
    double u65;
    double v65;
    double cosTheta0;
    double sinTheta0;
};

PtwConstants ptwConstants() {
    PtwConstants k{};
    k.x2020 = inverse(kM2020Xyz);
    k.m16i = inverse(kM16);
    k.d65 = d65Xyz();
    k.lms65 = mul3(kM16, k.d65);
    const double la = 0.2 * kWhiteNits;
    k.dMax = std::clamp(0.9 * (1.0 - (1.0 / 3.6) * std::exp((-la - 42.0) / 92.0)), 0.0, 1.0);
    const double fy = (90.0 + 16.0) / 116.0;
    const double fx = fy + 2.3 / 500.0;
    const double fz = fy;
    const double d = 6.0 / 29.0;
    const auto f = [d](double t) { return t > d ? t * t * t : 3.0 * d * d * (t - 4.0 / 29.0); };
    const Vec3 j{f(fx) * k.d65[0], f(fy) * k.d65[1], f(fz) * k.d65[2]};
    const double y = 0.9 * kWhiteNits;
    const std::array<double, 3> jAbs{j[0] * y / j[1], y, j[2] * y / j[1]};
    const std::array<double, 3> wAbs{y * k.d65[0], y * k.d65[1], y * k.d65[2]};
    const auto pj = opponent<double>(jAbs);
    const auto pw = opponent<double>(wAbs);
    const double v0 = pj[0] - pw[0];
    const double v1 = pj[1] - pw[1];
    k.aJ = std::hypot(v0, v1);
    k.eJ = hueFactor(v0, v1);
    const double s = k.d65[0] + 15.0 * k.d65[1] + 3.0 * k.d65[2] + 1e-12;
    k.u65 = 4.0 * k.d65[0] / s;
    k.v65 = 9.0 * k.d65[1] / s;
    const double theta = kTheta0Degrees * kPi / 180.0;
    k.cosTheta0 = std::cos(theta);
    k.sinTheta0 = std::sin(theta);
    return k;
}

Expr smooth(float e0, float e1, const Expr &v) {
    const Expr t = clamp((v - e0) * (1.0f / (e1 - e0)), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

Expr smooth(const Expr &e0, const Expr &e1, const Expr &v) {
    const Expr t = clamp((v - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

Expr skyPastelWeight(const Exprs3 &z, const Expr &y) {
    const double w0 = kLuma[0], w1 = kLuma[1], w2 = kLuma[2];
    const double d = std::sqrt(w0 * w1 * (w0 + w1));
    const double q = std::sqrt(w0 * w1 * w2) / d;
    const Expr p1 = static_cast<float>(w0 * w1 / d) * z[0] + static_cast<float>(-w1 * w0 / d) * z[1];
    const Expr p2 = static_cast<float>(w0 * q) * z[0] + static_cast<float>(w1 * q) * z[1] +
                    static_cast<float>(-(w0 + w1) * q) * z[2];
    const Expr cosSkin =
        (0.9199004885904384f * p1 + 0.3921518724819161f * p2) / max(sqrt(p1 * p1 + p2 * p2), 1e-8f);
    const Expr s0 = sqrt(z[0] * z[0] + z[1] * z[1] + z[2] * z[2]);
    return smooth(0.01f, 0.05f, s0) * (1.0f - smooth(0.12f, 0.30f, s0)) * smooth(0.35f, 0.60f, y) *
           (1.0f - smooth(0.75f, 0.92f, cosSkin));
}

std::array<Expr, 2> uv(const Exprs3 &xyz) {
    const Expr s = xyz[0] + 15.0f * xyz[1] + 3.0f * xyz[2] + 1e-12f;
    return {4.0f * xyz[0] / s, 9.0f * xyz[1] / s};
}

Expr frameAmplitude(const Expr &limit, const Expr &meanY, const Expr &meanY5, const Expr &ampMax) {
    constexpr float w = static_cast<float>(kWhiteNits);
    const Expr candidate = (limit - w * meanY) / select(meanY5 > 0.0f, meanY5, 1.0f);
    return select(meanY5 > 0.0f, min(ampMax - w, max(0.0f, candidate)), ampMax - w);
}

class SaSceneWhite : public Generator<SaSceneWhite> {
public:
    Input<Buffer<float, 3>> input{"input"};
    Input<Buffer<float, 1>> cut{"cut"};
    Input<Buffer<float, 1>> held{"held"};
    GeneratorParam<bool> device_ema{"device_ema", true};
    Output<Buffer<float, 1>> white{"white"};
    Output<Buffer<float, 1>> state{"state"};

    void generate() {
        const PtwConstants k = ptwConstants();
        const Expr width = input.dim(0).extent();
        const Expr height = input.dim(1).extent();
        const Expr x0 = input.dim(0).min();
        const Expr y0 = input.dim(1).min();
        const Expr pixelCount = width * height;

        const float binsPerLog2 = static_cast<float>(kCoarseBins) / (kHistHiLog2 - kHistLoLog2);
        const auto coarseIndex = [&](const Expr &y) {
            const Expr l2 = log(max(y, std::exp2(kHistLoLog2))) * static_cast<float>(1.0 / std::log(2.0));
            return clamp(Halide::cast<int>(floor((l2 - kHistLoLog2) * binsPerLog2)), 0, kCoarseBins - 1);
        };
        const auto binEdge = [&](const Expr &b) {
            return pow(2.0f, kHistLoLog2 + Halide::cast<float>(b) / binsPerLog2);
        };
        // Contention-free sharded histograms, bit-identical to the atomic version.
        // Shard layout (unchanged): s_ = ty * tilesX + tx, tx = x/1024, ty = y/8,
        // tilesX = (width+1023)/1024. Each shard s_ is owned by exactly one GPU thread,
        // which walks its 1024x8=8192 pixel slots serially; the pixel's contribution
        // goes to that shard's private row, so no atomics or cross-thread races exist.
        // Out-of-image slots read clamped coords but contribute 0; every in-image pixel
        // is counted exactly once, so the integer sums match the old scatter exactly.
        coarsePixels_ = RDom(0, width, 0, height, "scene_white_hist_pixels");
        tilePos_ = RDom(0, 1024 * 8, "scene_white_coarse_tile_pos");
        const Expr coarseTilesX = (width + 1023) / 1024;
        const Expr coarseShardCount = ((width + 1023) / 1024) * ((height + 7) / 8);
        {
            const Expr tx = (s_ % coarseTilesX) * 1024 + tilePos_.x % 1024;
            const Expr ty = (s_ / coarseTilesX) * 8 + tilePos_.x / 1024;
            const Expr inImg = tx < width && ty < height;
            const Expr y = sceneY(x0 + clamp(tx, 0, width - 1), y0 + clamp(ty, 0, height - 1));
            coarseShard_(b_, s_) = 0;
            coarseShard_(coarseIndex(y), s_) += select(inImg, 1, 0);
        }
        coarse_(b_) = 0;
        RDom coarseMerge(0, coarseShardCount, "scene_white_coarse_shard_merge");
        coarse_(b_) += coarseShard_(b_, coarseMerge.x);
        coarseCum_(b_) = coarse_(b_);
        RDom coarseScan(1, kCoarseBins - 1, "scene_white_coarse_scan");
        coarseCum_(coarseScan.x) = coarseCum_(coarseScan.x - 1) + coarse_(coarseScan.x);

        const Expr rankScaled = 95 * (pixelCount - 1);
        const Expr rank = rankScaled / 100 + select(rankScaled % 100 != 0, 1, 0);
        const Expr histRank = (95 * pixelCount + 99) / 100 - 1;
        RDom coarseFind(0, kCoarseBins, "scene_white_coarse_find");
        coarseBin_() = Tuple(sum(select(coarseCum_(coarseFind.x) <= rank, 1, 0), "scene_white_coarse_bin"),
                             sum(select(coarseCum_(coarseFind.x) <= histRank, 1, 0), "scene_white_hist_bin"));
        const Expr bin = clamp(coarseBin_()[0], 0, kCoarseBins - 1);
        const Expr below = select(bin > 0, coarseCum_(max(bin - 1, 0)), 0);
        const Expr binLo = select(bin == 0, 0.0f, binEdge(bin));
        const Expr binWidth = binEdge(bin + 1) - binLo;
        const Expr thresholdHist = binEdge(clamp(coarseBin_()[1], 0, kCoarseBins - 1));

        // Same contention-free tiling for the fine pass: tile slot's y is computed
        // once, then gated on in-image + winning coarse bin; the fine index derives
        // from the same y. Integer sums match the old scatter exactly.
        fineTilePos_ = RDom(0, 1024 * 8, "scene_white_fine_tile_pos");
        const Expr fineTilesX = (width + 1023) / 1024;
        const Expr fineShardCount = ((width + 1023) / 1024) * ((height + 7) / 8);
        {
            const Expr tx = (s_ % fineTilesX) * 1024 + fineTilePos_.x % 1024;
            const Expr ty = (s_ / fineTilesX) * 8 + fineTilePos_.x / 1024;
            const Expr inImg = tx < width && ty < height;
            const Expr fy = sceneY(x0 + clamp(tx, 0, width - 1), y0 + clamp(ty, 0, height - 1));
            const Expr fi =
                clamp(Halide::cast<int>((fy - binLo) / binWidth * static_cast<float>(kFineBins)), 0, kFineBins - 1);
            fineShard_(b_, s_) = 0;
            fineShard_(fi, s_) += select(inImg && coarseIndex(fy) == bin, 1, 0);
        }
        fine_(b_) = 0;
        RDom fineShardMerge(0, fineShardCount, "scene_white_fine_shard_merge");
        fine_(b_) += fineShard_(b_, fineShardMerge.x);
        fineCum_(b_) = fine_(b_);
        RDom fineScan(1, kFineBins - 1, "scene_white_fine_scan");
        fineCum_(fineScan.x) = fineCum_(fineScan.x - 1) + fine_(fineScan.x);
        RDom fineFind(0, kFineBins, "scene_white_fine_bin");
        fineBin_() = sum(select(fineCum_(fineFind.x) <= rank - below, 1, 0), "scene_white_fine_bin");
        const Expr fbin = clamp(fineBin_(), 0, kFineBins - 1);
        const Expr threshold = binLo + binWidth * (Halide::cast<float>(fbin) / static_cast<float>(kFineBins));
        const Expr thresholdBinCount = Halide::cast<float>(fine_(fbin));
        candidateY_ = threshold;

        const auto candidate = [&](const Pixel &p) {
            return p.y >= threshold && p.chroma < 0.08f && p.y > 0.05f;
        };
        const auto distance = [](const Pixel &p, const Expr &ma, const Expr &mb) {
            const Expr da = p.la - ma;
            const Expr db = p.lb - mb;
            return sqrt(da * da + db * db);
        };

        pass0_ = frameSum("scene_white_pass0", 6, [&](const Expr &x, const Expr &y) {
            const Pixel p = pixel(x, y);
            const Expr m = candidate(p);
            const Expr lum = p.luminance;
            const Expr lum2 = lum * lum;
            return std::vector<Expr>{select(m, 1.0f, 0.0f), select(m, p.weight, 0.0f), select(m, p.weight * p.la, 0.0f),
                                     select(m, p.weight * p.lb, 0.0f), lum, lum2 * lum2 * lum};
        }, Func(), &candidateLanes_);
        const Expr count0 = pass0_()[0];
        const Expr weight0 = max(pass0_()[1], 1e-30f);
        const Expr mu0a = pass0_()[2] / weight0;
        const Expr mu0b = pass0_()[3] / weight0;

        pass1_ = frameSum("scene_white_pass1", 2, [&](const Expr &x, const Expr &y) {
            const Pixel p = pixel(x, y);
            const Expr m = candidate(p);
            return std::vector<Expr>{select(m, 1.0f, 0.0f), select(m, p.weight * distance(p, mu0a, mu0b), 0.0f)};
        }, candidateLanes_, nullptr);
        const Expr trim0 = max(2.5f * (pass1_()[1] / weight0), 1e-3f);

        pass2_ = frameSum("scene_white_pass2", 4, [&](const Expr &x, const Expr &y) {
            const Pixel p = pixel(x, y);
            const Expr keep = candidate(p) && distance(p, mu0a, mu0b) <= trim0;
            return std::vector<Expr>{select(keep, 1.0f, 0.0f), select(keep, p.weight, 0.0f),
                                     select(keep, p.weight * p.la, 0.0f), select(keep, p.weight * p.lb, 0.0f)};
        }, candidateLanes_, nullptr);
        const Expr weight1 = max(pass2_()[1], 1e-30f);
        const Expr mu1a = pass2_()[2] / weight1;
        const Expr mu1b = pass2_()[3] / weight1;

        pass3_ = frameSum("scene_white_pass3", 2, [&](const Expr &x, const Expr &y) {
            const Pixel p = pixel(x, y);
            const Expr keep = candidate(p) && distance(p, mu0a, mu0b) <= trim0;
            return std::vector<Expr>{select(keep, 1.0f, 0.0f), select(keep, p.weight * distance(p, mu1a, mu1b), 0.0f)};
        }, candidateLanes_, nullptr);
        const Expr trim1 = max(2.5f * (pass3_()[1] / weight1), 1e-3f);

        pass4_ = frameSum("scene_white_pass4", 6, [&](const Expr &x, const Expr &y) {
            const Pixel p = pixel(x, y);
            const Expr keep = candidate(p) && distance(p, mu1a, mu1b) <= trim1;
            return std::vector<Expr>{select(keep, 1.0f, 0.0f), select(keep, p.weight, 0.0f),
                                     select(keep, p.weight * p.la, 0.0f), select(keep, p.weight * p.lb, 0.0f),
                                     select(keep, p.weight * p.y, 0.0f),
                                     select(keep, p.weight * (p.la * p.la + p.lb * p.lb), 0.0f)};
        }, candidateLanes_, nullptr);
        const Expr keepCount = pass4_()[0];
        const Expr weight2 = max(pass4_()[1], 1e-30f);
        const Expr mu2a = pass4_()[2] / weight2;
        const Expr mu2b = pass4_()[3] / weight2;
        const Expr yBar = pass4_()[4] / weight2;
        const Expr spread = sqrt(max(pass4_()[5] / weight2 - (mu2a * mu2a + mu2b * mu2b), 0.0f));
        const Expr fraction = keepCount / max(count0, 1.0f);
        const Expr confidence = smooth(0.25f, 0.7f, yBar) * (1.0f - smooth(0.02f, 0.08f, spread)) *
                                smooth(0.3f, 0.7f, fraction) * smooth(50.0f, 500.0f, keepCount);
        const Exprs3 lms{exp(mu2a), Expr(1.0f), exp(mu2b)};
        const Expr lmsY = static_cast<float>(k.m16i[1][0]) * lms[0] + static_cast<float>(k.m16i[1][1]) * lms[1] +
                          static_cast<float>(k.m16i[1][2]) * lms[2];
        const Expr fallback = count0 < 50.0f;
        const Expr total = max(Halide::cast<float>(pixelCount), 1.0f);

        const Expr rawR = lms[0] / lmsY, rawG = lms[1] / lmsY, rawB = lms[2] / lmsY;
        const Expr rawC = confidence, rawY = yBar;
        const Expr wasValid = held(6) > 0.5f;
        const Expr hLogR = held(0), hLogG = held(1), hLogB = held(2);
        const Expr hConf = held(3), hLogY = held(4);
        const Expr hCount = held(5);
        const Expr cutFlag = max(cut(0), cut(1));
        const Expr cutHere = select(cutFlag > 0.45f, 1.0f, select(hCount < 0.5f, 1.0f, 0.0f));
        const Expr frameIdx = hCount + 1.0f;
        const Expr notReady = select(wasValid < 0.5f, 1.0f, select(cutHere > 0.5f, 1.0f, 0.0f));
        const Expr doHold = select(notReady > 0.5f, 0.0f, select(rawY > 0.0f, 1.0f, 0.0f));
        const Expr reset = notReady;
        const Expr ySafe = select(rawY > 0.0f, max(rawY, 1e-3f), 1.0f);
        const Expr logRawR = log(max(rawR, 1e-30f)), logRawG = log(max(rawG, 1e-30f)), logRawB = log(max(rawB, 1e-30f));
        const Expr cEff = max(rawC, 0.05f);
        const Expr hEff = max(hConf, 0.05f);
        const Expr aEma = 0.15f * cEff / max(cEff, max(hEff, 0.05f));
        const Expr dR = aEma * (logRawR - hLogR), dG = aEma * (logRawG - hLogG), dB = aEma * (logRawB - hLogB);
        const Expr m16r = 0.3875265432361372f, m16g = 0.6214474419314753f, m16b = -0.00897398516761252f;
        const Expr yBase = exp(hLogR) * m16r + exp(hLogG) * m16g + exp(hLogB) * m16b;
        const auto slewAt = [&](const Expr &tt) {
            const Expr yT = exp(hLogR + tt * dR) * m16r + exp(hLogG + tt * dG) * m16g + exp(hLogB + tt * dB) * m16b;
            const Expr shift = log(max(yT, 1e-30f)) - log(max(yBase, 1e-30f));
            const Expr sR = abs(tt * dR - shift), sG = abs(tt * dG - shift), sB = abs(tt * dB - shift);
            return max(sR, max(sG, sB));
        };
        Expr tSlew = 1.0f, loSlew = 0.0f, hiSlew = 1.0f;
        for (int k = 0; k < 24; ++k) {
            const Expr mid = (loSlew + hiSlew) * 0.5f;
            const Expr ok = slewAt(mid) <= 0.005f;
            loSlew = select(ok, mid, loSlew);
            hiSlew = select(!ok, mid, hiSlew);
        }
        tSlew = select(slewAt(1.0f) > 0.005f, loSlew, 1.0f);
        const Expr nLogR = select(reset > 0.5f, logRawR, select(doHold > 0.5f, hLogR, hLogR + tSlew * dR));
        const Expr nLogG = select(reset > 0.5f, logRawG, select(doHold > 0.5f, hLogG, hLogG + tSlew * dG));
        const Expr nLogB = select(reset > 0.5f, logRawB, select(doHold > 0.5f, hLogB, hLogB + tSlew * dB));
        const Expr nConf = select(reset > 0.5f, rawC, select(doHold > 0.5f, hConf, (1.0f - 0.15f) * hConf + 0.15f * rawC));
        const Expr nLogY = select(reset > 0.5f, log(max(ySafe, 1e-30f)),
                                  select(doHold > 0.5f, hLogY, hLogY + aEma * (log(max(ySafe, 1e-30f)) - hLogY)));
        const Expr eR = exp(nLogR), eG = exp(nLogG), eB = exp(nLogB);
        const Expr yHeld = eR * m16r + eG * m16g + eB * m16b;
        const Expr heldR = eR / yHeld, heldG = eG / yHeld, heldBd = eB / yHeld;
        const Expr heldY = exp(nLogY);

        const Expr useHeld = device_ema ? select(wasValid > 0.5f, select(cutHere < 0.5f, 1.0f, 0.0f), 0.0f)
                                             : 0.0f;
        const Expr oR = select(useHeld > 0.5f, heldR, lms[0] / lmsY);
        const Expr oG = select(useHeld > 0.5f, heldG, lms[1] / lmsY);
        const Expr oB = select(useHeld > 0.5f, heldBd, lms[2] / lmsY);
        const Expr oC = select(useHeld > 0.5f, nConf, confidence);
        const Expr oY = select(useHeld > 0.5f, heldY, yBar);

        white(i_) = select(i_ == 0, select(fallback, static_cast<float>(k.lms65[0]), oR),
                           i_ == 1, select(fallback, static_cast<float>(k.lms65[1]), oG),
                           i_ == 2, select(fallback, static_cast<float>(k.lms65[2]), oB),
                           i_ == 3, select(fallback, 0.0f, oC),
                           i_ == 4, select(fallback, 0.0f, oY),
                           i_ == 5, count0,
                           i_ == 6, select(fallback, 0.0f, keepCount),
                           i_ == 7, threshold,
                           i_ == 8, pass0_()[4] / total,
                           i_ == 9, pass0_()[5] / total,
                           i_ == 10, select(fallback, 0.0f, spread),
                           i_ == 11, select(fallback, 0.0f, fraction),
                           i_ == 12, thresholdBinCount,
                           i_ == 13, thresholdHist,
                           0.0f);
        white.bound(i_, 0, kWhiteSlots);
        state(i_) = select(i_ == 0, nLogR, i_ == 1, nLogG, i_ == 2, nLogB, i_ == 3, nConf, i_ == 4, nLogY,
                           i_ == 5, frameIdx, i_ == 6, select(wasValid, 1.0f, 1.0f), 0.0f);
        state.bound(i_, 0, 7);
    }

    void schedule() {
        Var block("block"), lane("lane"), so("so"), si("si");
        // Each shard s_ is owned by exactly one GPU thread, which walks its 8192
        // tile slots serially (blocks over shard groups, one thread per shard,
        // serial inner loop over tilePos_). No atomics, no rfactor. Shard
        // (bin,row) count is unchanged: 1024 x 8-px bands.
        coarseShard_.compute_root()
            .bound(b_, 0, kCoarseBins)
            .bound(s_, 0, ((((input.dim(0).extent() + 1023) / 1024) * ((input.dim(1).extent() + 7) / 8) + 127) / 128) * 128)
            .gpu_tile(b_, s_, block, lane, 32, 8, TailStrategy::GuardWithIf);
        coarseShard_.update().split(s_, so, si, 128).gpu_blocks(so).gpu_threads(si).serial(tilePos_);
        coarse_.compute_root().bound(b_, 0, kCoarseBins).gpu_tile(b_, block, lane, 256);
        coarse_.update().gpu_tile(b_, block, lane, 256);
        coarseCum_.compute_root().bound(b_, 0, kCoarseBins).gpu_tile(b_, block, lane, 256);
        coarseCum_.update().gpu_single_thread();
        coarseBin_.compute_root().gpu_single_thread();
        fineShard_.compute_root()
            .bound(b_, 0, kFineBins)
            .bound(s_, 0, (((((input.dim(1).extent() + 7) / 8) * ((input.dim(0).extent() + 1023) / 1024) + 127) / 128) * 128))
            .gpu_tile(b_, s_, block, lane, 32, 8, TailStrategy::GuardWithIf);
        fineShard_.update().split(s_, so, si, 128).gpu_blocks(so).gpu_threads(si).serial(fineTilePos_);
        fine_.compute_root().bound(b_, 0, kFineBins).gpu_tile(b_, block, lane, 256);
        fine_.update().gpu_tile(b_, block, lane, 256);
        fineCum_.compute_root().bound(b_, 0, kFineBins).gpu_tile(b_, block, lane, 256);
        fineCum_.update().gpu_single_thread();
        fineBin_.compute_root().gpu_single_thread();
        white.compute_root().gpu_single_thread();
        state.compute_root().gpu_single_thread();
    }

private:
    struct Pixel {
        Expr y;
        Expr chroma;
        Expr la;
        Expr lb;
        Expr weight;
        Expr luminance;
    };

    Var i_{"i"}, b_{"b"}, r_{"r"}, u_{"u"};
    Var rowBlockX{"row_bx"}, rowBlockY{"row_by"}, rowThreadX{"row_tx"}, rowThreadY{"row_ty"};
    Func coarse_{"scene_white_coarse"}, coarseCum_{"scene_white_coarse_cum"}, coarseBin_{"scene_white_coarse_find"};
    Func coarseShard_{"scene_white_coarse_shard"};
    Func fine_{"scene_white_fine"}, fineCum_{"scene_white_fine_cum"}, fineBin_{"scene_white_fine_find"};
    RDom coarsePixels_;
    RDom tilePos_;
    RDom fineTilePos_;
    RDom finePixels_;
    Var s_{"shard"};
    Func fineShard_{"scene_white_fine_shard"};
    Func pass0_, pass1_, pass2_, pass3_, pass4_, candidateLanes_;
    Expr candidateY_;

    Expr sceneY(const Expr &x, const Expr &y) {
        return static_cast<float>(kM2020Xyz[1][0]) * input(x, y, 0) + static_cast<float>(kM2020Xyz[1][1]) * input(x, y, 1) +
               static_cast<float>(kM2020Xyz[1][2]) * input(x, y, 2);
    }

    Pixel pixel(const Expr &x, const Expr &y) {
        const Exprs3 rgb{input(x, y, 0), input(x, y, 1), input(x, y, 2)};
        const Exprs3 xyz = mul3(kM2020Xyz, rgb);
        const Exprs3 ok = mul3(kOk1, Exprs3{max(xyz[0], 0.0f), max(xyz[1], 0.0f), max(xyz[2], 0.0f)});
        Exprs3 root;
        for (int i = 0; i < 3; ++i) root[i] = select(ok[i] > 0.0f, exp(log(ok[i]) * (1.0f / 3.0f)), 0.0f);
        const Exprs3 lab = mul3(kOk2, root);
        const Exprs3 lms = mul3(kM16, xyz);
        Exprs3 logLms;
        for (int i = 0; i < 3; ++i) logLms[i] = log(max(lms[i], 1e-6f));
        Pixel p;
        p.y = xyz[1];
        p.chroma = sqrt(lab[1] * lab[1] + lab[2] * lab[2]);
        p.la = logLms[0] - logLms[1];
        p.lb = logLms[2] - logLms[1];
        p.weight = xyz[1] * (1.0f - p.chroma / 0.08f);
        p.luminance = fpl::internal::monoceros::formation::luminanceBt2020(rgb[0], rgb[1], rgb[2]);
        return p;
    }

    static Expr partialCount(const Expr &count) {
        return Halide::cast<int32_t>(((count + kLaneCount * kTermsPerLane - 1) / (kLaneCount * kTermsPerLane)) *
                                     kLaneCount);
    }

    static Tuple zeros(int n) { return Tuple(std::vector<Expr>(n, Expr(0.0f))); }

    Func collapse(const Func &source, const Expr &count, int n, const std::string &name) {
        RDom terms(0, kTermsPerLane, name + "_terms");
        const Expr index = (i_ / kLaneCount) * (kLaneCount * kTermsPerLane) + i_ % kLaneCount + terms.x * kLaneCount;
        terms.where(index < count);
        const Expr bounded = clamp(index, 0, max(count - 1, 0));
        Func result(name);
        result(i_) = zeros(n);
        std::vector<Expr> next(n);
        for (int j = 0; j < n; ++j) next[j] = result(i_)[j] + source(bounded)[j];
        result(i_) = Tuple(next);
        return result;
    }

    Func frameSum(const std::string &name, int n,
                  const std::function<std::vector<Expr>(const Expr &, const Expr &)> &values, const Func &gate,
                  Func *lanesOut) {
        const Expr width = input.dim(0).extent();
        const Expr height = input.dim(1).extent();
        const Expr rowLanes = ((width + kLaneCount - 1) / kLaneCount) * kLaneCount;
        const Expr laneCount = Halide::cast<int32_t>(((height + kBandRows - 1) / kBandRows) * rowLanes);
        RDom pixels(0, kBandRows, name + "_pixels");
        const Expr sx = i_ % rowLanes;
        const Expr sy = (i_ / rowLanes) * kBandRows + pixels.x;
        const Expr px = input.dim(0).min() + clamp(sx, 0, width - 1);
        const Expr py = input.dim(1).min() + clamp(sy, 0, height - 1);
        pixels.where(gate.defined()
                         ? sx < width && sy < height && gate(i_)[0] > 0.0f && sceneY(px, py) >= candidateY_
                         : sx < width && sy < height);
        const std::vector<Expr> v = values(px, py);
        Func acc(name + "_acc");
        acc(i_) = zeros(n);
        std::vector<Expr> next(n);
        for (int j = 0; j < n; ++j) next[j] = acc(i_)[j] + v[j];
        acc(i_) = Tuple(next);
        Func lanes(name + "_lanes");
        lanes(i_) = acc(i_);
        if (lanesOut) *lanesOut = lanes;
        const Expr groupCount = partialCount(laneCount);
        const Expr superCount = partialCount(groupCount);
        Func group = collapse(lanes, laneCount, n, name + "_group");
        Func super = collapse(group, groupCount, n, name + "_super");
        RDom rest(0, superCount, name + "_rest");
        Func total(name + "_total");
        total() = zeros(n);
        std::vector<Expr> sums(n);
        for (int j = 0; j < n; ++j) sums[j] = total()[j] + super(rest.x)[j];
        total() = Tuple(sums);

        Var block("block"), lane("lane");
        lanes.compute_root().bound(i_, 0, laneCount).gpu_tile(i_, block, lane, kLaneCount, TailStrategy::GuardWithIf);
        acc.compute_at(lanes, lane);
        group.compute_root().bound(i_, 0, groupCount).gpu_tile(i_, block, lane, kLaneCount, TailStrategy::GuardWithIf);
        group.update().gpu_tile(i_, block, lane, kLaneCount, TailStrategy::GuardWithIf);
        super.compute_root().bound(i_, 0, superCount).gpu_tile(i_, block, lane, kLaneCount, TailStrategy::GuardWithIf);
        super.update().gpu_tile(i_, block, lane, kLaneCount, TailStrategy::GuardWithIf);
        total.compute_root().gpu_single_thread();
        total.update().gpu_single_thread();
        return total;
    }
};

class SaPtwPremap : public Generator<SaPtwPremap> {
public:
    Input<Buffer<float, 3>> input{"input"};
    Input<Buffer<float, 1>> budget{"budget"};
    Input<Buffer<float, 1>> white{"white"};
    Input<float> look{"look", 1.25f};
    Input<float> amp_max{"amp_max", 700.0f};
    Output<Buffer<float, 3>> output{"output"};

    void generate() {
        const PtwConstants k = ptwConstants();
        const Expr strength = clamp(0.25f + 2.0f * (look - 1.25f), 0.0f, 1.0f);
        const Exprs3 lmsW{white(0), white(1), white(2)};
        const Expr confidence = white(3);
        const Expr whiteY = select(white(4) > 0.0f, white(4), 1.0f);
        const Expr degree = static_cast<float>(k.dMax) * confidence;
        Exprs3 gain;
        for (int i = 0; i < 3; ++i) gain[i] = (1.0f - degree) + degree * static_cast<float>(k.lms65[i]) / lmsW[i];
        std::array<Exprs3, 3> adaptM;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) {
                Expr acc = 0.0f;
                for (int j = 0; j < 3; ++j)
                    acc += static_cast<float>(k.m16i[r][j] * kM16[j][c]) * gain[j];
                adaptM[r][c] = acc;
            }
        std::array<Exprs3, 3> formM;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                formM[r][c] = adaptM[r][0] * static_cast<float>(kM2020Xyz[0][c]) +
                              adaptM[r][1] * static_cast<float>(kM2020Xyz[1][c]) +
                              adaptM[r][2] * static_cast<float>(kM2020Xyz[2][c]);
        const Exprs3 neutralLms{static_cast<float>(k.lms65[0]) / gain[0], static_cast<float>(k.lms65[1]) / gain[1],
                                static_cast<float>(k.lms65[2]) / gain[2]};
        const Exprs3 neutralRgb = mul3(k.x2020, mul3(k.m16i, neutralLms));
        const Expr neutralY = lumaOf(neutralRgb);
        const Exprs3 zn{neutralRgb[0] / neutralY - 1.0f, neutralRgb[1] / neutralY - 1.0f,
                        neutralRgb[2] / neutralY - 1.0f};
        const auto whiteUv = uv(mul3(k.m16i, lmsW));
        const Expr castU = whiteUv[0] - static_cast<float>(k.u65);
        const Expr castV = whiteUv[1] - static_cast<float>(k.v65);
        const Expr castNorm = sqrt(castU * castU + castV * castV);
        const Expr castScale = smooth(0.002f, 0.006f, castNorm);
        const Expr fadeFrame = 4.0f + 4.0f * (1.0f - clamp(confidence, 0.0f, 1.0f));
        const Expr amplitude = frameAmplitude(budget(0), white(8), white(9), amp_max);

        const Expr w = input.dim(0).extent();
        const Expr h = input.dim(1).extent();
        const Expr X0 = input.dim(0).min();
        const Expr Y0 = input.dim(1).min();
        const auto at = [&](const Expr &x, const Expr &y, int c) {
            return input(clamp(x, X0, X0 + w - 1), clamp(y, Y0, Y0 + h - 1), c);
        };
        const Exprs3 rgb{input(x_, y_, 0), input(x_, y_, 1), input(x_, y_, 2)};
        Exprs3 rgbP;
        for (int c = 0; c < 3; ++c) {
            Expr s = 0.0f;
            for (int i = -1; i <= 1; ++i)
                for (int j = -1; j <= 1; ++j) s += at(x_ + j, y_ + i, c);
            rgbP[c] = s / 9.0f;
        }
        const Expr y = lumaOf(rgb);
        const Expr safeY = select(y > 0.0f, y, 1.0f);
        Exprs3 z;
        for (int c = 0; c < 3; ++c) z[c] = select(y > 0.0f, rgb[c] / safeY - 1.0f, 0.0f);
        const Expr yp = lumaOf(rgbP);
        const Expr safeYp = select(yp > 0.0f, yp, 1.0f);
        Exprs3 zp;
        for (int c = 0; c < 3; ++c) zp[c] = select(yp > 0.0f, rgbP[c] / safeYp - 1.0f, 0.0f);
        const Expr y2 = y * y;
        const Expr target = min(static_cast<float>(kPeakNits), y * (static_cast<float>(kWhiteNits) + amplitude * y2 * y2));

        const Expr yRel = yp / max(whiteY, 1e-3f);
        const Expr lightGate = smooth(0.25f, 0.5f, yRel);
        const auto pixUv = uv(mul3(formM, rgbP));
        const Expr tu = pixUv[0] - static_cast<float>(k.u65);
        const Expr tv = pixUv[1] - static_cast<float>(k.v65);
        const Expr tNorm = sqrt(tu * tu + tv * tv);
        const Expr safeCast = select(castNorm > 0.0f, castNorm, 1.0f);
        const Expr castCos =
            select(castNorm > 0.0f, ((tu * castU + tv * castV) / safeCast + 0.001f) / (tNorm + 0.001f), 1.0f);
        const Expr castGate =
            castScale * smooth(0.0f, 0.5f, castCos) + (1.0f - castScale) * smooth(0.8f, 0.95f, yRel);
        const Expr rho = tNorm / (castNorm + 0.004f);
        const Expr sky = 1.0f - smooth(2.0f, 3.0f, rho);
        const Expr skyPastel = skyPastelWeight(z, y);
        const Expr gate = lightGate * castGate * sky * (1.0f - smooth(0.0f, 0.5f, skyPastel));
        const Expr fade = 4.0f + (fadeFrame - 4.0f) * (1.0f - smooth(1.0f, 2.0f, rho));

        const Exprs3 whiteXyz{target * static_cast<float>(k.d65[0]), target * static_cast<float>(k.d65[1]),
                              target * static_cast<float>(k.d65[2])};
        const OpponentWhite whiteOpp = opponentWhite(whiteXyz);
        const Expr scale = select(yp > 0.0f, target / max(yp, 1e-12f), 0.0f);
        const float invAJ = static_cast<float>(1.0 / k.aJ);
        const float log2InvEJ = static_cast<float>(-std::log2(k.eJ));
        const float cos0 = static_cast<float>(k.cosTheta0);
        const float sin0 = static_cast<float>(k.sinTheta0);
        Exprs3 srcBase, srcSlope;
        for (int c = 0; c < 3; ++c) {
            srcBase[c] = yp * (1.0f + zn[c]);
            srcSlope[c] = yp * (zp[c] - zn[c]);
        }
        const Exprs3 xyzBase = mul3(formM, srcBase);
        const Exprs3 xyzSlope = mul3(formM, srcSlope);
        Exprs3 scaledBase, scaledSlope;
        for (int c = 0; c < 3; ++c) {
            scaledBase[c] = xyzBase[c] * scale;
            scaledSlope[c] = xyzSlope[c] * scale;
        }
        const auto log2Tint = [&](const Expr &mu) {
            const Exprs3 scaled{max(scaledBase[0] + mu * scaledSlope[0], 0.0f),
                                max(scaledBase[1] + mu * scaledSlope[1], 0.0f),
                                max(scaledBase[2] + mu * scaledSlope[2], 0.0f)};
            const auto o = opponentDelta(scaled, whiteOpp);
            const Expr v0 = o[0];
            const Expr v1 = o[1];
            const Expr n = sqrt(v0 * v0 + v1 * v1);
            const Expr hc = select(n > 0.0f, (cos0 * v0 - sin0 * v1) * hwRcp(select(n > 0.0f, n, 1.0f)), 0.0f);
            return 0.74f * hwLog2(n * invAJ) + 0.068f * hwLog2(1.015f + hc) + log2InvEJ;
        };
        RDom tinted(0, 1, "ptw_tinted");
        tinted.where(gate > 0.0f);
        m0_(x_, y_) = 0.0f;
        m0_(x_, y_) += hwExp2(log2Tint(Expr(1.0f))) + Halide::cast<float>(tinted.x);
        const Expr m0 = m0_(x_, y_);
        const Expr shrink = 1.0f - strength * (1.0f - smooth(Expr(0.0f), fade, m0));
        const Expr goal = m0 * shrink;
        const Expr log2Goal = hwLog2(goal);
        const Expr seed = hwExp2(hwLog2(shrink) * (1.0f / 0.74f));
        const Expr seedOk = log2Tint(seed) <= log2Goal;
        Expr lo = select(seedOk, seed, 0.0f);
        Expr hi = select(seedOk, 1.0f, seed);
        for (int step = 0; step < 6; ++step) {
            const Expr mid = (lo + hi) * 0.5f;
            const Expr ok = log2Tint(mid) <= log2Goal;
            lo = select(ok, mid, lo);
            hi = select(ok, hi, mid);
        }
        const Expr mu = select(m0 <= goal, 1.0f, lo);
        const Expr handoff = smooth(fade, 2.0f * fade, m0);
        const Expr pull = gate * (1.0f - handoff) * (1.0f - mu);
        const Expr requestScale = gate * handoff + (1.0f - gate);
        RDom solved(0, 1, "ptw_solved");
        solved.where(gate > 0.0f);
        pull_(x_, y_) = 0.0f;
        pull_(x_, y_) += pull + Halide::cast<float>(solved.x);
        const Expr p = pull_(x_, y_);
        premap_(x_, y_) = Tuple(y * (1.0f + z[0] + p * (zn[0] - z[0])), y * (1.0f + z[1] + p * (zn[1] - z[1])),
                                y * (1.0f + z[2] + p * (zn[2] - z[2])), requestScale, skyPastel);
        output(x_, y_, c_) = select(c_ == 0, premap_(x_, y_)[0], c_ == 1, premap_(x_, y_)[1], c_ == 2,
                                    premap_(x_, y_)[2], c_ == 3, premap_(x_, y_)[3], premap_(x_, y_)[4]);
    }

    void schedule() {
        Var xo("xo"), yo("yo"), xi("xi"), yi("yi");
        output.compute_root()
            .bound(c_, 0, kPremapChannels)
            .reorder(c_, x_, y_)
            .unroll(c_)
            .gpu_tile(x_, y_, xo, yo, xi, yi, 32, 8, TailStrategy::GuardWithIf);
        premap_.compute_at(output, xi);
        m0_.compute_at(premap_, x_);
        pull_.compute_at(premap_, x_);
    }

private:
    Var x_{"x"}, y_{"y"}, c_{"c"};
    Func premap_{"ptw_premap"}, m0_{"ptw_m0"}, pull_{"ptw_pull"};

    static Expr lumaOf(const Exprs3 &v) {
        return static_cast<float>(kLuma[0]) * v[0] + static_cast<float>(kLuma[1]) * v[1] +
               static_cast<float>(kLuma[2]) * v[2];
    }
};
}  // namespace

HALIDE_REGISTER_GENERATOR(SaSceneWhite, sa_scene_white)
HALIDE_REGISTER_GENERATOR(SaPtwPremap, sa_ptw_premap)
