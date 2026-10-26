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
constexpr int kRowsPerPartial = 2;
constexpr int kTermsPerLane = 256;
constexpr int kCoarseBins = 1024;
constexpr int kFineBins = 1024;
constexpr int kWhiteSlots = 16;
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

Expr pqBase(const Expr &yp) {
    return (static_cast<float>(kPqC1) + static_cast<float>(kPqC2) * yp) * fast_inverse(static_cast<float>(kPqC3) * yp + 1.0f);
}

Expr expm1Accurate(const Expr &u) {
    const Expr t = tanh(0.5f * u);
    return select(abs(u) < 0.5f, 2.0f * t * fast_inverse(1.0f - t), exp(u) - 1.0f);
}

Expr log1pAccurate(const Expr &r) {
    return select(abs(r) < 0.5f, 2.0f * atanh(r * fast_inverse(2.0f + r)), log(1.0f + r));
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
        const Expr direct = signedPow(pqBase(signedPow(lms[i] * 1e-4f, kPqM1)), kPqM2) - w.lp[i];
        const Expr valid = lms[i] > 0.0f && w.lms[i] > 0.0f;
        const Expr ratio = select(valid, lms[i] * w.invLms[i], 1.0f);
        const Expr dy = w.yp[i] * expm1Accurate(static_cast<float>(kPqM1) * log(ratio));
        const Expr r =
            spread * dy * w.invBase[i] * fast_inverse(static_cast<float>(kPqC3) * (w.yp[i] + dy) + 1.0f);
        d[i] = select(valid, w.lp[i] * expm1Accurate(static_cast<float>(kPqM2) * log1pAccurate(r)), direct);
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
    Output<Buffer<float, 1>> white{"white"};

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
        coarsePixels_ = RDom(0, width, 0, height, "scene_white_hist_pixels");
        coarse_(b_) = 0;
        coarse_(coarseIndex(sceneY(x0 + coarsePixels_.x, y0 + coarsePixels_.y))) += 1;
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

        RDom rowPixels(0, width, "scene_white_fine_row_pixels");
        const Expr fineY = sceneY(x0 + rowPixels.x, y0 + r_);
        const Expr fineIndex =
            clamp(Halide::cast<int>((fineY - binLo) / binWidth * static_cast<float>(kFineBins)), 0, kFineBins - 1);
        fineRows_(b_, r_) = 0;
        fineRows_(fineIndex, r_) += select(coarseIndex(fineY) == bin, 1, 0);
        RDom rows(0, height, "scene_white_fine_rows");
        fine_(b_) = 0;
        fine_(b_) += fineRows_(b_, rows.x);
        fineCum_(b_) = fine_(b_);
        RDom fineScan(1, kFineBins - 1, "scene_white_fine_scan");
        fineCum_(fineScan.x) = fineCum_(fineScan.x - 1) + fine_(fineScan.x);
        RDom fineFind(0, kFineBins, "scene_white_fine_find");
        fineBin_() = sum(select(fineCum_(fineFind.x) <= rank - below, 1, 0), "scene_white_fine_bin");
        const Expr fbin = clamp(fineBin_(), 0, kFineBins - 1);
        const Expr threshold = binLo + binWidth * (Halide::cast<float>(fbin) / static_cast<float>(kFineBins));
        const Expr thresholdBinCount = Halide::cast<float>(fine_(fbin));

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
        });
        const Expr count0 = pass0_()[0];
        const Expr weight0 = max(pass0_()[1], 1e-30f);
        const Expr mu0a = pass0_()[2] / weight0;
        const Expr mu0b = pass0_()[3] / weight0;

        pass1_ = frameSum("scene_white_pass1", 2, [&](const Expr &x, const Expr &y) {
            const Pixel p = pixel(x, y);
            const Expr m = candidate(p);
            return std::vector<Expr>{select(m, 1.0f, 0.0f), select(m, p.weight * distance(p, mu0a, mu0b), 0.0f)};
        });
        const Expr trim0 = max(2.5f * (pass1_()[1] / weight0), 1e-3f);

        pass2_ = frameSum("scene_white_pass2", 4, [&](const Expr &x, const Expr &y) {
            const Pixel p = pixel(x, y);
            const Expr keep = candidate(p) && distance(p, mu0a, mu0b) <= trim0;
            return std::vector<Expr>{select(keep, 1.0f, 0.0f), select(keep, p.weight, 0.0f),
                                     select(keep, p.weight * p.la, 0.0f), select(keep, p.weight * p.lb, 0.0f)};
        });
        const Expr weight1 = max(pass2_()[1], 1e-30f);
        const Expr mu1a = pass2_()[2] / weight1;
        const Expr mu1b = pass2_()[3] / weight1;

        pass3_ = frameSum("scene_white_pass3", 2, [&](const Expr &x, const Expr &y) {
            const Pixel p = pixel(x, y);
            const Expr keep = candidate(p) && distance(p, mu0a, mu0b) <= trim0;
            return std::vector<Expr>{select(keep, 1.0f, 0.0f), select(keep, p.weight * distance(p, mu1a, mu1b), 0.0f)};
        });
        const Expr trim1 = max(2.5f * (pass3_()[1] / weight1), 1e-3f);

        pass4_ = frameSum("scene_white_pass4", 6, [&](const Expr &x, const Expr &y) {
            const Pixel p = pixel(x, y);
            const Expr keep = candidate(p) && distance(p, mu1a, mu1b) <= trim1;
            return std::vector<Expr>{select(keep, 1.0f, 0.0f), select(keep, p.weight, 0.0f),
                                     select(keep, p.weight * p.la, 0.0f), select(keep, p.weight * p.lb, 0.0f),
                                     select(keep, p.weight * p.y, 0.0f),
                                     select(keep, p.weight * (p.la * p.la + p.lb * p.lb), 0.0f)};
        });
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

        white(i_) = select(i_ == 0, select(fallback, static_cast<float>(k.lms65[0]), lms[0] / lmsY),
                           i_ == 1, select(fallback, static_cast<float>(k.lms65[1]), lms[1] / lmsY),
                           i_ == 2, select(fallback, static_cast<float>(k.lms65[2]), lms[2] / lmsY),
                           i_ == 3, select(fallback, 0.0f, confidence),
                           i_ == 4, select(fallback, 0.0f, yBar),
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
    }

    void schedule() {
        Var block("block"), lane("lane");
        RVar rxo("rxo"), ryo("ryo"), rxi("rxi"), ryi("ryi");
        coarse_.compute_root().bound(b_, 0, kCoarseBins).gpu_tile(b_, block, lane, 256);
        coarse_.update().atomic().gpu_tile(coarsePixels_.x, coarsePixels_.y, rxo, ryo, rxi, ryi, 32, 8,
                                           TailStrategy::GuardWithIf);
        coarseCum_.compute_root().bound(b_, 0, kCoarseBins).gpu_single_thread();
        coarseCum_.update().gpu_single_thread();
        coarseBin_.compute_root().gpu_single_thread();
        fineRows_.compute_root()
            .bound(b_, 0, kFineBins)
            .bound(r_, 0, input.dim(1).extent())
            .gpu_tile(b_, r_, rowBlockX, rowBlockY, rowThreadX, rowThreadY, 32, 8, TailStrategy::GuardWithIf);
        fineRows_.update().gpu_tile(r_, block, lane, 64, TailStrategy::GuardWithIf);
        fine_.compute_root().bound(b_, 0, kFineBins).gpu_tile(b_, block, lane, 256);
        fine_.update().gpu_tile(b_, block, lane, 256);
        fineCum_.compute_root().bound(b_, 0, kFineBins).gpu_single_thread();
        fineCum_.update().gpu_single_thread();
        fineBin_.compute_root().gpu_single_thread();
        white.compute_root().gpu_single_thread();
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

    Var i_{"i"}, b_{"b"}, r_{"r"};
    Var rowBlockX{"row_bx"}, rowBlockY{"row_by"}, rowThreadX{"row_tx"}, rowThreadY{"row_ty"};
    Func coarse_{"scene_white_coarse"}, coarseCum_{"scene_white_coarse_cum"}, coarseBin_{"scene_white_coarse_find"};
    Func fineRows_{"scene_white_fine_rows"};
    Func fine_{"scene_white_fine"}, fineCum_{"scene_white_fine_cum"}, fineBin_{"scene_white_fine_find"};
    Func pass0_, pass1_, pass2_, pass3_, pass4_;
    RDom coarsePixels_;

    Expr sceneY(const Expr &x, const Expr &y) {
        return static_cast<float>(kM2020Xyz[1][0]) * input(x, y, 0) + static_cast<float>(kM2020Xyz[1][1]) * input(x, y, 1) +
               static_cast<float>(kM2020Xyz[1][2]) * input(x, y, 2);
    }

    Pixel pixel(const Expr &x, const Expr &y) {
        const Exprs3 rgb{input(x, y, 0), input(x, y, 1), input(x, y, 2)};
        const Exprs3 xyz = mul3(kM2020Xyz, rgb);
        const Exprs3 ok = mul3(kOk1, Exprs3{max(xyz[0], 0.0f), max(xyz[1], 0.0f), max(xyz[2], 0.0f)});
        Exprs3 root;
        for (int i = 0; i < 3; ++i) root[i] = select(ok[i] > 0.0f, pow(ok[i], 1.0f / 3.0f), 0.0f);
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
                  const std::function<std::vector<Expr>(const Expr &, const Expr &)> &values) {
        const Expr width = input.dim(0).extent();
        const Expr height = input.dim(1).extent();
        const Expr laneCount = Halide::cast<int32_t>(((height + kRowsPerPartial - 1) / kRowsPerPartial) * kLaneCount);
        RDom pixels(0, (width + kLaneCount - 1) / kLaneCount, 0, kRowsPerPartial, name + "_pixels");
        const Expr sx = i_ % kLaneCount + pixels.x * kLaneCount;
        const Expr sy = (i_ / kLaneCount) * kRowsPerPartial + pixels.y;
        pixels.where(sx < width && sy < height);
        const std::vector<Expr> v =
            values(input.dim(0).min() + clamp(sx, 0, width - 1), input.dim(1).min() + clamp(sy, 0, height - 1));
        Func lanes(name + "_lanes");
        lanes(i_) = zeros(n);
        std::vector<Expr> next(n);
        for (int j = 0; j < n; ++j) next[j] = lanes(i_)[j] + v[j];
        lanes(i_) = Tuple(next);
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
        lanes.update().gpu_tile(i_, block, lane, kLaneCount, TailStrategy::GuardWithIf);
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
        const Expr gate = lightGate * castGate * sky;
        const Expr fade = 4.0f + (fadeFrame - 4.0f) * (1.0f - smooth(1.0f, 2.0f, rho));

        const Exprs3 whiteXyz{target * static_cast<float>(k.d65[0]), target * static_cast<float>(k.d65[1]),
                              target * static_cast<float>(k.d65[2])};
        const OpponentWhite whiteOpp = opponentWhite(whiteXyz);
        const Expr scale = select(yp > 0.0f, target / max(yp, 1e-12f), 0.0f);
        const float invAJ = static_cast<float>(1.0 / k.aJ);
        const float invEJ = static_cast<float>(1.0 / k.eJ);
        const float cos0 = static_cast<float>(k.cosTheta0);
        const float sin0 = static_cast<float>(k.sinTheta0);
        const auto tint = [&](const Expr &mu) {
            Exprs3 src;
            for (int c = 0; c < 3; ++c) src[c] = yp * (1.0f + zn[c] + mu * (zp[c] - zn[c]));
            const Exprs3 xyz = mul3(formM, src);
            const Exprs3 scaled{max(xyz[0] * scale, 0.0f), max(xyz[1] * scale, 0.0f), max(xyz[2] * scale, 0.0f)};
            const auto o = opponentDelta(scaled, whiteOpp);
            const Expr v0 = o[0];
            const Expr v1 = o[1];
            const Expr n = sqrt(v0 * v0 + v1 * v1);
            const Expr hc = select(n > 0.0f, (cos0 * v0 - sin0 * v1) * fast_inverse(select(n > 0.0f, n, 1.0f)), 0.0f);
            return pow(n * invAJ, 0.74f) * pow(1.015f + hc, 0.068f) * invEJ;
        };
        const Expr m0 = tint(Expr(1.0f));
        const Expr shrink = 1.0f - strength * (1.0f - smooth(Expr(0.0f), fade, m0));
        const Expr goal = m0 * shrink;
        const Expr seed = pow(shrink, 1.0f / 0.74f);
        const Expr seedOk = tint(seed) <= goal;
        Expr lo = select(seedOk, seed, 0.0f);
        Expr hi = select(seedOk, 1.0f, seed);
        for (int step = 0; step < 6; ++step) {
            const Expr mid = (lo + hi) * 0.5f;
            const Expr ok = tint(mid) <= goal;
            lo = select(ok, mid, lo);
            hi = select(ok, hi, mid);
        }
        const Expr mu = select(m0 <= goal, 1.0f, lo);
        const Expr handoff = smooth(fade, 2.0f * fade, m0);
        const Expr pull = gate * (1.0f - handoff) * (1.0f - mu);
        const Expr requestScale = gate * handoff + (1.0f - gate);
        premap_(x_, y_) = Tuple(y * (1.0f + z[0] + pull * (zn[0] - z[0])), y * (1.0f + z[1] + pull * (zn[1] - z[1])),
                                y * (1.0f + z[2] + pull * (zn[2] - z[2])), requestScale);
        output(x_, y_, c_) = select(c_ == 0, premap_(x_, y_)[0], c_ == 1, premap_(x_, y_)[1], c_ == 2,
                                    premap_(x_, y_)[2], premap_(x_, y_)[3]);
    }

    void schedule() {
        Var xo("xo"), yo("yo"), xi("xi"), yi("yi");
        output.compute_root().bound(c_, 0, 4).reorder(c_, x_, y_).unroll(c_).gpu_tile(x_, y_, xo, yo, xi, yi, 32, 8,
                                                                                      TailStrategy::GuardWithIf);
        premap_.compute_at(output, xo).gpu_threads(x_, y_);
    }

private:
    Var x_{"x"}, y_{"y"}, c_{"c"};
    Func premap_{"ptw_premap"};

    static Expr lumaOf(const Exprs3 &v) {
        return static_cast<float>(kLuma[0]) * v[0] + static_cast<float>(kLuma[1]) * v[1] +
               static_cast<float>(kLuma[2]) * v[2];
    }
};
}  // namespace

HALIDE_REGISTER_GENERATOR(SaSceneWhite, sa_scene_white)
HALIDE_REGISTER_GENERATOR(SaPtwPremap, sa_ptw_premap)
