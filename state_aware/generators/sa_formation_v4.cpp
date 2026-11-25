#include <Halide.h>

#include "smooth_chroma.h"
#include "smooth_chroma_v3_tables.hpp"

using namespace Halide;

namespace {
class SaFormationV4 : public Generator<SaFormationV4> {
public:
    GeneratorParam<bool> ptw{"ptw", true};
    Input<Buffer<float, 3>> input{"input"};
    Input<Buffer<float, 1>> budget{"budget"};
    Input<float> look{"look", 1.25f};
    Input<float> amp_max{"amp_max", 700.0f};
    Input<float> peak_nits{"peak_nits", 1000.0f};
    Input<bool> taper{"taper", true};
    Input<bool> sky{"sky", true};
    Input<float> skin_look{"skin_look", 0.0f};
    Input<Buffer<float, 2>> face_mask{"face_mask"};
    Output<Buffer<float, 3>> output{"output"};
    Output<Buffer<float, 1>> diagnostics{"diagnostics"};

    void generate() {
        using namespace fpl::internal::monoceros::formation;
        namespace tables = fpl::internal::formation::v3tables;
        for (int i = 0; i < tables::kP1Count; ++i)
            for (int j = 0; j < tables::kP2Count; ++j) {
                lut_th_(i, j) = static_cast<float>(tables::kTheta[i][j]);
                lut_th1_(i, j) = static_cast<float>(tables::kThetaSkin[i][j]);
                lut_kap_(i, j) = static_cast<float>(tables::kKappa[i][j]);
            }

        const Expr width = input.dim(0).extent();
        const Expr height = input.dim(1).extent();
        const Expr pixelCount = Halide::cast<int64_t>(width) * Halide::cast<int64_t>(height);
        pixelPartialCount_ = Halide::cast<int32_t>(
            ((Halide::cast<int64_t>(height) + (kRowsPerPartial - 1)) / kRowsPerPartial) * kLaneCount);
        groupPartialCount_ = partialCount(pixelPartialCount_);
        superPartialCount_ = partialCount(groupPartialCount_);

        RDom pixels(0, (width + kLaneCount - 1) / kLaneCount, 0, kRowsPerPartial, "formation_pixels");
        const Expr stripeX = i_ % kLaneCount + pixels.x * kLaneCount;
        const Expr stripeY = (i_ / kLaneCount) * kRowsPerPartial + pixels.y;
        pixels.where(stripeX < width && stripeY < height);
        const Expr pixelX = input.dim(0).min() + clamp(stripeX, 0, width - 1);
        const Expr pixelY = input.dim(1).min() + clamp(stripeY, 0, height - 1);
        const Expr luminance = luminanceBt2020(input(pixelX, pixelY, 0), input(pixelX, pixelY, 1),
                                               input(pixelX, pixelY, 2));
        const Expr squareY = luminance * luminance;
        const Expr fifthY = squareY * squareY * luminance;
        pixelPartials_(i_) = Tuple(sum(luminance, "formation_pixel_sum_y"), sum(fifthY, "formation_pixel_sum_y5"));
        groupPartials_ = stripedReduction(pixelPartials_, pixelPartialCount_, "formation_group_moments");
        superPartials_ = stripedReduction(groupPartials_, groupPartialCount_, "formation_super_moments");
        RDom remaining(0, superPartialCount_, "formation_remaining");
        frameMoments_() = Tuple(sum(superPartials_(remaining.x)[0], "formation_total_y"),
                                sum(superPartials_(remaining.x)[1], "formation_total_y5"));
        const Expr count = Halide::cast<float>(pixelCount);
        const Expr meanY = frameMoments_()[0] / max(count, 1.0f);
        const Expr meanY5 = frameMoments_()[1] / max(count, 1.0f);
        const Expr limit = budget(0);
        const Expr candidateA = (limit - kW * meanY) / select(meanY5 > 0.0f, meanY5, 1.0f);
        const Expr amplitude = select(meanY5 > 0.0f, min(amp_max - kW, max(0.0f, candidateA)), amp_max - kW);
        diagnostics(i_) = select(i_ == 0, amplitude, i_ == 1, meanY, i_ == 2, meanY5,
            i_ == 3, cast<float>(meanY5 > 0.0f && candidateA < amp_max-kW),
            i_ == 4, cast<float>(meanY5 > 0.0f && candidateA >= amp_max-kW), cast<float>(meanY5 <= 0.0f));

        const float u1 = 0.9199004885904384f;
        const float u2 = 0.3921518724819161f;
        const float kP1Zr = 0.2627002120112671f * 1.6563756669430039f;
        const float kP1Zg = 0.6779980715188708f * -0.6417868385693778f;
        const float kP2Zr = 0.2627002120112671f * 0.2510778818824844f;
        const float kP2Zg = 0.6779980715188708f * 0.2510778818824844f;
        const float kP2Zb = 0.0593017164698620f * -3.982827927742535f;
        const float kQ0 = 0.10277277257492151f / 0.2627002120112671f;
        const float kQ1 = 0.10277277257492151f / 0.6779980715188708f;
        const float kQ2 = 0.10277277257492151f / 0.0593017164698620f;
        const float p1min = static_cast<float>(tables::kP1Min);
        const float p1step = static_cast<float>(tables::kP1Step);
        const float p2min = static_cast<float>(tables::kP2Min);
        const float p2step = static_cast<float>(tables::kP2Step);
        const float invTight = 1.0f / (0.999f - 0.996f);
        const float invLuma = 1.0f / (0.12f - 0.09f);
        const float invWide = 1.0f / (0.92f - 0.75f);
        const float invDipRise = 1.0f / (0.22f - 0.12f);
        const float invDipFall = 1.0f / (0.44f - 0.38f);
        const float invRecRise = 1.0f / (0.46f - 0.42f);
        const float invRecFall = 1.0f / (0.60f - 0.52f);
        const float invP1Step = 1.0f / p1step;
        const float invP2Step = 1.0f / p2step;
        const float invNine = 1.0f / 9.0f;

        auto smoothFrom = [](const Expr &e0, const Expr &invSpan, const Expr &v) -> Expr {
            const Expr t = clamp((v - e0) * invSpan, 0.0f, 1.0f);
            return t * t * (3.0f - 2.0f * t);
        };
        auto primFrom = [](const Expr &a, const Expr &b, const Expr &invSpan, const Expr &s) -> Expr {
            const Expr t = clamp((s - a) * invSpan, 0.0f, 1.0f);
            const Expr over = max(s - b, 0.0f);
            return (b - a) * (t * t * t - 0.5f * t * t * t * t) + over;
        };
        auto lutWeights = [](const Expr &w00, const Expr &w10, const Expr &w01, const Expr &w11, const Expr &ii,
                             const Expr &jj, const Buffer<float, 2> &lut) -> Expr {
            return w00 * lut(ii, jj) + w10 * lut(ii + 1, jj) + w01 * lut(ii, jj + 1) + w11 * lut(ii + 1, jj + 1);
        };

        const Expr X0 = input.dim(0).min();
        const Expr Y0 = input.dim(1).min();
        const Expr X1 = X0 + width - 1;
        const Expr Y1 = Y0 + height - 1;
        const auto clamped = [&](const Expr &x, const Expr &y) {
            return std::array<Expr, 3>{input(clamp(x, X0, X1), clamp(y, Y0, Y1), 0),
                                       input(clamp(x, X0, X1), clamp(y, Y0, Y1), 1),
                                       input(clamp(x, X0, X1), clamp(y, Y0, Y1), 2)};
        };

        const Expr pr = input(x_, y_, 0);
        const Expr pg = input(x_, y_, 1);
        const Expr pb = input(x_, y_, 2);
        const Expr yy = luminanceBt2020(pr, pg, pb);
        const Expr safeYy = select(yy > 0.0f, yy, 1.0f);
        const Expr invYy = 1.0f / safeYy;
        const Expr zr0 = select(yy > 0.0f, pr * invYy - 1.0f, 0.0f);
        const Expr zg0 = select(yy > 0.0f, pg * invYy - 1.0f, 0.0f);
        const Expr zb0 = select(yy > 0.0f, pb * invYy - 1.0f, 0.0f);
        const Expr cr = clamped(x_, y_)[0];
        const Expr cg = clamped(x_, y_)[1];
        const Expr cb = clamped(x_, y_)[2];
        const Expr cy = luminanceBt2020(cr, cg, cb);
        const Expr invCy = 1.0f / select(cy > 0.0f, cy, 1.0f);
        const Expr czr = select(cy > 0.0f, cr * invCy - 1.0f, 0.0f);
        const Expr czg = select(cy > 0.0f, cg * invCy - 1.0f, 0.0f);
        const Expr czb = select(cy > 0.0f, cb * invCy - 1.0f, 0.0f);
        const Expr p1e = kP1Zr * czr + kP1Zg * czg;
        const Expr p2e = kP2Zr * czr + kP2Zg * czg + kP2Zb * czb;
        coordinates_(x_, y_) = Tuple(p1e, p2e);

        horizontal_(x_, y_) = Tuple(
            coordinates_(x_ - 1, y_)[0] + coordinates_(x_, y_)[0] + coordinates_(x_ + 1, y_)[0],
            coordinates_(x_ - 1, y_)[1] + coordinates_(x_, y_)[1] + coordinates_(x_ + 1, y_)[1]);
        g1f_(x_, y_) = (horizontal_(x_, y_ - 1)[0] + horizontal_(x_, y_)[0] +
                        horizontal_(x_, y_ + 1)[0]) *
                       invNine;
        g2f_(x_, y_) = (horizontal_(x_, y_ - 1)[1] + horizontal_(x_, y_)[1] +
                        horizontal_(x_, y_ + 1)[1]) *
                       invNine;

        const Expr sg1 = g1f_(x_, y_);
        const Expr sg2 = g2f_(x_, y_);
        const Expr sgy = cy;
        const Expr sgmag = sqrt(sg1 * sg1 + sg2 * sg2);
        const Expr sgcos = (sg1 * u1 + sg2 * u2) / max(sgmag, 1e-8f);
        skinf_(x_, y_) = Tuple(smoothFrom(0.996f, invTight, sgcos) * (1.0f - smoothFrom(0.09f, invLuma, sgy)),
                               sgmag);
        const Expr dskin = skinf_(x_, y_)[0];
        const Expr ds = skinf_(x_, y_)[1];
        const Expr dsc = clamp(ds, 0.0f, 2.5f);
        const Expr didip = primFrom(0.12f, 0.22f, invDipRise, dsc) - primFrom(0.38f, 0.44f, invDipFall, dsc);
        const Expr direc = primFrom(0.42f, 0.46f, invRecRise, dsc) - primFrom(0.52f, 0.60f, invRecFall, dsc);
        const Expr dnet = didip - 2.0f * direc;
        const Expr deficit = 0.25f * dskin * max(dnet, 0.0f);
        const auto requestAt = [&](const Expr &lk) {
            const Expr rdip = select(ds > 1e-4f, clamp(lk - deficit / max(ds, 1e-4f), 1.0f, lk), lk);
            const Expr deficitPx = (lk - rdip) * (lk - 1.0f) * 4.0f;
            return clamp(lk - deficitPx, 1.0f, lk);
        };
        rpxf_(x_, y_) = Tuple(requestAt(look), requestAt(Expr(kLookRef)));

        const Expr y0 = yy;
        const Expr zr = zr0;
        const Expr zg = zg0;
        const Expr zb = zb0;
        const Expr p1u = coordinates_(x_, y_)[0];
        const Expr p2u = coordinates_(x_, y_)[1];
        const Expr skin = clamp(skinf_(x_, y_)[0], 0.0f, 1.0f);
        const Expr hh = ptw ? Expr(input(x_, y_, 3)) : Expr(1.0f);
        const auto scaled = [&](const Expr &r) { return select(hh < 1.0f, 1.0f + (r - 1.0f) * hh, r); };
        const Expr rpxPtw = scaled(rpxf_(x_, y_)[0]);
        const Expr rpxRef = min(scaled(rpxf_(x_, y_)[1]), rpxPtw);
        const Expr y2t = y0 * y0;
        const Expr toneT = min(peak_nits, y0 * (kW + amplitude * y2t * y2t));
        const Expr shadowWeight = smoothFrom(2.0f, 1.0f / 18.0f, toneT);
        const Expr rpxTaper = select(Expr(taper) && look > kLookRef && shadowWeight < 1.0f,
                                     rpxRef + (rpxPtw - rpxRef) * shadowWeight, rpxPtw);
        const Expr wmag = sqrt(p1u * p1u + p2u * p2u);
        const Expr wcos = (p1u * u1 + p2u * u2) / max(wmag, 1e-8f);
        const Expr wide = smoothFrom(0.75f, invWide, wcos);
        const Expr chroma0 = sqrt(zr * zr + zg * zg + zb * zb);
        const Expr protect =
            ptw ? Expr(input(x_, y_, 4))
                : smoothFrom(0.01f, 1.0f / 0.04f, chroma0) * (1.0f - smoothFrom(0.12f, 1.0f / 0.18f, chroma0)) *
                      smoothFrom(0.35f, 1.0f / 0.25f, y0) * (1.0f - wide);
        const Expr fmw = face_mask.dim(0).extent(), fmh = face_mask.dim(1).extent();
        const Expr fmu = (x_ + 0.5f) * fmw / width - 0.5f, fmv = (y_ + 0.5f) * fmh / height - 0.5f;
        const Expr fx0 = clamp(Halide::cast<int>(floor(fmu)), 0, fmw - 1), fy0 = clamp(Halide::cast<int>(floor(fmv)), 0, fmh - 1);
        const Expr fx1 = min(fx0 + 1, fmw - 1), fy1 = min(fy0 + 1, fmh - 1);
        const Expr ftx = fmu - fx0, fty = fmv - fy0;
        const Expr fm = (1 - ftx) * (1 - fty) * face_mask(fx0, fy0) + ftx * (1 - fty) * face_mask(fx1, fy0) +
                        (1 - ftx) * fty * face_mask(fx0, fy1) + ftx * fty * face_mask(fx1, fy1);
        const Expr skinAtten = 1.0f - clamp(skin_look, 0.0f, 1.0f) * clamp(fm, 0.0f, 1.0f) * skin;
        const Expr rpxW =
            1.0f + (select(Expr(sky) && protect > 0.0f, 1.0f + (rpxTaper - 1.0f) * (1.0f - 0.6f * protect), rpxTaper) - 1.0f) * skinAtten;
        const Expr hTheta = clamp((rpxW - 1.0f) * 4.0f, 0.0f, 1.2f);
        const Expr hKappa = min(hTheta, 1.0f);
        const Expr fua = clamp((p1u - p1min) * invP1Step, 0.0f, 15.0f);
        const Expr fub = clamp((p2u - p2min) * invP2Step, 0.0f, 14.0f);
        const Expr fii = clamp(Halide::cast<int>(fua), 0, 14);
        const Expr fij = clamp(Halide::cast<int>(fub), 0, 13);
        const Expr fta = fua - Halide::cast<float>(fii);
        const Expr ftb = fub - Halide::cast<float>(fij);
        const Expr fw00 = (1.0f - fta) * (1.0f - ftb);
        const Expr fw10 = fta * (1.0f - ftb);
        const Expr fw01 = (1.0f - fta) * ftb;
        const Expr fw11 = fta * ftb;
        const Expr lutTh = lutWeights(fw00, fw10, fw01, fw11, fii, fij, lut_th_);
        const Expr lutTh1 = lutWeights(fw00, fw10, fw01, fw11, fii, fij, lut_th1_);
        const Expr lutKap = lutWeights(fw00, fw10, fw01, fw11, fii, fij, lut_kap_);
        const Expr theta = (skin * lutTh1 + (1.0f - skin) * lutTh) * wide * hTheta;
        const Expr kappa = 1.0f + (lutKap - 1.0f) * (1.0f - skin) * wide * hKappa;
        const Expr theta2 = theta * theta;
        const Expr ct = 1.0f + theta2 * (-0.5f + theta2 * (1.0f / 24.0f - theta2 * (1.0f / 720.0f)));
        const Expr st = theta * (1.0f + theta2 * (-1.0f / 6.0f + theta2 * (1.0f / 120.0f - theta2 * (1.0f / 5040.0f))));
        const Expr q0 = kQ0 * (zb - zg);
        const Expr q1 = kQ1 * (zr - zb);
        const Expr q2 = kQ2 * (zg - zr);
        const Expr zp0 = ct * zr + st * q0;
        const Expr zp1 = ct * zg + st * q1;
        const Expr zp2 = ct * zb + st * q2;
        const Expr zk0 = zp0 * kappa;
        const Expr zk1 = zp1 * kappa;
        const Expr zk2 = zp2 * kappa;

        const Expr ySq = y0 * y0;
        const Expr yQuad = ySq * ySq;
        const Expr tone = min(peak_nits, y0 * (kW + amplitude * yQuad));
        const Expr inversePeak = 1.0f / peak_nits;
        const Expr uu = tone * inversePeak;
        const Expr jj = (peak_nits - tone) * inversePeak;
        auto alloc = [&](const Expr &z0, const Expr &z1, const Expr &z2, const Expr &a0, const Expr &a1,
                         const Expr &a2) -> Tuple {
            const Expr mm = max(jj, max(a0, max(a1, a2)));
            const Expr safeM = select(mm > 0.0f, mm, 1.0f);
            const Expr inverseM = 1.0f / safeM;
            const Expr js = jj * inverseM;
            const Expr ss = eighthPower(js) + eighthPower(a0 * inverseM) + eighthPower(a1 * inverseM) +
                            eighthPower(a2 * inverseM);
            const Expr denom = sqrt(sqrt(sqrt(select(ss > 0.0f, ss, 1.0f))));
            const Expr cc = rpxW * js / denom;
            const Expr o0 = clamp(tone * (1.0f + cc * z0), 0.0f, peak_nits);
            const Expr o1 = clamp(tone * (1.0f + cc * z1), 0.0f, peak_nits);
            const Expr o2 = clamp(tone * (1.0f + cc * z2), 0.0f, peak_nits);
            return Tuple(o0, o1, o2);
        };
        const Expr heldA0 = rpxW * (jj * max(-zk0, 0.0f) + uu * max(zk0, 0.0f));
        const Expr heldA1 = rpxW * (jj * max(-zk1, 0.0f) + uu * max(zk1, 0.0f));
        const Expr heldA2 = rpxW * (jj * max(-zk2, 0.0f) + uu * max(zk2, 0.0f));
        const Tuple held = alloc(zk0, zk1, zk2, heldA0, heldA1, heldA2);
        const Expr out0 = select(y0 <= 0.0f, 0.0f, held[0]);
        const Expr out1 = select(y0 <= 0.0f, 0.0f, held[1]);
        const Expr out2 = select(y0 <= 0.0f, 0.0f, held[2]);
        output(x_, y_, c_) = select(c_ == 0, out0, c_ == 1, out1, out2);
    }

    void schedule() {
        pixelPartials_.compute_root().bound(i_, 0, pixelPartialCount_);
        groupPartials_.compute_root().bound(i_, 0, groupPartialCount_);
        superPartials_.compute_root().bound(i_, 0, superPartialCount_);
        frameMoments_.compute_root();
        Var block("block"), lane("lane");
        Var xo("xo"), yo("yo"), xi("xi"), yi("yi");
        pixelPartials_.gpu_tile(i_, block, lane, kLaneCount, TailStrategy::GuardWithIf);
        groupPartials_.gpu_tile(i_, block, lane, kLaneCount, TailStrategy::GuardWithIf);
        superPartials_.gpu_tile(i_, block, lane, kLaneCount, TailStrategy::GuardWithIf);
        frameMoments_.gpu_single_thread();
        diagnostics.bound(i_,0,6).compute_root().gpu_single_thread();
        output.compute_root().bound(c_, 0, 3).reorder(c_, x_, y_).unroll(c_).gpu_tile(x_, y_, xo, yo, xi, yi, 32, 8,
                                                                      TailStrategy::GuardWithIf);
        output.specialize(peak_nits == 1000.0f);
        coordinates_.compute_at(output, xo).bound_extent(x_, 34).bound_extent(y_, 10).gpu_threads(x_, y_);
        horizontal_.compute_at(output, xo).bound_extent(x_, 32).bound_extent(y_, 10).gpu_threads(x_, y_);
        g1f_.compute_at(output, xo).bound_extent(x_, 32).bound_extent(y_, 8).gpu_threads(x_, y_);
        g2f_.compute_at(output, xo).bound_extent(x_, 32).bound_extent(y_, 8).gpu_threads(x_, y_);
        skinf_.compute_at(output, xo).bound_extent(x_, 32).bound_extent(y_, 8).gpu_threads(x_, y_);
        rpxf_.compute_at(output, xo).bound_extent(x_, 32).bound_extent(y_, 8).gpu_threads(x_, y_);
    }

private:
    static constexpr float kW = 203.0f;
    static constexpr float kLookRef = 1.25f;
    static constexpr int kRowsPerPartial = 2;
    static constexpr int kLaneCount = 128;
    static constexpr int kTermsPerLane = 256;
    Var x_{"x"}, y_{"y"}, c_{"c"}, i_{"i"};
    Expr pixelPartialCount_, groupPartialCount_, superPartialCount_;
    Func pixelPartials_{"formation_pixel_moments"};
    Func groupPartials_{"formation_group_moments"};
    Func superPartials_{"formation_super_moments"};
    Func frameMoments_{"formation_frame_moments"};
    Func coordinates_{"v3_coordinates"};
    Func horizontal_{"v3_horizontal"};
    Func g1f_{"v3_g1"};
    Func g2f_{"v3_g2"};
    Func skinf_{"v3_skin"};
    Func rpxf_{"v3_rpx"};
    Buffer<float, 2> lut_th_{16, 15};
    Buffer<float, 2> lut_th1_{16, 15};
    Buffer<float, 2> lut_kap_{16, 15};

    static Expr partialCount(const Expr &count) {
        return Halide::cast<int32_t>(((count + kLaneCount * kTermsPerLane - 1) / (kLaneCount * kTermsPerLane)) *
                                     kLaneCount);
    }

    static Expr stripedIndex(const Expr &lane, const Expr &term) {
        return (lane / kLaneCount) * (kLaneCount * kTermsPerLane) + lane % kLaneCount + term * kLaneCount;
    }

    Func stripedReduction(const Func &source, const Expr &count, const std::string &name) {
        RDom terms(0, kTermsPerLane, name + "_terms");
        const Expr index = stripedIndex(i_, terms.x);
        terms.where(index < count);
        const Expr boundedIndex = clamp(index, 0, max(count - 1, 0));
        Func result(name);
        result(i_) = Tuple(sum(source(boundedIndex)[0], name + "_sum_y"),
                           sum(source(boundedIndex)[1], name + "_sum_y5"));
        return result;
    }
};
}

HALIDE_REGISTER_GENERATOR(SaFormationV4, sa_formation_v4)
