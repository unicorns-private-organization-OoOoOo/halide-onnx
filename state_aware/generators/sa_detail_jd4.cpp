#include <cmath>

#include "Halide.h"

using namespace Halide;

namespace {

Expr rhe(Expr f) {
    Expr t = floor(f);
    Expr fr = f - t;
    Expr odd = ((cast<int>(t) % 2 + 2) % 2) == 1;
    return select(fr < 0.5f, t, fr > 0.5f, t + 1.0f, select(odd, t + 1.0f, t));
}

Expr refl(Expr i, Expr n) {
    Expr p = 2 * n;
    Expr j = ((i % p) + p) % p;
    return clamp(select(j < n, j, 2 * n - 1 - j), 0, n - 1);
}

Expr gauss(Expr offset, float sigma, int radius) {
    float norm = 0.0f;
    for (int i = -radius; i <= radius; ++i) {
        norm += std::exp(-0.5f * float(i * i) / (sigma * sigma));
    }
    Expr o = cast<float>(offset);
    return exp(-0.5f * o * o / (sigma * sigma)) / norm;
}

Expr pqSlope(Expr nits) {
    Expr L = clamp(nits, 1e-6f, 9999.0f);
    Expr p = pow(L / 10000.0f, 0.1593017578125f);
    Expr q = 1023.0f * pow((0.8359375f + 18.8515625f * p) / (1.0f + 18.6875f * p), 78.84375f);
    return q * 78.84375f * 0.1593017578125f * (18.8515625f - 0.8359375f * 18.6875f) * p /
           (L * (0.8359375f + 18.8515625f * p) * (1.0f + 18.6875f * p));
}

Expr amp(Expr B, Expr m1, Expr m5, Expr amp_max) {
    Expr cap = amp_max - 203.0f;
    Expr d = B - 203.0f * m1;
    return select(m5 <= 0.0f || d <= 0.0f, 0.0f, d >= cap * m5, cap,
                  d / max(m5, 1e-30f));
}

Expr jd4Gain(Expr y, Expr mch, Expr v, Expr d, Expr r, Expr A, Expr k, Expr gStar, Expr gMax, Expr peak_nits) {
    Expr y2 = y * y;
    Expr y4 = y2 * y2;
    Expr y5 = y4 * y;
    Expr denS = max(pqSlope(203.0f * y) * 203.0f, 1e-30f);
    Expr r1 = pqSlope(203.0f * y + A * y5) * (203.0f + 5.0f * A * y4) / denS;
    Expr rk = pqSlope(k * (203.0f * y + A * y5)) * k * (203.0f + 5.0f * A * y4) / denS;
    Expr g0 = min(clamp(gStar / max(r1, 1e-30f), 1.0f, gMax), clamp(gStar / max(rk, 1e-30f), 1.0f, gMax));
    Expr peak = select(y > 1e-6f, mch * (203.0f + A * y4), peak_nits);
    Expr h = clamp((peak_nits - peak - 50.0f) / 150.0f, 0.0f, 1.0f);
    Expr hr = select(y > 1e-6f, h * h * (3.0f - 2.0f * h), 0.0f);
    Expr excess = (g0 - 1.0f) * hr * k * k;
    Expr ceilV = select(mch > 0.0f, pow(max(y, 0.0f) / max(mch, 1e-12f), 1.0f / 2.4f), 0.0f);
    Expr swing = r * abs(d);
    Expr cap = select(swing > 0.0f, 0.8f * max(ceilV - v, 0.0f) / max(swing, 1e-30f), gMax - 1.0f);
    return select(y > 1e-6f, 1.0f + min(excess, cap), 1.0f);
}

class SaDetailJd4 : public Generator<SaDetailJd4> {
public:
    Input<Buffer<float, 3>> input{"input"};
    Input<Buffer<float, 3>> source{"source"};
    Input<float> g_star{"g_star", 1.6f};
    Input<float> g_max{"g_max", 3.5f};
    Input<float> budget_factor{"budget_factor", 1.1f};
    Input<float> amp_max{"amp_max", 700.0f};
    Input<float> peak_nits{"peak_nits", 1000.0f};
    Output<Buffer<float, 3>> output{"output"};

    void generate() {
        Var x("x"), y("y"), c("c");
        Var gx("gx"), gy("gy"), gz("gz");
        Expr W = input.dim(0).extent(), H = input.dim(1).extent();
        Expr SW = source.dim(0).extent(), SH = source.dim(1).extent();
        Expr cnt0 = cast<float>(cast<int64_t>(SW) * cast<int64_t>(SH));
        Expr cntD = cast<float>(cast<int64_t>(W) * cast<int64_t>(H));
        Expr pc0 = cast<int32_t>(((cast<int64_t>(SH) + 1) / 2) * 128);
        Expr gc0 = cast<int32_t>(((pc0 + 128 * 256 - 1) / (128 * 256)) * 128);
        Expr sc0 = cast<int32_t>(((gc0 + 128 * 256 - 1) / (128 * 256)) * 128);
        Expr pcD = cast<int32_t>(((cast<int64_t>(H) + 1) / 2) * 128);
        Expr gcD = cast<int32_t>(((pcD + 128 * 256 - 1) / (128 * 256)) * 128);
        Expr scD = cast<int32_t>(((gcD + 128 * 256 - 1) / (128 * 256)) * 128);

        RDom r0(0, (SW + 127) / 128, 0, 2, "jd4_r0");
        Expr qx0 = ri_ % 128 + r0.x * 128;
        Expr qy0 = (ri_ / 128) * 2 + r0.y;
        r0.where(qx0 < SW && qy0 < SH);
        Expr sL = max(0.2627002120112671f * source(source.dim(0).min() + clamp(qx0, 0, SW - 1),
                                                  source.dim(1).min() + clamp(qy0, 0, SH - 1), 0) +
                          0.6779980715188708f * source(source.dim(0).min() + clamp(qx0, 0, SW - 1),
                                                      source.dim(1).min() + clamp(qy0, 0, SH - 1), 1) +
                          0.0593017164698620f * source(source.dim(0).min() + clamp(qx0, 0, SW - 1),
                                                      source.dim(1).min() + clamp(qy0, 0, SH - 1), 2),
                      0.0f);
        m0pp_(ri_) = sum(sL, "jd4_m0s");
        m5pp_(ri_) = sum(sL * sL * sL * sL * sL, "jd4_m5s");
        stripe(m0gp_, m0pp_, pc0, "jd4_m0g");
        stripe(m5gp_, m5pp_, pc0, "jd4_m5g");
        stripe(m0sp_, m0gp_, gc0, "jd4_m0t");
        stripe(m5sp_, m5gp_, gc0, "jd4_m5t");
        RDom rr0(0, sc0, "jd4_rr0"), rr5(0, sc0, "jd4_rr5");
        m0t_() = sum(m0sp_(rr0.x), "jd4_m0f");
        m5t_() = sum(m5sp_(rr5.x), "jd4_m5f");
        Expr m1 = m0t_() / max(cnt0, 1.0f);
        Expr m5 = m5t_() / max(cnt0, 1.0f);
        Expr B = budget_factor * 203.0f * m1;
        Expr A0 = amp(B, m1, m5, amp_max);

        lum_(x, y) = input(x, y, 0) * 0.2627002120112671f + input(x, y, 1) * 0.6779980715188708f +
                     input(x, y, 2) * 0.0593017164698620f;
        sig_(x, y) = pow(max(lum_(x, y), 0.0f), 1.0f / 2.4f);

        RDom row(0, input.dim(0).extent(), "row");
        rowLow_(y) = minimum(sig_(row.x, y));
        rowHigh_(y) = maximum(sig_(row.x, y));
        RDom rows(0, input.dim(1).extent(), "rows");
        lowf_() = minimum(rowLow_(rows.x));
        highf_() = maximum(rowHigh_(rows.x));
        Expr low = lowf_();
        Expr high = highf_();

        Expr Gx = cast<int>(rhe(cast<float>(W - 1) / 8.0f)) + 2;
        Expr Gy = cast<int>(rhe(cast<float>(H - 1) / 8.0f)) + 2;
        Expr Nz = cast<int>(rhe((high - low) / 0.04f)) + 2;

        RDom cell(-4, 9, -4, 9);
        Expr ox = 8 * gx + cell.x;
        Expr oy = 8 * gy + cell.y;
        Expr cx = clamp(ox, 0, W - 1);
        Expr cy = clamp(oy, 0, H - 1);
        Expr sxy = sig_(cx, cy);
        Expr hit = (ox >= 0) && (ox < W) && (oy >= 0) && (oy < H) &&
                   (cast<int>(rhe(cast<float>(cy) / 8.0f)) == gy) &&
                   (cast<int>(rhe(cast<float>(cx) / 8.0f)) == gx) &&
                   (cast<int>(rhe((sxy - low) / 0.04f)) == gz);
        vals_(gx, gy, gz) = sum(select(hit, sxy, 0.0f));
        wgts_(gx, gy, gz) = sum(select(hit, 1.0f, 0.0f));

        const int kMaxZ = 28;
        RDom rk1(-4, 9);
        Expr k1 = gauss(rk1, 1.0f, 4);
        bx_(gx, gy, gz) = sum(k1 * vals_(refl(gx + rk1, Gx), gy, gz));
        by_(gx, gy, gz) = sum(k1 * bx_(gx, refl(gy + rk1, Gy), gz));
        bz_(gx, gy, gz) = sum(k1 * by_(gx, gy, clamp(refl(gz + rk1, Nz), 0, kMaxZ - 1)));
        wx_(gx, gy, gz) = sum(k1 * wgts_(refl(gx + rk1, Gx), gy, gz));
        wy_(gx, gy, gz) = sum(k1 * wx_(gx, refl(gy + rk1, Gy), gz));
        wz_(gx, gy, gz) = sum(k1 * wy_(gx, gy, clamp(refl(gz + rk1, Nz), 0, kMaxZ - 1)));

        Expr fx = clamp(cast<float>(x) / 8.0f, 0.0f, cast<float>(Gx - 1));
        Expr fy = clamp(cast<float>(y) / 8.0f, 0.0f, cast<float>(Gy - 1));
        Expr fz = clamp((sig_(x, y) - low) / 0.04f, 0.0f, cast<float>(Nz - 1));
        Expr X0 = cast<int>(floor(fx)), Y0 = cast<int>(floor(fy)), Z0 = clamp(cast<int>(floor(fz)), 0, kMaxZ - 1);
        Expr tx = fx - cast<float>(X0), ty = fy - cast<float>(Y0), tz = fz - cast<float>(Z0);
        Expr X1 = min(X0 + 1, Gx - 1), Y1 = min(Y0 + 1, Gy - 1), Z1 = clamp(min(Z0 + 1, Nz - 1), 0, kMaxZ - 1);
        sV_(x, y) = bz_(X0, Y0, Z0) * (1 - tx) * (1 - ty) * (1 - tz) +
                    bz_(X1, Y0, Z0) * tx * (1 - ty) * (1 - tz) +
                    bz_(X0, Y1, Z0) * (1 - tx) * ty * (1 - tz) +
                    bz_(X1, Y1, Z0) * tx * ty * (1 - tz) +
                    bz_(X0, Y0, Z1) * (1 - tx) * (1 - ty) * tz +
                    bz_(X1, Y0, Z1) * tx * (1 - ty) * tz +
                    bz_(X0, Y1, Z1) * (1 - tx) * ty * tz +
                    bz_(X1, Y1, Z1) * tx * ty * tz;
        sW_(x, y) = wz_(X0, Y0, Z0) * (1 - tx) * (1 - ty) * (1 - tz) +
                    wz_(X1, Y0, Z0) * tx * (1 - ty) * (1 - tz) +
                    wz_(X0, Y1, Z0) * (1 - tx) * ty * (1 - tz) +
                    wz_(X1, Y1, Z0) * tx * ty * (1 - tz) +
                    wz_(X0, Y0, Z1) * (1 - tx) * (1 - ty) * tz +
                    wz_(X1, Y0, Z1) * tx * (1 - ty) * tz +
                    wz_(X0, Y1, Z1) * (1 - tx) * ty * tz +
                    wz_(X1, Y1, Z1) * tx * ty * tz;

        base_(x, y) = sV_(x, y) / max(sW_(x, y), 1e-12f);
        det_(x, y) = sig_(x, y) - base_(x, y);

        RDom rk7(-3, 7);
        Expr k7 = gauss(rk7, 0.7f, 3);
        dx_(x, y) = sum(k7 * det_(refl(x + rk7, W), y));
        dy_(x, y) = sum(k7 * dx_(x, refl(y + rk7, H)));

        Expr u = clamp((abs(dy_(x, y)) - 1.0f / 255.0f) / (1.0f / 255.0f), 0.0f, 1.0f);
        ramp_(x, y) = u * u * (3.0f - 2.0f * u);
        mch_(x, y) = max(max(input(x, y, 0), input(x, y, 1)), input(x, y, 2));

        gainP_(x, y) = jd4Gain(lum_(x, y), mch_(x, y), sig_(x, y), det_(x, y), ramp_(x, y), A0, 1.0f, g_star, g_max, peak_nits);
        vp_(x, y) = sig_(x, y) + ramp_(x, y) * (gainP_(x, y) - 1.0f) * det_(x, y);
        yp_(x, y) = pow(clamp(vp_(x, y), 0.0f, 1.0f), 2.4f);
        ratP_(x, y) = select(lum_(x, y) > 0.0f, max(yp_(x, y), 0.0f) / max(lum_(x, y), 1e-30f), 0.0f);
        ceilP_(x, y) = select(mch_(x, y) > 0.0f, 1.0f / mch_(x, y), 1e30f);
        prov_(x, y, c) = input(x, y, c) * min(ratP_(x, y), max(ceilP_(x, y), min(ratP_(x, y), 1.0f)));

        RDom rD(0, (W + 127) / 128, 0, 2, "jd4_rD");
        Expr qxD = ri_ % 128 + rD.x * 128;
        Expr qyD = (ri_ / 128) * 2 + rD.y;
        rD.where(qxD < W && qyD < H);
        Expr pL = max(0.2627002120112671f * prov_(clamp(qxD, 0, W - 1), clamp(qyD, 0, H - 1), 0) +
                          0.6779980715188708f * prov_(clamp(qxD, 0, W - 1), clamp(qyD, 0, H - 1), 1) +
                          0.0593017164698620f * prov_(clamp(qxD, 0, W - 1), clamp(qyD, 0, H - 1), 2),
                      0.0f);
        p1pp_(ri_) = sum(pL, "jd4_p1s");
        p5pp_(ri_) = sum(pL * pL * pL * pL * pL, "jd4_p5s");
        stripe(p1gp_, p1pp_, pcD, "jd4_p1g");
        stripe(p5gp_, p5pp_, pcD, "jd4_p5g");
        stripe(p1sp_, p1gp_, gcD, "jd4_p1t");
        stripe(p5sp_, p5gp_, gcD, "jd4_p5t");
        RDom rr1(0, scD, "jd4_rr1"), rr2(0, scD, "jd4_rr2");
        p1t_() = sum(p1sp_(rr1.x), "jd4_p1f");
        p5t_() = sum(p5sp_(rr2.x), "jd4_p5f");
        Expr pm1 = p1t_() / max(cntD, 1.0f);
        Expr pm5 = p5t_() / max(cntD, 1.0f);
        Expr Ah = amp(B, pm1, pm5, amp_max);
        Expr tot = 203.0f * pm1 + Ah * pm5;
        Expr kh = select(tot > 0.0f, min(1.0f, B / tot), 1.0f);
        gainF_(x, y) = jd4Gain(lum_(x, y), mch_(x, y), sig_(x, y), det_(x, y), ramp_(x, y), Ah, kh, g_star, g_max, peak_nits);
        vf_(x, y) = sig_(x, y) + ramp_(x, y) * (gainF_(x, y) - 1.0f) * det_(x, y);
        yf_(x, y) = pow(clamp(vf_(x, y), 0.0f, 1.0f), 2.4f);
        ratF_(x, y) = select(lum_(x, y) > 0.0f, max(yf_(x, y), 0.0f) / max(lum_(x, y), 1e-30f), 0.0f);
        ceilF_(x, y) = select(mch_(x, y) > 0.0f, 1.0f / mch_(x, y), 1e30f);
        output(x, y, c) = input(x, y, c) * min(ratF_(x, y), max(ceilF_(x, y), min(ratF_(x, y), 1.0f)));

        pc0_ = pc0;
        gc0_ = gc0;
        sc0_ = sc0;
        pcD_ = pcD;
        gcD_ = gcD;
        scD_ = scD;
    }

    void schedule() {
        Var xo, yo, xi, yi, b("b"), l("l");
        output.bound(c, 0, 3);
        output.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4, TailStrategy::GuardWithIf);
        lum_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4, TailStrategy::GuardWithIf);
        sig_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4, TailStrategy::GuardWithIf);
        rowLow_.compute_root().gpu_tile(y, xo, xi, 64, TailStrategy::GuardWithIf);
        rowHigh_.compute_root().gpu_tile(y, xo, xi, 64, TailStrategy::GuardWithIf);
        lowf_.compute_root().gpu_single_thread();
        highf_.compute_root().gpu_single_thread();
        vals_.compute_root().gpu_tile(gx, gy, xo, yo, xi, yi, 8, 8).gpu_blocks(gz);
        wgts_.compute_root().gpu_tile(gx, gy, xo, yo, xi, yi, 8, 8).gpu_blocks(gz);
        bx_.compute_root().gpu_tile(gx, gy, xo, yo, xi, yi, 8, 8).gpu_blocks(gz);
        by_.compute_root().gpu_tile(gx, gy, xo, yo, xi, yi, 8, 8).gpu_blocks(gz);
        bz_.compute_root().gpu_tile(gx, gy, xo, yo, xi, yi, 8, 8).gpu_blocks(gz);
        wx_.compute_root().gpu_tile(gx, gy, xo, yo, xi, yi, 8, 8).gpu_blocks(gz);
        wy_.compute_root().gpu_tile(gx, gy, xo, yo, xi, yi, 8, 8).gpu_blocks(gz);
        wz_.compute_root().gpu_tile(gx, gy, xo, yo, xi, yi, 8, 8).gpu_blocks(gz);
        sV_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4, TailStrategy::GuardWithIf);
        sW_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4, TailStrategy::GuardWithIf);
        base_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4, TailStrategy::GuardWithIf);
        det_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4, TailStrategy::GuardWithIf);
        dx_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4, TailStrategy::GuardWithIf);
        dy_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4, TailStrategy::GuardWithIf);
        ramp_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4, TailStrategy::GuardWithIf);
        mch_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4, TailStrategy::GuardWithIf);
        gainP_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4, TailStrategy::GuardWithIf);
        vp_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4, TailStrategy::GuardWithIf);
        yp_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4, TailStrategy::GuardWithIf);
        ratP_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4, TailStrategy::GuardWithIf);
        ceilP_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4, TailStrategy::GuardWithIf);
        prov_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4, TailStrategy::GuardWithIf);
        gainF_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4, TailStrategy::GuardWithIf);
        vf_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4, TailStrategy::GuardWithIf);
        yf_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4, TailStrategy::GuardWithIf);
        ratF_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4, TailStrategy::GuardWithIf);
        ceilF_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4, TailStrategy::GuardWithIf);
        m0pp_.compute_root().bound(ri_, 0, pc0_);
        m5pp_.compute_root().bound(ri_, 0, pc0_);
        m0gp_.compute_root().bound(ri_, 0, gc0_);
        m5gp_.compute_root().bound(ri_, 0, gc0_);
        m0sp_.compute_root().bound(ri_, 0, sc0_);
        m5sp_.compute_root().bound(ri_, 0, sc0_);
        m0pp_.gpu_tile(ri_, b, l, 128, TailStrategy::GuardWithIf);
        m5pp_.gpu_tile(ri_, b, l, 128, TailStrategy::GuardWithIf);
        m0gp_.gpu_tile(ri_, b, l, 128, TailStrategy::GuardWithIf);
        m5gp_.gpu_tile(ri_, b, l, 128, TailStrategy::GuardWithIf);
        m0sp_.gpu_tile(ri_, b, l, 128, TailStrategy::GuardWithIf);
        m5sp_.gpu_tile(ri_, b, l, 128, TailStrategy::GuardWithIf);
        p1pp_.compute_root().bound(ri_, 0, pcD_);
        p5pp_.compute_root().bound(ri_, 0, pcD_);
        p1gp_.compute_root().bound(ri_, 0, gcD_);
        p5gp_.compute_root().bound(ri_, 0, gcD_);
        p1sp_.compute_root().bound(ri_, 0, scD_);
        p5sp_.compute_root().bound(ri_, 0, scD_);
        p1pp_.gpu_tile(ri_, b, l, 128, TailStrategy::GuardWithIf);
        p5pp_.gpu_tile(ri_, b, l, 128, TailStrategy::GuardWithIf);
        p1gp_.gpu_tile(ri_, b, l, 128, TailStrategy::GuardWithIf);
        p5gp_.gpu_tile(ri_, b, l, 128, TailStrategy::GuardWithIf);
        p1sp_.gpu_tile(ri_, b, l, 128, TailStrategy::GuardWithIf);
        p5sp_.gpu_tile(ri_, b, l, 128, TailStrategy::GuardWithIf);
        m0t_.compute_root().gpu_single_thread();
        m5t_.compute_root().gpu_single_thread();
        p1t_.compute_root().gpu_single_thread();
        p5t_.compute_root().gpu_single_thread();
    }
private:
    Var x{"x"}, y{"y"}, c{"c"}, gx{"gx"}, gy{"gy"}, gz{"gz"}, ri_{"i"};
    Expr pc0_, gc0_, sc0_, pcD_, gcD_, scD_;
    Func m0pp_{"jd4_m0pp"}, m5pp_{"jd4_m5pp"}, m0gp_{"jd4_m0gp"}, m5gp_{"jd4_m5gp"}, m0sp_{"jd4_m0sp"},
        m5sp_{"jd4_m5sp"}, m0t_{"jd4_m0t"}, m5t_{"jd4_m5t"};
    Func p1pp_{"jd4_p1pp"}, p5pp_{"jd4_p5pp"}, p1gp_{"jd4_p1gp"}, p5gp_{"jd4_p5gp"}, p1sp_{"jd4_p1sp"},
        p5sp_{"jd4_p5sp"}, p1t_{"jd4_p1t"}, p5t_{"jd4_p5t"};
    Func lum_{"jd4_lum"}, sig_{"jd4_sig"}, rowLow_{"jd4_rowLow"}, rowHigh_{"jd4_rowHigh"}, lowf_{"jd4_low"},
        highf_{"jd4_high"};
    Func vals_{"jd4_vals"}, wgts_{"jd4_wgts"}, bx_{"jd4_bx"}, by_{"jd4_by"}, bz_{"jd4_bz"}, wx_{"jd4_wx"},
        wy_{"jd4_wy"}, wz_{"jd4_wz"};
    Func sV_{"jd4_sV"}, sW_{"jd4_sW"}, base_{"jd4_base"}, det_{"jd4_det"}, dx_{"jd4_dx"}, dy_{"jd4_dy"},
        ramp_{"jd4_ramp"}, mch_{"jd4_mch"};
    Func gainP_{"jd4_gainP"}, vp_{"jd4_vp"}, yp_{"jd4_yp"}, ratP_{"jd4_ratP"}, ceilP_{"jd4_ceilP"}, prov_{"jd4_prov"};
    Func gainF_{"jd4_gainF"}, vf_{"jd4_vf"}, yf_{"jd4_yf"}, ratF_{"jd4_ratF"}, ceilF_{"jd4_ceilF"};

    void stripe(Func &dst, Func &src, const Expr &count, const std::string &name) {
        RDom t(0, 256, (name + "_t").c_str());
        Expr idx = (ri_ / 128) * (128 * 256) + ri_ % 128 + t.x * 128;
        t.where(idx < count);
        dst(ri_) = sum(src(clamp(idx, 0, max(count - 1, 0))), (name + "_s").c_str());
    }
};

}  // namespace

HALIDE_REGISTER_GENERATOR(SaDetailJd4, sa_detail_jd4)
