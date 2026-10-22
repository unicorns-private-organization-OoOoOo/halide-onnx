#include "Halide.h"

using namespace Halide;

namespace {

Expr pqEnc(Expr nits) {
    Expr y = pow(clamp(nits / 10000.0f, 0.0f, 1.0f), 0.1593017578125f);
    return pow((0.8359375f + 18.8515625f * y) / (1.0f + 18.6875f * y), 78.84375f) * 1023.0f;
}

class SaObserve : public Generator<SaObserve> {
public:
    Input<Buffer<float, 3>> formed{"formed"};
    Input<Buffer<float, 3>> sdr{"sdr"};
    Output<Buffer<float, 1>> summary{"summary"};

    void generate() {
        Var x("x"), y("y"), i("i");
        Expr W = formed.dim(0).extent(), H = formed.dim(1).extent();
        Func f = BoundaryConditions::repeat_edge(formed);
        Func s = BoundaryConditions::repeat_edge(sdr);
        Expr HW = (W + 3) / 4, HH = (H + 3) / 4;
        Expr HW2 = (W + 1) / 2, HH2 = (H + 1) / 2;
        RDom wx(-2, 5, "obs_wx");
        RDom wy(-2, 5, "obs_wy");
        Expr gk0e = 0.0113f, gk1e = 0.0838f, gk2e = 0.6194f;
        RDom erb{0, 8, "obs_erb"};

        ecc_(x, y) = Tuple(
            pqEnc(203.0f * (0.21264f * pow(max(s(2 * x, 2 * y, 0), 0.0f), 2.4f) +
                            0.715145f * pow(max(s(2 * x, 2 * y, 1), 0.0f), 2.4f) +
                            0.072215f * pow(max(s(2 * x, 2 * y, 2), 0.0f), 2.4f))),
            203.0f * (0.21264f * pow(max(s(2 * x, 2 * y, 0), 0.0f), 2.4f) +
                      0.715145f * pow(max(s(2 * x, 2 * y, 1), 0.0f), 2.4f) +
                      0.072215f * pow(max(s(2 * x, 2 * y, 2), 0.0f), 2.4f)),
            pqEnc(max(0.2627002120112671f * f(2 * x, 2 * y, 0) + 0.6779980715188708f * f(2 * x, 2 * y, 1) +
                          0.0593017164698620f * f(2 * x, 2 * y, 2),
                      0.0f)));
        Func ec = BoundaryConditions::repeat_edge(ecc_, {{0, HW2}, {0, HH2}});
        erow_(x, y) = Tuple(-1e30f, 1e30f, 0.0f);
        erow_(x, y) = Tuple(max(erow_(x, y)[0], ec(x + wx.x, y)[0]),
                            min(erow_(x, y)[1], ec(x + wx.x, y)[0]),
                            erow_(x, y)[2] + ec(x + wx.x, y)[1]);
        ewin_(x, y) = Tuple(-1e30f, 1e30f, 0.0f);
        ewin_(x, y) = Tuple(max(ewin_(x, y)[0], erow_(x, y + wy.x)[0]),
                            min(ewin_(x, y)[1], erow_(x, y + wy.x)[1]),
                            ewin_(x, y)[2] + erow_(x, y + wy.x)[2]);
        Expr edark = ewin_(x, y)[2] / 25.0f < 5.0f;
        Expr eedge = edark && (ewin_(x, y)[0] - ewin_(x, y)[1]) >= 12.0f;
        Expr eflm = edark && (ewin_(x, y)[0] - ewin_(x, y)[1]) < 12.0f;
        Expr erc = ec(x, y)[0], eoc = ec(x, y)[2];
        Expr ebR = gk0e * (ec(x - 1, y - 1)[0] + ec(x + 1, y - 1)[0] + ec(x - 1, y + 1)[0] + ec(x + 1, y + 1)[0]) +
                   gk1e * (ec(x, y - 1)[0] + ec(x, y + 1)[0] + ec(x - 1, y)[0] + ec(x + 1, y)[0]) + gk2e * erc;
        Expr ehR = erc - ebR;
        Expr ebO = gk0e * (ec(x - 1, y - 1)[2] + ec(x + 1, y - 1)[2] + ec(x - 1, y + 1)[2] + ec(x + 1, y + 1)[2]) +
                   gk1e * (ec(x, y - 1)[2] + ec(x, y + 1)[2] + ec(x - 1, y)[2] + ec(x + 1, y)[2]) + gk2e * eoc;
        Expr ehO = eoc - ebO;
        epx_(x, y) = Tuple(select(eedge, ehO * ehO, 0.0f), select(eedge, ehR * ehR, 0.0f),
                           select(eedge, 1.0f, 0.0f), select(eflm, ehO * ehO, 0.0f),
                           select(eflm, ehR * ehR, 0.0f), select(eflm, 1.0f, 0.0f));
        RDom erx(0, HW2, "obs_erx");
        RDom ery(0, HH2, "obs_ery");
        eprow_(bx, y) = Tuple(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
        RDom eck(0, 128, "obs_eck");
        Expr exx = bx * 128 + eck.x;
        Expr exxOk = exx < HW2;
        eprow_(bx, y) += Tuple(select(exxOk, epx_(min(exx, HW2 - 1), y)[0], 0.0f),
                               select(exxOk, epx_(min(exx, HW2 - 1), y)[1], 0.0f),
                               select(exxOk, epx_(min(exx, HW2 - 1), y)[2], 0.0f),
                               select(exxOk, epx_(min(exx, HW2 - 1), y)[3], 0.0f),
                               select(exxOk, epx_(min(exx, HW2 - 1), y)[4], 0.0f),
                               select(exxOk, epx_(min(exx, HW2 - 1), y)[5], 0.0f));
        etot_() = Tuple(sum(eprow_(0, ery.x)[0] + eprow_(1, ery.x)[0] + eprow_(2, ery.x)[0] + eprow_(3, ery.x)[0] + eprow_(4, ery.x)[0] + eprow_(5, ery.x)[0] + eprow_(6, ery.x)[0] + eprow_(7, ery.x)[0]), sum(eprow_(0, ery.x)[1] + eprow_(1, ery.x)[1] + eprow_(2, ery.x)[1] + eprow_(3, ery.x)[1] + eprow_(4, ery.x)[1] + eprow_(5, ery.x)[1] + eprow_(6, ery.x)[1] + eprow_(7, ery.x)[1]), sum(eprow_(0, ery.x)[2] + eprow_(1, ery.x)[2] + eprow_(2, ery.x)[2] + eprow_(3, ery.x)[2] + eprow_(4, ery.x)[2] + eprow_(5, ery.x)[2] + eprow_(6, ery.x)[2] + eprow_(7, ery.x)[2]), sum(eprow_(0, ery.x)[3] + eprow_(1, ery.x)[3] + eprow_(2, ery.x)[3] + eprow_(3, ery.x)[3] + eprow_(4, ery.x)[3] + eprow_(5, ery.x)[3] + eprow_(6, ery.x)[3] + eprow_(7, ery.x)[3]), sum(eprow_(0, ery.x)[4] + eprow_(1, ery.x)[4] + eprow_(2, ery.x)[4] + eprow_(3, ery.x)[4] + eprow_(4, ery.x)[4] + eprow_(5, ery.x)[4] + eprow_(6, ery.x)[4] + eprow_(7, ery.x)[4]), sum(eprow_(0, ery.x)[5] + eprow_(1, ery.x)[5] + eprow_(2, ery.x)[5] + eprow_(3, ery.x)[5] + eprow_(4, ery.x)[5] + eprow_(5, ery.x)[5] + eprow_(6, ery.x)[5] + eprow_(7, ery.x)[5]));
        cc_(x, y) = Tuple(
            pqEnc(203.0f * (0.21264f * pow(max(s(4 * x, 4 * y, 0), 0.0f), 2.4f) +
                            0.715145f * pow(max(s(4 * x, 4 * y, 1), 0.0f), 2.4f) +
                            0.072215f * pow(max(s(4 * x, 4 * y, 2), 0.0f), 2.4f))),
            pqEnc(max(0.2627002120112671f * f(4 * x, 4 * y, 0) + 0.6779980715188708f * f(4 * x, 4 * y, 1) +
                          0.0593017164698620f * f(4 * x, 4 * y, 2),
                      0.0f)),
            203.0f * (0.21264f * pow(max(s(4 * x, 4 * y, 0), 0.0f), 2.4f) +
                      0.715145f * pow(max(s(4 * x, 4 * y, 1), 0.0f), 2.4f) +
                      0.072215f * pow(max(s(4 * x, 4 * y, 2), 0.0f), 2.4f)),
            0.2627002120112671f * f(4 * x, 4 * y, 0) + 0.6779980715188708f * f(4 * x, 4 * y, 1) +
                0.0593017164698620f * f(4 * x, 4 * y, 2),
            f(4 * x, 4 * y, 0), f(4 * x, 4 * y, 1), f(4 * x, 4 * y, 2));
        Func c = BoundaryConditions::repeat_edge(cc_, {{0, HW}, {0, HH}});
        Expr rc = c(x, y)[0], oc = c(x, y)[1], ry = c(x, y)[2], oy = c(x, y)[3];
        wrow_(x, y) = Tuple(-1e30f, 1e30f, 0.0f);
        wrow_(x, y) = Tuple(max(wrow_(x, y)[0], c(x + wx.x, y)[0]),
                            min(wrow_(x, y)[1], c(x + wx.x, y)[0]),
                            wrow_(x, y)[2] + c(x + wx.x, y)[2]);
        win_(x, y) = Tuple(-1e30f, 1e30f, 0.0f);
        win_(x, y) = Tuple(max(win_(x, y)[0], wrow_(x, y + wy.x)[0]),
                           min(win_(x, y)[1], wrow_(x, y + wy.x)[1]),
                           win_(x, y)[2] + wrow_(x, y + wy.x)[2]);
        Expr dark = win_(x, y)[2] / 25.0f < 5.0f;
        Expr edge = dark && (win_(x, y)[0] - win_(x, y)[1]) >= 12.0f;
        Expr flatm = dark && (win_(x, y)[0] - win_(x, y)[1]) < 12.0f;
        Expr gk0 = 0.0113f, gk1 = 0.0838f, gk2 = 0.6194f;
        Expr blurO = gk0 * (c(x - 1, y - 1)[1] + c(x + 1, y - 1)[1] + c(x - 1, y + 1)[1] + c(x + 1, y + 1)[1]) +
                     gk1 * (c(x, y - 1)[1] + c(x, y + 1)[1] + c(x - 1, y)[1] + c(x + 1, y)[1]) + gk2 * oc;
        Expr blurR = gk0 * (c(x - 1, y - 1)[0] + c(x + 1, y - 1)[0] + c(x - 1, y + 1)[0] + c(x + 1, y + 1)[0]) +
                     gk1 * (c(x, y - 1)[0] + c(x, y + 1)[0] + c(x - 1, y)[0] + c(x + 1, y)[0]) + gk2 * rc;
        Expr hr = oc - blurO;
        Expr hrr = rc - blurR;
        Expr fr = c(x, y)[4], fg = c(x, y)[5], fb = c(x, y)[6];
        Expr t0 = 1.660454f * fr - 0.587644f * fg - 0.07286f * fb;
        Expr t1 = -0.124448f * fr + 1.132822f * fg - 0.00837f * fb;
        Expr t2 = -0.018109f * fr - 0.100569f * fg + 1.118784f * fb;
        Expr o709 = oy > 0.05f && (t0 < -1e-3f * oy || t1 < -1e-3f * oy || t2 < -1e-3f * oy);
        Expr p0 = 1.343626f * fr - 0.282353f * fg - 0.061313f * fb;
        Expr p1 = -0.065367f * fr + 1.075915f * fg - 0.010546f * fb;
        Expr p2 = 0.002824f * fr - 0.019565f * fg + 1.016836f * fb;
        Expr oP3 = oy > 0.05f && (p0 < -1e-3f * oy || p1 < -1e-3f * oy || p2 < -1e-3f * oy);
        Expr a600 = oy > 600.0f;
        px_(x, y) = Tuple(select(edge, hr * hr, 0.0f), select(edge, hrr * hrr, 0.0f),
                          select(edge, 1.0f, 0.0f), select(flatm, hr * hr, 0.0f),
                          select(flatm, hrr * hrr, 0.0f), select(flatm, 1.0f, 0.0f),
                          select(o709, 1.0f, 0.0f), select(oP3, 1.0f, 0.0f), select(a600, 1.0f, 0.0f),
                          select(dark, 1.0f, 0.0f), oy, ry);
        rx = RDom(0, HW, "obs_rx"); ry2 = RDom(0, HH, "obs_ry");
        prow_(bx, y) = Tuple(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
        RDom ck(0, 128, "obs_ck");
        Expr pxx = bx * 128 + ck.x;
        Expr pxxOk = pxx < HW;
        prow_(bx, y) += Tuple(select(pxxOk, px_(min(pxx, HW - 1), y)[0], 0.0f), select(pxxOk, px_(min(pxx, HW - 1), y)[1], 0.0f), select(pxxOk, px_(min(pxx, HW - 1), y)[2], 0.0f), select(pxxOk, px_(min(pxx, HW - 1), y)[3], 0.0f),
select(pxxOk, px_(min(pxx, HW - 1), y)[4], 0.0f), select(pxxOk, px_(min(pxx, HW - 1), y)[5], 0.0f), select(pxxOk, px_(min(pxx, HW - 1), y)[6], 0.0f), select(pxxOk, px_(min(pxx, HW - 1), y)[7], 0.0f),
select(pxxOk, px_(min(pxx, HW - 1), y)[8], 0.0f), select(pxxOk, px_(min(pxx, HW - 1), y)[9], 0.0f), select(pxxOk, px_(min(pxx, HW - 1), y)[10], 0.0f), select(pxxOk, px_(min(pxx, HW - 1), y)[11], 0.0f));
        tot_() = Tuple(sum(prow_(0, ry2.x)[0] + prow_(1, ry2.x)[0] + prow_(2, ry2.x)[0] + prow_(3, ry2.x)[0] + prow_(4, ry2.x)[0] + prow_(5, ry2.x)[0] + prow_(6, ry2.x)[0] + prow_(7, ry2.x)[0]), sum(prow_(0, ry2.x)[1] + prow_(1, ry2.x)[1] + prow_(2, ry2.x)[1] + prow_(3, ry2.x)[1] + prow_(4, ry2.x)[1] + prow_(5, ry2.x)[1] + prow_(6, ry2.x)[1] + prow_(7, ry2.x)[1]), sum(prow_(0, ry2.x)[2] + prow_(1, ry2.x)[2] + prow_(2, ry2.x)[2] + prow_(3, ry2.x)[2] + prow_(4, ry2.x)[2] + prow_(5, ry2.x)[2] + prow_(6, ry2.x)[2] + prow_(7, ry2.x)[2]), sum(prow_(0, ry2.x)[3] + prow_(1, ry2.x)[3] + prow_(2, ry2.x)[3] + prow_(3, ry2.x)[3] + prow_(4, ry2.x)[3] + prow_(5, ry2.x)[3] + prow_(6, ry2.x)[3] + prow_(7, ry2.x)[3]), sum(prow_(0, ry2.x)[4] + prow_(1, ry2.x)[4] + prow_(2, ry2.x)[4] + prow_(3, ry2.x)[4] + prow_(4, ry2.x)[4] + prow_(5, ry2.x)[4] + prow_(6, ry2.x)[4] + prow_(7, ry2.x)[4]), sum(prow_(0, ry2.x)[5] + prow_(1, ry2.x)[5] + prow_(2, ry2.x)[5] + prow_(3, ry2.x)[5] + prow_(4, ry2.x)[5] + prow_(5, ry2.x)[5] + prow_(6, ry2.x)[5] + prow_(7, ry2.x)[5]), sum(prow_(0, ry2.x)[6] + prow_(1, ry2.x)[6] + prow_(2, ry2.x)[6] + prow_(3, ry2.x)[6] + prow_(4, ry2.x)[6] + prow_(5, ry2.x)[6] + prow_(6, ry2.x)[6] + prow_(7, ry2.x)[6]), sum(prow_(0, ry2.x)[7] + prow_(1, ry2.x)[7] + prow_(2, ry2.x)[7] + prow_(3, ry2.x)[7] + prow_(4, ry2.x)[7] + prow_(5, ry2.x)[7] + prow_(6, ry2.x)[7] + prow_(7, ry2.x)[7]), sum(prow_(0, ry2.x)[8] + prow_(1, ry2.x)[8] + prow_(2, ry2.x)[8] + prow_(3, ry2.x)[8] + prow_(4, ry2.x)[8] + prow_(5, ry2.x)[8] + prow_(6, ry2.x)[8] + prow_(7, ry2.x)[8]), sum(prow_(0, ry2.x)[9] + prow_(1, ry2.x)[9] + prow_(2, ry2.x)[9] + prow_(3, ry2.x)[9] + prow_(4, ry2.x)[9] + prow_(5, ry2.x)[9] + prow_(6, ry2.x)[9] + prow_(7, ry2.x)[9]), sum(prow_(0, ry2.x)[10] + prow_(1, ry2.x)[10] + prow_(2, ry2.x)[10] + prow_(3, ry2.x)[10] + prow_(4, ry2.x)[10] + prow_(5, ry2.x)[10] + prow_(6, ry2.x)[10] + prow_(7, ry2.x)[10]), sum(prow_(0, ry2.x)[11] + prow_(1, ry2.x)[11] + prow_(2, ry2.x)[11] + prow_(3, ry2.x)[11] + prow_(4, ry2.x)[11] + prow_(5, ry2.x)[11] + prow_(6, ry2.x)[11] + prow_(7, ry2.x)[11]));
        mrow_(bx, y) = -1e30f;
        mrow_(bx, y) = max(mrow_(bx, y), select(pxxOk, px_(min(pxx, HW - 1), y)[10], -1e30f));
        mx_() = maximum(max(max(max(mrow_(0, ry2.x), mrow_(1, ry2.x)), max(mrow_(2, ry2.x), mrow_(3, ry2.x))), max(max(mrow_(4, ry2.x), mrow_(5, ry2.x)), max(mrow_(6, ry2.x), mrow_(7, ry2.x)))));
        Expr n = max(cast<float>(HW * HH), 1.0f);
        Expr n2 = max(cast<float>(HW2 * HH2), 1.0f);
        Expr heOut = etot_()[0] / max(etot_()[2], 1.0f);
        Expr heRef = etot_()[1] / max(etot_()[2], 1.0f);
        summary(i) =
            select(i == 0, sqrt(max(heOut, 0.0f)) / max(sqrt(max(heRef, 0.0f)), 0.4f),
                   i == 1, etot_()[2] / n2, i == 2, tot_()[6] / n,
                   i == 3, tot_()[7] / n, i == 4, (tot_()[10] / n) / max(tot_()[11] / n, 0.5f), i == 5,
                   tot_()[8] / n, i == 6, mx_(), i == 7, mx_(), 0.0f);
        summary.bound(i, 0, 8);
    }

    void schedule() {
        Var xo("xo"), yo("yo"), xi("xi"), yi("yi"), b("b"), l("l");
        cc_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 8, TailStrategy::GuardWithIf);
        wrow_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 8, TailStrategy::GuardWithIf);
        wrow_.update().gpu_tile(x, y, xo, yo, xi, yi, 32, 8, TailStrategy::GuardWithIf);
        win_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 8, TailStrategy::GuardWithIf);
        win_.update().gpu_tile(x, y, xo, yo, xi, yi, 32, 8, TailStrategy::GuardWithIf);
        px_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 8, TailStrategy::GuardWithIf);
        ecc_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 8, TailStrategy::GuardWithIf);
        erow_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 8, TailStrategy::GuardWithIf);
        erow_.update().gpu_tile(x, y, xo, yo, xi, yi, 32, 8, TailStrategy::GuardWithIf);
        ewin_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 8, TailStrategy::GuardWithIf);
        ewin_.update().gpu_tile(x, y, xo, yo, xi, yi, 32, 8, TailStrategy::GuardWithIf);
        epx_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 8, TailStrategy::GuardWithIf);
        eprow_.compute_root().gpu_tile(bx, y, b, l, 8, 64);
        eprow_.update().gpu_tile(bx, y, b, l, 8, 64);
        prow_.compute_root().gpu_tile(bx, y, b, l, 8, 64);
        prow_.update().gpu_tile(bx, y, b, l, 8, 64);
        mrow_.compute_root().gpu_tile(bx, y, b, l, 8, 64);
        mrow_.update().gpu_tile(bx, y, b, l, 8, 64);
        etot_.compute_root().gpu_single_thread();
        tot_.compute_root().gpu_single_thread();
        mx_.compute_root().gpu_single_thread();
        summary.compute_root().gpu_single_thread();
    }

private:
    Var x{"x"}, y{"y"}, tx{"tx"}, bx{"bx"};
    Func cc_{"obs_cc"}, px_{"obs_px"}, tot_{"obs_tot"}, mx_{"obs_max"};
    Func win_{"obs_win"}, wrow_{"obs_wrow"};
    Func prow_{"obs_prow"}, mrow_{"obs_mrow"};
    Func ecc_{"obs_ecc"}, erow_{"obs_erow"}, ewin_{"obs_ewin"}, epx_{"obs_epx"}, eprow_{"obs_eprow"}, etot_{"obs_etot"};
    RDom rx, ry2, rb{0, 8, "obs_rb"}, ery, erb{0, 8, "obs_erb"};
};

}  // namespace

HALIDE_REGISTER_GENERATOR(SaObserve, sa_observe)
