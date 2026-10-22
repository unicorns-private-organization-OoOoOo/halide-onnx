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
        Expr HW = (W + 1) / 2, HH = (H + 1) / 2;

        cc_(x, y) = Tuple(
            pqEnc(203.0f * pow(max(0.2627002120112671f * s(2 * x, 2 * y, 0) +
                                     0.6779980715188708f * s(2 * x, 2 * y, 1) +
                                     0.0593017164698620f * s(2 * x, 2 * y, 2),
                                 0.0f),
                             2.4f)),
            pqEnc(max(0.2627002120112671f * f(2 * x, 2 * y, 0) + 0.6779980715188708f * f(2 * x, 2 * y, 1) +
                          0.0593017164698620f * f(2 * x, 2 * y, 2),
                      0.0f)),
            0.2627002120112671f * s(2 * x, 2 * y, 0) + 0.6779980715188708f * s(2 * x, 2 * y, 1) +
                0.0593017164698620f * s(2 * x, 2 * y, 2),
            0.2627002120112671f * f(2 * x, 2 * y, 0) + 0.6779980715188708f * f(2 * x, 2 * y, 1) +
                0.0593017164698620f * f(2 * x, 2 * y, 2),
            f(2 * x, 2 * y, 0), f(2 * x, 2 * y, 1), f(2 * x, 2 * y, 2));
        Func c = BoundaryConditions::repeat_edge(cc_, {{0, HW}, {0, HH}});
        Expr sg = c(x, y)[2];
        Expr ryn = 203.0f * pow(max(sg, 0.0f), 2.4f);
        Expr rc = c(x, y)[0], oc = c(x, y)[1], ry = ryn, oy = c(x, y)[3];
        Expr loc = max(max(abs(rc - c(x - 1, y)[0]), abs(rc - c(x + 1, y)[0])),
                       max(abs(rc - c(x, y - 1)[0]), abs(rc - c(x, y + 1)[0])));
        Expr dark = ry < 5.0f;
        Expr edge = dark && loc > 12.0f;
        Expr flatm = dark && loc <= 12.0f;
        Expr hr = oc - (c(x - 1, y)[1] + c(x + 1, y)[1] + c(x, y - 1)[1] + c(x, y + 1)[1]) * 0.25f;
        Expr hrr = rc - (c(x - 1, y)[0] + c(x + 1, y)[0] + c(x, y - 1)[0] + c(x, y + 1)[0]) * 0.25f;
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
        RDom red(0, HW, 0, HH, "obs_red");
        tot_() = Tuple(sum(px_(red.x, red.y)[0]), sum(px_(red.x, red.y)[1]), sum(px_(red.x, red.y)[2]),
                       sum(px_(red.x, red.y)[3]), sum(px_(red.x, red.y)[4]), sum(px_(red.x, red.y)[5]),
                       sum(px_(red.x, red.y)[6]), sum(px_(red.x, red.y)[7]), sum(px_(red.x, red.y)[8]),
                       sum(px_(red.x, red.y)[9]), sum(px_(red.x, red.y)[10]), sum(px_(red.x, red.y)[11]));
        RDom all(0, HW, 0, HH, "obs_max");
        mx_() = maximum(px_(all.x, all.y)[10]);
        Expr n = max(cast<float>(HW * HH), 1.0f);
        Expr eOut = tot_()[0] / max(tot_()[2], 1.0f);
        Expr eRef = tot_()[1] / max(tot_()[2], 1.0f);
        Expr fOut = tot_()[3] / max(tot_()[5], 1.0f);
        Expr fRef = tot_()[4] / max(tot_()[5], 1.0f);
        summary(i) =
            select(i == 0, sqrt(max(eOut, 0.0f)) / max(sqrt(max(eRef, 0.0f)), 0.4f),
                   i == 1, sqrt(max(fOut, 0.0f)) / max(sqrt(max(fRef, 0.0f)), 0.4f), i == 2, tot_()[6] / n,
                   i == 3, tot_()[7] / n, i == 4, (tot_()[10] / n) / max(tot_()[11] / n, 0.5f), i == 5,
                   tot_()[8] / n, i == 6, mx_(), 0.0f);
        summary.bound(i, 0, 8);
    }

    void schedule() {
        Var xo("xo"), yo("yo"), xi("xi"), yi("yi");
        cc_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 8, TailStrategy::GuardWithIf);
        px_.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 8, TailStrategy::GuardWithIf);
        tot_.compute_root().gpu_single_thread();
        mx_.compute_root().gpu_single_thread();
        summary.compute_root().gpu_single_thread();
    }

private:
    Var x{"x"}, y{"y"};
    Func cc_{"obs_cc"}, px_{"obs_px"}, tot_{"obs_tot"}, mx_{"obs_max"};
};

}  // namespace

HALIDE_REGISTER_GENERATOR(SaObserve, sa_observe)
