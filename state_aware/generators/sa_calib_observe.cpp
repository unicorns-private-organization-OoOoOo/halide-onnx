#include <limits>

#include "Halide.h"

using namespace Halide;

namespace {

class SaGammaReference : public Generator<SaGammaReference> {
public:
    Input<Buffer<uint16_t, 3>> gbr{"gbr"};
    Output<Buffer<float, 3>> gamma{"gamma"};

    void generate() {
        Expr g = gbr(x, y, 0), b = gbr(x, y, 1), r = gbr(x, y, 2);
        Expr code = select(c == 0, r, c == 1, g, b);
        gamma(x, y, c) = clamp(cast<float>(code) / 65280.0f, 0.0f, 1.0f);
        Var xo, yo, xi, yi;
        gamma.bound(c, 0, 3).reorder(c, x, y).unroll(c).gpu_tile(x, y, xo, yo, xi, yi, 32, 8, TailStrategy::GuardWithIf);
    }

private:
    Var x{"x"}, y{"y"}, c{"c"};
};

class SaChromaObserve : public Generator<SaChromaObserve> {
public:
    Input<Buffer<float, 3>> formed{"formed"};
    Input<Buffer<float, 3>> source{"source"};
    Output<Buffer<float, 1>> summary{"summary"};

    void generate() {
        Var i("i");
        Expr W = formed.dim(0).extent(), H = formed.dim(1).extent();
        Expr HW = (W + 3) / 4, HH = (H + 3) / 4, NB = (HW + 127) / 128;
        Func f = BoundaryConditions::repeat_edge(formed);
        Func s = BoundaryConditions::repeat_edge(source);

        auto radius = [](Expr r, Expr g, Expr b) {
            Expr X = 0.636958048f * r + 0.144616904f * g + 0.168880975f * b;
            Expr Y = 0.262700212f * r + 0.677998072f * g + 0.059301716f * b;
            Expr Z = 0.028072693f * g + 1.060985058f * b;
            Expr d = X + 15.0f * Y + 3.0f * Z;
            Expr sd = select(d > 0.0f, d, 1.0f);
            Expr du = 4.0f * X / sd - 0.19783000664282654f, dv = 9.0f * Y / sd - 0.46831999493876675f;
            return Tuple(Y, select(d > 0.0f && Y > 0.0f, sqrt(du * du + dv * dv), 0.0f));
        };

        Tuple src = radius(s(4 * x, 4 * y, 0), s(4 * x, 4 * y, 1), s(4 * x, 4 * y, 2));
        Tuple out = radius(f(4 * x, 4 * y, 0), f(4 * x, 4 * y, 1), f(4 * x, 4 * y, 2));
        Expr mask = src[0] * 203.0f > 1.0f && src[1] > 0.005f;
        Expr neutral = out[0] <= 1.0f || out[1] <= 0.0025f;
        px_(x, y) = Tuple(select(mask, 1.0f, 0.0f), select(mask, src[1], 0.0f), select(mask, out[1], 0.0f),
                          select(mask && neutral, 1.0f, 0.0f), select(mask, out[1] * out[1], 0.0f));

        RDom ck(0, 128, "chr_ck");
        Expr xx = bx * 128 + ck.x;
        Expr ok = xx < HW;
        Expr xc = min(xx, HW - 1);
        prow_(bx, y) = Tuple(0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
        prow_(bx, y) = Tuple(prow_(bx, y)[0] + select(ok, px_(xc, y)[0], 0.0f),
                             prow_(bx, y)[1] + select(ok, px_(xc, y)[1], 0.0f),
                             prow_(bx, y)[2] + select(ok, px_(xc, y)[2], 0.0f),
                             prow_(bx, y)[3] + select(ok, px_(xc, y)[3], 0.0f),
                             prow_(bx, y)[4] + select(ok, px_(xc, y)[4], 0.0f));

        RDom ry(0, HH, "chr_ry");
        pcol_(bx) = Tuple(0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
        pcol_(bx) = Tuple(pcol_(bx)[0] + prow_(bx, ry.x)[0], pcol_(bx)[1] + prow_(bx, ry.x)[1],
                          pcol_(bx)[2] + prow_(bx, ry.x)[2], pcol_(bx)[3] + prow_(bx, ry.x)[3],
                          pcol_(bx)[4] + prow_(bx, ry.x)[4]);

        RDom rb(0, NB, "chr_rb");
        tot_() = Tuple(0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
        tot_() = Tuple(tot_()[0] + pcol_(rb.x)[0], tot_()[1] + pcol_(rb.x)[1], tot_()[2] + pcol_(rb.x)[2],
                       tot_()[3] + pcol_(rb.x)[3], tot_()[4] + pcol_(rb.x)[4]);

        Expr m = tot_()[0];
        Expr nan = Expr(std::numeric_limits<float>::quiet_NaN());
        Expr has = m > 0.0f;
        Expr sm = max(m, 1.0f);
        Expr n = cast<float>(HW * HH);
        summary(i) = select(i == 3, m / n,
                            !has, nan,
                            i == 0, tot_()[1] / sm,
                            i == 1, tot_()[2] / sm,
                            i == 2, tot_()[2] / max(tot_()[1], 1e-30f),
                            i == 4, tot_()[3] / sm,
                            sqrt(tot_()[4] / sm));
        summary.bound(i, 0, 6);
    }

    void schedule() {
        Var b("b"), l("l");
        prow_.compute_root().gpu_tile(bx, y, b, l, 8, 64, TailStrategy::GuardWithIf);
        prow_.update().gpu_tile(bx, y, b, l, 8, 64, TailStrategy::GuardWithIf);
        pcol_.compute_root().gpu_tile(bx, b, l, 64, TailStrategy::GuardWithIf);
        pcol_.update().gpu_tile(bx, b, l, 64, TailStrategy::GuardWithIf);
        tot_.compute_root().gpu_single_thread();
        tot_.update().gpu_single_thread();
        summary.compute_root().gpu_single_thread();
    }

private:
    Var x{"x"}, y{"y"}, bx{"bx"};
    Func px_{"chr_px"}, prow_{"chr_prow"}, pcol_{"chr_pcol"}, tot_{"chr_tot"};
};

}

HALIDE_REGISTER_GENERATOR(SaGammaReference, sa_gamma_reference)
HALIDE_REGISTER_GENERATOR(SaChromaObserve, sa_chroma_observe)
