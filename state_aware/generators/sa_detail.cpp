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

Expr pq_enc(Expr y) {
    Expr pm = pow(clamp(y, 0.0f, 10000.0f) / 10000.0f, 0.1593017578125f);
    return pow((0.8359375f + 18.8515625f * pm) / (1.0f + 18.6875f * pm), 78.84375f);
}

Expr pq_dec(Expr q) {
    Expr e = pow(clamp(q, 0.0f, 1.0f), 1.0f / 78.84375f);
    return 10000.0f * pow(max(e - 0.8359375f, 0.0f) / (18.8515625f - 18.6875f * e), 1.0f / 0.1593017578125f);
}

class SaDetail : public Generator<SaDetail> {
public:
    GeneratorParam<bool> pq{"pq", false};
    GeneratorParam<bool> mapped{"mapped", false};
    Input<Buffer<float, 3>> input{"input"};
    Input<float> gain{"gain", 1.6f};
    Input<Buffer<float, 2>> gain_map{"gain_map"};
    Input<float> peak_nits{"peak_nits", 1000.0f};
    Output<Buffer<float, 3>> output{"output"};

    void generate() {
        bool is_pq = pq.value();
        Var x("x"), y("y"), c("c");
        Var gx("gx"), gy("gy"), gz("gz");
        RDom row(0, input.dim(0).extent(), "row");

        Func lum("lum");
        lum(x, y) = input(x, y, 0) * 0.2627002120112671f + input(x, y, 1) * 0.6779980715188708f +
                    input(x, y, 2) * 0.0593017164698620f;

        Func sig("sig");
        if (is_pq)
            sig(x, y) = pq_enc(lum(x, y));
        else
            sig(x, y) = pow(max(lum(x, y), 0.0f), 1.0f / 2.4f);

        Func rowLow("row_low"), rowHigh("row_high");
        rowLow(y) = minimum(sig(row.x, y));
        rowHigh(y) = maximum(sig(row.x, y));
        RDom rows(0, input.dim(1).extent(), "rows");
        Func lowf("lowf"), highf("highf");
        lowf() = minimum(rowLow(rows.x));
        highf() = maximum(rowHigh(rows.x));
        Expr low = lowf();
        Expr high = highf();

        Expr W = input.dim(0).extent(), H = input.dim(1).extent();
        Expr Gx = cast<int>(rhe(cast<float>(W - 1) / 8.0f)) + 2;
        Expr Gy = cast<int>(rhe(cast<float>(H - 1) / 8.0f)) + 2;
        Expr Nz = cast<int>(rhe((high - low) / 0.04f)) + 2;

        RDom cell(-4, 9, -4, 9);
        Expr ox = 8 * gx + cell.x;
        Expr oy = 8 * gy + cell.y;
        Expr cx = clamp(ox, 0, W - 1);
        Expr cy = clamp(oy, 0, H - 1);
        Expr sxy = sig(cx, cy);
        Expr hit = (ox >= 0) && (ox < W) && (oy >= 0) && (oy < H) &&
                   (cast<int>(rhe(cast<float>(cy) / 8.0f)) == gy) &&
                   (cast<int>(rhe(cast<float>(cx) / 8.0f)) == gx) &&
                   (cast<int>(rhe((sxy - low) / 0.04f)) == gz);

        Func vals("vals"), wgts("wgts");
        vals(gx, gy, gz) = sum(select(hit, sxy, 0.0f));
        wgts(gx, gy, gz) = sum(select(hit, 1.0f, 0.0f));

        Func bx("bx"), by("by"), bz("bz");
        Func wx("wx"), wy("wy"), wz("wz");
        const int kMaxZ = 28;
        RDom rk1(-4, 9);
        Expr k1 = gauss(rk1, 1.0f, 4);
        bx(gx, gy, gz) = sum(k1 * vals(refl(gx + rk1, Gx), gy, gz));
        by(gx, gy, gz) = sum(k1 * bx(gx, refl(gy + rk1, Gy), gz));
        bz(gx, gy, gz) = sum(k1 * by(gx, gy, clamp(refl(gz + rk1, Nz), 0, kMaxZ - 1)));
        wx(gx, gy, gz) = sum(k1 * wgts(refl(gx + rk1, Gx), gy, gz));
        wy(gx, gy, gz) = sum(k1 * wx(gx, refl(gy + rk1, Gy), gz));
        wz(gx, gy, gz) = sum(k1 * wy(gx, gy, clamp(refl(gz + rk1, Nz), 0, kMaxZ - 1)));

        Func sV("sV"), sW("sW");
        Expr fx = clamp(cast<float>(x) / 8.0f, 0.0f, cast<float>(Gx - 1));
        Expr fy = clamp(cast<float>(y) / 8.0f, 0.0f, cast<float>(Gy - 1));
        Expr fz = clamp((sig(x, y) - low) / 0.04f, 0.0f, cast<float>(Nz - 1));
        Expr x0 = cast<int>(floor(fx)), y0 = cast<int>(floor(fy)), z0 = clamp(cast<int>(floor(fz)), 0, kMaxZ - 1);
        Expr tx = fx - cast<float>(x0), ty = fy - cast<float>(y0), tz = fz - cast<float>(z0);
        Expr x1 = min(x0 + 1, Gx - 1), y1 = min(y0 + 1, Gy - 1), z1 = clamp(min(z0 + 1, Nz - 1), 0, kMaxZ - 1);
        sV(x, y) = bz(x0, y0, z0) * (1 - tx) * (1 - ty) * (1 - tz) +
                   bz(x1, y0, z0) * tx * (1 - ty) * (1 - tz) +
                   bz(x0, y1, z0) * (1 - tx) * ty * (1 - tz) +
                   bz(x1, y1, z0) * tx * ty * (1 - tz) +
                   bz(x0, y0, z1) * (1 - tx) * (1 - ty) * tz +
                   bz(x1, y0, z1) * tx * (1 - ty) * tz +
                   bz(x0, y1, z1) * (1 - tx) * ty * tz +
                   bz(x1, y1, z1) * tx * ty * tz;
        sW(x, y) = wz(x0, y0, z0) * (1 - tx) * (1 - ty) * (1 - tz) +
                   wz(x1, y0, z0) * tx * (1 - ty) * (1 - tz) +
                   wz(x0, y1, z0) * (1 - tx) * ty * (1 - tz) +
                   wz(x1, y1, z0) * tx * ty * (1 - tz) +
                   wz(x0, y0, z1) * (1 - tx) * (1 - ty) * tz +
                   wz(x1, y0, z1) * tx * (1 - ty) * tz +
                   wz(x0, y1, z1) * (1 - tx) * ty * tz +
                   wz(x1, y1, z1) * tx * ty * tz;

        Func base("base");
        base(x, y) = sV(x, y) / max(sW(x, y), 1e-12f);
        Func detail("detail");
        detail(x, y) = sig(x, y) - base(x, y);

        Func dx("dx"), dy("dy");
        RDom rk7(-3, 7);
        Expr k7 = gauss(rk7, 0.7f, 3);
        dx(x, y) = sum(k7 * detail(refl(x + rk7, W), y));
        dy(x, y) = sum(k7 * dx(x, refl(y + rk7, H)));

        float floorv = is_pq ? (1.0f / 1023.0f) : (1.0f / 255.0f);
        Expr u = clamp((abs(dy(x, y)) - floorv) / floorv, 0.0f, 1.0f);
        Func ramp("ramp");
        ramp(x, y) = u * u * (3.0f - 2.0f * u);
        Func snew("snew");
        if (mapped.value())
            snew(x, y) = base(x, y) + detail(x, y) * (1.0f + (gain_map(x, y) - 1.0f) * ramp(x, y));
        else
            snew(x, y) = base(x, y) + detail(x, y) * (1.0f + (gain - 1.0f) * ramp(x, y));

        Func ynew("ynew");
        if (is_pq)
            ynew(x, y) = pq_dec(snew(x, y));
        else
            ynew(x, y) = pow(clamp(snew(x, y), 0.0f, 1.0f), 2.4f);
        const Expr chlim = is_pq ? Expr(peak_nits) : Expr(1.0f);
        Func lrg("lrg");
        lrg(x, y) = max(max(input(x, y, 0), input(x, y, 1)), input(x, y, 2));
        Expr ratio = select(lum(x, y) > 0.0f, max(ynew(x, y), 0.0f) / max(lum(x, y), 1e-30f), 0.0f);
        Expr channelCeiling = select(lrg(x, y) > 0.0f, chlim / lrg(x, y), 1e30f);
        output(x, y, c) = input(x, y, c) * min(ratio, max(channelCeiling, min(ratio, 1.0f)));

        Var xo, yo, xi, yi;
        output.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4);
        sig.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4);
        lum.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4);
        Var t("t"), ti("ti");
        rowLow.compute_root().gpu_tile(y, t, ti, 64);
        rowHigh.compute_root().gpu_tile(y, t, ti, 64);
        lowf.compute_root().gpu_single_thread();
        highf.compute_root().gpu_single_thread();
        vals.compute_root().gpu_tile(gx, gy, xo, yo, xi, yi, 8, 8).gpu_blocks(gz);
        wgts.compute_root().gpu_tile(gx, gy, xo, yo, xi, yi, 8, 8).gpu_blocks(gz);
        bx.compute_root().gpu_tile(gx, gy, xo, yo, xi, yi, 8, 8).gpu_blocks(gz);
        by.compute_root().gpu_tile(gx, gy, xo, yo, xi, yi, 8, 8).gpu_blocks(gz);
        bz.compute_root().gpu_tile(gx, gy, xo, yo, xi, yi, 8, 8).gpu_blocks(gz);
        wx.compute_root().gpu_tile(gx, gy, xo, yo, xi, yi, 8, 8).gpu_blocks(gz);
        wy.compute_root().gpu_tile(gx, gy, xo, yo, xi, yi, 8, 8).gpu_blocks(gz);
        wz.compute_root().gpu_tile(gx, gy, xo, yo, xi, yi, 8, 8).gpu_blocks(gz);
        sV.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4);
        sW.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4);
        base.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4);
        detail.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4);
        dx.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4);
        dy.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4);
        ramp.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4);
        snew.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4);
        ynew.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 4);
    }
};

}  // namespace

HALIDE_REGISTER_GENERATOR(SaDetail, sa_detail)
