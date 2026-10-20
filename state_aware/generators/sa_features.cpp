#include <Halide.h>

using namespace Halide;

namespace {
class SaFeatures : public Generator<SaFeatures> {
public:
    Input<Buffer<float, 3>> input{"input"};
    Input<Buffer<float, 3>> source{"source"};
    Output<Buffer<float, 3>> features{"features"};

    void generate() {
        Var gx("gx"), gy("gy"), gc("gc");
        Var xo("xo"), yo("yo"), xi("xi"), yi("yi");
        Expr W = input.dim(0).extent(), H = input.dim(1).extent();
        Func in = BoundaryConditions::repeat_edge(input);

        Func vc("vc");
        vc(x_, y_) = enc(lin(in(x_, y_, 0), in(x_, y_, 1), in(x_, y_, 2)));

        Expr x0 = cast<int>(floor(cast<float>(gx) * cast<float>(W) / 120.0f));
        Expr x1 = cast<int>(floor(cast<float>(gx + 1) * cast<float>(W) / 120.0f));
        Expr y00 = cast<int>(floor(cast<float>(gy) * cast<float>(H) / 68.0f));
        Expr y11 = cast<int>(floor(cast<float>(gy + 1) * cast<float>(H) / 68.0f));
        Expr yStart = (y00 + 1) / 2 * 2;
        RDom ry(0, H / 136 + 2, "row");
        Expr py = clamp(yStart + 2 * ry.x, 0, H - 1);
        Expr inY = yStart + 2 * ry.x < y11;
        Expr sxp = clamp(2 * x_, 0, W - 1);
        auto at = [&](int dx, int dy) { return vc(clamp(sxp + dx, 0, W - 1), clamp(py + dy, 0, H - 1)); };
        Expr c = at(0, 0);
        Expr box = (at(-1, -1) + at(0, -1) + at(1, -1) + at(-1, 0) + c + at(1, 0) + at(-1, 1) + at(0, 1) + at(1, 1)) / 9.0f;
        Expr sx = -at(-1, -1) - 2.0f * at(-1, 0) - at(-1, 1) + at(1, -1) + 2.0f * at(1, 0) + at(1, 1);
        Expr sy = -at(-1, -1) - 2.0f * at(0, -1) - at(1, -1) + at(-1, 1) + 2.0f * at(0, 1) + at(1, 1);
        Expr blur = (at(-1, -1) + 2.0f * at(0, -1) + at(1, -1) + 2.0f * at(-1, 0) + 4.0f * c + 2.0f * at(1, 0) +
                     at(-1, 1) + 2.0f * at(0, 1) + at(1, 1)) / 16.0f;
        Expr grain = c - blur;
        Expr r = input(sxp, py, 0), g = input(sxp, py, 1), b = input(sxp, py, 2);
        Expr yl = lin(r, g, b);
        Expr s = enc(lin(source(sxp, py, 0), source(sxp, py, 1), source(sxp, py, 2)));
        Expr sat = max(max(r, g), b) / max(yl, 1e-30f);
        Expr yp = max(yl, 0.0f);
        Expr y5 = yp * yp * yp * yp * yp;
        auto keep = [&](Expr e) { return select(inY, e, 0.0f); };
        Func cols("cols");
        cols(x_, gy) = Tuple(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1e30f, -1e30f);
        cols(x_, gy) = Tuple(cols(x_, gy)[0] + keep(c), cols(x_, gy)[1] + keep(s), cols(x_, gy)[2] + keep(c * c),
                             cols(x_, gy)[3] + keep(abs(c - box)), cols(x_, gy)[4] + keep(sqrt(sx * sx + sy * sy)),
                             cols(x_, gy)[5] + keep(grain), cols(x_, gy)[6] + keep(grain * grain),
                             cols(x_, gy)[7] + keep(sat), cols(x_, gy)[8] + keep(y5),
                             min(cols(x_, gy)[9], select(inY, c, 1e30f)), max(cols(x_, gy)[10], select(inY, c, -1e30f)));

        Expr xStart = (x0 + 1) / 2;
        RDom rx(0, W / 240 + 2, "col");
        Expr px = min(xStart + rx.x, (W - 1) / 2);
        Expr inX = 2 * (xStart + rx.x) < x1;
        Func cells("cells");
        cells(gx, gy) = Tuple(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1e30f, -1e30f);
        std::vector<Expr> next;
        for (int k = 0; k < 9; ++k) next.push_back(cells(gx, gy)[k] + select(inX, cols(px, gy)[k], 0.0f));
        next.push_back(min(cells(gx, gy)[9], select(inX, cols(px, gy)[9], 1e30f)));
        next.push_back(max(cells(gx, gy)[10], select(inX, cols(px, gy)[10], -1e30f)));
        cells(gx, gy) = Tuple(next);

        Expr area = max(cast<float>((x1 - 2 * xStart + 1) / 2) * cast<float>((y11 - yStart + 1) / 2), 1.0f);
        Func means("means");
        std::vector<Expr> m;
        for (int k = 0; k < 9; ++k) m.push_back(cells(gx, gy)[k] / area);
        m.push_back(cells(gx, gy)[10] - cells(gx, gy)[9]);
        m.push_back(cells(gx, gy)[0]);
        m.push_back(cells(gx, gy)[8]);
        means(gx, gy) = Tuple(m);
        RDom all(0, 120, 0, 68, "all");
        Func frame("frame");
        frame() = Tuple(0.0f, 0.0f);
        frame() = Tuple(frame()[0] + means(all.x, all.y)[10], frame()[1] + means(all.x, all.y)[11]);
        Expr total = cast<float>((W + 1) / 2) * cast<float>((H + 1) / 2);
        Expr mean = means(gx, gy)[0];
        Expr grainMean = means(gx, gy)[5];
        features(gx, gy, gc) =
            select(gc == 0, mean, gc == 1, means(gx, gy)[1], gc == 2, sqrt(max(means(gx, gy)[2] - mean * mean, 0.0f)),
                   gc == 3, means(gx, gy)[3], gc == 4, means(gx, gy)[4],
                   gc == 5, sqrt(max(means(gx, gy)[6] - grainMean * grainMean, 0.0f)), gc == 6, means(gx, gy)[9],
                   gc == 7, means(gx, gy)[7], gc == 8, means(gx, gy)[8], gc == 9, frame()[0] / total,
                   gc == 10, frame()[1] / total, 0.0f);

        features.bound(gx, 0, 120).bound(gy, 0, 68).bound(gc, 0, 16);
        vc.compute_root().gpu_tile(x_, y_, xo, yo, xi, yi, 32, 8, TailStrategy::GuardWithIf);
        cols.compute_root().gpu_tile(x_, gy, xo, yo, xi, yi, 128, 1, TailStrategy::GuardWithIf);
        cols.update().gpu_tile(x_, gy, xo, yo, xi, yi, 128, 1, TailStrategy::GuardWithIf);
        cells.compute_root().gpu_tile(gx, gy, xo, yo, xi, yi, 8, 8);
        cells.update().gpu_tile(gx, gy, xo, yo, xi, yi, 8, 8);
        means.compute_root().gpu_tile(gx, gy, xo, yo, xi, yi, 8, 8);
        frame.compute_root().gpu_single_thread();
        frame.update().gpu_single_thread();
        features.compute_root().gpu_tile(gx, gy, xo, yo, xi, yi, 16, 8).gpu_blocks(gc);
    }

private:
    Var x_{"x"}, y_{"y"};
    static Expr lin(Expr r, Expr g, Expr b) {
        return r * 0.2627002120112671f + g * 0.6779980715188708f + b * 0.0593017164698620f;
    }
    static Expr enc(Expr y) { return pow(max(y, 0.0f), 1.0f / 2.4f); }
};
}

HALIDE_REGISTER_GENERATOR(SaFeatures, sa_features)
