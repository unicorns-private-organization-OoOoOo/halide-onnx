#include <Halide.h>

using namespace Halide;

namespace {
class SaApplyControl : public Generator<SaApplyControl> {
public:
    Input<Buffer<float, 3>> input{"input"};
    Input<Buffer<float, 3>> control{"control"};
    Output<Buffer<float, 2>> gain_map{"gain_map"};

    void generate() {
        Var x("x"), y("y");
        Var xo("xo"), yo("yo"), xi("xi"), yi("yi");
        Expr W = cast<float>(input.dim(0).extent()), H = cast<float>(input.dim(1).extent());
        Expr fx = (cast<float>(x) + 0.5f) * 120.0f / W - 0.5f;
        Expr fy = (cast<float>(y) + 0.5f) * 68.0f / H - 0.5f;
        Expr x0 = clamp(cast<int>(floor(fx)), 0, 119), y0 = clamp(cast<int>(floor(fy)), 0, 67);
        Expr x1 = min(x0 + 1, 119), y1 = min(y0 + 1, 67);
        Expr tx = clamp(fx - cast<float>(x0), 0.0f, 1.0f), ty = clamp(fy - cast<float>(y0), 0.0f, 1.0f);
        Expr g = control(x0, y0, 0) * (1 - tx) * (1 - ty) + control(x1, y0, 0) * tx * (1 - ty) +
                 control(x0, y1, 0) * (1 - tx) * ty + control(x1, y1, 0) * tx * ty;
        gain_map(x, y) = 1.0f + clamp(g, 0.0f, 1.0f) * (2.0f - 1.0f);
        gain_map.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 32, 8);
    }
};
}

HALIDE_REGISTER_GENERATOR(SaApplyControl, sa_apply_control)
