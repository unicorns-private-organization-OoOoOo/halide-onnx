#include "Halide.h"

using namespace Halide;

namespace {

const float kM[3][3] = {{0.6274038959346990f, 0.3292830383778837f, 0.0433130656874172f},
                        {0.0690972893582321f, 0.9195403950754588f, 0.0113623155663091f},
                        {0.0163914388751503f, 0.0880133078772258f, 0.8955952532476239f}};

class SaLinearize : public Generator<SaLinearize> {
public:
    Input<Buffer<uint16_t, 3>> gbr{"gbr"};
    Output<Buffer<float, 3>> output{"output"};

    void generate() {
        Func code("code");
        code(x, y, c) = pow(clamp(cast<float>(gbr(x, y, c)) / 65280.0f, 0.0f, 1.0f), 2.4f);
        Expr r = code(x, y, 2), g = code(x, y, 0), b = code(x, y, 1);
        output(x, y, c) = clamp(select(c == 0, kM[0][0] * r + kM[0][1] * g + kM[0][2] * b,
                                       c == 1, kM[1][0] * r + kM[1][1] * g + kM[1][2] * b,
                                       kM[2][0] * r + kM[2][1] * g + kM[2][2] * b),
                                0.0f, 1.0f);
        Var xo, yo, xi, yi;
        output.bound(c, 0, 3).reorder(c, x, y).unroll(c).gpu_tile(x, y, xo, yo, xi, yi, 32, 8, TailStrategy::GuardWithIf);
    }

private:
    Var x{"x"}, y{"y"}, c{"c"};
};

class SaEncodePq : public Generator<SaEncodePq> {
public:
    Input<Buffer<float, 3>> nits{"nits"};
    Output<Buffer<uint16_t, 3>> gbr{"gbr"};

    void generate() {
        Expr channel = select(c == 0, 1, c == 1, 2, 0);
        Expr p = pow(clamp(nits(x, y, channel), 0.0f, 10000.0f) / 10000.0f, 0.1593017578125f);
        Expr q = pow((0.8359375f + 18.8515625f * p) / (1.0f + 18.6875f * p), 78.84375f);
        gbr(x, y, c) = cast<uint16_t>(clamp(round(q * 1023.0f), 0.0f, 1023.0f)) * cast<uint16_t>(64);
        Var xo, yo, xi, yi;
        gbr.bound(c, 0, 3).reorder(c, x, y).unroll(c).gpu_tile(x, y, xo, yo, xi, yi, 32, 8, TailStrategy::GuardWithIf);
    }

private:
    Var x{"x"}, y{"y"}, c{"c"};
};

}

HALIDE_REGISTER_GENERATOR(SaLinearize, sa_linearize)
HALIDE_REGISTER_GENERATOR(SaEncodePq, sa_encode_pq)
