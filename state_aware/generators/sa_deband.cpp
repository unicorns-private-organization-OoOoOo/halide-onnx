#include <cmath>
#include <string>

#include "Halide.h"

using namespace Halide;

namespace {

Expr reflectIndex(Expr i, Expr n) {
    Expr period = 2 * n;
    Expr j = ((i % period) + period) % period;
    return clamp(select(j < n, j, period - 1 - j), 0, n - 1);
}

Expr smoothstep(Expr e0, Expr e1, Expr t) {
    Expr u = clamp((t - e0) / (e1 - e0), 0.0f, 1.0f);
    return u * u * (3.0f - 2.0f * u);
}

class SaDeband : public Generator<SaDeband> {
public:
    GeneratorParam<bool> grain{"grain", false};
    Input<Buffer<float, 3>> input{"input"};
    Input<float> strength{"strength", 1.0f};
    Input<float> floor{"floor", 2.0f};
    Output<Buffer<float, 3>> output{"output"};

    void generate() {
        width_ = input.dim(0).extent();
        height_ = input.dim(1).extent();
        const float code = 1.0f / 255.0f;
        lum_(x_, y_) = 0.2627002120112671f * input(x_, y_, 0) + 0.6779980715188708f * input(x_, y_, 1) +
                       0.0593017164698620f * input(x_, y_, 2);
        v_(x_, y_) = pow(max(lum_(x_, y_), 0.0f), 1.0f / 2.4f);

        Func base, threshold;
        if (grain) {
            Func blurOne = blur(v_, 1.0f, "g1");
            high_(x_, y_) = v_(x_, y_) - blurOne(x_, y_);
            square_(x_, y_) = high_(x_, y_) * high_(x_, y_);
            Func energy = blur(square_, 8.0f, "g8");
            base = blur(v_, 1.5f, "g15");
            const float highpassGain = impulseGain(1.0f, true);
            const float baseGain = impulseGain(1.5f, false);
            Expr sigma = sqrt(max(energy(x_, y_), 0.0f)) / highpassGain;
            threshold(x_, y_) = sqrt(4.0f * code * code + 9.0f * sigma * sigma * baseGain * baseGain);
        } else {
            base = v_;
            threshold(x_, y_) = floor * code;
        }
        base_(x_, y_) = base(x_, y_);
        RDom window(-9, 19, "window");
        rowMax_(x_, y_) = maximum(base_(clamp(x_ + window, 0, width_ - 1), y_));
        rowMin_(x_, y_) = minimum(base_(clamp(x_ + window, 0, width_ - 1), y_));
        range_(x_, y_) = maximum(rowMax_(x_, clamp(y_ + window, 0, height_ - 1))) -
                         minimum(rowMin_(x_, clamp(y_ + window, 0, height_ - 1)));
        Func smooth = blur(base_, 3.0f, "g3");
        gate_(x_, y_) = (1.0f - smoothstep(threshold(x_, y_), 2.0f * threshold(x_, y_), range_(x_, y_))) * strength;
        Expr vNew = v_(x_, y_) + gate_(x_, y_) * (smooth(x_, y_) - base_(x_, y_));
        Expr yNew = pow(max(vNew, 0.0f), 2.4f);
        Expr y = lum_(x_, y_);
        Expr largest = max(input(x_, y_, 0), max(input(x_, y_, 1), input(x_, y_, 2)));
        Expr ratio = select(y > 0.0f, max(yNew, 0.0f) / max(y, 1e-30f), 0.0f);
        Expr ceiling = select(largest > 0.0f, 1.0f / largest, 1e30f);
        scale_(x_, y_) = min(ratio, max(ceiling, min(ratio, 1.0f)));
        output(x_, y_, c_) = input(x_, y_, c_) * scale_(x_, y_);

        Var xo("xo"), yo("yo"), xi("xi"), yi("yi");
        for (Func f : roots_) f.compute_root().gpu_tile(x_, y_, xo, yo, xi, yi, 32, 8, TailStrategy::GuardWithIf);
        for (Func f : {Func(v_), Func(base_), rowMax_, rowMin_, range_, gate_, scale_}) {
            f.compute_root().gpu_tile(x_, y_, xo, yo, xi, yi, 32, 8, TailStrategy::GuardWithIf);
        }
        if (grain) square_.compute_root().gpu_tile(x_, y_, xo, yo, xi, yi, 32, 8, TailStrategy::GuardWithIf);
        output.bound(c_, 0, 3).reorder(c_, x_, y_).unroll(c_).gpu_tile(x_, y_, xo, yo, xi, yi, 32, 8,
                                                                       TailStrategy::GuardWithIf);
    }

private:
    Var x_{"x"}, y_{"y"}, c_{"c"};
    Expr width_, height_;
    Func lum_{"lum"}, v_{"v"}, high_{"high"}, square_{"square"}, base_{"base"};
    Func rowMax_{"row_max"}, rowMin_{"row_min"}, range_{"range"}, gate_{"gate"}, scale_{"scale"};
    std::vector<Func> roots_;

    static float impulseGain(float sigma, bool highpass) {
        const int radius = int(4.0f * sigma + 0.5f);
        std::vector<float> taps(2 * radius + 1);
        float norm = 0.0f;
        for (int i = -radius; i <= radius; ++i) norm += taps[i + radius] = std::exp(-0.5f * i * i / (sigma * sigma));
        double sum = 0.0;
        for (int a = -radius; a <= radius; ++a) {
            for (int b = -radius; b <= radius; ++b) {
                double g = taps[a + radius] * taps[b + radius] / (norm * norm);
                double v = highpass ? ((a == 0 && b == 0) ? 1.0 - g : -g) : g;
                sum += v * v;
            }
        }
        return float(std::sqrt(sum));
    }

    Func blur(Func source, float sigma, const std::string &name) {
        const int radius = int(4.0f * sigma + 0.5f);
        float norm = 0.0f;
        for (int i = -radius; i <= radius; ++i) norm += std::exp(-0.5f * i * i / (sigma * sigma));
        RDom tap(-radius, 2 * radius + 1, name + "_tap");
        Expr o = cast<float>(tap);
        Expr weight = exp(-0.5f * o * o / (sigma * sigma)) / norm;
        Func horizontal(name + "_x"), vertical(name + "_y");
        horizontal(x_, y_) = sum(weight * source(reflectIndex(x_ + tap, width_), y_));
        vertical(x_, y_) = sum(weight * horizontal(x_, reflectIndex(y_ + tap, height_)));
        roots_.push_back(horizontal);
        roots_.push_back(vertical);
        return vertical;
    }
};

}

HALIDE_REGISTER_GENERATOR(SaDeband, sa_deband)
