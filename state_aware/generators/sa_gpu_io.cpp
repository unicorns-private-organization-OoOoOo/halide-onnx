#include <array>
#include <cmath>

#include "Halide.h"

using namespace Halide;

namespace {

const float kM[3][3] = {{0.6274038959346990f, 0.3292830383778837f, 0.0433130656874172f},
                        {0.0690972893582321f, 0.9195403950754588f, 0.0113623155663091f},
                        {0.0163914388751503f, 0.0880133078772258f, 0.8955952532476239f}};

constexpr float kPqM1 = 0.1593017578125f;
constexpr float kPqM2 = 78.84375f;
constexpr float kPqC1 = 0.8359375f;
constexpr float kPqC2 = 18.8515625f;
constexpr float kPqC3 = 18.6875f;

constexpr float kBt2020Kr = 0.2627f;
constexpr float kBt2020Kg = 0.6780f;
constexpr float kBt2020Kb = 0.0593f;

std::array<float, 8> bicubicWeights(int scale, bool left = false) {
    const std::array<double, 8> weights = left
        ? std::array<double, 8>{-3.0 / 80, 0.0, 23.0 / 80, 0.5, 23.0 / 80, 0.0, -3.0 / 80, 0.0}
        : std::array<double, 8>{-9.0 / 640, -27.0 / 640, 77.0 / 640, 279.0 / 640,
                               279.0 / 640, 77.0 / 640, -27.0 / 640, -9.0 / 640};
    std::array<float, 8> result{};
    double error = 0.0;
    for (size_t i = 0; i < weights.size(); ++i) {
        const double value = weights[i] * scale + error;
        const long quantized = std::lround(value);
        error = value - quantized;
        result[i] = static_cast<float>(quantized) / scale;
    }
    return result;
}

template <typename T, int Shift>
class SaYuvLinearize : public Generator<SaYuvLinearize<T, Shift>> {
public:
    GeneratorParam<bool> pq_decode{"pq_decode", false};
    GeneratorInput<Buffer<T, 2>> y{"y"};
    GeneratorInput<Buffer<T, 2>> uv{"uv"};
    GeneratorInput<bool> full_range{"full_range"};
    GeneratorInput<Buffer<int32_t, 2>> luma_x_index{"luma_x_index"};
    GeneratorInput<Buffer<float, 2>> luma_x_weight{"luma_x_weight"};
    GeneratorInput<Buffer<int32_t, 2>> luma_y_index{"luma_y_index"};
    GeneratorInput<Buffer<float, 2>> luma_y_weight{"luma_y_weight"};
    GeneratorInput<Buffer<int32_t, 2>> chroma_x_index{"chroma_x_index"};
    GeneratorInput<Buffer<float, 2>> chroma_x_weight{"chroma_x_weight"};
    GeneratorInput<Buffer<int32_t, 2>> chroma_y_index{"chroma_y_index"};
    GeneratorInput<Buffer<float, 2>> chroma_y_weight{"chroma_y_weight"};
    GeneratorInput<int32_t> luma_row_min{"luma_row_min"};
    GeneratorInput<int32_t> luma_row_max{"luma_row_max"};
    GeneratorInput<int32_t> chroma_row_min{"chroma_row_min"};
    GeneratorInput<int32_t> chroma_row_max{"chroma_row_max"};
    GeneratorOutput<Buffer<float, 3>> output{"output"};

    void generate() {
        const float depthScale = Shift ? 4.0f : 1.0f;
        const float maxCode = Shift ? 1023.0f : 255.0f;

        const Expr lumaMin = y.dim(0).min();
        const Expr lumaMax = y.dim(0).min() + y.dim(0).extent() - 1;
        const Expr pairMax = uv.dim(0).extent() / 2 - 1;

        RDom lx(0, luma_x_index.dim(0).extent(), "luma_x_taps");
        const Expr lumaColumn = clamp(luma_x_index(lx, x_), lumaMin, lumaMax);
        lumaH_(x_, r_) = sum(luma_x_weight(lx, x_) * cast<float>(y(lumaColumn, r_) >> Shift), "luma_h_sum");

        RDom cx(0, chroma_x_index.dim(0).extent(), "chroma_x_taps");
        const Expr chromaColumn = uv.dim(0).min() + 2 * clamp(chroma_x_index(cx, x_), 0, pairMax) + c_;
        chromaH_(x_, r_, c_) =
            sum(chroma_x_weight(cx, x_) * cast<float>(uv(chromaColumn, r_) >> Shift), "chroma_h_sum");

        RDom ly(0, luma_y_index.dim(0).extent(), "luma_y_taps");
        const Expr lumaRow = clamp(luma_y_index(ly, v_), luma_row_min, luma_row_max);
        luma_(x_, v_) = sum(luma_y_weight(ly, v_) * lumaH_(x_, lumaRow), "luma_v_sum");

        RDom cy(0, chroma_y_index.dim(0).extent(), "chroma_y_taps");
        const Expr chromaRow = clamp(chroma_y_index(cy, v_), chroma_row_min, chroma_row_max);
        chroma_(x_, v_, c_) = sum(chroma_y_weight(cy, v_) * chromaH_(x_, chromaRow, c_), "chroma_v_sum");

        const Expr full = full_range;
        const Expr lumaOffset = select(full, 0.0f, 16.0f * depthScale);
        const Expr lumaScale = select(full, 1.0f / maxCode, 1.0f / (219.0f * depthScale));
        const Expr chromaScale = select(full, 1.0f / maxCode, 1.0f / (224.0f * depthScale));
        const Expr luma = (luma_(x_, v_) - lumaOffset) * lumaScale;
        const Expr cb = (chroma_(x_, v_, 0) - 128.0f * depthScale) * chromaScale;
        const Expr cr = (chroma_(x_, v_, 1) - 128.0f * depthScale) * chromaScale;
        if (pq_decode) {
            const Expr prime = select(c_ == 0, luma + 1.4746f * cr,
                                      c_ == 1, luma - 0.1645531268f * cb - 0.5713531268f * cr,
                                      luma + 1.8814f * cb);
            const Expr code = clamp(round(prime * 65280.0f), 0.0f, 65280.0f) / 65280.0f;
            const Expr p = pow(code, 1.0f / kPqM2);
            output(x_, v_, c_) = 10000.0f * pow(max(p-kPqC1,0.0f)/(kPqC2-kPqC3*p),1.0f/kPqM1);
        } else {
            const Expr prime = select(c_ == 0, luma + 1.5748f * cr,
                                      c_ == 1, luma - 0.1873242729f * cb - 0.4681242729f * cr,
                                      luma + 1.8556f * cb);
            linear_(x_, v_, c_) = pow(clamp(round(prime * 65280.0f), 0.0f, 65280.0f) / 65280.0f, 2.4f);
            const Expr red = linear_(x_, v_, 0), green = linear_(x_, v_, 1), blue = linear_(x_, v_, 2);
            output(x_, v_, c_) = clamp(select(c_ == 0, kM[0][0] * red + kM[0][1] * green + kM[0][2] * blue,
                                              c_ == 1, kM[1][0] * red + kM[1][1] * green + kM[1][2] * blue,
                                              kM[2][0] * red + kM[2][1] * green + kM[2][2] * blue),
                                       0.0f, 1.0f);
        }
    }

    void schedule() {
        Var xo("xo"), ro("ro"), xi("xi"), ri("ri");
        lumaH_.compute_root().gpu_tile(x_, r_, xo, ro, xi, ri, 32, 8, TailStrategy::GuardWithIf);
        chromaH_.compute_root()
            .bound(c_, 0, 2)
            .reorder(c_, x_, r_)
            .unroll(c_)
            .gpu_tile(x_, r_, xo, ro, xi, ri, 32, 8, TailStrategy::GuardWithIf);
        output.bound(c_, 0, 3)
            .reorder(c_, x_, v_)
            .unroll(c_)
            .gpu_tile(x_, v_, xo, ro, xi, ri, 32, 8, TailStrategy::GuardWithIf);
        luma_.compute_at(output, xi);
        chroma_.compute_at(output, xi).bound(c_, 0, 2).unroll(c_);
        if (!pq_decode) linear_.compute_at(output, xi).bound(c_, 0, 3).unroll(c_);
    }

private:
    Var x_{"x"}, v_{"v"}, r_{"r"}, c_{"c"};
    Func lumaH_{"luma_h"}, chromaH_{"chroma_h"}, luma_{"luma"}, chroma_{"chroma"}, linear_{"linear"};
};

using SaNv12Linearize = SaYuvLinearize<uint8_t, 0>;
using SaP010Linearize = SaYuvLinearize<uint16_t, 6>;

class SaPqP010 : public Generator<SaPqP010> {
public:
    GeneratorParam<bool> left_chroma{"left_chroma", false};
    GeneratorParam<bool> collect_stats{"collect_stats", true};
    Input<Buffer<float, 3>> nits{"nits"};
    Input<Buffer<float, 1>> previous_stats{"previous_stats"};
    Output<Buffer<uint16_t, 2>> y_out{"y_out"};
    Output<Buffer<uint16_t, 2>> uv_out{"uv_out"};
    Output<Buffer<float, 1>> stats_out{"stats_out"};

    void generate() {
        const Expr x0 = nits.dim(0).min(), y0 = nits.dim(1).min();
        const Expr width = nits.dim(0).extent(), height = nits.dim(1).extent();
        const Expr xLast = x0 + width - 1, yLast = y0 + height - 1;

        const Expr p = pow(clamp(nits(x_, v_, c_), 0.0f, 10000.0f) / 10000.0f, kPqM1);
        const Expr q = pow((kPqC1 + kPqC2 * p) / (1.0f + kPqC3 * p), kPqM2);
        code_(x_, v_, c_) = cast<uint16_t>(clamp(round(q * 1023.0f), 0.0f, 1023.0f));

        const float primeScale = 64.0f / 65280.0f;
        auto prime = [&](const Expr &px, const Expr &py, int channel) {
            return cast<float>(code_(px, py, channel)) * primeScale;
        };
        auto luminance = [](const Expr &red, const Expr &green, const Expr &blue) {
            return kBt2020Kr * red + kBt2020Kg * green + kBt2020Kb * blue;
        };

        const Expr lumaPrime = luminance(prime(x_, v_, 0), prime(x_, v_, 1), prime(x_, v_, 2));
        y_out(x_, v_) = cast<uint16_t>(clamp(round(64.0f + 876.0f * lumaPrime), 0.0f, 1023.0f)) * cast<uint16_t>(64);

        const Expr red = prime(x_, v_, 0), green = prime(x_, v_, 1), blue = prime(x_, v_, 2);
        const Expr chromaLuma = luminance(red, green, blue);
        chromaFull_(x_, v_, c_) = select(c_ == 0, (blue - chromaLuma) / (2.0f * (1.0f - kBt2020Kb)),
                                         (red - chromaLuma) / (2.0f * (1.0f - kBt2020Kr)));
        const auto horizontal = bicubicWeights(1 << 14, left_chroma);
        const auto vertical = bicubicWeights(1 << 12);
        Expr hsum = 0.0f;
        for (int tap = 0; tap < 8; ++tap)
            hsum += horizontal[tap] * chromaFull_(clamp(x0 + 2 * x_ - 3 + tap, x0, xLast), v_, c_);
        chromaH_(x_, v_, c_) = hsum;
        Expr difference = 0.0f;
        for (int tap = 0; tap < 8; ++tap)
            difference += vertical[tap] * chromaH_(x_ / 2, clamp(y0 + 2 * v_ - 3 + tap, y0, yLast), x_ % 2);
        uv_out(x_, v_) = cast<uint16_t>(clamp(round(512.0f + 896.0f * difference), 0.0f, 1023.0f)) * cast<uint16_t>(64);

        if (!collect_stats) {
            stats_out(i_) = previous_stats(i_);
            return;
        }

        const Expr e = pow(cast<float>(i_) / 1023.0f, 1.0f / kPqM2);
        lut_(i_) = 10000.0f * pow(max(e - kPqC1, 0.0f) / (kPqC2 - kPqC3 * e), 1.0f / kPqM1);

        pixelPartialCount_ = cast<int32_t>(((cast<int64_t>(height) + (kRowsPerPartial - 1)) / kRowsPerPartial) * kLaneCount);
        groupPartialCount_ = partialCount(pixelPartialCount_);
        superPartialCount_ = partialCount(groupPartialCount_);

        RDom pixels(0, (width + kLaneCount - 1) / kLaneCount, 0, kRowsPerPartial, "stats_pixels");
        const Expr stripeX = i_ % kLaneCount + pixels.x * kLaneCount;
        const Expr stripeY = (i_ / kLaneCount) * kRowsPerPartial + pixels.y;
        pixels.where(stripeX < width && stripeY < height);
        const Expr pixelX = x0 + clamp(stripeX, 0, width - 1);
        const Expr pixelY = y0 + clamp(stripeY, 0, height - 1);
        const Expr brightest = max(code_(pixelX, pixelY, 0), max(code_(pixelX, pixelY, 1), code_(pixelX, pixelY, 2)));
        const Expr light = lut_(clamp(cast<int32_t>(brightest), 0, 1023));
        pixelPartials_(i_) = Tuple(0.0f, 0.0f);
        pixelPartials_(i_) = Tuple(max(pixelPartials_(i_)[0], light), pixelPartials_(i_)[1] + light);

        groupPartials_ = stripedReduction(pixelPartials_, pixelPartialCount_, "stats_group");
        superPartials_ = stripedReduction(groupPartials_, groupPartialCount_, "stats_super");

        RDom remaining(0, superPartialCount_, "stats_remaining");
        total_() = Tuple(0.0f, 0.0f);
        total_() = Tuple(max(total_()[0], superPartials_(remaining.x)[0]), total_()[1] + superPartials_(remaining.x)[1]);

        const Expr count = cast<float>(cast<int64_t>(width) * cast<int64_t>(height));
        stats_out(i_) = select(i_ == 0, max(previous_stats(0), total_()[0]),
                               max(previous_stats(1), total_()[1] / max(count, 1.0f)));
    }

    void schedule() {
        Var xo("xo"), yo("yo"), xi("xi"), yi("yi"), block("block"), lane("lane");
        code_.compute_root()
            .bound(c_, 0, 3)
            .reorder(c_, x_, v_)
            .unroll(c_)
            .gpu_tile(x_, v_, xo, yo, xi, yi, 32, 8, TailStrategy::GuardWithIf);
        chromaH_.compute_root().bound(c_, 0, 2).reorder(c_, x_, v_).unroll(c_)
            .gpu_tile(x_, v_, xo, yo, xi, yi, 32, 8, TailStrategy::GuardWithIf);
        y_out.gpu_tile(x_, v_, xo, yo, xi, yi, 32, 8, TailStrategy::GuardWithIf);
        uv_out.gpu_tile(x_, v_, xo, yo, xi, yi, 32, 8, TailStrategy::GuardWithIf);
        if (collect_stats) {
            lut_.compute_root().bound(i_, 0, 1024).gpu_tile(i_, block, lane, kLaneCount, TailStrategy::GuardWithIf);
            scheduleReduction(pixelPartials_, pixelPartialCount_, block, lane);
            scheduleReduction(groupPartials_, groupPartialCount_, block, lane);
            scheduleReduction(superPartials_, superPartialCount_, block, lane);
            total_.compute_root().gpu_single_thread();
            total_.update().gpu_single_thread();
        }
        stats_out.bound(i_, 0, 2).gpu_tile(i_, block, lane, 2, TailStrategy::GuardWithIf);
    }

private:
    static constexpr int kRowsPerPartial = 2;
    static constexpr int kLaneCount = 128;
    static constexpr int kTermsPerLane = 256;
    Var x_{"x"}, v_{"v"}, c_{"c"}, i_{"i"};
    Expr pixelPartialCount_, groupPartialCount_, superPartialCount_;
    Func code_{"pq_code"}, lut_{"pq_nits"};
    Func chromaFull_{"pq_chroma"}, chromaH_{"pq_chroma_h"};
    Func pixelPartials_{"stats_pixel_partials"};
    Func groupPartials_{"stats_group_partials"};
    Func superPartials_{"stats_super_partials"};
    Func total_{"stats_total"};

    static Expr partialCount(const Expr &count) {
        return cast<int32_t>(((count + kLaneCount * kTermsPerLane - 1) / (kLaneCount * kTermsPerLane)) * kLaneCount);
    }

    void scheduleReduction(Func &f, const Expr &count, const Var &block, const Var &lane) {
        f.compute_root().bound(i_, 0, count).gpu_tile(i_, block, lane, kLaneCount, TailStrategy::GuardWithIf);
        f.update().gpu_tile(i_, block, lane, kLaneCount, TailStrategy::GuardWithIf);
    }

    Func stripedReduction(const Func &source, const Expr &count, const std::string &name) {
        RDom terms(0, kTermsPerLane, name + "_terms");
        const Expr index = (i_ / kLaneCount) * (kLaneCount * kTermsPerLane) + i_ % kLaneCount + terms.x * kLaneCount;
        terms.where(index < count);
        const Expr boundedIndex = clamp(index, 0, max(count - 1, 0));
        Func result(name);
        result(i_) = Tuple(0.0f, 0.0f);
        result(i_) = Tuple(max(result(i_)[0], source(boundedIndex)[0]), result(i_)[1] + source(boundedIndex)[1]);
        return result;
    }
};

}

HALIDE_REGISTER_GENERATOR(SaNv12Linearize, sa_nv12_linearize)
HALIDE_REGISTER_GENERATOR(SaP010Linearize, sa_p010_linearize)
HALIDE_REGISTER_GENERATOR(SaPqP010, sa_pq_p010)
