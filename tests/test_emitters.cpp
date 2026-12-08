#include <Halide.h>

#include "halide_onnx/compiler/emit_ir.h"
#include "halide_onnx/compiler/ir.h"
#include "halide_onnx/detail/windows_job.h"
#include "test_support.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

extern "C" void halide_onnx_ensure_cuda_hook();

namespace {

using halide_onnx::Backend;
using halide_onnx::compiler::Attribute;
using halide_onnx::compiler::BuildOptions;
using halide_onnx::compiler::BuiltPipeline;
using halide_onnx::compiler::Graph;
using halide_onnx::compiler::Initializer;
using halide_onnx::compiler::NameMap;
using halide_onnx::compiler::Node;
using halide_onnx::compiler::Shape;
using halide_onnx::compiler::assemble;
using halide_onnx::compiler::validate_graph;
using halide_onnx::tests::TestSuite;
using halide_onnx::tests::expect_error;
using halide_onnx::tests::require;

constexpr double kRelativeTolerance = 1e-4;
constexpr double kAbsoluteTolerance = 1e-5;

struct RunOptions {
    Backend backend = Backend::Cpu;
    int cuda_capability = 0;
    std::filesystem::path plugin;
};

struct RuntimeInput {
    std::string name;
    Shape shape;
    std::vector<float> values;
};

struct ExpectedOutput {
    std::string name;
    Shape shape;
    std::vector<float> values;
};

struct ConvSpec {
    const char* name;
    int n;
    int c;
    int m;
    int h;
    int w;
    int kh;
    int kw;
    int sy;
    int sx;
    int pt;
    int pl;
    int pb;
    int pr;
    int dy;
    int dx;
    int groups;
    bool bias;
    bool zero_weight;
    bool explicit_kernel;
    bool empty_bias_slot;
    bool explicit_notset;
};

std::size_t element_count(const Shape& shape);

class Draft {
public:
    Graph graph;
    std::vector<RuntimeInput> runtime;

    Draft() {
        graph.ir_version = 8;
        graph.opset = 11;
        graph.name = "emitters";
    }

    void input(std::string name, Shape shape, std::vector<float> values) {
        require(values.size() == element_count(shape), "input storage does not match " + name);
        graph.inputs.push_back(name);
        auto& info = graph.tensors[name];
        info.element_type = 1;
        info.shape = shape;
        runtime.push_back(RuntimeInput{std::move(name), std::move(shape), std::move(values)});
    }

    void f32(std::string name, Shape shape, std::vector<float> values) {
        require(values.size() == element_count(shape), "float initializer storage does not match " + name);
        Initializer initializer;
        initializer.name = std::move(name);
        initializer.shape = std::move(shape);
        initializer.values = std::move(values);
        graph.initializers.push_back(std::move(initializer));
    }

    void i64(std::string name, Shape shape, std::vector<std::int64_t> values) {
        require(values.size() == element_count(shape), "int64 initializer storage does not match " + name);
        Initializer initializer;
        initializer.name = std::move(name);
        initializer.shape = std::move(shape);
        initializer.values = std::move(values);
        graph.initializers.push_back(std::move(initializer));
    }

    void op(std::string type, std::vector<std::string> inputs, std::vector<std::string> outputs,
            NameMap<Attribute> attributes = {}, std::string name = {}) {
        Node node;
        node.name = name.empty() ? type : std::move(name);
        node.op_type = std::move(type);
        node.inputs = std::move(inputs);
        node.outputs = std::move(outputs);
        node.attributes = std::move(attributes);
        graph.nodes.push_back(std::move(node));
    }

    void output(std::string name) {
        graph.outputs.push_back(std::move(name));
    }
};

struct HeldEvaluation {
    BuiltPipeline built;
    std::vector<std::vector<float>> storage;
    std::vector<Halide::Buffer<float>> inputs;
    std::vector<Halide::Buffer<float>> weights;
};

template<class Function>
void run_case(TestSuite& suite, std::string_view name, Function&& function) {
    std::cout << "run " << name << std::endl;
    try {
        std::invoke(std::forward<Function>(function));
        suite.pass();
    } catch (const Halide::Error& error) {
        suite.fail(name, std::string("Halide error: ") + error.what());
    } catch (const std::exception& error) {
        suite.fail(name, error.what());
    } catch (...) {
        suite.fail(name, "non-standard exception");
    }
}

std::size_t element_count(const Shape& shape) {
    if (shape.empty()) {
        return 1;
    }
    std::size_t count = 1;
    for (const auto extent : shape) {
        require(extent >= 0, "shape extent is negative");
        count *= static_cast<std::size_t>(extent);
    }
    return count;
}

std::string shape_text(const Shape& shape) {
    std::string text = "[";
    for (std::size_t axis = 0; axis < shape.size(); ++axis) {
        if (axis != 0) {
            text += ',';
        }
        text += std::to_string(shape[axis]);
    }
    text += ']';
    return text;
}

float dyadic(std::size_t index, int salt) {
    const auto mixed = index * 2 + static_cast<std::size_t>(salt * 3 + 1);
    return static_cast<float>(static_cast<int>(mixed % 16) - 8) / 16.0f;
}

std::vector<float> fill_dyadic(const Shape& shape, int salt) {
    std::vector<float> values(element_count(shape));
    for (std::size_t index = 0; index < values.size(); ++index) {
        values[index] = dyadic(index, salt);
    }
    return values;
}

std::vector<float> fill_negative(const Shape& shape, int salt) {
    std::vector<float> values(element_count(shape));
    for (std::size_t index = 0; index < values.size(); ++index) {
        values[index] = -std::fabs(dyadic(index, salt)) - 0.0625f;
    }
    return values;
}

std::vector<float> bias_values(int channels) {
    std::vector<float> values(static_cast<std::size_t>(channels));
    for (int channel = 0; channel < channels; ++channel) {
        values[static_cast<std::size_t>(channel)] = static_cast<float>((channel % 3) + 1) / 4.0f;
    }
    return values;
}

std::vector<int> halide_extents(const Shape& shape) {
    std::vector<int> extents(shape.size());
    for (std::size_t axis = 0; axis < shape.size(); ++axis) {
        extents[shape.size() - 1 - axis] = shape[axis];
    }
    return extents;
}

std::size_t offset_of(const Shape& shape, std::span<const int> coordinates) {
    std::size_t offset = 0;
    for (std::size_t axis = 0; axis < shape.size(); ++axis) {
        offset = offset * static_cast<std::size_t>(shape[axis]) + static_cast<std::size_t>(coordinates[axis]);
    }
    return offset;
}

std::size_t index4(const Shape& shape, int n, int c, int y, int x) {
    const int coordinates[] = {n, c, y, x};
    return offset_of(shape, coordinates);
}

NameMap<Attribute> conv_attributes(const ConvSpec& spec) {
    NameMap<Attribute> attributes;
    attributes.emplace("group", std::int64_t{spec.groups});
    attributes.emplace("strides", std::vector<std::int64_t>{spec.sy, spec.sx});
    attributes.emplace("pads", std::vector<std::int64_t>{spec.pt, spec.pl, spec.pb, spec.pr});
    attributes.emplace("dilations", std::vector<std::int64_t>{spec.dy, spec.dx});
    if (spec.explicit_kernel) {
        attributes.emplace("kernel_shape", std::vector<std::int64_t>{spec.kh, spec.kw});
    }
    if (spec.explicit_notset) {
        attributes.emplace("auto_pad", std::string{"NOTSET"});
    }
    return attributes;
}

NameMap<Attribute> pool_attributes(bool explicit_defaults) {
    NameMap<Attribute> attributes;
    attributes.emplace("kernel_shape", std::vector<std::int64_t>{2, 2});
    attributes.emplace("strides", std::vector<std::int64_t>{2, 2});
    if (explicit_defaults) {
        attributes.emplace("pads", std::vector<std::int64_t>{0, 0, 0, 0});
        attributes.emplace("ceil_mode", std::int64_t{0});
        attributes.emplace("dilations", std::vector<std::int64_t>{1, 1});
        attributes.emplace("auto_pad", std::string{"NOTSET"});
        attributes.emplace("storage_order", std::int64_t{0});
    }
    return attributes;
}

NameMap<Attribute> resize_attributes(bool cubic) {
    NameMap<Attribute> attributes;
    attributes.emplace("mode", std::string{"nearest"});
    attributes.emplace("coordinate_transformation_mode", std::string{"asymmetric"});
    attributes.emplace("nearest_mode", std::string{"floor"});
    if (cubic) {
        attributes.emplace("cubic_coeff_a", -0.75f);
    }
    return attributes;
}

int conv_extent(int input, int kernel, int stride, int dilation, int pad_before, int pad_after) {
    const int extent = (input + pad_before + pad_after - dilation * (kernel - 1) - 1) / stride + 1;
    require(extent > 0, "convolution oracle produced a nonpositive extent");
    return extent;
}

Shape conv_output_shape(const ConvSpec& spec) {
    return {spec.n, spec.m, conv_extent(spec.h, spec.kh, spec.sy, spec.dy, spec.pt, spec.pb),
            conv_extent(spec.w, spec.kw, spec.sx, spec.dx, spec.pl, spec.pr)};
}

std::vector<float> conv_oracle(const std::vector<float>& input, const Shape& input_shape,
                               const std::vector<float>& weight, const Shape& weight_shape,
                               const std::vector<float>* bias, const ConvSpec& spec) {
    require(spec.groups > 0 && spec.m % spec.groups == 0 && spec.c % spec.groups == 0, "conv oracle groups");
    const int cg = spec.c / spec.groups;
    const int mpg = spec.m / spec.groups;
    require(weight_shape == Shape({spec.m, cg, spec.kh, spec.kw}), "conv oracle weight shape");
    const auto output_shape = conv_output_shape(spec);
    std::vector<float> output(element_count(output_shape), 0.0f);
    for (int n = 0; n < spec.n; ++n) {
        for (int m = 0; m < spec.m; ++m) {
            for (int y = 0; y < output_shape[2]; ++y) {
                for (int x = 0; x < output_shape[3]; ++x) {
                    float sum = 0.0f;
                    for (int kw = 0; kw < spec.kw; ++kw) {
                        for (int kh = 0; kh < spec.kh; ++kh) {
                            for (int c = 0; c < cg; ++c) {
                                const int gch = (m / mpg) * cg + c;
                                const int iy = y * spec.sy + kh * spec.dy - spec.pt;
                                const int ix = x * spec.sx + kw * spec.dx - spec.pl;
                                float sample = 0.0f;
                                if (iy >= 0 && iy < spec.h && ix >= 0 && ix < spec.w) {
                                    sample = input[index4(input_shape, n, gch, iy, ix)];
                                }
                                sum += sample * weight[index4(weight_shape, m, c, kh, kw)];
                            }
                        }
                    }
                    if (bias != nullptr) {
                        sum += (*bias)[static_cast<std::size_t>(m)];
                    }
                    output[index4(output_shape, n, m, y, x)] = sum;
                }
            }
        }
    }
    return output;
}

std::vector<float> unary_oracle(const std::vector<float>& input, bool sigmoid) {
    std::vector<float> output(input.size());
    for (std::size_t index = 0; index < input.size(); ++index) {
        const float value = input[index];
        output[index] = sigmoid ? 1.0f / (1.0f + std::exp(-value)) : std::max(value, 0.0f);
    }
    return output;
}

// Multiples of 1/32 in [-15/32, 15/32] repeating every 31 elements (fill_dyadic repeats every 8, so a matrix with
// rows a multiple of 8 long would have identical rows). Products are multiples of 1/1024, so dot products of thousands
// of terms are exact in float in any summation order.
std::vector<float> fill_varied(const Shape& shape, int salt, float scale = 1.0f) {
    std::vector<float> values(element_count(shape));
    for (std::size_t index = 0; index < values.size(); ++index) {
        const auto mixed = (index * 7 + static_cast<std::size_t>(salt) * 13) % 31;
        values[index] = scale * static_cast<float>(static_cast<int>(mixed) - 15) / 32.0f;
    }
    return values;
}

// alpha * A B + beta * C in double for A [M, K], B [K, N] (or [N, K] with trans_b), C broadcast from [N] or [M, N].
std::vector<float> gemm_oracle(const std::vector<float>& a, const std::vector<float>& b, const std::vector<float>* c,
                               int m, int k, int n, bool trans_b, float alpha, float beta) {
    std::vector<float> output(static_cast<std::size_t>(m) * static_cast<std::size_t>(n));
    for (int row = 0; row < m; ++row) {
        for (int column = 0; column < n; ++column) {
            double sum = 0.0;
            for (int index = 0; index < k; ++index) {
                const int b_index = trans_b ? column * k + index : index * n + column;
                sum += static_cast<double>(a[static_cast<std::size_t>(row * k + index)]) *
                       b[static_cast<std::size_t>(b_index)];
            }
            double value = alpha * sum;
            if (c != nullptr) {
                const int c_index = c->size() == static_cast<std::size_t>(n) ? column : row * n + column;
                value += static_cast<double>(beta) * (*c)[static_cast<std::size_t>(c_index)];
            }
            output[static_cast<std::size_t>(row * n + column)] = static_cast<float>(value);
        }
    }
    return output;
}

// ONNX GRU in double: forward, linear_before_reset = 1, sigmoid/tanh, batch 1. Returns Y as [seq, 1, 1, hidden].
std::vector<float> gru_oracle(const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>& r,
                              const std::vector<float>* bias, const std::vector<float>* h0, int seq, int input,
                              int hidden) {
    const auto size = [](int value) { return static_cast<std::size_t>(value); };
    const auto b = [&](int index) { return bias != nullptr ? static_cast<double>((*bias)[size(index)]) : 0.0; };
    const auto sigmoid = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
    std::vector<double> h(size(hidden), 0.0);
    if (h0 != nullptr) {
        h.assign(h0->begin(), h0->end());
    }
    std::vector<double> xw(size(3 * hidden)), hr(size(3 * hidden)), next(size(hidden));
    std::vector<float> y;
    y.reserve(size(seq * hidden));
    for (int t = 0; t < seq; ++t) {
        for (int g = 0; g < 3 * hidden; ++g) {
            xw[size(g)] = b(g);
            for (int i = 0; i < input; ++i) {
                xw[size(g)] += static_cast<double>(x[size(t * input + i)]) * w[size(g * input + i)];
            }
            hr[size(g)] = b(3 * hidden + g);
            for (int i = 0; i < hidden; ++i) {
                hr[size(g)] += h[size(i)] * r[size(g * hidden + i)];
            }
        }
        for (int j = 0; j < hidden; ++j) {
            const double z = sigmoid(xw[size(j)] + hr[size(j)]);
            const double reset = sigmoid(xw[size(hidden + j)] + hr[size(hidden + j)]);
            const double candidate = std::tanh(xw[size(2 * hidden + j)] + reset * hr[size(2 * hidden + j)]);
            next[size(j)] = (1.0 - z) * candidate + z * h[size(j)];
        }
        h = next;
        for (const double value : h) {
            y.push_back(static_cast<float>(value));
        }
    }
    return y;
}

Shape broadcast_shape(const Shape& left, const Shape& right) {
    const auto rank = std::max(left.size(), right.size());
    Shape output(rank);
    for (std::size_t axis = 0; axis < rank; ++axis) {
        const auto left_dim = axis < rank - left.size() ? 1 : left[axis - (rank - left.size())];
        const auto right_dim = axis < rank - right.size() ? 1 : right[axis - (rank - right.size())];
        require(left_dim == right_dim || left_dim == 1 || right_dim == 1, "add oracle cannot broadcast");
        output[axis] = std::max(left_dim, right_dim);
    }
    return output;
}

std::size_t broadcast_offset(const Shape& shape, const Shape& output_shape, std::span<const int> coordinates) {
    if (shape.empty()) {
        return 0;
    }
    std::size_t offset = 0;
    for (std::size_t axis = 0; axis < output_shape.size(); ++axis) {
        if (axis < output_shape.size() - shape.size()) {
            continue;
        }
        const auto input_axis = axis - (output_shape.size() - shape.size());
        const int coordinate = shape[input_axis] == 1 ? 0 : coordinates[axis];
        offset = offset * static_cast<std::size_t>(shape[input_axis]) + static_cast<std::size_t>(coordinate);
    }
    return offset;
}

std::vector<float> add_oracle(const std::vector<float>& left, const Shape& left_shape,
                              const std::vector<float>& right, const Shape& right_shape) {
    const auto output_shape = broadcast_shape(left_shape, right_shape);
    std::vector<float> output(element_count(output_shape));
    std::vector<int> coordinates(output_shape.size());
    for (std::size_t index = 0; index < output.size(); ++index) {
        auto remainder = index;
        for (int axis = static_cast<int>(output_shape.size()) - 1; axis >= 0; --axis) {
            coordinates[static_cast<std::size_t>(axis)] =
                static_cast<int>(remainder % static_cast<std::size_t>(output_shape[static_cast<std::size_t>(axis)]));
            remainder /= static_cast<std::size_t>(output_shape[static_cast<std::size_t>(axis)]);
        }
        output[index] = left[broadcast_offset(left_shape, output_shape, coordinates)] +
                        right[broadcast_offset(right_shape, output_shape, coordinates)];
    }
    return output;
}

std::vector<float> maxpool_oracle(const std::vector<float>& input, const Shape& shape) {
    require(shape.size() == 4 && shape[2] >= 2 && shape[3] >= 2, "maxpool oracle shape");
    const Shape output_shape{shape[0], shape[1], shape[2] / 2, shape[3] / 2};
    std::vector<float> output(element_count(output_shape));
    for (int n = 0; n < shape[0]; ++n) {
        for (int c = 0; c < shape[1]; ++c) {
            for (int y = 0; y < output_shape[2]; ++y) {
                for (int x = 0; x < output_shape[3]; ++x) {
                    float best = -std::numeric_limits<float>::infinity();
                    for (int ky = 0; ky < 2; ++ky) {
                        for (int kx = 0; kx < 2; ++kx) {
                            best = std::max(best, input[index4(shape, n, c, y * 2 + ky, x * 2 + kx)]);
                        }
                    }
                    output[index4(output_shape, n, c, y, x)] = best;
                }
            }
        }
    }
    return output;
}

Shape transposed_shape(const Shape& shape, std::span<const int> permutation) {
    require(permutation.size() == shape.size(), "transpose oracle rank");
    Shape output(shape.size());
    std::vector<bool> seen(shape.size());
    for (std::size_t axis = 0; axis < permutation.size(); ++axis) {
        const auto source = permutation[axis];
        require(source >= 0 && static_cast<std::size_t>(source) < shape.size() && !seen[static_cast<std::size_t>(source)],
                "transpose oracle permutation");
        seen[static_cast<std::size_t>(source)] = true;
        output[axis] = shape[static_cast<std::size_t>(source)];
    }
    return output;
}

std::vector<float> transpose_oracle(const std::vector<float>& input, const Shape& shape,
                                    std::span<const int> permutation) {
    const auto output_shape = transposed_shape(shape, permutation);
    std::vector<float> output(element_count(output_shape));
    std::vector<int> output_coordinates(output_shape.size());
    std::vector<int> input_coordinates(shape.size());
    for (std::size_t index = 0; index < output.size(); ++index) {
        auto remainder = index;
        for (int axis = static_cast<int>(output_shape.size()) - 1; axis >= 0; --axis) {
            output_coordinates[static_cast<std::size_t>(axis)] =
                static_cast<int>(remainder % static_cast<std::size_t>(output_shape[static_cast<std::size_t>(axis)]));
            remainder /= static_cast<std::size_t>(output_shape[static_cast<std::size_t>(axis)]);
        }
        for (std::size_t axis = 0; axis < permutation.size(); ++axis) {
            input_coordinates[static_cast<std::size_t>(permutation[axis])] = output_coordinates[axis];
        }
        output[index] = input[offset_of(shape, input_coordinates)];
    }
    return output;
}

Shape resolved_reshape(const Shape& input, std::span<const std::int64_t> target) {
    require(!target.empty(), "reshape oracle target");
    Shape output(target.size());
    std::optional<std::size_t> inferred;
    std::int64_t known = 1;
    for (std::size_t axis = 0; axis < target.size(); ++axis) {
        auto dimension = target[axis];
        require(dimension >= -1, "reshape oracle dimension");
        if (dimension == -1) {
            require(!inferred, "reshape oracle has two inferred axes");
            inferred = axis;
            output[axis] = 0;
            continue;
        }
        if (dimension == 0) {
            require(axis < input.size(), "reshape oracle zero axis");
            dimension = input[axis];
        }
        output[axis] = static_cast<std::int32_t>(dimension);
        known *= dimension;
    }
    const auto count = static_cast<std::int64_t>(element_count(input));
    if (inferred) {
        require(known > 0 && count % known == 0, "reshape oracle divisibility");
        output[*inferred] = static_cast<std::int32_t>(count / known);
    } else {
        require(known == count, "reshape oracle element count");
    }
    return output;
}

std::vector<float> resize_oracle(const std::vector<float>& input, const Shape& shape, int scale_y, int scale_x) {
    require(shape.size() == 4 && scale_y > 0 && scale_x > 0, "resize oracle");
    const Shape output_shape{shape[0], shape[1], shape[2] * scale_y, shape[3] * scale_x};
    std::vector<float> output(element_count(output_shape));
    for (int n = 0; n < output_shape[0]; ++n) {
        for (int c = 0; c < output_shape[1]; ++c) {
            for (int y = 0; y < output_shape[2]; ++y) {
                for (int x = 0; x < output_shape[3]; ++x) {
                    output[index4(output_shape, n, c, y, x)] = input[index4(shape, n, c, y / scale_y, x / scale_x)];
                }
            }
        }
    }
    return output;
}

void expect_close(std::string_view name, const std::vector<float>& actual, const std::vector<float>& expected) {
    require(actual.size() == expected.size(), std::string(name) + " element count");
    for (std::size_t index = 0; index < actual.size(); ++index) {
        const double got = actual[index];
        const double wanted = expected[index];
        const double limit = kAbsoluteTolerance + kRelativeTolerance * std::fabs(wanted);
        if (!(std::fabs(got - wanted) <= limit)) {
            require(false, std::string(name) + " mismatch at " + std::to_string(index) + " got " +
                               std::to_string(got) + " expected " + std::to_string(wanted));
        }
    }
}

void expect_exact(std::string_view name, const std::vector<float>& actual, const std::vector<float>& expected) {
    require(actual.size() == expected.size(), std::string(name) + " element count");
    for (std::size_t index = 0; index < actual.size(); ++index) {
        if (actual[index] != expected[index]) {
            require(false, std::string(name) + " remap mismatch at " + std::to_string(index) + " got " +
                               std::to_string(actual[index]) + " expected " + std::to_string(expected[index]));
        }
    }
}

void require_target(const Halide::Target& target, const RunOptions& options) {
    const auto text = target.to_string();
#ifdef _WIN32
    require(target.os == Halide::Target::Windows && target.arch == Halide::Target::X86 && target.bits == 64, text);
#else
    require(target.os == Halide::Target::Linux && target.arch == Halide::Target::X86 && target.bits == 64, text);
#endif
    require(target.has_feature(Halide::Target::SSE41), text);
    require(target.has_feature(Halide::Target::AVX), text);
    require(target.has_feature(Halide::Target::AVX2), text);
    require(target.has_feature(Halide::Target::FMA), text);
    if (options.backend == Backend::Cpu) {
        require(!target.has_feature(Halide::Target::CUDA), text);
        return;
    }
    require(target.has_feature(Halide::Target::CUDA), text);
    require(target.has_feature(Halide::Target::EnableLLVMLoopOpt), text);
    require(target.get_cuda_capability_lower_bound() == options.cuda_capability, text);
    const Halide::Target::Feature selected = [&] {
        switch (options.cuda_capability) {
        case 30: return Halide::Target::CUDACapability30;
        case 32: return Halide::Target::CUDACapability32;
        case 35: return Halide::Target::CUDACapability35;
        case 50: return Halide::Target::CUDACapability50;
        case 61: return Halide::Target::CUDACapability61;
        case 70: return Halide::Target::CUDACapability70;
        case 75: return Halide::Target::CUDACapability75;
        case 80: return Halide::Target::CUDACapability80;
        case 86: return Halide::Target::CUDACapability86;
        default: break;
        }
        throw std::runtime_error("unsupported cuda capability feature");
    }();
    require(target.has_feature(selected), text);
    const Halide::Target::Feature others[] = {
        Halide::Target::CUDACapability30, Halide::Target::CUDACapability32, Halide::Target::CUDACapability35,
        Halide::Target::CUDACapability50, Halide::Target::CUDACapability61, Halide::Target::CUDACapability70,
        Halide::Target::CUDACapability75, Halide::Target::CUDACapability80, Halide::Target::CUDACapability86};
    for (const auto feature : others) {
        if (feature != selected) {
            require(!target.has_feature(feature), text);
        }
    }
}

const RuntimeInput* find_runtime(const std::vector<RuntimeInput>& inputs, std::string_view name) {
    const auto found = std::find_if(inputs.begin(), inputs.end(), [&](const RuntimeInput& input) {
        return input.name == name;
    });
    return found == inputs.end() ? nullptr : &*found;
}

Halide::Buffer<float> wrap_onnx(std::vector<float>& storage, const Shape& shape) {
    require(storage.size() == element_count(shape), "wrapped storage rank/count");
    auto buffer = Halide::Buffer<float>(storage.data(), halide_extents(shape));
    buffer.set_host_dirty(true);
    return buffer;
}

Halide::Buffer<float> make_output(const Shape& shape) {
    auto buffer = Halide::Buffer<float>(halide_extents(shape));
    buffer.fill(std::numeric_limits<float>::quiet_NaN());
    return buffer;
}

std::vector<float> read_host(const Halide::Buffer<float>& buffer, const Shape& shape) {
    require(buffer.dimensions() == static_cast<int>(shape.size()), "realized rank " + shape_text(shape));
    std::size_t stride = 1;
    for (int dimension = 0; dimension < buffer.dimensions(); ++dimension) {
        const auto axis = buffer.dim(dimension);
        const auto onnx_axis = shape.size() - 1 - static_cast<std::size_t>(dimension);
        require(axis.min() == 0, "realized output minimum is not zero");
        require(axis.extent() == shape[onnx_axis], "realized extent does not match " + shape_text(shape));
        require(axis.stride() == static_cast<int>(stride), "realized output is not contiguous in ONNX order");
        stride *= static_cast<std::size_t>(axis.extent());
    }
    const auto* host = reinterpret_cast<const float*>(buffer.raw_buffer()->host);
    require(host != nullptr, "realized output has no host pointer");
    return std::vector<float>(host, host + element_count(shape));
}

struct DeviceRelease {
    Halide::Buffer<float>& buffer;
    bool done = false;

    ~DeviceRelease() {
        if (!done && buffer.defined() && buffer.raw_buffer()->device != 0) {
            buffer.device_free();
        }
    }

    void finish() {
        require(buffer.device_free() == 0, "device_free failed");
        done = true;
    }
};

std::vector<float> realize_one(BuiltPipeline& built, Halide::Buffer<float>& destination, const Shape& shape, bool cuda) {
    DeviceRelease release{destination};
    if (cuda) {
        halide_onnx_ensure_cuda_hook();
    }
    built.pipeline.realize(destination, built.target);
    if (!cuda) {
        release.done = true;
        return read_host(destination, shape);
    }
    require(destination.raw_buffer()->device != 0, "caller-owned output has no device allocation");
    require(destination.device_dirty(), "caller-owned output was not device-dirty before copy");
    require(destination.copy_to_host() == 0, "copy_to_host failed");
    auto actual = read_host(destination, shape);
    release.finish();
    return actual;
}

std::vector<std::vector<float>> realize_outputs(BuiltPipeline& built, std::vector<Halide::Buffer<float>>& destinations,
                                                const std::vector<Shape>& shapes, bool cuda) {
    require(destinations.size() == shapes.size() && !destinations.empty(), "pipeline has no realized output");
    if (destinations.size() == 1) {
        return {realize_one(built, destinations[0], shapes[0], cuda)};
    }
    require(!cuda, "cuda emitter cases realize one caller-owned output");
    std::vector<Halide::Buffer<void>> views;
    views.reserve(destinations.size());
    for (auto& destination : destinations) {
        views.emplace_back(destination);
    }
    Halide::Realization realization(std::move(views));
    built.pipeline.realize(realization, built.target);
    std::vector<std::vector<float>> actual;
    actual.reserve(destinations.size());
    for (std::size_t index = 0; index < destinations.size(); ++index) {
        actual.push_back(read_host(destinations[index], shapes[index]));
    }
    return actual;
}

HeldEvaluation prepare(Draft& draft, const RunOptions& options) {
    validate_graph(draft.graph);
    BuildOptions build;
    build.backend = options.backend;
    build.cuda_capability = options.backend == Backend::Cuda ? options.cuda_capability : 0;
    if (options.backend == Backend::Cuda) {
        build.autoscheduler_plugin = options.plugin;
    }
    HeldEvaluation evaluation;
    evaluation.built = assemble(std::move(draft.graph), build);
    require(static_cast<bool>(evaluation.built.builder), "assemble returned no builder");
    require_target(evaluation.built.target, options);
    auto input_bindings = evaluation.built.builder->input_bindings();
    require(input_bindings.size() == draft.runtime.size(), "runtime input binding count");
    evaluation.storage.reserve(draft.runtime.size());
    evaluation.inputs.reserve(draft.runtime.size());
    for (const auto& binding : input_bindings) {
        const auto* input = find_runtime(draft.runtime, binding.original_name);
        require(input != nullptr, "unexpected runtime input " + binding.original_name);
        require(binding.shape == input->shape, "input binding shape " + binding.original_name + " is " +
                                                    shape_text(binding.shape) + ", expected " + shape_text(input->shape));
        evaluation.storage.push_back(input->values);
        auto buffer = wrap_onnx(evaluation.storage.back(), input->shape);
        Halide::ImageParam parameter = binding.parameter;
        parameter.set(buffer);
        evaluation.inputs.push_back(std::move(buffer));
    }
    auto weight_bindings = evaluation.built.builder->weight_bindings();
    evaluation.weights.reserve(weight_bindings.size());
    for (const auto& binding : weight_bindings) {
        require(binding.backing.defined(), "weight " + binding.original_name + " has no backing storage");
        require(binding.parameter.defined(), "weight " + binding.original_name + " has no ImageParam");
        auto backing = binding.backing;
        backing.set_host_dirty(true);
        Halide::ImageParam parameter = binding.parameter;
        parameter.set(backing);
        evaluation.weights.push_back(std::move(backing));
    }
    return evaluation;
}

void check_outputs(std::string_view name, HeldEvaluation& evaluation, const std::vector<ExpectedOutput>& expected,
                   bool exact, bool cuda) {
    require(evaluation.built.outputs.size() == expected.size(), std::string(name) + " output count");
    std::vector<Halide::Buffer<float>> destinations;
    std::vector<Shape> shapes;
    destinations.reserve(expected.size());
    shapes.reserve(expected.size());
    for (std::size_t index = 0; index < expected.size(); ++index) {
        const auto& binding = evaluation.built.outputs[index];
        require(binding.original_name == expected[index].name, "output name " + binding.original_name);
        require(binding.shape == expected[index].shape, "output shape " + shape_text(binding.shape) + " expected " +
                                                             shape_text(expected[index].shape));
        require(!binding.parameter_name.empty(), "output parameter name is empty");
        destinations.push_back(make_output(expected[index].shape));
        shapes.push_back(expected[index].shape);
    }
    const auto actual = realize_outputs(evaluation.built, destinations, shapes, cuda);
    for (std::size_t index = 0; index < expected.size(); ++index) {
        if (exact) {
            expect_exact(expected[index].name, actual[index], expected[index].values);
        } else {
            expect_close(expected[index].name, actual[index], expected[index].values);
        }
    }
}

void check_model(TestSuite& suite, std::string_view name, Draft draft, const RunOptions& options,
                 std::vector<ExpectedOutput> expected, bool exact) {
    run_case(suite, name, [&] {
        auto evaluation = prepare(draft, options);
        check_outputs(name, evaluation, expected, exact, options.backend == Backend::Cuda);
    });
}

void reject_validate(TestSuite& suite, std::string_view name, Draft draft, std::string_view fragment) {
    run_case(suite, name, [&] {
        std::string message;
        try {
            validate_graph(draft.graph);
        } catch (const std::exception& error) {
            message = error.what();
        }
        require(!message.empty(), "expected validation to fail");
        if (!fragment.empty()) {
            require(message.find(fragment) != std::string::npos,
                    "expected diagnostic containing '" + std::string(fragment) + "', received: " + message);
        }
    });
}

BuildOptions cuda_build(const RunOptions& options, int capability) {
    BuildOptions build;
    build.backend = Backend::Cuda;
    build.cuda_capability = capability;
    build.autoscheduler_plugin = options.plugin;
    return build;
}

ConvSpec conv_spec(const char* name, int n, int c, int m, int h, int w, int kh, int kw, int sy, int sx, int pad,
                   int groups, bool bias) {
    ConvSpec spec{};
    spec.name = name;
    spec.n = n;
    spec.c = c;
    spec.m = m;
    spec.h = h;
    spec.w = w;
    spec.kh = kh;
    spec.kw = kw;
    spec.sy = sy;
    spec.sx = sx;
    spec.pt = pad;
    spec.pl = pad;
    spec.pb = pad;
    spec.pr = pad;
    spec.dy = 1;
    spec.dx = 1;
    spec.groups = groups;
    spec.bias = bias;
    return spec;
}

void run_conv(TestSuite& suite, const RunOptions& options, const ConvSpec& spec, int salt) {
    run_case(suite, spec.name, [&] {
        require(!(spec.bias && spec.empty_bias_slot), "empty bias slot cannot also carry bias");
        const Shape input_shape{spec.n, spec.c, spec.h, spec.w};
        const int cg = spec.c / spec.groups;
        const Shape weight_shape{spec.m, cg, spec.kh, spec.kw};
        const auto input = fill_dyadic(input_shape, salt);
        auto weight = spec.zero_weight ? std::vector<float>(element_count(weight_shape), 0.0f)
                                       : fill_dyadic(weight_shape, salt + 17);
        std::vector<float> bias;
        Draft draft;
        draft.input("X", input_shape, input);
        draft.f32("W", weight_shape, weight);
        std::vector<std::string> inputs{"X", "W"};
        if (spec.bias) {
            bias = bias_values(spec.m);
            draft.f32("B", Shape{spec.m}, bias);
            inputs.push_back("B");
        } else if (spec.empty_bias_slot) {
            inputs.push_back("");
        }
        draft.op("Conv", std::move(inputs), {"Y"}, conv_attributes(spec), spec.name);
        draft.output("Y");
        const auto expected = conv_oracle(input, input_shape, weight, weight_shape, spec.bias ? &bias : nullptr, spec);
        auto evaluation = prepare(draft, options);
        check_outputs(spec.name, evaluation, {ExpectedOutput{"Y", conv_output_shape(spec), expected}}, false,
                      options.backend == Backend::Cuda);
    });
}

void run_unary(TestSuite& suite, const RunOptions& options, std::string_view op, const Shape& shape, int salt,
               bool sigmoid) {
    const auto input = fill_dyadic(shape, salt);
    Draft draft;
    draft.input("X", shape, input);
    draft.op(std::string(op), {"X"}, {"Y"}, {}, std::string(op));
    draft.output("Y");
    check_model(suite, std::string(op) + " " + shape_text(shape), std::move(draft), options,
                {ExpectedOutput{"Y", shape, unary_oracle(input, sigmoid)}}, !sigmoid);
}

void run_add(TestSuite& suite, const RunOptions& options, std::string_view name, const Shape& left_shape,
             const Shape& right_shape, bool left_constant, bool right_constant, int salt) {
    const auto left = fill_dyadic(left_shape, salt);
    const auto right = fill_dyadic(right_shape, salt + 5);
    Draft draft;
    if (left_constant) {
        draft.f32("A", left_shape, left);
    } else {
        draft.input("A", left_shape, left);
    }
    if (right_constant) {
        draft.f32("B", right_shape, right);
    } else {
        draft.input("B", right_shape, right);
    }
    draft.op("Add", {"A", "B"}, {"Y"}, {}, std::string(name));
    draft.output("Y");
    check_model(suite, name, std::move(draft), options,
                {ExpectedOutput{"Y", broadcast_shape(left_shape, right_shape), add_oracle(left, left_shape, right, right_shape)}},
                true);
}

void run_pool(TestSuite& suite, const RunOptions& options, std::string_view name, const Shape& shape, bool negative,
              bool empty_indices, bool explicit_defaults, int salt) {
    const auto input = negative ? fill_negative(shape, salt) : fill_dyadic(shape, salt);
    Draft draft;
    draft.input("X", shape, input);
    draft.op("MaxPool", {"X"}, empty_indices ? std::vector<std::string>{"Y", ""} : std::vector<std::string>{"Y"},
             pool_attributes(explicit_defaults), std::string(name));
    draft.output("Y");
    check_model(suite, name, std::move(draft), options,
                {ExpectedOutput{"Y", Shape{shape[0], shape[1], shape[2] / 2, shape[3] / 2}, maxpool_oracle(input, shape)}},
                true);
}

void run_transpose(TestSuite& suite, const RunOptions& options, const Shape& shape, std::vector<int> permutation,
                   int salt) {
    const auto input = fill_dyadic(shape, salt);
    Draft draft;
    draft.input("X", shape, input);
    draft.op("Transpose", {"X"}, {"Y"},
             NameMap<Attribute>{{"perm", std::vector<std::int64_t>(permutation.begin(), permutation.end())}},
             "transpose");
    draft.output("Y");
    const auto output_shape = transposed_shape(shape, permutation);
    check_model(suite, "transpose " + shape_text(shape) + " -> " + shape_text(output_shape), std::move(draft), options,
                {ExpectedOutput{"Y", output_shape, transpose_oracle(input, shape, permutation)}}, true);
}

void run_reshape(TestSuite& suite, const RunOptions& options, const Shape& shape, std::vector<std::int64_t> target,
                 int salt) {
    const auto input = fill_dyadic(shape, salt);
    const auto output_shape = resolved_reshape(shape, target);
    Draft draft;
    draft.input("X", shape, input);
    draft.i64("S", Shape{static_cast<std::int32_t>(target.size())}, target);
    draft.op("Reshape", {"X", "S"}, {"Y"}, {}, "reshape");
    draft.output("Y");
    check_model(suite, "reshape " + shape_text(shape) + " -> " + shape_text(output_shape), std::move(draft), options,
                {ExpectedOutput{"Y", output_shape, input}}, true);
}

void run_resize(TestSuite& suite, const RunOptions& options, const Shape& shape, int scale_y, int scale_x, bool cubic,
                bool empty_roi, bool empty_sizes, int salt) {
    const auto input = fill_dyadic(shape, salt);
    Draft draft;
    draft.input("X", shape, input);
    std::vector<std::string> inputs{"X", "", "scales"};
    if (empty_roi) {
        draft.f32("roi", Shape{0}, {});
        inputs[1] = "roi";
    }
    draft.f32("scales", Shape{4}, {1.0f, 1.0f, static_cast<float>(scale_y), static_cast<float>(scale_x)});
    if (empty_sizes) {
        draft.i64("sizes", Shape{0}, {});
        inputs.push_back("sizes");
    }
    draft.op("Resize", std::move(inputs), {"Y"}, resize_attributes(cubic), "resize");
    draft.output("Y");
    const Shape output_shape{shape[0], shape[1], shape[2] * scale_y, shape[3] * scale_x};
    check_model(suite, "resize " + shape_text(shape) + " x" + std::to_string(scale_y) + "," + std::to_string(scale_x),
                std::move(draft), options, {ExpectedOutput{"Y", output_shape, resize_oracle(input, shape, scale_y, scale_x)}},
                true);
}

void test_conv_suite(TestSuite& suite, const RunOptions& options) {
    const ConvSpec cases[] = {
        conv_spec("conv dense k3 s2 p1", 1, 3, 8, 8, 8, 3, 3, 2, 2, 1, 1, true),
        conv_spec("conv packed-1x1 m16", 1, 8, 16, 8, 8, 1, 1, 1, 1, 0, 1, true),
        conv_spec("conv grouped g16", 1, 16, 32, 8, 8, 3, 3, 1, 1, 1, 16, true),
        conv_spec("conv grouped g32", 1, 32, 64, 8, 8, 3, 3, 1, 1, 1, 32, false),
        conv_spec("conv depthwise-stencil c64", 1, 64, 64, 8, 8, 3, 3, 1, 1, 1, 64, true),
        conv_spec("conv dense k3", 1, 8, 8, 8, 8, 3, 3, 1, 1, 1, 1, true),
        conv_spec("conv grouped multiplier g4", 1, 8, 16, 8, 8, 3, 3, 1, 1, 1, 4, true),
        conv_spec("conv grouped g10", 1, 20, 30, 8, 8, 3, 3, 1, 1, 1, 10, false),
        conv_spec("conv no-bias stride2", 1, 3, 4, 8, 8, 3, 3, 2, 2, 1, 1, false),
        conv_spec("conv packed-1x1 m8", 1, 4, 8, 4, 8, 1, 1, 1, 1, 0, 1, true),
        conv_spec("conv packed-3x3-s2 m8", 1, 4, 8, 15, 15, 3, 3, 2, 2, 1, 1, true),
        conv_spec("conv packed-3x3-s2 m16", 1, 4, 16, 15, 15, 3, 3, 2, 2, 1, 1, false),
        conv_spec("conv panel m2", 1, 4, 2, 4, 8, 1, 1, 1, 1, 0, 1, true),
        conv_spec("conv panel m6", 1, 3, 6, 2, 16, 1, 1, 1, 1, 0, 1, false),
        conv_spec("conv panel m10", 1, 4, 10, 4, 8, 1, 1, 1, 1, 0, 1, true),
        conv_spec("conv generic-1x1 m5", 1, 4, 5, 4, 8, 1, 1, 1, 1, 0, 1, true),
        conv_spec("conv zero-weight packed bias", 1, 4, 8, 4, 8, 1, 1, 1, 1, 0, 1, true),
        conv_spec("conv zero-weight panel bias", 1, 2, 2, 4, 8, 1, 1, 1, 1, 0, 1, true),
        conv_spec("conv zero-weight stencil bias", 1, 4, 4, 5, 5, 3, 3, 1, 1, 1, 4, true),
        conv_spec("conv narrow ow1", 1, 2, 3, 3, 3, 3, 3, 1, 1, 0, 1, false),
        conv_spec("conv narrow ow3", 1, 2, 3, 5, 5, 3, 3, 1, 1, 0, 1, true),
        conv_spec("conv narrow ow5", 1, 2, 4, 7, 7, 3, 3, 1, 1, 0, 1, false),
        conv_spec("conv narrow ow7", 1, 3, 4, 9, 9, 3, 3, 1, 1, 0, 1, true),
        conv_spec("conv generic vector ow8", 1, 3, 4, 8, 8, 3, 3, 1, 1, 1, 1, true),
        conv_spec("conv single-pixel", 1, 1, 1, 1, 1, 3, 3, 1, 1, 1, 1, true),
        conv_spec("conv single-row", 1, 3, 3, 1, 17, 3, 3, 1, 1, 1, 3, false),
        conv_spec("conv batch2 odd-edges", 2, 3, 3, 7, 9, 3, 3, 1, 1, 1, 3, true),
        conv_spec("conv depthwise stride2", 1, 4, 4, 9, 11, 3, 3, 2, 2, 1, 4, true),
        conv_spec("conv dilation2", 1, 4, 4, 9, 11, 3, 3, 1, 1, 1, 4, false),
        conv_spec("conv kernel5", 1, 4, 4, 9, 11, 5, 5, 1, 1, 1, 4, true),
        conv_spec("conv unpadded depthwise", 1, 4, 4, 9, 11, 3, 3, 1, 1, 0, 4, true),
        conv_spec("conv channel-multiplier", 1, 8, 16, 8, 8, 3, 3, 1, 1, 1, 8, true),
        conv_spec("conv parallel-tall stencil", 1, 4, 4, 161, 4, 3, 3, 1, 1, 1, 4, true),
        conv_spec("conv parallel-flops generic", 1, 64, 32, 8, 8, 3, 3, 1, 1, 1, 1, true),
    };
    int salt = 1;
    for (auto spec : cases) {
        if (std::strcmp(spec.name, "conv zero-weight packed bias") == 0 ||
            std::strcmp(spec.name, "conv zero-weight panel bias") == 0 ||
            std::strcmp(spec.name, "conv zero-weight stencil bias") == 0) {
            spec.zero_weight = true;
        }
        if (std::strcmp(spec.name, "conv dilation2") == 0) {
            spec.dy = 2;
            spec.dx = 2;
        }
        run_conv(suite, options, spec, salt);
        salt += 2;
    }

    ConvSpec asymmetric{};
    asymmetric.name = "conv asymmetric pads";
    asymmetric.n = 1;
    asymmetric.c = 3;
    asymmetric.m = 4;
    asymmetric.h = 8;
    asymmetric.w = 8;
    asymmetric.kh = 3;
    asymmetric.kw = 3;
    asymmetric.sy = 1;
    asymmetric.sx = 1;
    asymmetric.pt = 0;
    asymmetric.pl = 1;
    asymmetric.pb = 2;
    asymmetric.pr = 0;
    asymmetric.dy = 1;
    asymmetric.dx = 1;
    asymmetric.groups = 1;
    asymmetric.bias = true;
    asymmetric.explicit_kernel = true;
    run_conv(suite, options, asymmetric, 80);

    ConvSpec nonsquare{};
    nonsquare.name = "conv nonsquare asymmetric stride";
    nonsquare.n = 1;
    nonsquare.c = 3;
    nonsquare.m = 4;
    nonsquare.h = 8;
    nonsquare.w = 9;
    nonsquare.kh = 3;
    nonsquare.kw = 1;
    nonsquare.sy = 1;
    nonsquare.sx = 2;
    nonsquare.pt = 0;
    nonsquare.pl = 1;
    nonsquare.pb = 2;
    nonsquare.pr = 0;
    nonsquare.dy = 1;
    nonsquare.dx = 1;
    nonsquare.groups = 1;
    nonsquare.bias = false;
    nonsquare.empty_bias_slot = true;
    nonsquare.explicit_notset = true;
    run_conv(suite, options, nonsquare, 81);

    ConvSpec unequal_dilation{};
    unequal_dilation.name = "conv unequal dilation";
    unequal_dilation.n = 1;
    unequal_dilation.c = 3;
    unequal_dilation.m = 4;
    unequal_dilation.h = 11;
    unequal_dilation.w = 9;
    unequal_dilation.kh = 3;
    unequal_dilation.kw = 3;
    unequal_dilation.sy = 1;
    unequal_dilation.sx = 1;
    unequal_dilation.pt = 1;
    unequal_dilation.pl = 1;
    unequal_dilation.pb = 1;
    unequal_dilation.pr = 1;
    unequal_dilation.dy = 2;
    unequal_dilation.dx = 1;
    unequal_dilation.groups = 1;
    unequal_dilation.bias = true;
    run_conv(suite, options, unequal_dilation, 82);
}

void test_other_math(TestSuite& suite, const RunOptions& options) {
    run_unary(suite, options, "Relu", Shape{1, 3, 4, 4}, 3, false);
    run_unary(suite, options, "Sigmoid", Shape{1, 3, 4, 4}, 4, true);
    run_unary(suite, options, "Relu", Shape{8}, 5, false);
    run_unary(suite, options, "Sigmoid", Shape{8}, 6, true);
    run_unary(suite, options, "Relu", Shape{2, 40, 3}, 7, false);
    if (options.backend == Backend::Cpu) {
        run_unary(suite, options, "Relu", Shape(17, 1), 8, false);
    }

    run_add(suite, options, "add broadcast runtime", Shape{1, 3, 4, 4}, Shape{3, 1, 1}, false, false, 9);
    run_add(suite, options, "add scalar constant", Shape{1, 3, 4, 4}, Shape{}, false, true, 10);
    run_add(suite, options, "add left scalar constant", Shape{}, Shape{1, 2, 3, 4}, true, false, 11);
    run_add(suite, options, "add width broadcast", Shape{1, 2, 2, 3}, Shape{3}, false, true, 12);
    run_add(suite, options, "add rank1", Shape{6}, Shape{6}, false, false, 13);
    run_add(suite, options, "add rank1 scalar", Shape{6}, Shape{}, false, true, 14);

    run_case(suite, "add producer constant", [&] {
        const Shape input_shape{1, 3, 4, 4};
        const Shape weight_shape{4, 3, 1, 1};
        const Shape constant_shape{4, 1, 1};
        const auto input = fill_dyadic(input_shape, 15);
        const auto weight = fill_dyadic(weight_shape, 16);
        const auto constant = fill_dyadic(constant_shape, 17);
        ConvSpec spec = conv_spec("producer", 1, 3, 4, 4, 4, 1, 1, 1, 1, 0, 1, false);
        const auto conv = conv_oracle(input, input_shape, weight, weight_shape, nullptr, spec);
        Draft draft;
        draft.input("X", input_shape, input);
        draft.f32("W", weight_shape, weight);
        draft.f32("C", constant_shape, constant);
        draft.op("Conv", {"X", "W"}, {"A"}, conv_attributes(spec), "producer-conv");
        draft.op("Add", {"A", "C"}, {"Y"}, {}, "producer-add");
        draft.output("Y");
        const auto expected = add_oracle(conv, conv_output_shape(spec), constant, constant_shape);
        auto evaluation = prepare(draft, options);
        check_outputs("add producer constant", evaluation,
                      {ExpectedOutput{"Y", broadcast_shape(conv_output_shape(spec), constant_shape), expected}}, true,
                      options.backend == Backend::Cuda);
    });

    run_pool(suite, options, "maxpool", Shape{1, 2, 8, 8}, false, false, false, 18);
    run_pool(suite, options, "maxpool negative odd", Shape{1, 2, 5, 7}, true, false, true, 19);
    run_pool(suite, options, "maxpool narrow empty-indices", Shape{1, 3, 4, 2}, true, true, true, 20);

    run_transpose(suite, options, Shape{1, 3, 4, 5}, {0, 2, 3, 1}, 21);
    run_transpose(suite, options, Shape{1, 3, 4, 5}, {0, 1, 3, 2}, 22);
    run_transpose(suite, options, Shape{2, 5, 4}, {2, 0, 1}, 23);
    run_transpose(suite, options, Shape{3, 6}, {1, 0}, 24);
    run_transpose(suite, options, Shape{8}, {0}, 25);
    run_transpose(suite, options, Shape{1, 2, 3, 4}, {0, 1, 2, 3}, 26);

    run_reshape(suite, options, Shape{1, 4, 5, 3}, {1, -1, 1}, 27);
    run_reshape(suite, options, Shape{1, 4, 5, 3}, {1, -1, 4}, 28);
    run_reshape(suite, options, Shape{1, 4, 5, 3}, {1, -1, 10}, 29);
    run_reshape(suite, options, Shape{1, 4, 5, 3}, {0, -1, 3}, 30);
    run_reshape(suite, options, Shape{1, 4, 5, 3}, {3, 20}, 31);
    run_reshape(suite, options, Shape{12}, {3, 4}, 32);
    run_reshape(suite, options, Shape{12}, {2, 2, 3}, 33);

    run_resize(suite, options, Shape{1, 2, 4, 5}, 2, 2, false, false, false, 34);
    run_resize(suite, options, Shape{1, 2, 3, 1}, 2, 3, true, true, true, 35);
    run_case(suite, "gemm transB alpha beta", [&] {
        Draft draft;
        draft.input("A", Shape{1, 3}, {1.0f, -2.0f, 3.0f});
        draft.f32("B", Shape{2, 3}, {0.5f, 1.0f, -1.0f, 2.0f, 0.0f, 1.5f});
        draft.f32("C", Shape{2}, {0.25f, -0.5f});
        draft.op("Gemm", {"A", "B", "C"}, {"Y"},
                 {{"transB", std::int64_t{1}}, {"alpha", 2.0f}, {"beta", 0.5f}}, "gemm");
        draft.output("Y");
        auto evaluation = prepare(draft, options);
        check_outputs("gemm transB alpha beta", evaluation,
                      {ExpectedOutput{"Y", Shape{1, 2}, {-8.875f, 12.75f}}}, true,
                      options.backend == Backend::Cuda);
    });

    run_case(suite, "mul clip exp", [&] {
        Draft draft;
        draft.input("X", Shape{1, 4}, {-2.0f, 0.0f, 0.5f, 3.0f});
        draft.f32("S", Shape{1}, {2.0f});
        draft.op("Constant", {}, {"LO"}, {{"value", Initializer{"LO", Shape{}, std::vector<float>{-1.0f}}}}, "c_lo");
        draft.op("Constant", {}, {"HI"}, {{"value", Initializer{"HI", Shape{}, std::vector<float>{1.0f}}}}, "c_hi");
        draft.op("Clip", {"X", "LO", "HI"}, {"C"}, {}, "clip");
        draft.op("Mul", {"C", "S"}, {"M"}, {}, "mul");
        draft.op("Exp", {"M"}, {"Y"}, {}, "exp");
        draft.output("Y");
        auto evaluation = prepare(draft, options);
        check_outputs("mul clip exp", evaluation,
                      {ExpectedOutput{"Y", Shape{1, 4},
                                      {std::exp(-2.0f), 1.0f, std::exp(1.0f), std::exp(2.0f)}}},
                      false, options.backend == Backend::Cuda);
    });

    run_case(suite, "matmul 3d broadcast", [&] {
        Draft draft;
        draft.input("A", Shape{1, 2, 3}, {1.0f, 2.0f, 3.0f, -1.0f, 0.5f, 2.0f});
        draft.f32("B", Shape{3, 2}, {1.0f, 0.0f, 0.5f, 2.0f, -1.0f, 1.0f});
        draft.op("MatMul", {"A", "B"}, {"Y"}, {}, "matmul");
        draft.output("Y");
        auto evaluation = prepare(draft, options);
        check_outputs("matmul 3d broadcast", evaluation,
                      {ExpectedOutput{"Y", Shape{1, 2, 2}, {-1.0f, 7.0f, -2.75f, 3.0f}}}, true,
                      options.backend == Backend::Cuda);
    });

    run_case(suite, "slice gather unsqueeze concat expand", [&] {
        Draft draft;
        draft.graph.opset = 17;
        draft.input("X", Shape{2, 4}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f});
        draft.i64("starts", Shape{1}, {1});
        draft.i64("ends", Shape{1}, {3});
        draft.i64("axes", Shape{1}, {1});
        draft.i64("steps", Shape{1}, {1});
        draft.op("Slice", {"X", "starts", "ends", "axes", "steps"}, {"S"}, {}, "slice");
        draft.i64("idx", Shape{}, {1});
        draft.op("Gather", {"S", "idx"}, {"G"}, {{"axis", std::int64_t{0}}}, "gather");
        draft.i64("u_axes", Shape{1}, {0});
        draft.op("Unsqueeze", {"G", "u_axes"}, {"U"}, {}, "unsqueeze");
        draft.i64("e_shape", Shape{2}, {2, 2});
        draft.op("Expand", {"U", "e_shape"}, {"E"}, {}, "expand");
        draft.op("Concat", {"S", "E"}, {"Y"}, {{"axis", std::int64_t{1}}}, "concat");
        draft.output("Y");
        auto evaluation = prepare(draft, options);
        check_outputs("slice gather unsqueeze concat expand", evaluation,
                      {ExpectedOutput{"Y", Shape{2, 4}, {2.0f, 3.0f, 6.0f, 7.0f, 6.0f, 7.0f, 6.0f, 7.0f}}},
                      true, options.backend == Backend::Cuda);
    });

    run_case(suite, "shape constant fold", [&] {
        Draft draft;
        draft.graph.opset = 17;
        draft.input("X", Shape{2, 3, 4}, fill_dyadic(Shape{2, 3, 4}, 50));
        draft.op("Shape", {"X"}, {"S"}, {}, "shape");
        draft.i64("idx", Shape{}, {1});
        draft.op("Gather", {"S", "idx"}, {"G"}, {{"axis", std::int64_t{0}}}, "gather");
        draft.i64("u_axes", Shape{1}, {0});
        draft.op("Unsqueeze", {"G", "u_axes"}, {"U"}, {}, "unsqueeze");
        draft.i64("tail", Shape{1}, {8});
        draft.op("Concat", {"U", "tail"}, {"T"}, {{"axis", std::int64_t{0}}}, "concat");
        draft.op("Reshape", {"X", "T"}, {"Y"}, {}, "reshape");
        draft.output("Y");
        auto evaluation = prepare(draft, options);
        check_outputs("shape constant fold", evaluation,
                      {ExpectedOutput{"Y", Shape{3, 8}, fill_dyadic(Shape{2, 3, 4}, 50)}},
                      true, options.backend == Backend::Cuda);
    });

    run_case(suite, "gru forward lbr1", [&] {
        Draft draft;
        draft.input("X", Shape{2, 1, 2}, {0.5f, -0.5f, 1.0f, 0.25f});
        draft.f32("W", Shape{1, 6, 2}, {
            0.1f, 0.2f, -0.3f, 0.4f,
            0.5f, -0.1f, 0.2f, 0.3f,
            -0.2f, 0.6f, 0.4f, -0.5f
        });
        draft.f32("R", Shape{1, 6, 2}, {
            0.2f, -0.1f, 0.3f, 0.2f,
            -0.4f, 0.5f, 0.1f, -0.2f,
            0.3f, 0.1f, -0.2f, 0.4f
        });
        draft.f32("B", Shape{1, 12}, {
            0.1f, -0.1f, 0.05f, 0.0f, -0.05f, 0.1f,
            0.0f, 0.05f, -0.05f, 0.1f, 0.02f, -0.02f
        });
        draft.op("GRU", {"X", "W", "R", "B"}, {"Y", "Yh"},
                 {{"hidden_size", std::int64_t{2}}, {"linear_before_reset", std::int64_t{1}}}, "gru");
        draft.output("Yh");
        auto evaluation = prepare(draft, options);
        const float x[2][2] = {{0.5f, -0.5f}, {1.0f, 0.25f}};
        const float W[6][2] = {{0.1f, 0.2f}, {-0.3f, 0.4f}, {0.5f, -0.1f}, {0.2f, 0.3f}, {-0.2f, 0.6f}, {0.4f, -0.5f}};
        const float R[6][2] = {{0.2f, -0.1f}, {0.3f, 0.2f}, {-0.4f, 0.5f}, {0.1f, -0.2f}, {0.3f, 0.1f}, {-0.2f, 0.4f}};
        const float Wb[6] = {0.1f, -0.1f, 0.05f, 0.0f, -0.05f, 0.1f};
        const float Rb[6] = {0.0f, 0.05f, -0.05f, 0.1f, 0.02f, -0.02f};
        float h[2] = {0.0f, 0.0f};
        auto sig = [](float v) { return 1.0f / (1.0f + std::exp(-v)); };
        for (int t = 0; t < 2; ++t) {
            float xw[6]{}, hr[6]{};
            for (int i = 0; i < 6; ++i) {
                xw[i] = Wb[i] + x[t][0] * W[i][0] + x[t][1] * W[i][1];
                hr[i] = Rb[i] + h[0] * R[i][0] + h[1] * R[i][1];
            }
            for (int j = 0; j < 2; ++j) {
                float z = sig(xw[j] + hr[j]);
                float r = sig(xw[2 + j] + hr[2 + j]);
                float n = std::tanh(xw[4 + j] + r * hr[4 + j]);
                h[j] = (1.0f - z) * n + z * h[j];
            }
        }
        // Tolerance, not bit-exact: the CUDA gates use approximate intrinsics and the CPU gates ONNX Runtime's
        // rational approximations, while this oracle uses libm.
        check_outputs("gru forward lbr1", evaluation,
                      {ExpectedOutput{"Yh", Shape{1, 1, 2}, {h[0], h[1]}}},
                      false, options.backend == Backend::Cuda);
    });
}

// Gemm, MatMul and GRU through each backend's distinct paths. CUDA: unrolled dots with constant or runtime B (recorded
// for refine_gpu_dots once k >= 16), RDom reductions past max_unrolled_dot, the GRU with compile-time transposed or
// runtime weights. CPU: one or several 256-wide k blocks, column-blocked and row-vectorized (narrow) outputs, packed
// constant or runtime GRU weights. The Gemm/MatMul operands keep every summation order exact.
void test_dots_and_gru(TestSuite& suite, const RunOptions& options) {
    struct GemmCase {
        const char* name;
        int m;
        int k;
        int n;
        bool trans_b;
        bool runtime_b;
        bool full_bias;
        float alpha;
        float beta;
    };
    const GemmCase gemms[] = {
        {"gemm transB bias k96", 1, 96, 64, true, false, false, 1.0f, 1.0f},
        {"gemm alpha beta k300", 3, 300, 40, false, false, true, 2.0f, 0.5f},
        {"gemm runtime transB", 2, 20, 16, true, true, false, 1.0f, 1.0f},
        {"gemm narrow n2", 9, 32, 2, true, false, false, 1.0f, 1.0f},
    };
    int salt = 100;
    for (const auto& item : gemms) {
        const Shape a_shape{item.m, item.k};
        const Shape b_shape = item.trans_b ? Shape{item.n, item.k} : Shape{item.k, item.n};
        const Shape c_shape = item.full_bias ? Shape{item.m, item.n} : Shape{item.n};
        const auto a = fill_varied(a_shape, salt);
        const auto b = fill_varied(b_shape, salt + 1);
        const auto c = fill_varied(c_shape, salt + 2);
        salt += 3;
        Draft draft;
        draft.input("A", a_shape, a);
        if (item.runtime_b) {
            draft.input("B", b_shape, b);
        } else {
            draft.f32("B", b_shape, b);
        }
        draft.f32("C", c_shape, c);
        draft.op("Gemm", {"A", "B", "C"}, {"Y"},
                 {{"transB", std::int64_t{item.trans_b ? 1 : 0}}, {"alpha", item.alpha}, {"beta", item.beta}}, "gemm");
        draft.output("Y");
        check_model(suite, item.name, std::move(draft), options,
                    {ExpectedOutput{"Y", Shape{item.m, item.n},
                                    gemm_oracle(a, b, &c, item.m, item.k, item.n, item.trans_b, item.alpha, item.beta)}},
                    true);
    }

    struct MatMulCase {
        const char* name;
        Shape a_shape;
        int n;
    };
    const MatMulCase matmuls[] = {
        {"matmul k9 n96 rows70", Shape{1, 70, 9}, 96},
        {"matmul k64 n1 rows16", Shape{1, 16, 64}, 1},
        {"matmul k300 batch2", Shape{2, 5, 300}, 12},
    };
    for (const auto& item : matmuls) {
        const int k = item.a_shape.back();
        const int rows = static_cast<int>(element_count(item.a_shape)) / k;
        const Shape b_shape{k, item.n};
        Shape y_shape = item.a_shape;
        y_shape.back() = item.n;
        const auto a = fill_varied(item.a_shape, salt);
        const auto b = fill_varied(b_shape, salt + 1);
        salt += 2;
        Draft draft;
        draft.input("A", item.a_shape, a);
        draft.f32("B", b_shape, b);
        draft.op("MatMul", {"A", "B"}, {"Y"}, {}, "matmul");
        draft.output("Y");
        check_model(suite, item.name, std::move(draft), options,
                    {ExpectedOutput{"Y", y_shape, gemm_oracle(a, b, nullptr, rows, k, item.n, false, 1.0f, 0.0f)}},
                    true);
    }

    // One graph output per case (the CUDA harness realizes a single caller-owned output): Y, or Yh alone.
    const auto gru_case = [&](const std::string& name, int seq, int input, int hidden, bool runtime_weights,
                              bool bias_and_h0, bool yh_only, int gru_salt) {
        run_case(suite, name, [&] {
            const Shape x_shape{seq, 1, input};
            const Shape w_shape{1, 3 * hidden, input};
            const Shape r_shape{1, 3 * hidden, hidden};
            const Shape b_shape{1, 6 * hidden};
            const Shape h_shape{1, 1, hidden};
            const auto x = fill_varied(x_shape, gru_salt, 2.0f);
            const auto w = fill_varied(w_shape, gru_salt + 1, 0.5f);
            const auto r = fill_varied(r_shape, gru_salt + 2, 0.25f);
            const auto bias = fill_varied(b_shape, gru_salt + 3, 0.25f);
            const auto h0 = fill_varied(h_shape, gru_salt + 4);
            Draft draft;
            draft.input("X", x_shape, x);
            if (runtime_weights) {
                draft.input("W", w_shape, w);
                draft.input("R", r_shape, r);
            } else {
                draft.f32("W", w_shape, w);
                draft.f32("R", r_shape, r);
            }
            std::vector<std::string> inputs{"X", "W", "R"};
            if (bias_and_h0) {
                draft.f32("B", b_shape, bias);
                draft.input("H0", h_shape, h0);
                inputs = {"X", "W", "R", "B", "", "H0"};
            }
            draft.op("GRU", inputs, yh_only ? std::vector<std::string>{"Y", "Yh"} : std::vector<std::string>{"Y"},
                     {{"hidden_size", std::int64_t{hidden}}, {"linear_before_reset", std::int64_t{1}}}, "gru");
            draft.output(yh_only ? "Yh" : "Y");
            const auto y = gru_oracle(x, w, r, bias_and_h0 ? &bias : nullptr, bias_and_h0 ? &h0 : nullptr, seq, input,
                                      hidden);
            auto evaluation = prepare(draft, options);
            // Tolerance: the CUDA gates use approximate intrinsics, the CPU gates ONNX Runtime's rational
            // approximations.
            check_outputs(name, evaluation,
                          {yh_only ? ExpectedOutput{"Yh", h_shape, std::vector<float>(y.end() - hidden, y.end())}
                                   : ExpectedOutput{"Y", Shape{seq, 1, 1, hidden}, y}},
                          false, options.backend == Backend::Cuda);
        });
    };
    gru_case("gru h32 seq12 bias h0", 12, 10, 32, false, true, false, 130);
    gru_case("gru h8 seq5 runtime weights yh", 5, 6, 8, true, false, true, 140);
}

void test_shared_initializer(TestSuite& suite, const RunOptions& options) {
    run_case(suite, "shared raw and packed initializer", [&] {
        const Shape input_shape{1, 4, 8, 8};
        const Shape weight_shape{8, 4, 1, 1};
        const auto input = fill_dyadic(input_shape, 40);
        const auto weight = fill_dyadic(weight_shape, 41);
        ConvSpec packed = conv_spec("packed", 1, 4, 8, 8, 8, 1, 1, 1, 1, 0, 1, false);
        ConvSpec raw = conv_spec("raw", 1, 4, 8, 8, 8, 1, 1, 2, 2, 0, 1, false);
        Draft draft;
        draft.input("X", input_shape, input);
        draft.f32("W", weight_shape, weight);
        draft.op("Conv", {"X", "W"}, {"Ypacked"}, conv_attributes(packed), "packed");
        draft.op("Conv", {"X", "W"}, {"Yraw"}, conv_attributes(raw), "raw");
        draft.output("Ypacked");
        draft.output("Yraw");
        auto evaluation = prepare(draft, options);
        check_outputs("shared raw and packed initializer", evaluation,
                      {ExpectedOutput{"Ypacked", conv_output_shape(packed),
                                      conv_oracle(input, input_shape, weight, weight_shape, nullptr, packed)},
                       ExpectedOutput{"Yraw", conv_output_shape(raw),
                                      conv_oracle(input, input_shape, weight, weight_shape, nullptr, raw)}},
                      false, false);
    });
}

void test_invalid(TestSuite& suite) {
    const Shape image{1, 4, 8, 8};
    const auto pixels = fill_dyadic(image, 1);
    auto conv = [&](NameMap<Attribute> attributes, std::vector<std::string> inputs, bool runtime_weight) {
        Draft draft;
        draft.input("X", image, pixels);
        if (runtime_weight) {
            draft.input("W", Shape{4, 4, 1, 1}, fill_dyadic(Shape{4, 4, 1, 1}, 2));
        } else if (std::find(inputs.begin(), inputs.end(), "W") != inputs.end()) {
            draft.f32("W", Shape{4, 4, 1, 1}, fill_dyadic(Shape{4, 4, 1, 1}, 2));
        }
        draft.op("Conv", std::move(inputs), {"Y"}, std::move(attributes), "bad-conv");
        draft.output("Y");
        return draft;
    };
    NameMap<Attribute> base;
    base.emplace("strides", std::vector<std::int64_t>{1, 1});
    base.emplace("pads", std::vector<std::int64_t>{0, 0, 0, 0});
    base.emplace("dilations", std::vector<std::int64_t>{1, 1});
    auto with = [&](std::string key, Attribute value) {
        auto attributes = base;
        attributes.insert_or_assign(std::move(key), std::move(value));
        return attributes;
    };
    reject_validate(suite, "conv rejects auto_pad", conv(with("auto_pad", std::string{"SAME_UPPER"}), {"X", "W"}, false),
                    "auto_pad");
    reject_validate(suite, "conv rejects negative pad",
                    conv(with("pads", std::vector<std::int64_t>{0, -1, 0, 0}), {"X", "W"}, false), "pads");
    reject_validate(suite, "conv rejects kernel_shape mismatch",
                    conv(with("kernel_shape", std::vector<std::int64_t>{3, 3}), {"X", "W"}, false), "kernel_shape");
    reject_validate(suite, "conv rejects indivisible group", conv(with("group", std::int64_t{3}), {"X", "W"}, false),
                    "group");
    reject_validate(suite, "conv rejects missing weight", conv(base, {"X"}, false), "inputs");
    reject_validate(suite, "conv rejects runtime weight", conv(base, {"X", "W"}, true), "initializer");
    {
        Draft draft;
        const Shape weight_shape{4, 4, 3, 3};
        draft.input("X", image, pixels);
        draft.f32("W", weight_shape, fill_dyadic(weight_shape, 2));
        auto attributes = base;
        attributes.insert_or_assign("dilations", std::vector<std::int64_t>{4, 4});
        draft.op("Conv", {"X", "W"}, {"Y"}, std::move(attributes), "bad-conv");
        draft.output("Y");
        reject_validate(suite, "conv rejects nonpositive output", std::move(draft), "nonpositive");
    }
    reject_validate(suite, "conv rejects unknown attribute", conv(with("bogus", std::int64_t{1}), {"X", "W"}, false),
                    "unsupported attribute");

    auto pool = [&](NameMap<Attribute> attributes, std::vector<std::string> outputs) {
        Draft draft;
        draft.input("X", image, pixels);
        draft.op("MaxPool", {"X"}, std::move(outputs), std::move(attributes), "bad-pool");
        draft.output("Y");
        return draft;
    };
    reject_validate(suite, "maxpool rejects indices",
                    pool(pool_attributes(true), {"Y", "indices"}), "indices");
    auto bad_kernel = pool_attributes(true);
    bad_kernel.insert_or_assign("kernel_shape", std::vector<std::int64_t>{3, 3});
    reject_validate(suite, "maxpool rejects kernel", pool(bad_kernel, {"Y"}), "kernel_shape");
    auto bad_ceil = pool_attributes(true);
    bad_ceil.insert_or_assign("ceil_mode", std::int64_t{1});
    reject_validate(suite, "maxpool rejects ceil_mode", pool(bad_ceil, {"Y"}), "ceil_mode");
    auto bad_stride = pool_attributes(false);
    bad_stride.insert_or_assign("strides", std::vector<std::int64_t>{1, 1});
    reject_validate(suite, "maxpool rejects stride", pool(bad_stride, {"Y"}), "strides");

    auto reshape = [&](std::vector<std::int64_t> target, std::int64_t opset, bool allowzero) {
        Draft draft;
        draft.graph.opset = opset;
        draft.input("X", Shape{1, 4, 5, 3}, fill_dyadic(Shape{1, 4, 5, 3}, 3));
        draft.i64("S", Shape{static_cast<std::int32_t>(target.size())}, target);
        NameMap<Attribute> attributes;
        if (allowzero) {
            attributes.emplace("allowzero", std::int64_t{1});
        }
        draft.op("Reshape", {"X", "S"}, {"Y"}, std::move(attributes), "bad-reshape");
        draft.output("Y");
        return draft;
    };
    reject_validate(suite, "reshape rejects two inferred axes", reshape({1, -1, -1}, 11, false), "-1");
    reject_validate(suite, "reshape rejects element-count change", reshape({1, 7}, 11, false), "element count");
    reject_validate(suite, "reshape rejects dimensions below -1", reshape({1, -2, 4}, 11, false), "below -1");
    reject_validate(suite, "reshape rejects allowzero before opset 14", reshape({1, 60}, 11, true), "allowzero");
    reject_validate(suite, "reshape rejects allowzero=1", reshape({1, 60}, 14, true), "allowzero");

    auto resize = [&](bool coordinate, bool nearest, std::vector<float> scales, bool sizes) {
        Draft draft;
        draft.input("X", Shape{1, 2, 4, 4}, fill_dyadic(Shape{1, 2, 4, 4}, 4));
        draft.f32("scales", Shape{4}, std::move(scales));
        NameMap<Attribute> attributes;
        attributes.emplace("mode", std::string{"nearest"});
        if (coordinate) {
            attributes.emplace("coordinate_transformation_mode", std::string{"asymmetric"});
        }
        if (nearest) {
            attributes.emplace("nearest_mode", std::string{"floor"});
        }
        std::vector<std::string> inputs{"X", "", "scales"};
        if (sizes) {
            draft.i64("sizes", Shape{4}, {1, 2, 8, 8});
            inputs.push_back("sizes");
        }
        draft.op("Resize", std::move(inputs), {"Y"}, std::move(attributes), "bad-resize");
        draft.output("Y");
        return draft;
    };
    reject_validate(suite, "resize rejects default half_pixel", resize(false, true, {1, 1, 2, 2}, false), "half_pixel");
    reject_validate(suite, "resize rejects default nearest mode", resize(true, false, {1, 1, 2, 2}, false),
                    "round_prefer_floor");
    reject_validate(suite, "resize rejects fractional scale", resize(true, true, {1, 1, 1.5f, 2}, false),
                    "positive integers");
    reject_validate(suite, "resize rejects sizes", resize(true, true, {1, 1, 2, 2}, true), "sizes");
    {
        Draft draft;
        draft.input("X", Shape{1, 2, 4, 4}, fill_dyadic(Shape{1, 2, 4, 4}, 4));
        draft.f32("scales", Shape{4}, {1, 1, 2, 2});
        NameMap<Attribute> attributes;
        attributes.emplace("mode", std::string{"linear"});
        attributes.emplace("coordinate_transformation_mode", std::string{"asymmetric"});
        attributes.emplace("nearest_mode", std::string{"floor"});
        draft.op("Resize", {"X", "", "scales"}, {"Y"}, std::move(attributes), "bad-resize-mode");
        draft.output("Y");
        reject_validate(suite, "resize rejects linear mode", std::move(draft), "mode");
    }

    reject_validate(suite, "transpose rejects missing perm", [&] {
        Draft draft;
        draft.input("X", image, pixels);
        draft.op("Transpose", {"X"}, {"Y"}, {}, "bad-transpose");
        draft.output("Y");
        return draft;
    }(), "perm");
    reject_validate(suite, "transpose rejects non-bijection", [&] {
        Draft draft;
        draft.input("X", image, pixels);
        draft.op("Transpose", {"X"}, {"Y"},
                 NameMap<Attribute>{{"perm", std::vector<std::int64_t>{0, 0, 1, 2}}}, "bad-transpose");
        draft.output("Y");
        return draft;
    }(), "bijection");

    reject_validate(suite, "relu rejects attributes", [&] {
        Draft draft;
        draft.input("X", Shape{4}, fill_dyadic(Shape{4}, 5));
        draft.op("Relu", {"X"}, {"Y"}, NameMap<Attribute>{{"alpha", std::int64_t{1}}}, "bad-relu");
        draft.output("Y");
        return draft;
    }(), "unsupported attribute");
    reject_validate(suite, "sigmoid rejects arity", [&] {
        Draft draft;
        draft.input("X", Shape{4}, fill_dyadic(Shape{4}, 5));
        draft.input("Z", Shape{4}, fill_dyadic(Shape{4}, 6));
        draft.op("Sigmoid", {"X", "Z"}, {"Y"}, {}, "bad-sigmoid");
        draft.output("Y");
        return draft;
    }(), "inputs");
    reject_validate(suite, "add rejects broadcast", [&] {
        Draft draft;
        draft.input("A", Shape{1, 3, 4, 4}, fill_dyadic(Shape{1, 3, 4, 4}, 7));
        draft.input("B", Shape{1, 2, 4, 4}, fill_dyadic(Shape{1, 2, 4, 4}, 8));
        draft.op("Add", {"A", "B"}, {"Y"}, {}, "bad-add");
        draft.output("Y");
        return draft;
    }(), "broadcast");
    reject_validate(suite, "add rejects attributes", [&] {
        Draft draft;
        draft.input("A", Shape{4}, fill_dyadic(Shape{4}, 7));
        draft.input("B", Shape{4}, fill_dyadic(Shape{4}, 8));
        draft.op("Add", {"A", "B"}, {"Y"}, NameMap<Attribute>{{"axis", std::int64_t{0}}}, "bad-add");
        draft.output("Y");
        return draft;
    }(), "unsupported attribute");
}

void test_cuda_emitters(TestSuite& suite, const RunOptions& options) {
    run_unary(suite, options, "Relu", Shape{1, 8, 32, 32}, 50, false);
    run_unary(suite, options, "Sigmoid", Shape{1, 8, 32, 32}, 51, true);
    run_add(suite, options, "cuda add constant", Shape{1, 8, 32, 32}, Shape{1, 8, 1, 1}, false, true, 52);
    run_conv(suite, options, conv_spec("cuda conv", 1, 8, 16, 24, 24, 3, 3, 1, 1, 1, 1, true), 53);
    run_pool(suite, options, "cuda maxpool negative odd", Shape{1, 8, 32, 34}, true, false, true, 54);
    run_reshape(suite, options, Shape{1, 8, 32, 32}, {1, 8, 16, 64}, 55);
    run_resize(suite, options, Shape{1, 4, 16, 16}, 2, 2, true, false, false, 56);
    run_transpose(suite, options, Shape{1, 8, 32, 24}, {0, 2, 3, 1}, 57);
}

void test_cuda_depthwise(TestSuite& suite, const RunOptions& options) {
    struct Depthwise {
        const char* name;
        int n;
        int c;
        int m;
        int h;
        int w;
        int groups;
        int stride;
        int dilation;
        int pad;
        bool bias;
    };
    const Depthwise cases[] = {
        {"cuda depthwise channels512", 1, 512, 512, 1, 1, 512, 1, 1, 1, true},
        {"cuda depthwise 5x7", 1, 16, 16, 5, 7, 16, 1, 1, 1, true},
        {"cuda depthwise batch2", 2, 8, 8, 7, 9, 8, 1, 1, 1, false},
        {"cuda depthwise row", 1, 32, 32, 1, 17, 32, 1, 1, 1, false},
        {"cuda depthwise multiplier", 1, 8, 16, 7, 9, 8, 1, 1, 1, true},
        {"cuda depthwise stride2", 1, 16, 16, 9, 11, 16, 2, 1, 1, true},
        {"cuda depthwise dilation2", 1, 8, 8, 9, 11, 8, 1, 2, 2, false},
    };
    int salt = 60;
    for (const auto& item : cases) {
        ConvSpec spec = conv_spec(item.name, item.n, item.c, item.m, item.h, item.w, 3, 3, item.stride, item.stride,
                                  item.pad, item.groups, item.bias);
        spec.dy = item.dilation;
        spec.dx = item.dilation;
        run_conv(suite, options, spec, salt);
        salt += 2;
    }
}

Halide::Buffer<float> dense_weight(const std::vector<float>& weight, int m, int c) {
    Halide::Buffer<float> buffer(1, 1, c, m);
    for (int channel = 0; channel < m; ++channel) {
        for (int input = 0; input < c; ++input) {
            buffer(0, 0, input, channel) = weight[static_cast<std::size_t>(channel * c + input)];
        }
    }
    buffer.set_host_dirty(true);
    return buffer;
}

void bind_input(HeldEvaluation& evaluation, std::string_view name, const std::vector<float>& values, const Shape& shape) {
    auto bindings = evaluation.built.builder->input_bindings();
    const auto found = std::find_if(bindings.begin(), bindings.end(), [&](const auto& binding) {
        return binding.original_name == name;
    });
    require(found != bindings.end(), "missing input binding " + std::string(name));
    evaluation.storage.push_back(values);
    auto buffer = wrap_onnx(evaluation.storage.back(), shape);
    Halide::ImageParam parameter = found->parameter;
    parameter.set(buffer);
    evaluation.inputs.push_back(std::move(buffer));
}

void test_cuda_weight_layout(TestSuite& suite, const RunOptions& options) {
    run_case(suite, "cuda weight layout dense padded shifted", [&] {
        constexpr int n = 1;
        constexpr int c = 32;
        constexpr int m = 64;
        constexpr int hw = 160;
        const Shape input_shape{n, c, hw, hw};
        const Shape weight_shape{m, c, 1, 1};
        const Shape bias_shape{m};
        const auto input_a = fill_dyadic(input_shape, 90);
        const auto input_b = fill_dyadic(input_shape, 91);
        const auto weight = fill_dyadic(weight_shape, 92);
        const auto bias = bias_values(m);
        ConvSpec spec = conv_spec("cuda-weight-layout", n, c, m, hw, hw, 1, 1, 1, 1, 0, 1, true);
        Draft draft;
        draft.input("X", input_shape, input_a);
        draft.f32("W", weight_shape, weight);
        draft.f32("B", bias_shape, bias);
        draft.op("Conv", {"X", "W", "B"}, {"Y"}, conv_attributes(spec), "weight-layout");
        draft.output("Y");
        const auto expected_a = conv_oracle(input_a, input_shape, weight, weight_shape, &bias, spec);
        const auto expected_b = conv_oracle(input_b, input_shape, weight, weight_shape, &bias, spec);
        const auto output_shape = conv_output_shape(spec);
        auto evaluation = prepare(draft, options);
        require(evaluation.built.outputs.size() == 1, "weight-layout output count");
        require(evaluation.built.outputs[0].shape == output_shape, "weight-layout output shape");
        auto weights = evaluation.built.builder->weight_bindings();
        const auto found = std::find_if(weights.begin(), weights.end(), [](const auto& binding) {
            return binding.original_name == "W";
        });
        require(found != weights.end(), "missing weight binding W");
        require(found->layout == halide_onnx::compiler::WeightLayout::Raw, "cuda weight layout is not raw");
        require(found->parameter.dimensions() == 4, "cuda weight rank");
        require(found->shape == weight_shape, "cuda weight physical shape " + shape_text(found->shape));
        Halide::ImageParam weight_parameter = found->parameter;

        auto realize_layout = [&](Halide::Buffer<float>& weight_buffer, const std::vector<float>& input,
                                  const std::vector<float>& expected, std::string_view label) {
            weight_buffer.set_host_dirty(true);
            weight_parameter.set(weight_buffer);
            bind_input(evaluation, "X", input, input_shape);
            auto destination = make_output(output_shape);
            const auto actual = realize_one(evaluation.built, destination, output_shape, true);
            expect_close(label, actual, expected);
            return actual;
        };

        auto dense = dense_weight(weight, m, c);
        const auto first = realize_layout(dense, input_a, expected_a, "dense");

        Halide::Buffer<float> padded_storage(1, 1, c + 1, m);
        padded_storage.fill(std::numeric_limits<float>::quiet_NaN());
        for (int channel = 0; channel < m; ++channel) {
            for (int input = 0; input < c; ++input) {
                padded_storage(0, 0, input, channel) = weight[static_cast<std::size_t>(channel * c + input)];
            }
        }
        Halide::Buffer<float> padded(padded_storage.cropped(2, 0, c));
        require(padded.raw_buffer()->host == padded_storage.raw_buffer()->host, "padded weight view does not alias storage");
        require(padded.dim(0).stride() == 1, "padded weight stride(0) is not 1");
        require(padded.dim(2).extent() == c, "padded weight channel extent");
        require(padded.dim(3).stride() == c + 1, "padded weight outer stride");
        realize_layout(padded, input_b, expected_b, "padded-outer-stride");

        Halide::Buffer<float> shifted(1, 1, c, m + 2);
        shifted.fill(std::numeric_limits<float>::quiet_NaN());
        shifted.set_min(0, 0, 0, -1);
        for (int channel = 0; channel < m; ++channel) {
            for (int input = 0; input < c; ++input) {
                shifted(0, 0, input, channel) = weight[static_cast<std::size_t>(channel * c + input)];
            }
        }
        require(shifted.dim(0).stride() == 1, "shifted weight stride(0) is not 1");
        require(shifted.dim(3).min() == -1, "shifted weight minimum");
        realize_layout(shifted, input_a, expected_a, "shifted-min");

        auto dense_again = dense_weight(weight, m, c);
        const auto repeated = realize_layout(dense_again, input_a, expected_a, "dense-again");
        expect_exact("dense-again identity", repeated, first);
    });
}

void test_cuda_conv_chain(TestSuite& suite, const RunOptions& options) {
    run_case(suite, "cuda internal dense depthwise pointwise chain with ragged tiles", [&] {
        const ConvSpec dense = conv_spec("dense", 2, 5, 12, 13, 37, 3, 3, 1, 1, 1, 1, true);
        const ConvSpec depthwise = conv_spec("depthwise", 2, 12, 12, 13, 37, 3, 3, 1, 1, 1, 12, true);
        const ConvSpec pointwise = conv_spec("pointwise", 2, 12, 40, 13, 37, 1, 1, 1, 1, 0, 1, true);
        const Shape input_shape{2, 5, 13, 37};
        const auto input = fill_dyadic(input_shape, 61);
        Draft draft;
        draft.input("X", input_shape, input);
        std::vector<float> values = input;
        Shape shape = input_shape;
        std::string previous = "X";
        int salt = 62;
        for (const auto* spec : {&dense, &depthwise, &pointwise}) {
            const Shape weight_shape{spec->m, spec->c / spec->groups, spec->kh, spec->kw};
            const auto weight = fill_dyadic(weight_shape, salt++);
            const auto bias = bias_values(spec->m);
            const std::string name(spec->name);
            draft.f32(name + "_W", weight_shape, weight);
            draft.f32(name + "_B", Shape{spec->m}, bias);
            draft.op("Conv", {previous, name + "_W", name + "_B"}, {name}, conv_attributes(*spec), name);
            values = conv_oracle(values, shape, weight, weight_shape, &bias, *spec);
            shape = conv_output_shape(*spec);
            previous = name;
        }
        draft.output("pointwise");
        auto evaluation = prepare(draft, options);
        check_outputs("cuda conv chain", evaluation, {ExpectedOutput{"pointwise", shape, values}}, false, true);
    });
}

void test_cuda_rejections(TestSuite& suite, const RunOptions& options) {
    run_case(suite, "cuda rejects capability 89", [&] {
        Draft draft;
        draft.input("X", Shape{1, 1, 8, 8}, fill_dyadic(Shape{1, 1, 8, 8}, 1));
        draft.op("Relu", {"X"}, {"Y"}, {}, "capability");
        draft.output("Y");
        validate_graph(draft.graph);
        std::string message;
        try {
            auto built = assemble(std::move(draft.graph), cuda_build(options, 89));
            (void)built;
        } catch (const Halide::Error& error) {
            message = error.what();
        } catch (const std::exception& error) {
            message = error.what();
        }
        require(!message.empty(), "capability 89 was accepted");
        require(message.find("89") != std::string::npos, message);
    });
    run_case(suite, "cuda rejects rank 17", [&] {
        Draft draft;
        draft.input("wide_input", Shape(17, 1), {-0.5f});
        draft.op("Relu", {"wide_input"}, {"wide_output"}, {}, "rank17");
        draft.output("wide_output");
        validate_graph(draft.graph);
        std::string message;
        try {
            auto built = assemble(std::move(draft.graph), cuda_build(options, options.cuda_capability));
            (void)built;
        } catch (const Halide::Error& error) {
            message = error.what();
        } catch (const std::exception& error) {
            message = error.what();
        }
        require(!message.empty(), "rank-17 cuda assembly was accepted");
        require(message.find("17") != std::string::npos, message);
        require(message.find("16") != std::string::npos, message);
        require(message.find("wide_input") != std::string::npos || message.find("wide_output") != std::string::npos,
                message);
    });
}

std::string usage() {
    return "usage: halide_onnx_test_emitters --backend cpu|cuda [--autoscheduler-plugin ABSOLUTE_PATH --cuda-capability N]";
}

int parse_capability(std::string_view text) {
    int value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) {
        throw std::runtime_error(usage());
    }
    return value;
}

RunOptions parse_options(int argc, char** argv) {
    RunOptions options;
    bool saw_backend = false;
    bool saw_plugin = false;
    bool saw_capability = false;
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument = argv[index];
        const auto require_value = [&](std::string_view flag) {
            if (index + 1 >= argc) {
                throw std::runtime_error(usage());
            }
            return std::string_view(argv[++index]);
        };
        if (argument == "--help") {
            std::cout << usage() << '\n';
            std::exit(0);
        } else if (argument == "--backend") {
            const auto value = require_value(argument);
            if (value == "cpu") {
                options.backend = Backend::Cpu;
            } else if (value == "cuda") {
                options.backend = Backend::Cuda;
            } else {
                throw std::runtime_error(usage());
            }
            saw_backend = true;
        } else if (argument == "--autoscheduler-plugin") {
            options.plugin = std::filesystem::path(require_value(argument));
            saw_plugin = true;
        } else if (argument == "--cuda-capability") {
            options.cuda_capability = parse_capability(require_value(argument));
            saw_capability = true;
        } else {
            throw std::runtime_error(usage());
        }
    }
    if (!saw_backend) {
        throw std::runtime_error(usage());
    }
    if (options.backend == Backend::Cpu) {
        if (saw_plugin || saw_capability) {
            throw std::runtime_error(usage());
        }
        return options;
    }
    if (!saw_plugin || !saw_capability) {
        throw std::runtime_error(usage());
    }
    require(options.plugin.is_absolute(), "autoscheduler plugin path must be absolute");
    require(std::filesystem::is_regular_file(options.plugin), "autoscheduler plugin is missing");
    constexpr int allowed[] = {30, 32, 35, 50, 61, 70, 75, 80, 86};
    require(std::find(std::begin(allowed), std::end(allowed), options.cuda_capability) != std::end(allowed),
            "cuda capability is not a supported Halide 21 baseline");
    return options;
}

}

int main(int argc, char** argv) {
    try {
        halide_onnx::detail::verify_compiler_job();
        const auto options = parse_options(argc, argv);
        TestSuite suite;
        std::cout << "emitters " << (options.backend == Backend::Cpu ? "cpu" : "cuda") << std::endl;
        if (options.backend == Backend::Cpu) {
            test_conv_suite(suite, options);
            test_other_math(suite, options);
            test_dots_and_gru(suite, options);
            test_shared_initializer(suite, options);
            test_invalid(suite);
        } else {
            test_cuda_rejections(suite, options);
            test_cuda_emitters(suite, options);
            test_dots_and_gru(suite, options);
            test_cuda_depthwise(suite, options);
            test_cuda_weight_layout(suite, options);
            test_cuda_conv_chain(suite, options);
            test_invalid(suite);
        }
        return suite.finish();
    } catch (const Halide::Error& error) {
        std::cerr << "halide_onnx_test_emitters: Halide error: " << error.what() << '\n';
        return 1;
    } catch (const std::exception& error) {
        std::cerr << "halide_onnx_test_emitters: " << error.what() << '\n';
        return 1;
    }
}
