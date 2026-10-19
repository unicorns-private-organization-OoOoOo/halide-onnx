#include "halide_onnx/compiler/emitters.h"
#include "halide_onnx/compiler/builder.h"
#include "halide_onnx/compiler/emit_ir.h"
#include "inference.h"

#include <Halide.h>

#include <algorithm>
#include <array>
#include <exception>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace halide_onnx::compiler {
namespace {

template<std::size_t Count>
std::array<std::int32_t, Count> integer_list(const Node& node, std::string_view name) {
    const auto found = node.attributes.find(name);
    if (found == node.attributes.end()) {
        node_error(node, "missing inferred attribute '" + std::string(name) + "'");
    }
    const auto* values = std::get_if<std::vector<std::int64_t>>(&found->second);
    if (!values || values->size() != Count) {
        node_error(node, "attribute '" + std::string(name) + "' does not match its inferred rank");
    }
    std::array<std::int32_t, Count> narrowed{};
    for (std::size_t index = 0; index < Count; ++index) {
        const auto value = (*values)[index];
        if (value < 0 || value > std::numeric_limits<std::int32_t>::max()) {
            node_error(node, "attribute '" + std::string(name) + "' exceeds int32 convolution arithmetic");
        }
        narrowed[index] = static_cast<std::int32_t>(value);
    }
    return narrowed;
}

std::int32_t integer_attribute(const Node& node, std::string_view name) {
    const auto found = node.attributes.find(name);
    if (found == node.attributes.end()) {
        node_error(node, "missing inferred attribute '" + std::string(name) + "'");
    }
    const auto* value = std::get_if<std::int64_t>(&found->second);
    if (!value || *value <= 0 || *value > std::numeric_limits<std::int32_t>::max()) {
        node_error(node, "attribute '" + std::string(name) + "' is not a positive int32 value");
    }
    return static_cast<std::int32_t>(*value);
}

bool all_equal(const std::array<std::int32_t, 4>& values, std::int32_t expected) {
    return std::all_of(values.begin(), values.end(), [&](auto value) { return value == expected; });
}

bool parallel_rows(std::int32_t output_channels, std::int32_t group_channels, std::int32_t kernel_h,
                   std::int32_t kernel_w, std::int32_t output_height, std::int32_t output_width) {
    if (output_height >= 160) {
        return true;
    }
    const std::array<std::int64_t, 6> extents{
        output_channels, group_channels, kernel_h, kernel_w, output_height, output_width};
    std::int64_t flops = 2;
    for (const auto extent : extents) {
        if (extent != 0 && flops > std::numeric_limits<std::int64_t>::max() / extent) {
            return true;
        }
        flops *= extent;
    }
    return flops >= 2'000'000;
}

bool packed_output8(std::int32_t groups, std::int32_t output_channels, std::int32_t kernel_h,
                    std::int32_t kernel_w, std::int32_t stride_y, std::int32_t stride_x,
                    std::int32_t dilation_y, std::int32_t dilation_x,
                    const std::array<std::int32_t, 4>& pads, std::int32_t output_width) {
    if (groups != 1 || output_channels < 8 || output_channels % 8 != 0) {
        return false;
    }
    const bool pointwise = kernel_h == 1 && kernel_w == 1 && stride_y == 1 && stride_x == 1 &&
                           all_equal(pads, 0) && output_width >= 4 && output_width % 4 == 0;
    const bool down2 = kernel_h == 3 && kernel_w == 3 && stride_y == 2 && stride_x == 2 &&
                       all_equal(pads, 1) && dilation_y == 1 && dilation_x == 1 &&
                       output_width >= 8 && output_width % 8 == 0;
    return pointwise || down2;
}

bool panel_output(std::int32_t groups, std::int32_t output_channels, std::int32_t kernel_h,
                  std::int32_t kernel_w, std::int32_t stride_y, std::int32_t stride_x,
                  const std::array<std::int32_t, 4>& pads, std::int32_t output_width) {
    return groups == 1 && kernel_h == 1 && kernel_w == 1 && stride_y == 1 && stride_x == 1 &&
           all_equal(pads, 0) && output_channels >= 2 && output_channels % 2 == 0 &&
           output_width >= 8 && output_width % 8 == 0;
}

bool depthwise_spatial(std::int32_t groups, std::int32_t output_channels, std::int32_t group_channels,
                       std::int32_t kernel_h, std::int32_t kernel_w, std::int32_t stride_y,
                       std::int32_t stride_x, std::int32_t dilation_y, std::int32_t dilation_x,
                       const std::array<std::int32_t, 4>& pads) {
    return groups == output_channels && group_channels == 1 && kernel_h == 3 && kernel_w == 3 &&
           stride_y == 1 && stride_x == 1 && dilation_y == 1 && dilation_x == 1 && all_equal(pads, 1);
}

void require_reversed(const Node& node, const Halide::Func& func, const std::vector<Halide::Var>& onnx) {
    const auto args = func.args();
    if (args.size() != onnx.size()) {
        node_error(node, "function rank does not match its ONNX axes");
    }
    for (std::size_t axis = 0; axis < args.size(); ++axis) {
        if (args[axis].name() != onnx[onnx.size() - 1 - axis].name()) {
            node_error(node, "function arguments are not reversed ONNX axes");
        }
    }
}

Halide::Expr weight_at(const Halide::ImageParam& weights, bool packed, const Halide::Expr& kernel_x,
                       const Halide::Expr& kernel_y, const Halide::Expr& channel,
                       const Halide::Expr& output_channel) {
    if (packed) {
        const std::vector<Halide::Expr> coordinates{
            output_channel / 8, channel, kernel_y, kernel_x, output_channel % 8};
        return call(weights, coordinates);
    }
    const std::vector<Halide::Expr> coordinates{output_channel, channel, kernel_y, kernel_x};
    return call(weights, coordinates);
}

Halide::Expr bordered(const Halide::Func& input, std::int32_t input_height, std::int32_t input_width,
                      const Halide::Expr& ix, const Halide::Expr& iy, const Halide::Expr& channel,
                      const Halide::Expr& batch) {
    const auto inside = iy >= 0 && iy < input_height && ix >= 0 && ix < input_width;
    const std::vector<Halide::Expr> coordinates{
        batch, channel, Halide::clamp(iy, 0, input_height - 1), Halide::clamp(ix, 0, input_width - 1)};
    return Halide::select(inside, call(input, coordinates), 0.0f);
}

void schedule_packed(Halide::Func& output, Halide::Func& accumulator, const Halide::Var& x,
                     const Halide::Var& y, const Halide::Var& m, const Halide::Var& n,
                     const Halide::RDom& reduction, std::int32_t output_channels, bool parallel) {
    const int channels = output_channels % 16 == 0 ? 16 : 8;
    const int blocks = channels / 8;
    const Halide::Var x_outer("stem_x_outer");
    const Halide::Var x_inner("stem_x_inner");
    const Halide::Var m_outer("stem_m_outer");
    const Halide::Var m_inner("stem_m_inner");
    output.compute_root();
    output.split(x, x_outer, x_inner, 4, Halide::TailStrategy::GuardWithIf);
    output.split(m, m_outer, m_inner, channels, Halide::TailStrategy::GuardWithIf);
    output.reorder(x_inner, m_inner, x_outer, m_outer, y, n);
    output.vectorize(x_inner);
    output.unroll(m_inner);
    if (parallel) {
        output.parallel(y);
    }
    accumulator.compute_at(output, x_outer);
    accumulator.reorder_storage(m, x, y, n);
    accumulator.bound_storage(m, channels);
    accumulator.bound_storage(x, 4);
    const Halide::Var init_m_outer("stem_init_m_outer");
    const Halide::Var init_m_inner("stem_init_m_inner");
    accumulator.split(m, init_m_outer, init_m_inner, 8, Halide::TailStrategy::GuardWithIf);
    accumulator.reorder(init_m_inner, x, init_m_outer, y, n);
    accumulator.vectorize(init_m_inner);
    accumulator.unroll(x, 4, Halide::TailStrategy::GuardWithIf);
    accumulator.unroll(init_m_outer, blocks, Halide::TailStrategy::GuardWithIf);
    const Halide::Var update_m_outer("stem_update_m_outer");
    const Halide::Var update_m_inner("stem_update_m_inner");
    accumulator.update().split(m, update_m_outer, update_m_inner, 8, Halide::TailStrategy::GuardWithIf);
    accumulator.update().reorder(update_m_inner, x, update_m_outer, reduction.x, reduction.y, reduction.z, y, n);
    accumulator.update().vectorize(update_m_inner);
    accumulator.update().unroll(x, 4, Halide::TailStrategy::GuardWithIf);
    accumulator.update().unroll(update_m_outer, blocks, Halide::TailStrategy::GuardWithIf);
}

void schedule_panel(Halide::Func& output, Halide::Func& accumulator, const Halide::Var& x,
                    const Halide::Var& y, const Halide::Var& m, const Halide::Var& n,
                    const Halide::RDom& reduction, bool parallel) {
    const Halide::Var x_outer("conv_panel_x_outer");
    const Halide::Var x_inner("conv_panel_x_inner");
    const Halide::Var m_outer("conv_panel_m_outer");
    const Halide::Var m_inner("conv_panel_m_inner");
    output.compute_root();
    output.split(x, x_outer, x_inner, 8, Halide::TailStrategy::GuardWithIf);
    output.split(m, m_outer, m_inner, 2, Halide::TailStrategy::GuardWithIf);
    output.reorder(x_inner, m_inner, x_outer, m_outer, y, n);
    output.vectorize(x_inner);
    output.unroll(m_inner);
    if (parallel) {
        output.parallel(y);
    }
    accumulator.compute_at(output, x_outer);
    accumulator.reorder_storage(x, m, y, n);
    accumulator.bound_storage(x, 8);
    accumulator.bound_storage(m, 2);
    accumulator.vectorize(x, 8, Halide::TailStrategy::GuardWithIf);
    accumulator.unroll(m, 2, Halide::TailStrategy::GuardWithIf);
    accumulator.update().reorder(x, m, reduction.x, reduction.y, reduction.z, y, n);
    accumulator.update().vectorize(x, 8, Halide::TailStrategy::GuardWithIf);
    accumulator.update().unroll(m, 2, Halide::TailStrategy::GuardWithIf);
}

void schedule_generic(Halide::Func& output, const Halide::Var& x, const Halide::Var& y,
                      const Halide::Var& m, const Halide::Var& n, bool parallel, std::int32_t groups,
                      std::int32_t output_channels, std::int32_t output_width) {
    if (parallel || groups == 1) {
        output.reorder(x, m, y, n);
    }
    output.compute_root();
    if (parallel) {
        output.parallel(y);
    }
    const int vector_width = std::max(1, std::min(8, output_width));
    if (vector_width >= 2) {
        output.vectorize(x, vector_width);
    }
    if (output_channels % 4 == 0) {
        output.unroll(m, 4, Halide::TailStrategy::GuardWithIf);
    }
}

Halide::Expr reduction_term(const Halide::Func& input, const Halide::ImageParam& weights, bool packed,
                            const Halide::Var& n, const Halide::Var& m, const Halide::Var& y,
                            const Halide::Var& x, const Halide::RDom& reduction, std::int32_t per_group,
                            std::int32_t group_channels, std::int32_t stride_y, std::int32_t stride_x,
                            std::int32_t dilation_y, std::int32_t dilation_x, std::int32_t pad_top,
                            std::int32_t pad_left, std::int32_t input_height, std::int32_t input_width) {
    const auto input_channel = (m / per_group) * group_channels + reduction.x;
    const auto iy = y * stride_y + reduction.y * dilation_y - pad_top;
    const auto ix = x * stride_x + reduction.z * dilation_x - pad_left;
    return bordered(input, input_height, input_width, ix, iy, input_channel, n) *
           weight_at(weights, packed, reduction.z, reduction.y, reduction.x, m);
}

std::int32_t spatial_extent(const Node& node, std::int32_t input, std::int32_t kernel,
                            std::int64_t stride, std::int64_t dilation,
                            std::int64_t before, std::int64_t after) {
    const auto tap_offset = inference::multiply(node, kernel - 1, dilation, "dilated kernel");
    const auto effective_kernel = inference::add(node, tap_offset, 1, "dilated kernel");
    const auto padded = inference::add(node, inference::add(node, input, before, "padded input"),
                                       after, "padded input");
    if (padded < effective_kernel) {
        node_error(node, "kernel, dilation and pads produce a nonpositive spatial output extent");
    }
    const auto output = inference::extent(node, (padded - effective_kernel) / stride + 1,
                                          "convolution output extent");
    const auto last_origin = inference::multiply(node, output - 1, stride, "convolution index");
    if (inference::add(node, last_origin, tap_offset, "convolution index") >
        std::numeric_limits<std::int32_t>::max()) {
        node_error(node, "stride, dilation and pads exceed int32 convolution index arithmetic");
    }
    return output;
}

}

void infer_conv(Graph& graph, Node& node) {
    inference::arity(node, 2, 3);
    inference::attributes(node, {"group", "strides", "dilations", "pads", "kernel_shape", "auto_pad"});
    const auto& input = inference::data(graph, node, 0).shape;
    const auto& weight = inference::constant(graph, node, 1, 1);
    if (input.size() != 4 || weight.shape.size() != 4) {
        node_error(node, "input[0] must be rank-4 NCHW and input[1] rank-4 OIHW weights");
    }
    const auto& w = weight.shape;
    const auto groups = inference::integer(node, "group", 1);
    if (groups <= 0 || groups > std::numeric_limits<std::int32_t>::max()) {
        node_error(node, "attribute 'group' must be a positive int32 value");
    }
    if (inference::multiply(node, w[1], groups, "grouped input channels") != input[1] || w[0] % groups != 0) {
        node_error(node, "input channels must equal weight channels times group and output channels must be divisible by group");
    }
    const auto& strides = inference::integers(node, "strides", {1, 1});
    const auto& dilations = inference::integers(node, "dilations", {1, 1});
    const auto& pads = inference::integers(node, "pads", {0, 0, 0, 0});
    const auto& kernel = inference::integers(node, "kernel_shape", {w[2], w[3]});
    inference::positive_indices(node, "strides", strides, 2);
    inference::positive_indices(node, "dilations", dilations, 2);
    inference::positive_indices(node, "kernel_shape", kernel, 2);
    if (kernel[0] != w[2] || kernel[1] != w[3]) {
        node_error(node, "attribute 'kernel_shape' does not match input[1] weight dimensions");
    }
    if (pads.size() != 4 || std::any_of(pads.begin(), pads.end(), [](auto value) {
            return value < 0 || value > std::numeric_limits<std::int32_t>::max();
        })) {
        node_error(node, "attribute 'pads' must contain four nonnegative int32 values");
    }
    if (inference::string(node, "auto_pad", "NOTSET") != "NOTSET") {
        node_error(node, "attribute 'auto_pad' must be NOTSET");
    }
    if (node.inputs.size() == 3 && !node.inputs[2].empty()) {
        const auto& bias = inference::constant(graph, node, 2, 1);
        if (bias.shape.size() != 1 || bias.shape[0] != w[0]) {
            node_error(node, "input[2] bias must have shape [output_channels]");
        }
    }
    const auto height = spatial_extent(node, input[2], w[2], strides[0], dilations[0], pads[0], pads[2]);
    const auto width = spatial_extent(node, input[3], w[3], strides[1], dilations[1], pads[1], pads[3]);
    set_output_shape(graph, node, 0, {input[0], w[0], height, width});
}

Halide::Func emit_conv(Builder& builder, const Node& node) {
    if (node.inputs.size() < 2 || node.outputs.empty() || node.inputs[0].empty() || node.inputs[1].empty()) {
        node_error(node, "convolution is missing an operand");
    }
    const auto& input_shape = builder.shape(node.inputs[0]);
    const auto& weight_shape = builder.shape(node.inputs[1]);
    const auto& output_shape = builder.shape(node.outputs[0]);
    if (input_shape.size() != 4 || weight_shape.size() != 4 || output_shape.size() != 4) {
        node_error(node, "convolution tensors must be rank 4");
    }
    const auto output_channels = weight_shape[0];
    const auto group_channels = weight_shape[1];
    const auto kernel_h = weight_shape[2];
    const auto kernel_w = weight_shape[3];
    const auto input_height = input_shape[2];
    const auto input_width = input_shape[3];
    const auto output_height = output_shape[2];
    const auto output_width = output_shape[3];
    const auto groups = integer_attribute(node, "group");
    if (output_channels % groups != 0) {
        node_error(node, "output channels must be divisible by group");
    }
    const auto strides = integer_list<2>(node, "strides");
    const auto dilations = integer_list<2>(node, "dilations");
    const auto pads = integer_list<4>(node, "pads");
    const auto stride_y = strides[0];
    const auto stride_x = strides[1];
    const auto dilation_y = dilations[0];
    const auto dilation_x = dilations[1];
    const auto per_group = output_channels / groups;
    const bool cpu = builder.backend() == halide_onnx::Backend::Cpu;
    const bool packed = cpu && packed_output8(groups, output_channels, kernel_h, kernel_w, stride_y, stride_x,
                                              dilation_y, dilation_x, pads, output_width);
    const bool panel = cpu && !packed && panel_output(groups, output_channels, kernel_h, kernel_w, stride_y,
                                                      stride_x, pads, output_width);
    const bool depthwise = depthwise_spatial(groups, output_channels, group_channels, kernel_h, kernel_w,
                                             stride_y, stride_x, dilation_y, dilation_x, pads);
    const bool direct = cpu && depthwise && input_height > 0 && input_width > 0;
    const bool parallel = parallel_rows(output_channels, group_channels, kernel_h, kernel_w, output_height,
                                        output_width);
    const auto& output_name = node.outputs[0];
    auto output = builder.make_func(output_name);
    const auto variables = builder.vars(output_name);
    if (variables.size() != 4) {
        node_error(node, "convolution output must have four axes");
    }
    const auto n = variables[0];
    const auto m = variables[1];
    const auto y = variables[2];
    const auto x = variables[3];
    const auto weights = builder.initializer_param(node.inputs[1],
                                                   packed ? WeightLayout::PackedOutput8 : WeightLayout::Raw);
    const auto input = builder.func(node.inputs[0]);
    const bool has_bias = node.inputs.size() == 3 && !node.inputs[2].empty();
    Halide::Expr value = Halide::cast<float>(0);
    if (direct) {
        for (int tap_x = 0; tap_x < 3; ++tap_x) {
            for (int tap_y = 0; tap_y < 3; ++tap_y) {
                value = value + bordered(input, input_height, input_width, x + tap_x - 1, y + tap_y - 1, m, n) *
                                    weight_at(weights, false, tap_x, tap_y, 0, m);
            }
        }
    } else {
        Halide::RDom reduction(0, group_channels, 0, kernel_h, 0, kernel_w);
        const auto term = reduction_term(input, weights, packed, n, m, y, x, reduction, per_group, group_channels,
                                         stride_y, stride_x, dilation_y, dilation_x, pads[0], pads[1],
                                         input_height, input_width);
        Halide::Func helper;
        if (packed || panel) {
            helper = builder.make_helper(output_name, "acc");
            define(helper, variables, Halide::cast<float>(0));
            require_reversed(node, helper, variables);
            const auto args = helper.args();
            helper(args[0], args[1], args[2], args[3]) += term;
            const std::vector<Halide::Expr> at{n, m, y, x};
            value = call(helper, at);
        } else {
            helper = builder.make_helper(output_name, "sum");
            value = Halide::sum(reduction, term, helper);
        }
        if (has_bias) {
            const auto bias = builder.initializer_param(node.inputs[2], WeightLayout::Raw);
            const std::vector<Halide::Expr> at{m};
            value = value + call(bias, at);
        }
        define(output, variables, value);
        require_reversed(node, output, variables);
        if (cpu) {
            try {
                if (packed) {
                    schedule_packed(output, helper, x, y, m, n, reduction, output_channels, parallel);
                } else if (panel) {
                    schedule_panel(output, helper, x, y, m, n, reduction, parallel);
                } else {
                    schedule_generic(output, x, y, m, n, parallel, groups, output_channels, output_width);
                }
            } catch (const Halide::Error& error) {
                node_error(node, std::string("scheduling failed: ") + error.what());
            } catch (const std::exception& error) {
                node_error(node, std::string("scheduling failed: ") + error.what());
            }
        }
        if (!(packed || panel)) {
            builder.record_reduction(node, output, helper, reduction, ReductionKind::Convolution,
                                     ReductionEligibility{depthwise});
        }
        builder.set_func(output_name, output);
        return output;
    }
    if (has_bias) {
        const auto bias = builder.initializer_param(node.inputs[2], WeightLayout::Raw);
        const std::vector<Halide::Expr> at{m};
        value = value + call(bias, at);
    }
    define(output, variables, value);
    require_reversed(node, output, variables);
    if (cpu) {
        try {
            schedule_generic(output, x, y, m, n, parallel, groups, output_channels, output_width);
        } catch (const Halide::Error& error) {
            node_error(node, std::string("scheduling failed: ") + error.what());
        } catch (const std::exception& error) {
            node_error(node, std::string("scheduling failed: ") + error.what());
        }
    }
    builder.set_func(output_name, output);
    return output;
}

namespace {

using ForType = Halide::Internal::ForType;
using Split = Halide::Internal::Split;

std::string quote_text(std::string_view text) {
    std::string result;
    result.push_back('"');
    for (const unsigned char character : text) {
        if (character == '\\' || character == '"') {
            result.push_back('\\');
        }
        result.push_back(static_cast<char>(character));
    }
    result.push_back('"');
    return result;
}

bool cuda_pipeline(const BuiltPipeline& built) {
    return built.builder != nullptr && built.builder->backend() == halide_onnx::Backend::Cuda;
}

bool loop_root(const Halide::LoopLevel& level) {
    return level.var_name() == Halide::LoopLevel::root().var_name();
}

bool loop_inlined(const Halide::LoopLevel& level) {
    return level.var_name() == Halide::LoopLevel::inlined().var_name();
}

bool name_match(std::string_view qualified, std::string_view variable) {
    if (variable.empty()) {
        return false;
    }
    if (qualified == variable) {
        return true;
    }
    return qualified.size() > variable.size() && qualified[qualified.size() - variable.size() - 1] == '.' &&
           qualified.substr(qualified.size() - variable.size()) == variable;
}

std::string short_name(std::string_view qualified) {
    const auto dot = qualified.rfind('.');
    return dot == std::string_view::npos ? std::string(qualified) : std::string(qualified.substr(dot + 1));
}

const Node& node_at(const Graph& graph, std::size_t index) {
    if (index >= graph.nodes.size()) {
        throw std::runtime_error("GPU reduction node index is outside the graph");
    }
    return graph.nodes[index];
}

const Node* find_producer(const Graph& graph, std::string_view output) {
    for (const auto index : graph.live_nodes) {
        const auto& node = graph.nodes[index];
        for (const auto& name : node.outputs) {
            if (name == output) {
                return &node;
            }
        }
    }
    return nullptr;
}

std::int64_t attribute_integer(const Node& node, std::string_view name, std::int64_t fallback) {
    const auto found = node.attributes.find(std::string(name));
    if (found == node.attributes.end()) {
        return fallback;
    }
    const auto* value = std::get_if<std::int64_t>(&found->second);
    if (value == nullptr) {
        node_error(node, "attribute '" + std::string(name) + "' is not an integer");
    }
    return *value;
}

const std::vector<std::int64_t>* attribute_integers(const Node& node, std::string_view name) {
    const auto found = node.attributes.find(std::string(name));
    if (found == node.attributes.end()) {
        return nullptr;
    }
    const auto* value = std::get_if<std::vector<std::int64_t>>(&found->second);
    if (value == nullptr) {
        node_error(node, "attribute '" + std::string(name) + "' is not an integer list");
    }
    return value;
}

bool any_nonzero(const std::vector<std::int64_t>* values) {
    return values != nullptr && std::any_of(values->begin(), values->end(), [](auto value) { return value != 0; });
}

bool strides_are_one(const Node& node) {
    const auto* strides = attribute_integers(node, "strides");
    if (strides == nullptr) {
        return true;
    }
    return strides->size() == 2 && (*strides)[0] == 1 && (*strides)[1] == 1;
}

bool positive_rank4(const Shape& shape) {
    return shape.size() == 4 && std::all_of(shape.begin(), shape.end(), [](auto extent) { return extent > 0; });
}

const WeightBinding* raw_weight(const Builder& builder, std::string_view name) {
    const WeightBinding* found = nullptr;
    for (const auto& binding : builder.weight_bindings()) {
        if (binding.original_name == name && binding.layout == WeightLayout::Raw) {
            found = &binding;
        }
    }
    return found;
}

bool compute_root(const Halide::Func& function) {
    return loop_root(function.function().schedule().compute_level());
}

bool explicit_storage(const Halide::Func& function) {
    const auto& schedule = function.function().schedule();
    if (schedule.memory_type() != Halide::MemoryType::Auto) {
        return true;
    }
    const auto& store = schedule.store_level();
    if (!loop_inlined(store) && !loop_root(store) && store.var_name() != Halide::LoopLevel().var_name()) {
        return true;
    }
    for (const auto& dimension : schedule.storage_dims()) {
        if (dimension.alignment.defined() || dimension.fold_factor.defined()) {
            return true;
        }
    }
    return false;
}

bool update_fused(const Halide::Func& function) {
    return !loop_inlined(function.function().update(0).schedule().fuse_level().level);
}

std::string axis_origin(const Halide::Internal::StageSchedule& schedule, const std::string& qualified) {
    std::string current = qualified;
    std::unordered_set<std::string> seen;
    while (seen.insert(current).second) {
        const Split* producer = nullptr;
        for (auto split = schedule.splits().rbegin(); split != schedule.splits().rend(); ++split) {
            if (split->split_type == Split::FuseVars) {
                if (split->old_var == current) {
                    return {};
                }
                continue;
            }
            if (split->outer == current || (split->split_type == Split::SplitVar && split->inner == current)) {
                producer = &*split;
                break;
            }
        }
        if (producer == nullptr) {
            return current;
        }
        current = producer->old_var;
    }
    return {};
}

struct ResolvedReduction {
    const ReductionRecord* record = nullptr;
    Halide::Func function;
    std::vector<Halide::RVar> rvars;
};

std::vector<Halide::Func> pipeline_functions(BuiltPipeline& built, const Node& context) {
    std::map<std::string, Halide::Internal::Function> environment;
    for (const auto& output : built.pipeline.outputs()) {
        const auto more = Halide::Internal::find_transitive_calls(output.function());
        environment.insert(more.begin(), more.end());
    }
    std::vector<Halide::Func> functions;
    functions.reserve(environment.size());
    for (std::size_t index = 0; index < environment.size(); index += 1) {
        Halide::Func function;
        try {
            function = built.pipeline.get_func(index);
        } catch (const Halide::Error& error) {
            node_error(context, std::string("GPU schedule function identity changed: ") + error.what());
        } catch (const std::exception& error) {
            node_error(context, std::string("GPU schedule function identity changed: ") + error.what());
        }
        const auto found = environment.find(function.name());
        if (found == environment.end() || !found->second.same_as(function.function())) {
            node_error(context, "GPU schedule function identity changed: " + function.name());
        }
        functions.push_back(std::move(function));
    }
    return functions;
}

std::vector<ResolvedReduction> resolve_reductions(BuiltPipeline& built,
                                                  const std::vector<const ReductionRecord*>& recorded) {
    if (recorded.empty()) {
        return {};
    }
    std::map<std::vector<std::string>, const ReductionRecord*> wanted;
    for (const auto* record : recorded) {
        if (!wanted.emplace(record->rvar_names, record).second) {
            node_error(node_at(built.builder->graph(), record->node_index),
                       "duplicate GPU reduction identities for " + record->output_name);
        }
    }
    const auto& context = node_at(built.builder->graph(), recorded.front()->node_index);
    std::vector<ResolvedReduction> resolved;
    for (const auto& function : pipeline_functions(built, context)) {
        if (function.num_update_definitions() != 1) {
            continue;
        }
        std::vector<Halide::RVar> rvars;
        try {
            rvars = function.rvars(0);
        } catch (const Halide::Error& error) {
            node_error(context, std::string("GPU schedule reduction identity failed: ") + error.what());
        } catch (const std::exception& error) {
            node_error(context, std::string("GPU schedule reduction identity failed: ") + error.what());
        }
        std::vector<std::string> names;
        names.reserve(rvars.size());
        for (const auto& variable : rvars) {
            names.push_back(variable.name());
        }
        const auto found = wanted.find(names);
        if (found == wanted.end()) {
            continue;
        }
        const auto* record = found->second;
        const auto& node = node_at(built.builder->graph(), record->node_index);
        if (!function.function().same_as(record->helper.function())) {
            node_error(node, "GPU schedule function identity changed: " + function.name() + "/" +
                                 record->helper_func_name);
        }
        resolved.push_back(ResolvedReduction{record, function, std::move(rvars)});
        wanted.erase(found);
    }
    if (!wanted.empty()) {
        std::string omitted;
        for (const auto& [names, record] : wanted) {
            if (!omitted.empty()) {
                omitted += ", ";
            }
            omitted += record->output_name;
        }
        node_error(node_at(built.builder->graph(), wanted.begin()->second->node_index),
                   "GPU schedule omitted reductions: " + omitted);
    }
    return resolved;
}

std::vector<const ReductionRecord*> records_where(const Builder& builder, auto predicate) {
    std::vector<const ReductionRecord*> selected;
    for (const auto& record : builder.reductions()) {
        if (predicate(record)) {
            selected.push_back(&record);
        }
    }
    return selected;
}

Halide::Var argument_named(const Node& node, const Halide::Func& function, std::string_view name) {
    for (const auto& argument : function.args()) {
        if (argument.name() == name) {
            return argument;
        }
    }
    node_error(node, "GPU storage producer does not share its logical rank4 coordinates");
}

bool names_equal(const std::vector<Halide::Var>& left, const std::vector<Halide::Var>& right) {
    if (left.size() != right.size()) {
        return false;
    }
    std::unordered_set<std::string> names;
    for (const auto& argument : left) {
        names.insert(argument.name());
    }
    for (const auto& argument : right) {
        if (!names.contains(argument.name())) {
            return false;
        }
    }
    return true;
}

bool block_local(const std::vector<Halide::Internal::Dim>& dims, std::string_view scope) {
    int scope_index = -1;
    int max_thread = -1;
    int min_block = -1;
    for (int index = 0; index < static_cast<int>(dims.size()); index += 1) {
        const auto& dimension = dims[static_cast<std::size_t>(index)];
        if (scope_index < 0 && name_match(dimension.var, scope)) {
            scope_index = index;
        }
        if (dimension.for_type == ForType::GPUThread) {
            max_thread = index;
        }
        if (dimension.for_type == ForType::GPUBlock && (min_block < 0 || index < min_block)) {
            min_block = index;
        }
    }
    return min_block >= 0 && max_thread >= 0 && scope_index >= 0 && max_thread < scope_index && scope_index < min_block;
}

std::string y_axis(Builder& builder, std::string_view output) {
    const auto variables = builder.vars(output);
    if (variables.size() != 4) {
        return {};
    }
    return variables[2].name();
}

Halide::Expr balanced_and(std::vector<Halide::Expr> terms) {
    while (terms.size() > 1) {
        std::vector<Halide::Expr> next;
        next.reserve((terms.size() + 1) / 2);
        for (std::size_t index = 0; index < terms.size(); index += 2) {
            if (index + 1 < terms.size()) {
                next.push_back(terms[index] & terms[index + 1]);
            } else {
                next.push_back(std::move(terms[index]));
            }
        }
        terms = std::move(next);
    }
    return terms.front();
}

bool placed_in(const Halide::LoopLevel& level, const std::unordered_set<std::string>& owners) {
    if (loop_inlined(level) || loop_root(level) || level.var_name() == Halide::LoopLevel().var_name()) {
        return false;
    }
    return owners.count(level.func_name()) != 0;
}

bool placed_inside(const Halide::Func& function, const std::unordered_set<std::string>& owners) {
    const auto& schedule = function.function().schedule();
    if (placed_in(schedule.compute_level(), owners) || placed_in(schedule.store_level(), owners) ||
        placed_in(function.function().definition().schedule().fuse_level().level, owners)) {
        return true;
    }
    for (const auto& update : function.function().updates()) {
        if (placed_in(update.schedule().fuse_level().level, owners)) {
            return true;
        }
    }
    return false;
}

int channel_block(std::int32_t output_channels) {
    if (output_channels > 0 && output_channels <= 32) {
        return output_channels;
    }
    for (const int block : {32, 16, 8}) {
        if (output_channels % block == 0) {
            return block;
        }
    }
    return 0;
}

}

void refine_gpu_depthwise_schedule(BuiltPipeline& built) {
    if (!cuda_pipeline(built)) {
        return;
    }
    const auto recorded = records_where(*built.builder, [](const ReductionRecord& record) {
        return record.kind == ReductionKind::Convolution && record.eligibility.depthwise_spatial;
    });
    if (recorded.empty()) {
        return;
    }
    auto resolved = resolve_reductions(built, recorded);
    std::string statements;
    for (auto& reduction : resolved) {
        const auto& node = node_at(built.builder->graph(), reduction.record->node_index);
        if (reduction.rvars.size() < 3 || reduction.rvars.size() != reduction.record->rvar_names.size()) {
            node_error(node, "depthwise reduction identity is not a fixed spatial RDom");
        }
        try {
            reduction.function.update(0).unroll(reduction.rvars[1]).unroll(reduction.rvars[2]);
        } catch (const Halide::Error& error) {
            node_error(node, std::string("depthwise spatial unroll failed: ") + error.what());
        } catch (const std::exception& error) {
            node_error(node, std::string("depthwise spatial unroll failed: ") + error.what());
        }
        statements += reduction.function.name() + ".update(0).unroll(RVar(" + quote_text(reduction.rvars[1].name()) +
                      ")).unroll(RVar(" + quote_text(reduction.rvars[2].name()) + "));\n";
    }
    built.schedule_text +=
        "\n// Post-AS depthwise spatial unroll; original definitions and search unchanged.\n" + statements;
}

std::vector<PristineSchedule> capture_gpu_convolutions(BuiltPipeline& built) {
    std::vector<PristineSchedule> captured;
    if (!cuda_pipeline(built)) {
        return captured;
    }
    const auto& builder = *built.builder;
    for (const auto& record : builder.reductions()) {
        if (record.kind != ReductionKind::Convolution || builder.is_output(record.output_name) ||
            !positive_rank4(builder.shape(record.output_name))) {
            continue;
        }
        const auto& node = node_at(builder.graph(), record.node_index);
        const auto* weights = node.inputs.size() < 2 ? nullptr : raw_weight(builder, node.inputs[1]);
        const int block = weights != nullptr && weights->shape.size() == 4 && attribute_integer(node, "group", 1) == 1
                              ? channel_block(weights->shape[0])
                              : 0;
        if (block == 0 && !record.eligibility.depthwise_spatial) {
            continue;
        }
        std::map<Halide::Internal::FunctionPtr, Halide::Internal::FunctionPtr> copied;
        auto output = record.output.function();
        auto helper = record.helper.function();
        captured.push_back(PristineSchedule{&record, block,
                                            output.schedule().deep_copy(copied), helper.schedule().deep_copy(copied),
                                            output.definition().schedule().get_copy(),
                                            helper.definition().schedule().get_copy(),
                                            helper.update(0).schedule().get_copy()});
    }
    return captured;
}

void refine_gpu_convolutions(BuiltPipeline& built, const std::vector<PristineSchedule>& captured) {
    if (captured.empty()) {
        return;
    }
    auto& builder = *built.builder;
    std::vector<const ReductionRecord*> records;
    for (const auto& pristine : captured) {
        records.push_back(pristine.record);
    }
    std::unordered_map<std::string, ResolvedReduction> resolved;
    for (auto& reduction : resolve_reductions(built, records)) {
        resolved.emplace(reduction.record->output_name, std::move(reduction));
    }
    const auto functions = pipeline_functions(built, node_at(builder.graph(), records.front()->node_index));
    auto owners_of = [&](const PristineSchedule& pristine) {
        const auto& helper = resolved.at(pristine.record->output_name).function;
        std::unordered_set<std::string> owners{pristine.record->output.name(), helper.name()};
        for (const auto& function : {pristine.record->output, helper}) {
            for (const auto& [name, wrapper] : function.function().schedule().wrappers()) {
                owners.insert(Halide::Internal::Function(wrapper).name());
            }
        }
        return owners;
    };
    auto placed_within = [&](const std::unordered_set<std::string>& owners,
                             const std::unordered_set<std::string>& exempt) {
        std::unordered_set<std::string> names;
        for (const auto& function : functions) {
            if (owners.count(function.name()) == 0 && exempt.count(function.name()) == 0 &&
                placed_inside(function, owners)) {
                names.insert(function.name());
            }
        }
        return names;
    };
    auto reset = [&](const PristineSchedule& pristine) {
        auto output = pristine.record->output.function();
        auto helper = resolved.at(pristine.record->output_name).function.function();
        output.schedule() = pristine.output;
        output.definition().schedule() = pristine.output_stage;
        helper.schedule() = pristine.helper;
        helper.definition().schedule() = pristine.helper_stage;
        helper.update(0).schedule() = pristine.helper_update;
    };
    std::string statements;
    std::unordered_set<std::string> scheduled;
    auto schedule_depthwise = [&](const PristineSchedule& pristine, const std::string& origin) {
        const auto& node = node_at(builder.graph(), pristine.record->node_index);
        auto output = pristine.record->output;
        const auto& reduction = resolved.at(pristine.record->output_name);
        auto helper = reduction.function;
        const auto variables = builder.vars(pristine.record->output_name);
        const auto prefix = output.name() + "_dw_";
        const Halide::Var n = variables[0], m = variables[1], y = variables[2], x = variables[3];
        const Halide::Var xo(prefix + "xo"), yo(prefix + "yo"), xi(prefix + "xi"), yi(prefix + "yi");
        if (reduction.rvars.size() < 3) {
            node_error(node, "depthwise reduction identity is not a fixed spatial RDom");
        }
        try {
            reset(pristine);
            output.compute_root()
                .reorder(x, y, m, n)
                .gpu_tile(x, y, xo, yo, xi, yi, 32, 4, Halide::TailStrategy::GuardWithIf)
                .gpu_blocks(m);
            helper.compute_at(output, xi).store_in(Halide::MemoryType::Register);
            helper.update(0).unroll(reduction.rvars[1]).unroll(reduction.rvars[2]);
        } catch (const Halide::Error& error) {
            node_error(node, std::string("depthwise GPU schedule failed: ") + error.what());
        } catch (const std::exception& error) {
            node_error(node, std::string("depthwise GPU schedule failed: ") + error.what());
        }
        scheduled.insert(pristine.record->output_name);
        statements += output.name() + ": " + origin + "compute_root, 32x4 thread tile per channel; taps unrolled\n";
    };
    for (const auto& pristine : captured) {
        if (pristine.channel_block == 0) {
            continue;
        }
        const auto& record = *pristine.record;
        const auto& node = node_at(builder.graph(), record.node_index);
        const auto owners = owners_of(pristine);
        const auto blockers = placed_within(owners, {});
        const PristineSchedule* producer = nullptr;
        if (!blockers.empty()) {
            for (const auto& candidate : captured) {
                if (candidate.channel_block != 0) {
                    continue;
                }
                const auto candidate_owners = owners_of(candidate);
                if (std::all_of(blockers.begin(), blockers.end(),
                                [&](const std::string& name) { return candidate_owners.count(name) != 0; }) &&
                    placed_within(candidate_owners, owners).empty()) {
                    producer = &candidate;
                    break;
                }
            }
            if (producer == nullptr) {
                continue;
            }
        }
        auto output = record.output;
        const auto& reduction = resolved.at(record.output_name);
        auto helper = reduction.function;
        const auto variables = builder.vars(record.output_name);
        const auto prefix = output.name() + "_dense_";
        const Halide::Var n = variables[0], m = variables[1], y = variables[2], x = variables[3];
        const Halide::Var xo(prefix + "xo"), yo(prefix + "yo"), xi(prefix + "xi"), yi(prefix + "yi"),
            mo(prefix + "mo"), mi(prefix + "mi");
        const auto helper_m = argument_named(node, helper, m.name());
        try {
            reset(pristine);
            output.compute_root()
                .split(m, mo, mi, pristine.channel_block, Halide::TailStrategy::GuardWithIf)
                .reorder(mi, x, y, mo, n)
                .gpu_tile(x, y, xo, yo, xi, yi, 32, 4, Halide::TailStrategy::GuardWithIf)
                .gpu_blocks(mo)
                .unroll(mi);
            helper.compute_at(output, xi).store_in(Halide::MemoryType::Register).unroll(helper_m);
            std::vector<Halide::VarOrRVar> order{helper_m};
            order.insert(order.end(), reduction.rvars.begin(), reduction.rvars.end());
            helper.update(0).reorder(order).unroll(helper_m);
        } catch (const Halide::Error& error) {
            node_error(node, std::string("dense GPU schedule failed: ") + error.what());
        } catch (const std::exception& error) {
            node_error(node, std::string("dense GPU schedule failed: ") + error.what());
        }
        statements += output.name() + ": compute_root, channel block " + std::to_string(pristine.channel_block) +
                      ", 32x4 thread tile; " + helper.name() + " in registers\n";
        if (producer != nullptr) {
            schedule_depthwise(*producer, "un-fused from " + output.name() + "; ");
        }
    }
    for (const auto& pristine : captured) {
        if (pristine.channel_block == 0 && scheduled.count(pristine.record->output_name) == 0 &&
            placed_within(owners_of(pristine), {}).empty()) {
            schedule_depthwise(pristine, "");
        }
    }
    if (!statements.empty()) {
        built.schedule_text += "\n// Post-AS dense and depthwise convolution schedules replacing Anderson's.\n" + statements;
    }
}

void refine_gpu_storage(BuiltPipeline& built) {
    if (!cuda_pipeline(built)) {
        return;
    }
    auto& builder = *built.builder;
    const auto convolutions = records_where(builder, [](const ReductionRecord& record) {
        return record.kind == ReductionKind::Convolution;
    });
    if (convolutions.empty()) {
        return;
    }
    const auto pools = resolve_reductions(built, records_where(builder, [](const ReductionRecord& record) {
                                              return record.kind == ReductionKind::MaxPool;
                                          }));
    std::unordered_map<std::string, Halide::Func> pool_producers;
    for (const auto& reduction : pools) {
        pool_producers.emplace(reduction.record->output_name, reduction.function);
    }
    std::unordered_set<std::string> depthwise_outputs;
    for (const auto* record : convolutions) {
        if (record->eligibility.depthwise_spatial) {
            depthwise_outputs.insert(record->output_name);
        }
    }
    std::unordered_map<std::string, std::vector<const Node*>> consumers;
    const auto& graph = builder.graph();
    for (const auto index : graph.live_nodes) {
        const auto& node = graph.nodes[index];
        for (const auto& input : node.inputs) {
            if (!input.empty()) {
                consumers[input].push_back(&node);
            }
        }
    }
    struct Candidate {
        const Node* producer_node = nullptr;
        std::string output;
        Halide::Func producer;
        bool rooted = false;
        const Node* consumer = nullptr;
    };
    std::vector<Candidate> possible;
    std::unordered_map<std::string, const ReductionRecord*> convolution_by_output;
    for (const auto* record : convolutions) {
        convolution_by_output.emplace(record->output_name, record);
    }
    for (const auto index : graph.live_nodes) {
        const auto& node = graph.nodes[index];
        if (node.outputs.empty() || node.outputs[0].empty()) {
            continue;
        }
        const auto& output = node.outputs[0];
        if (builder.is_output(output)) {
            continue;
        }
        const auto& shape = builder.shape(output);
        if (!positive_rank4(shape)) {
            continue;
        }
        const auto pooled = pool_producers.find(output);
        Halide::Func producer = pooled == pool_producers.end() ? builder.func(output) : pooled->second;
        const bool rooted = compute_root(producer);
        if (!rooted && (depthwise_outputs.count(output) == 0 || explicit_storage(producer))) {
            continue;
        }
        const auto following_found = consumers.find(output);
        if (following_found == consumers.end() || following_found->second.size() != 1) {
            continue;
        }
        const auto* following = following_found->second.front();
        const bool via_relu = following->op_type == "Relu";
        if (!rooted && !via_relu) {
            continue;
        }
        if (via_relu) {
            if (following->outputs.empty() || following->outputs[0].empty() || builder.is_output(following->outputs[0])) {
                continue;
            }
            const auto relu_consumers = consumers.find(following->outputs[0]);
            if (relu_consumers == consumers.end() || relu_consumers->second.size() != 1) {
                continue;
            }
            following = relu_consumers->second.front();
        }
        if (following->op_type != "Conv" || following->inputs.size() < 2 || following->inputs[1].empty() ||
            following->outputs.empty() || following->outputs[0].empty()) {
            continue;
        }
        const auto* weights = raw_weight(builder, following->inputs[1]);
        if (weights == nullptr || weights->shape.size() != 4) {
            continue;
        }
        const auto output_channels = weights->shape[0];
        const auto group_channels = weights->shape[1];
        const auto kernel_h = weights->shape[2];
        const auto kernel_w = weights->shape[3];
        if (attribute_integer(*following, "group", 1) != 1 || kernel_h != 1 || kernel_w != 1 || output_channels < 16 ||
            group_channels != shape[1] || !strides_are_one(*following) || any_nonzero(attribute_integers(*following, "pads"))) {
            continue;
        }
        if (convolution_by_output.count(following->outputs[0]) == 0) {
            node_error(*following, "pointwise consumer has no recorded reduction identity");
        }
        possible.push_back(Candidate{&node, output, producer, rooted, following});
    }
    if (possible.empty()) {
        return;
    }
    std::vector<const ReductionRecord*> consumer_records;
    std::unordered_set<std::string> seen_consumers;
    for (const auto& candidate : possible) {
        if (seen_consumers.insert(candidate.consumer->outputs[0]).second) {
            consumer_records.push_back(convolution_by_output.at(candidate.consumer->outputs[0]));
        }
    }
    std::unordered_map<std::string, ResolvedReduction> helpers;
    for (auto& reduction : resolve_reductions(built, consumer_records)) {
        helpers.emplace(reduction.record->output_name, std::move(reduction));
    }
    std::string statements;
    for (auto& candidate : possible) {
        const auto helper_found = helpers.find(candidate.consumer->outputs[0]);
        if (helper_found == helpers.end()) {
            node_error(*candidate.consumer, "GPU schedule omitted the pointwise consumer reduction");
        }
        const auto& helper = helper_found->second.function;
        if (!compute_root(helper)) {
            continue;
        }
        const auto& update = helper.function().update(0).schedule();
        const auto& dims = update.dims();
        const Halide::Internal::Dim* fastest = nullptr;
        for (const auto& dimension : dims) {
            if (dimension.for_type == ForType::GPUThread) {
                fastest = &dimension;
                break;
            }
        }
        const auto logical_y = y_axis(builder, candidate.consumer->outputs[0]);
        if (fastest == nullptr || logical_y.empty() || axis_origin(update, fastest->var) != logical_y) {
            continue;
        }
        std::string scope;
        if (!candidate.rooted) {
            const auto& placement = candidate.producer.function().schedule().compute_level();
            if (loop_inlined(placement) || loop_root(placement)) {
                continue;
            }
            if (placement.func_name() != helper.name()) {
                continue;
            }
            scope = placement.var_name();
            bool pure_argument = false;
            for (const auto& argument : builder.func(candidate.consumer->outputs[0]).args()) {
                if (argument.name() == scope) {
                    pure_argument = true;
                    break;
                }
            }
            if (!pure_argument || !block_local(dims, scope)) {
                continue;
            }
        }
        const auto logical = builder.func(candidate.output).args();
        const auto onnx = builder.vars(candidate.output);
        const auto producer_arguments = candidate.producer.args();
        if (onnx.size() != 4 || logical.size() != 4 || producer_arguments.size() != 4 || !names_equal(logical, onnx) ||
            !names_equal(producer_arguments, logical)) {
            node_error(*candidate.producer_node, "GPU storage producer does not share its logical rank4 coordinates");
        }
        const std::vector<Halide::Var> storage_order{
            argument_named(*candidate.producer_node, candidate.producer, onnx[2].name()),
            argument_named(*candidate.producer_node, candidate.producer, onnx[3].name()),
            argument_named(*candidate.producer_node, candidate.producer, onnx[1].name()),
            argument_named(*candidate.producer_node, candidate.producer, onnx[0].name()),
        };
        try {
            candidate.producer.reorder_storage(storage_order);
        } catch (const Halide::Error& error) {
            node_error(*candidate.producer_node, std::string("GPU storage reorder failed: ") + error.what());
        } catch (const std::exception& error) {
            node_error(*candidate.producer_node, std::string("GPU storage reorder failed: ") + error.what());
        }
        statements += candidate.producer.name() + ".reorder_storage(";
        for (std::size_t index = 0; index < storage_order.size(); index += 1) {
            if (index != 0) {
                statements += ", ";
            }
            statements += "Var(" + quote_text(storage_order[index].name()) + ")";
        }
        statements += ");\n// producer_output=" + quote_text(candidate.output) +
                      " producer_helper=" + quote_text(candidate.producer.name()) +
                      " consumer_output=" + quote_text(candidate.consumer->outputs[0]) +
                      " consumer_helper=" + quote_text(helper.name()) +
                      " fastest_thread_var=" + quote_text(short_name(fastest->var)) +
                      " storage_scope=" + (candidate.rooted ? "root" : "block") +
                      " compute_at=" + quote_text(scope) + "\n";
    }
    if (statements.empty()) {
        return;
    }
    built.schedule_text += "\n// Internal storage follows the rooted pointwise consumer's Y lanes.\n" + statements;
}

void refine_gpu_weight_layout(BuiltPipeline& built) {
    if (!cuda_pipeline(built)) {
        return;
    }
    auto& builder = *built.builder;
    const auto recorded = records_where(builder, [](const ReductionRecord& record) {
        return record.kind == ReductionKind::Convolution;
    });
    if (recorded.empty()) {
        return;
    }
    std::unordered_map<std::string, ResolvedReduction> handles;
    for (auto& reduction : resolve_reductions(built, recorded)) {
        handles.emplace(reduction.record->output_name, std::move(reduction));
    }
    struct Candidate {
        const Node* node = nullptr;
        Halide::Func function;
        std::int64_t flops = 0;
    };
    std::vector<Candidate> candidates;
    for (const auto& node : builder.graph().nodes) {
        if (node.op_type != "Conv" || node.outputs.empty() || node.outputs[0].empty() || node.inputs.size() < 2) {
            continue;
        }
        const auto handle = handles.find(node.outputs[0]);
        if (handle == handles.end()) {
            continue;
        }
        const auto& shape = builder.shape(node.outputs[0]);
        const auto* weights = raw_weight(builder, node.inputs[1]);
        if (!positive_rank4(shape) || weights == nullptr || weights->shape.size() != 4) {
            continue;
        }
        const auto output_channels = weights->shape[0];
        const auto group_channels = weights->shape[1];
        if (attribute_integer(node, "group", 1) != 1 || weights->shape[2] != 1 || weights->shape[3] != 1 ||
            output_channels < 16 || !strides_are_one(node) || any_nonzero(attribute_integers(node, "pads")) ||
            !compute_root(handle->second.function)) {
            continue;
        }
        if (!handle->second.function.function().update(0).specializations().empty() || update_fused(handle->second.function)) {
            continue;
        }
        std::int64_t flops = 2;
        for (const auto extent : {static_cast<std::int64_t>(output_channels), static_cast<std::int64_t>(group_channels),
                                  static_cast<std::int64_t>(shape[0]), static_cast<std::int64_t>(shape[2]),
                                  static_cast<std::int64_t>(shape[3])}) {
            if (extent != 0 && flops > std::numeric_limits<std::int64_t>::max() / extent) {
                flops = std::numeric_limits<std::int64_t>::max();
                break;
            }
            flops *= extent;
        }
        candidates.push_back(Candidate{&node, handle->second.function, flops});
    }
    if (candidates.empty()) {
        return;
    }
    std::vector<std::unordered_set<std::string>> needed_sets;
    needed_sets.reserve(candidates.size());
    for (const auto& candidate : candidates) {
        std::unordered_set<std::string> needed;
        try {
            for (const auto& argument : candidate.function.infer_arguments()) {
                needed.insert(argument.name);
            }
        } catch (const Halide::Error& error) {
            node_error(*candidate.node, std::string("weight layout argument snapshot failed: ") + error.what());
        } catch (const std::exception& error) {
            node_error(*candidate.node, std::string("weight layout argument snapshot failed: ") + error.what());
        }
        needed_sets.push_back(std::move(needed));
    }
    std::string additions;
    for (std::size_t index = 0; index < candidates.size(); index += 1) {
        auto& candidate = candidates[index];
        const auto& needed = needed_sets[index];
        std::vector<Halide::Expr> terms;
        std::string layouts;
        std::size_t layout_count = 0;
        for (const auto& binding : builder.weight_bindings()) {
            if (!needed.contains(binding.parameter.name())) {
                continue;
            }
            int stride = 1;
            layouts += layouts.empty() ? "" : ",";
            layouts += "{initializer:" + quote_text(binding.original_name) + ",parameter:" + quote_text(binding.parameter.name()) +
                       ",shape:[";
            for (std::size_t axis = 0; axis < binding.shape.size(); axis += 1) {
                if (axis != 0) {
                    layouts += ",";
                }
                layouts += std::to_string(binding.shape[axis]);
            }
            layouts += "],dimensions:[";
            for (int dimension = 0; dimension < static_cast<int>(binding.shape.size()); dimension += 1) {
                const auto extent = binding.shape[binding.shape.size() - 1 - static_cast<std::size_t>(dimension)];
                if (extent > 0 && stride > std::numeric_limits<int>::max() / static_cast<int>(extent)) {
                    node_error(*candidate.node, binding.original_name + ": weight layout stride exceeds int32");
                }
                terms.push_back(binding.parameter.dim(dimension).min() == 0);
                terms.push_back(binding.parameter.dim(dimension).extent() == static_cast<int>(extent));
                terms.push_back(binding.parameter.dim(dimension).stride() == stride);
                if (dimension != 0) {
                    layouts += ",";
                }
                layouts += "{dimension:" + std::to_string(dimension) + ",min:0,extent:" + std::to_string(extent) +
                           ",stride:" + std::to_string(stride) + "}";
                stride *= static_cast<int>(extent);
            }
            layouts += "]}";
            layout_count += 1;
        }
        if (terms.empty()) {
            continue;
        }
        const auto term_count = terms.size();
        try {
            candidate.function.update(0).specialize(balanced_and(std::move(terms)));
        } catch (const Halide::Error& error) {
            node_error(*candidate.node, std::string("weight layout specialization failed: ") + error.what());
        } catch (const std::exception& error) {
            node_error(*candidate.node, std::string("weight layout specialization failed: ") + error.what());
        }
        additions += "\n// Post-AS " + candidate.function.name() +
                     ".update(0) initializer-layout specialization with generic fallback.\n// " +
                     "selected_output=" + quote_text(candidate.node->outputs[0]) +
                     " selected_helper=" + quote_text(candidate.function.name()) +
                     " selection_flops=" + std::to_string(candidate.flops) +
                     " layout_parameter_count=" + std::to_string(layout_count) +
                     " condition_term_count=" + std::to_string(term_count) +
                     " condition_parameter_scope=selected_func_inferred_arguments" +
                     " generic_fallback_preserved=true hard_weight_constraints_added=false" +
                     " graph_io_constraints_added=false layouts=[" + layouts + "]\n";
    }
    if (!additions.empty()) {
        built.schedule_text += additions;
    }
}


}
