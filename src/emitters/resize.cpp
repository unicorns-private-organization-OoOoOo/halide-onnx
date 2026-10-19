#include "halide_onnx/compiler/emitters.h"
#include "inference.h"
#include "halide_onnx/compiler/builder.h"
#include "halide_onnx/compiler/emit_ir.h"
#include <Halide.h>

#include <algorithm>

#include <cmath>
#include <limits>
#include <utility>

namespace halide_onnx::compiler {

void infer_resize(Graph& graph, Node& node) {
    inference::arity(node, 3, 4);
    inference::attributes(node, {"mode", "coordinate_transformation_mode", "nearest_mode", "cubic_coeff_a",
                               "exclude_outside", "extrapolation_value", "axes", "antialias", "keep_aspect_ratio_policy"});
    const auto& input = inference::data(graph, node, 0).shape;
    if (input.size() != 4) {
        node_error(node, "input[0] must have rank 4");
    }
    for (const std::string_view name : {"axes", "antialias", "keep_aspect_ratio_policy"}) {
        if (node.opset < 18 && node.attributes.contains(name)) {
            node_error(node, "attribute '" + std::string(name) + "' requires opset >=18");
        }
    }
    const auto& mode = inference::string(node, "mode", "nearest");
    const auto& coordinates = inference::string(node, "coordinate_transformation_mode", "half_pixel");
    const auto& nearest = inference::string(node, "nearest_mode", "round_prefer_floor");
    inference::floating(node, "cubic_coeff_a", -0.75f);
    const auto exclude_outside = inference::integer(node, "exclude_outside", 0);
    const auto extrapolation = inference::floating(node, "extrapolation_value", 0.0f);
    if (mode != "nearest") {
        node_error(node, "attribute 'mode' must be nearest");
    }
    if (coordinates != "asymmetric") {
        node_error(node, "attribute 'coordinate_transformation_mode' must be asymmetric; ONNX default half_pixel is unsupported");
    }
    if (nearest != "floor") {
        node_error(node, "attribute 'nearest_mode' must be floor; ONNX default round_prefer_floor is unsupported");
    }
    if (exclude_outside != 0) {
        node_error(node, "attribute 'exclude_outside' must be 0");
    }
    if (extrapolation != 0.0f) {
        node_error(node, "attribute 'extrapolation_value' must be 0");
    }
    if (node.opset >= 18) {
        const auto& axes = inference::integers(node, "axes", {0, 1, 2, 3});
        if (axes.size() != 4) {
            node_error(node, "attribute 'axes' must be [0,1,2,3]");
        }
        for (std::size_t axis = 0; axis < axes.size(); ++axis) {
            if (axes[axis] != static_cast<std::int64_t>(axis)) {
                node_error(node, "attribute 'axes' must be [0,1,2,3]");
            }
        }
        if (inference::integer(node, "antialias", 0) != 0) {
            node_error(node, "attribute 'antialias' must be 0");
        }
        if (inference::string(node, "keep_aspect_ratio_policy", "stretch") != "stretch") {
            node_error(node, "attribute 'keep_aspect_ratio_policy' must be stretch");
        }
    }
    if (!node.inputs[1].empty()) {
        const auto& roi = inference::constant(graph, node, 1, 1);
        const auto count = std::get<std::vector<float>>(roi.values).size();
        if (roi.shape.size() != 1 || (count != 0 && count != 8)) {
            node_error(node, "input[1] ROI must be an empty or eight-element rank-1 FLOAT initializer");
        }
    }
    if (node.inputs.size() == 4 && !node.inputs[3].empty()) {
        const auto& sizes = inference::constant(graph, node, 3, 7);
        if (sizes.shape.size() != 1 || !std::get<std::vector<std::int64_t>>(sizes.values).empty()) {
            node_error(node, "input[3] sizes-based resizing is unsupported; use constant scales and leave sizes empty");
        }
    }
    const auto& scales = inference::constant(graph, node, 2, 1);
    const auto& values = std::get<std::vector<float>>(scales.values);
    if (scales.shape.size() != 1 || values.size() != 4) {
        node_error(node, "input[2] scales must be a four-element rank-1 FLOAT initializer");
    }
    for (const auto value : values) {
        if (!std::isfinite(value)) {
            node_error(node, "input[2] scales must be finite");
        }
    }
    if (values[0] != 1.0f || values[1] != 1.0f) {
        node_error(node, "input[2] batch and channel scales must be 1");
    }
    Shape output = input;
    for (std::size_t axis = 2; axis < 4; ++axis) {
        const double scale = values[axis];
        if (scale <= 0.0 || std::floor(scale) != scale || scale > std::numeric_limits<std::int32_t>::max()) {
            node_error(node, "input[2] spatial scales must be positive integers representable as int32");
        }
        output[axis] = inference::extent(node,
            inference::multiply(node, input[axis], static_cast<std::int64_t>(scale), "resized spatial extent"),
            "resized spatial extent");
    }
    set_output_shape(graph, node, 0, std::move(output));
}

Halide::Func emit_resize(Builder& builder, const Node& node) {
    const auto& output_name = node.outputs[0];
    auto output = builder.make_func(output_name);
    const auto variables = builder.vars(output_name);
    const auto& input_shape = builder.shape(node.inputs[0]);
    const auto& output_shape = builder.shape(output_name);
    const auto sy = output_shape[2] / input_shape[2];
    const auto sx = output_shape[3] / input_shape[3];
    const std::vector<Halide::Expr> coordinates{
        variables[0],
        variables[1],
        variables[2] / sy,
        variables[3] / sx,
    };
    define(output, variables, call(builder.func(node.inputs[0]), coordinates));
    const int width = output_shape[3];
    schedule_rank4(builder, node, output, output_shape[2] >= 160, std::max(1, std::min(8, width)));
    builder.set_func(output_name, output);
    return output;
}

}
