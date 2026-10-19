#include "halide_onnx/compiler/emitters.h"
#include "inference.h"
#include "halide_onnx/compiler/builder.h"
#include "halide_onnx/compiler/emit_ir.h"
#include <Halide.h>

#include <utility>

namespace halide_onnx::compiler {

void infer_reshape(Graph& graph, Node& node) {
    inference::arity(node, 2, 2);
    inference::attributes(node, {"allowzero"});
    if (node.opset < 14 && node.attributes.contains("allowzero")) {
        node_error(node, "attribute 'allowzero' requires opset >=14");
    }
    if (node.opset >= 14 && inference::integer(node, "allowzero", 0) != 0) {
        node_error(node, "attribute 'allowzero' must be 0");
    }
    const auto& input = inference::data(graph, node, 0).shape;
    const auto& target = inference::constant(graph, node, 1, 7);
    if (target.shape.size() != 1) {
        node_error(node, "input[1] target shape must be a rank-1 INT64 initializer");
    }
    const auto& dimensions = std::get<std::vector<std::int64_t>>(target.values);
    if (dimensions.empty() || dimensions.size() > 255) {
        node_error(node, "input[1] target rank must be 1..255");
    }
    Shape output;
    output.reserve(dimensions.size());
    std::optional<std::size_t> inferred_axis;
    std::int64_t known_count = 1;
    for (std::size_t axis = 0; axis < dimensions.size(); ++axis) {
        auto dimension = dimensions[axis];
        if (dimension == -1) {
            if (inferred_axis) {
                node_error(node, "input[1] target shape may contain at most one -1");
            }
            inferred_axis = axis;
            output.push_back(0);
            continue;
        }
        if (dimension < -1) {
            node_error(node, "input[1] target dimensions cannot be below -1");
        }
        if (dimension == 0) {
            if (axis >= input.size()) {
                node_error(node, "input[1] zero-copy dimension exceeds input[0] rank");
            }
            dimension = input[axis];
        }
        output.push_back(inference::extent(node, dimension, "reshape target extent"));
        known_count = inference::multiply(node, known_count, dimension, "reshape target element count");
    }
    const auto input_count = static_cast<std::int64_t>(checked_element_count(input, "reshape input"));
    if (inferred_axis) {
        if (input_count % known_count != 0) {
            node_error(node, "input[1] target shape does not divide input[0] element count");
        }
        output[*inferred_axis] = inference::extent(node, input_count / known_count, "inferred reshape extent");
    } else if (known_count != input_count) {
        node_error(node, "input[1] target shape does not preserve input[0] element count");
    }
    set_output_shape(graph, node, 0, std::move(output));
}

Halide::Func emit_reshape(Builder& builder, const Node& node) {
    const auto& output_name = node.outputs[0];
    auto output = builder.make_func(output_name);
    const auto variables = builder.vars(output_name);
    const auto& input_shape = builder.shape(node.inputs[0]);
    const auto& output_shape = builder.shape(output_name);
    Halide::Expr linear = variables[0];
    for (std::size_t axis = 1; axis < output_shape.size(); ++axis) {
        linear = linear * output_shape[axis] + variables[axis];
    }
    std::vector<Halide::Expr> input_coordinates(input_shape.size());
    auto remainder = linear;
    for (std::size_t remaining = input_shape.size(); remaining > 0; --remaining) {
        const auto axis = remaining - 1;
        input_coordinates[axis] = remainder % input_shape[axis];
        if (axis > 0) {
            remainder = remainder / input_shape[axis];
        }
    }
    define(output, variables, call(builder.func(node.inputs[0]), input_coordinates));
    schedule_pointwise(builder, node, output);
    builder.set_func(output_name, output);
    return output;
}

}
