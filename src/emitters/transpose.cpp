#include "halide_onnx/compiler/emitters.h"
#include "inference.h"
#include "halide_onnx/compiler/builder.h"
#include "halide_onnx/compiler/emit_ir.h"
#include <Halide.h>

#include <array>
#include <utility>

namespace halide_onnx::compiler {

void infer_transpose(Graph& graph, Node& node) {
    inference::arity(node, 1, 1);
    inference::attributes(node, {"perm"});
    const auto& input = inference::data(graph, node, 0).shape;
    const auto& permutation = inference::required_integers(node, "perm");
    if (permutation.size() != input.size()) {
        node_error(node, "attribute 'perm' must contain every input axis exactly once");
    }
    std::array<bool, 255> seen{};
    Shape output(input.size());
    for (std::size_t axis = 0; axis < permutation.size(); ++axis) {
        const auto input_axis = permutation[axis];
        if (input_axis < 0 || input_axis >= static_cast<std::int64_t>(input.size()) ||
            seen[static_cast<std::size_t>(input_axis)]) {
            node_error(node, "attribute 'perm' must be a full bijection of the input axes");
        }
        seen[static_cast<std::size_t>(input_axis)] = true;
        output[axis] = input[static_cast<std::size_t>(input_axis)];
    }
    set_output_shape(graph, node, 0, std::move(output));
}

Halide::Func emit_transpose(Builder& builder, const Node& node) {
    const auto& output_name = node.outputs[0];
    auto output = builder.make_func(output_name);
    const auto variables = builder.vars(output_name);
    const auto& permutation = std::get<std::vector<std::int64_t>>(node.attributes.at("perm"));
    std::vector<Halide::Expr> input_coordinates(permutation.size());
    for (std::size_t axis = 0; axis < permutation.size(); ++axis) {
        input_coordinates[static_cast<std::size_t>(permutation[axis])] = variables[axis];
    }
    define(output, variables, call(builder.func(node.inputs[0]), input_coordinates));
    schedule_pointwise(builder, node, output);
    builder.set_func(output_name, output);
    return output;
}

}
