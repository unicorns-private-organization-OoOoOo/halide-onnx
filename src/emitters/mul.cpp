#include "halide_onnx/compiler/emitters.h"
#include "inference.h"
#include "halide_onnx/compiler/builder.h"
#include "halide_onnx/compiler/emit_ir.h"
#include "ort_math.h"
#include <Halide.h>

#include <algorithm>
#include <utility>

namespace halide_onnx::compiler {

void infer_mul(Graph& graph, Node& node) {
    inference::arity(node, 2, 2);
    inference::attributes(node, {});
    const auto& left = inference::data(graph, node, 0).shape;
    const auto& right = inference::data(graph, node, 1).shape;
    const auto rank = std::max(left.size(), right.size());
    Shape output(rank);
    for (std::size_t axis = 0; axis < rank; ++axis) {
        const auto left_dim = axis < rank - left.size() ? 1 : left[axis - (rank - left.size())];
        const auto right_dim = axis < rank - right.size() ? 1 : right[axis - (rank - right.size())];
        if (left_dim != right_dim && left_dim != 1 && right_dim != 1) {
            node_error(node, "inputs cannot broadcast at output axis " + std::to_string(axis));
        }
        output[axis] = std::max(left_dim, right_dim);
    }
    set_output_shape(graph, node, 0, std::move(output));
}

Halide::Func emit_mul(Builder& builder, const Node& node) {
    const auto& output_name = node.outputs[0];
    auto output = builder.make_func(output_name);
    const auto variables = builder.vars(output_name);
    const auto rank = variables.size();
    const auto coordinates = [&](std::string_view input) {
        const auto& operand = builder.shape(input);
        std::vector<Halide::Expr> result;
        result.reserve(operand.size());
        const auto leading = rank - operand.size();
        for (std::size_t axis = 0; axis < operand.size(); ++axis) {
            if (operand[axis] == 1) {
                result.push_back(0);
            } else {
                result.push_back(variables[leading + axis]);
            }
        }
        return result;
    };
    const auto left = call(builder.func(node.inputs[0]), coordinates(node.inputs[0]));
    const auto right = call(builder.func(node.inputs[1]), coordinates(node.inputs[1]));
    // CPU: an IEEE multiply that fast-math cannot contract into a consumer's add (ONNX Runtime rounds each op).
    define(output, variables, builder.backend() == halide_onnx::Backend::Cpu ? ort::mul(left, right) : left * right);
    schedule_pointwise(builder, node, output);
    builder.set_func(output_name, output);
    return output;
}

}
