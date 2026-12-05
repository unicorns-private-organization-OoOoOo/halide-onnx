#include "halide_onnx/compiler/emitters.h"
#include "inference.h"
#include "halide_onnx/compiler/builder.h"
#include "halide_onnx/compiler/emit_ir.h"
#include <Halide.h>

#include <algorithm>
#include <utility>
#include <vector>

namespace halide_onnx::compiler {

void infer_expand(Graph& graph, Node& node) {
    inference::arity(node, 2, 2, 1);
    inference::attributes(node, {});
    const auto& data_shape = inference::data(graph, node, 0).shape;
    const auto& target_init = inference::constant(graph, node, 1, 7);
    if (target_init.shape.size() != 1) {
        node_error(node, "Expand input[1] shape must be a 1-D INT64 constant");
    }
    const auto& target_vals = std::get<std::vector<std::int64_t>>(target_init.values);
    const auto out_rank = std::max(data_shape.size(), target_vals.size());
    Shape output(out_rank);
    for (std::size_t axis = 0; axis < out_rank; ++axis) {
        const std::int64_t data_dim =
            axis < out_rank - data_shape.size() ? 1 : data_shape[axis - (out_rank - data_shape.size())];
        const std::int64_t target_dim =
            axis < out_rank - target_vals.size() ? 1 : target_vals[axis - (out_rank - target_vals.size())];
        if (target_dim <= 0) {
            node_error(node, "Expand target dimensions must be positive");
        }
        if (data_dim != target_dim && data_dim != 1 && target_dim != 1) {
            node_error(node, "Expand input cannot broadcast to target shape at axis " + std::to_string(axis));
        }
        output[axis] = inference::extent(node, std::max(data_dim, target_dim), "Expand output extent");
    }
    set_output_shape(graph, node, 0, std::move(output));
}

Halide::Func emit_expand(Builder& builder, const Node& node) {
    const auto& output_name = node.outputs[0];
    auto output = builder.make_func(output_name);
    const auto variables = builder.vars(output_name);
    const auto& data_shape = builder.shape(node.inputs[0]);
    const auto rank = variables.size();
    const auto leading = rank - data_shape.size();
    std::vector<Halide::Expr> coords;
    coords.reserve(data_shape.size());
    for (std::size_t axis = 0; axis < data_shape.size(); ++axis) {
        coords.push_back(data_shape[axis] == 1 ? Halide::Expr(0) : Halide::Expr(variables[leading + axis]));
    }
    define(output, variables, call(builder.func(node.inputs[0]), coords));
    schedule_pointwise(builder, node, output);
    builder.set_func(output_name, output);
    return output;
}

}
