#include "halide_onnx/compiler/emitters.h"
#include "inference.h"
#include "halide_onnx/compiler/builder.h"
#include "halide_onnx/compiler/emit_ir.h"
#include <Halide.h>

#include <algorithm>
#include <utility>
#include <vector>

namespace halide_onnx::compiler {
namespace {

std::vector<bool> unsqueezed_mask(const Graph& graph, const Node& node, std::size_t input_rank) {
    std::vector<std::int64_t> axes;
    if (node.opset >= 13) {
        const auto& axes_init = inference::constant(graph, node, 1, 7);
        if (axes_init.shape.size() != 1) {
            node_error(node, "Unsqueeze axes must be a 1-D INT64 constant");
        }
        axes = std::get<std::vector<std::int64_t>>(axes_init.values);
    } else {
        axes = inference::required_integers(node, "axes");
    }
    if (axes.empty()) {
        node_error(node, "Unsqueeze requires at least one axis");
    }
    const auto out_rank = input_rank + axes.size();
    std::vector<bool> is_unsqueezed(out_rank, false);
    for (auto axis : axes) {
        if (axis < 0) {
            axis += static_cast<std::int64_t>(out_rank);
        }
        if (axis < 0 || axis >= static_cast<std::int64_t>(out_rank)) {
            node_error(node, "Unsqueeze axis out of bounds");
        }
        const auto uaxis = static_cast<std::size_t>(axis);
        if (is_unsqueezed[uaxis]) {
            node_error(node, "Unsqueeze duplicate axis");
        }
        is_unsqueezed[uaxis] = true;
    }
    return is_unsqueezed;
}

}

void infer_unsqueeze(Graph& graph, Node& node) {
    if (node.opset >= 13) {
        inference::arity(node, 2, 2, 1);
        inference::attributes(node, {});
    } else {
        inference::arity(node, 1, 1, 1);
        inference::attributes(node, {"axes"});
    }
    const auto& data_name = node.inputs[0];
    const auto& data_info = tensor_info(graph, data_name);
    if (data_info.element_type != 1 && data_info.element_type != 7) {
        node_error(node, "Unsqueeze input[0] must be FLOAT or INT64");
    }
    const auto mask = unsqueezed_mask(graph, node, data_info.shape.size());
    Shape output;
    output.reserve(mask.size());
    std::size_t in_axis = 0;
    for (const bool added : mask) {
        output.push_back(added ? 1 : data_info.shape[in_axis++]);
    }
    if (data_info.element_type == 7) {
        const auto* data_init = find_initializer(graph, data_name);
        if (!data_init || !std::holds_alternative<std::vector<std::int64_t>>(data_init->values)) {
            node_error(node, "Unsqueeze INT64 input[0] must be a constant initializer");
        }
        Initializer result;
        result.name = node.outputs[0];
        result.shape = std::move(output);
        result.values = std::get<std::vector<std::int64_t>>(data_init->values);
        register_constant(graph, node, std::move(result));
        return;
    }
    set_output_shape(graph, node, 0, std::move(output));
}

Halide::Func emit_unsqueeze(Builder& builder, const Node& node) {
    const auto& output_name = node.outputs[0];
    if (tensor_info(builder.graph(), output_name).element_type == 7) {
        return {};
    }
    const auto& input_shape = builder.shape(node.inputs[0]);
    const auto mask = unsqueezed_mask(builder.graph(), node, input_shape.size());
    auto output = builder.make_func(output_name);
    const auto variables = builder.vars(output_name);
    std::vector<Halide::Expr> coords;
    coords.reserve(input_shape.size());
    for (std::size_t axis = 0; axis < mask.size(); ++axis) {
        if (!mask[axis]) {
            coords.push_back(variables[axis]);
        }
    }
    define(output, variables, call(builder.func(node.inputs[0]), coords));
    schedule_pointwise(builder, node, output);
    builder.set_func(output_name, output);
    return output;
}

}
