#include "halide_onnx/compiler/emitters.h"
#include "inference.h"
#include "halide_onnx/compiler/builder.h"
#include "halide_onnx/compiler/emit_ir.h"
#include <Halide.h>

#include <utility>
#include <vector>

namespace halide_onnx::compiler {
namespace {

std::size_t normalize_axis(const Node& node, std::int64_t axis, std::size_t rank) {
    if (axis < 0) {
        axis += static_cast<std::int64_t>(rank);
    }
    if (axis < 0 || axis >= static_cast<std::int64_t>(rank)) {
        node_error(node, "attribute 'axis' is out of bounds for input[0] rank");
    }
    return static_cast<std::size_t>(axis);
}

std::int32_t normalize_index(const Node& node, std::int64_t index, std::int32_t extent) {
    if (index < 0) {
        index += extent;
    }
    if (index < 0 || index >= extent) {
        node_error(node, "Gather index is out of bounds");
    }
    return static_cast<std::int32_t>(index);
}

}

void infer_gather(Graph& graph, Node& node) {
    inference::arity(node, 2, 2, 1);
    inference::attributes(node, {"axis"});
    const auto& data_name = node.inputs[0];
    const auto& data_info = tensor_info(graph, data_name);
    if (data_info.element_type != 1 && data_info.element_type != 7) {
        node_error(node, "Gather input[0] must be FLOAT or INT64");
    }
    if (data_info.shape.empty()) {
        node_error(node, "Gather input[0] must have rank >= 1");
    }
    const auto axis = normalize_axis(node, inference::integer(node, "axis", 0), data_info.shape.size());
    const auto& indices = inference::constant(graph, node, 1, 7);
    const auto& idx_vals = std::get<std::vector<std::int64_t>>(indices.values);
    for (const auto idx : idx_vals) {
        (void)normalize_index(node, idx, data_info.shape[axis]);
    }

    Shape output;
    output.reserve(data_info.shape.size() - 1 + indices.shape.size());
    for (std::size_t i = 0; i < axis; ++i) {
        output.push_back(data_info.shape[i]);
    }
    for (const auto dim : indices.shape) {
        output.push_back(dim);
    }
    for (std::size_t i = axis + 1; i < data_info.shape.size(); ++i) {
        output.push_back(data_info.shape[i]);
    }

    if (data_info.element_type == 7) {
        const auto* data_init = find_initializer(graph, data_name);
        if (!data_init || !std::holds_alternative<std::vector<std::int64_t>>(data_init->values)) {
            node_error(node, "Gather INT64 input[0] must be a constant initializer");
        }
        const auto& src = std::get<std::vector<std::int64_t>>(data_init->values);
        std::size_t outer = 1;
        for (std::size_t i = 0; i < axis; ++i) {
            outer *= static_cast<std::size_t>(data_info.shape[i]);
        }
        std::size_t inner = 1;
        for (std::size_t i = axis + 1; i < data_info.shape.size(); ++i) {
            inner *= static_cast<std::size_t>(data_info.shape[i]);
        }
        const auto axis_dim = static_cast<std::size_t>(data_info.shape[axis]);
        std::vector<std::int64_t> folded;
        folded.reserve(outer * idx_vals.size() * inner);
        for (std::size_t o = 0; o < outer; ++o) {
            for (const auto raw_idx : idx_vals) {
                const auto idx = static_cast<std::size_t>(normalize_index(node, raw_idx, data_info.shape[axis]));
                for (std::size_t in = 0; in < inner; ++in) {
                    folded.push_back(src[(o * axis_dim + idx) * inner + in]);
                }
            }
        }
        Initializer result;
        result.name = node.outputs[0];
        result.shape = std::move(output);
        result.values = std::move(folded);
        register_constant(graph, node, std::move(result));
        return;
    }

    set_output_info(graph, node, 0, std::move(output), 1);
}

Halide::Func emit_gather(Builder& builder, const Node& node) {
    const auto& output_name = node.outputs[0];
    if (tensor_info(builder.graph(), output_name).element_type == 7) {
        return {};
    }
    const auto& data_shape = builder.shape(node.inputs[0]);
    const auto axis = normalize_axis(node, inference::integer(const_cast<Node&>(node), "axis", 0), data_shape.size());
    const auto* indices = find_initializer(builder.graph(), node.inputs[1]);
    if (!indices || !std::holds_alternative<std::vector<std::int64_t>>(indices->values)) {
        node_error(node, "Gather indices must be an INT64 constant");
    }
    const auto& idx_vals = std::get<std::vector<std::int64_t>>(indices->values);
    if (!indices->shape.empty() && idx_vals.size() != 1) {
        node_error(node, "Gather currently supports scalar or single-element constant indices for FLOAT tensors");
    }
    const int gathered_index = normalize_index(node, idx_vals[0], data_shape[axis]);

    auto output = builder.make_func(output_name);
    const auto variables = builder.vars(output_name);
    std::vector<Halide::Expr> coords;
    coords.reserve(data_shape.size());
    for (std::size_t i = 0; i < axis; ++i) {
        coords.push_back(variables[i]);
    }
    coords.push_back(gathered_index);
    const std::size_t idx_rank = indices->shape.size();
    for (std::size_t i = axis + 1; i < data_shape.size(); ++i) {
        coords.push_back(variables[i - 1 + idx_rank]);
    }
    define(output, variables, call(builder.func(node.inputs[0]), coords));
    schedule_pointwise(builder, node, output);
    builder.set_func(output_name, output);
    return output;
}

}
