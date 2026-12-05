#include "halide_onnx/compiler/emitters.h"
#include "inference.h"
#include "halide_onnx/compiler/builder.h"
#include "halide_onnx/compiler/emit_ir.h"
#include <Halide.h>

#include <utility>
#include <vector>

namespace halide_onnx::compiler {
namespace {

std::size_t concat_axis(const Node& node, std::size_t rank) {
    if (!node.attributes.contains("axis")) {
        node_error(node, "Concat requires attribute 'axis'");
    }
    auto axis = inference::integer(const_cast<Node&>(node), "axis", 0);
    if (axis < 0) {
        axis += static_cast<std::int64_t>(rank);
    }
    if (axis < 0 || axis >= static_cast<std::int64_t>(rank)) {
        node_error(node, "Concat attribute 'axis' is out of bounds");
    }
    return static_cast<std::size_t>(axis);
}

}

void infer_concat(Graph& graph, Node& node) {
    inference::arity(node, 1, 255, 1);
    inference::attributes(node, {"axis"});
    const auto& first_info = tensor_info(graph, node.inputs[0]);
    if (first_info.element_type != 1 && first_info.element_type != 7) {
        node_error(node, "Concat inputs must be FLOAT or INT64");
    }
    if (first_info.shape.empty()) {
        node_error(node, "Concat inputs must have rank >= 1");
    }
    const auto rank = first_info.shape.size();
    const auto axis = concat_axis(node, rank);
    Shape output = first_info.shape;
    std::int64_t axis_sum = output[axis];

    for (std::size_t i = 1; i < node.inputs.size(); ++i) {
        const auto& info = tensor_info(graph, node.inputs[i]);
        if (info.element_type != first_info.element_type) {
            node_error(node, "Concat inputs must have matching element types");
        }
        if (info.shape.size() != rank) {
            node_error(node, "Concat inputs must have matching ranks");
        }
        for (std::size_t a = 0; a < rank; ++a) {
            if (a != axis && info.shape[a] != output[a]) {
                node_error(node, "Concat inputs must match on non-concatenation axes");
            }
        }
        axis_sum = inference::add(node, axis_sum, info.shape[axis], "Concat axis extent");
    }
    output[axis] = inference::extent(node, axis_sum, "Concat axis extent");

    if (first_info.element_type == 7) {
        std::size_t outer = 1;
        for (std::size_t a = 0; a < axis; ++a) {
            outer *= static_cast<std::size_t>(output[a]);
        }
        std::size_t inner = 1;
        for (std::size_t a = axis + 1; a < rank; ++a) {
            inner *= static_cast<std::size_t>(output[a]);
        }
        std::vector<const std::vector<std::int64_t>*> sources;
        std::vector<std::size_t> axis_extents;
        sources.reserve(node.inputs.size());
        axis_extents.reserve(node.inputs.size());
        for (std::size_t i = 0; i < node.inputs.size(); ++i) {
            const auto& init = inference::constant(graph, node, i, 7);
            sources.push_back(&std::get<std::vector<std::int64_t>>(init.values));
            axis_extents.push_back(static_cast<std::size_t>(init.shape[axis]));
        }
        std::vector<std::int64_t> folded;
        folded.reserve(outer * static_cast<std::size_t>(output[axis]) * inner);
        for (std::size_t o = 0; o < outer; ++o) {
            for (std::size_t i = 0; i < sources.size(); ++i) {
                const auto chunk = axis_extents[i] * inner;
                const auto* ptr = sources[i]->data() + o * chunk;
                folded.insert(folded.end(), ptr, ptr + chunk);
            }
        }
        Initializer result;
        result.name = node.outputs[0];
        result.shape = std::move(output);
        result.values = std::move(folded);
        register_constant(graph, node, std::move(result));
        return;
    }

    set_output_shape(graph, node, 0, std::move(output));
}

Halide::Func emit_concat(Builder& builder, const Node& node) {
    const auto& output_name = node.outputs[0];
    if (tensor_info(builder.graph(), output_name).element_type == 7) {
        return {};
    }
    const auto& out_shape = builder.shape(output_name);
    const auto axis = concat_axis(node, out_shape.size());
    auto output = builder.make_func(output_name);
    const auto variables = builder.vars(output_name);

    std::vector<int> offsets(node.inputs.size(), 0);
    std::vector<int> extents(node.inputs.size(), 0);
    int running = 0;
    for (std::size_t i = 0; i < node.inputs.size(); ++i) {
        offsets[i] = running;
        extents[i] = builder.shape(node.inputs[i])[axis];
        running += extents[i];
    }

    const auto make_call = [&](std::size_t i) {
        std::vector<Halide::Expr> coords(variables.begin(), variables.end());
        coords[axis] = Halide::clamp(variables[axis] - offsets[i], 0, extents[i] - 1);
        return call(builder.func(node.inputs[i]), coords);
    };
    Halide::Expr expr = make_call(node.inputs.size() - 1);
    for (std::size_t i = node.inputs.size() - 1; i > 0; --i) {
        const std::size_t prev = i - 1;
        expr = Halide::select(variables[axis] < offsets[i], make_call(prev), expr);
    }
    define(output, variables, expr);
    schedule_pointwise(builder, node, output);
    builder.set_func(output_name, output);
    return output;
}

}
