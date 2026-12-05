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

struct SlicePlan {
    Shape output_shape;
    std::vector<std::int32_t> starts;
    std::vector<std::int32_t> steps;
};

SlicePlan plan_slice(const Graph& graph, const Node& node) {
    const auto& data_shape = inference::data(graph, node, 0).shape;
    const auto rank = data_shape.size();
    const auto& starts_init = inference::constant(graph, node, 1, 7);
    const auto& ends_init = inference::constant(graph, node, 2, 7);
    if (starts_init.shape.size() != 1 || ends_init.shape.size() != 1) {
        node_error(node, "Slice starts and ends must be 1-D INT64 constants");
    }
    const auto& starts_raw = std::get<std::vector<std::int64_t>>(starts_init.values);
    const auto& ends_raw = std::get<std::vector<std::int64_t>>(ends_init.values);
    if (starts_raw.size() != ends_raw.size()) {
        node_error(node, "Slice starts and ends must have the same length");
    }
    const auto count = starts_raw.size();
    std::vector<std::int64_t> axes_raw;
    if (node.inputs.size() >= 4 && !node.inputs[3].empty()) {
        const auto& axes_init = inference::constant(graph, node, 3, 7);
        if (axes_init.shape.size() != 1) {
            node_error(node, "Slice axes must be a 1-D INT64 constant");
        }
        axes_raw = std::get<std::vector<std::int64_t>>(axes_init.values);
        if (axes_raw.size() != count) {
            node_error(node, "Slice axes length must match starts");
        }
    } else {
        axes_raw.resize(count);
        for (std::size_t i = 0; i < count; ++i) {
            axes_raw[i] = static_cast<std::int64_t>(i);
        }
    }
    std::vector<std::int64_t> steps_raw(count, 1);
    if (node.inputs.size() >= 5 && !node.inputs[4].empty()) {
        const auto& steps_init = inference::constant(graph, node, 4, 7);
        if (steps_init.shape.size() != 1) {
            node_error(node, "Slice steps must be a 1-D INT64 constant");
        }
        steps_raw = std::get<std::vector<std::int64_t>>(steps_init.values);
        if (steps_raw.size() != count) {
            node_error(node, "Slice steps length must match starts");
        }
    }

    SlicePlan plan;
    plan.output_shape = data_shape;
    plan.starts.assign(rank, 0);
    plan.steps.assign(rank, 1);
    std::vector<bool> seen(rank, false);

    for (std::size_t i = 0; i < count; ++i) {
        auto axis = axes_raw[i];
        if (axis < 0) {
            axis += static_cast<std::int64_t>(rank);
        }
        if (axis < 0 || axis >= static_cast<std::int64_t>(rank)) {
            node_error(node, "Slice axis out of bounds");
        }
        const auto uaxis = static_cast<std::size_t>(axis);
        if (seen[uaxis]) {
            node_error(node, "Slice duplicate axis");
        }
        seen[uaxis] = true;
        const auto step = steps_raw[i];
        if (step == 0) {
            node_error(node, "Slice step cannot be 0");
        }
        const std::int64_t dim = data_shape[uaxis];
        auto start = starts_raw[i];
        auto end = ends_raw[i];
        if (start < 0) {
            start += dim;
        }
        if (end < 0) {
            end += dim;
        }
        std::int64_t out_dim = 0;
        if (step > 0) {
            start = std::clamp<std::int64_t>(start, 0, dim);
            end = std::clamp<std::int64_t>(end, 0, dim);
            if (end > start) {
                out_dim = (end - start + step - 1) / step;
            }
        } else {
            start = std::clamp<std::int64_t>(start, 0, dim - 1);
            end = std::clamp<std::int64_t>(end, -1, dim - 1);
            if (start > end) {
                out_dim = (start - end + (-step) - 1) / (-step);
            }
        }
        if (out_dim <= 0) {
            node_error(node, "Slice produced a nonpositive output extent");
        }
        plan.starts[uaxis] = static_cast<std::int32_t>(start);
        plan.steps[uaxis] = static_cast<std::int32_t>(step);
        plan.output_shape[uaxis] = static_cast<std::int32_t>(out_dim);
    }
    return plan;
}

}

void infer_slice(Graph& graph, Node& node) {
    inference::arity(node, 3, 5, 1);
    inference::attributes(node, {});
    auto plan = plan_slice(graph, node);
    set_output_shape(graph, node, 0, std::move(plan.output_shape));
}

Halide::Func emit_slice(Builder& builder, const Node& node) {
    const auto plan = plan_slice(builder.graph(), node);
    const auto& output_name = node.outputs[0];
    auto output = builder.make_func(output_name);
    const auto variables = builder.vars(output_name);
    std::vector<Halide::Expr> coords;
    coords.reserve(variables.size());
    for (std::size_t axis = 0; axis < variables.size(); ++axis) {
        coords.push_back(plan.starts[axis] + variables[axis] * plan.steps[axis]);
    }
    define(output, variables, call(builder.func(node.inputs[0]), coords));
    schedule_pointwise(builder, node, output);
    builder.set_func(output_name, output);
    return output;
}

}
