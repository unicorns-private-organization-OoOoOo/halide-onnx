#include "halide_onnx/compiler/emitters.h"
#include "halide_onnx/compiler/builder.h"
#include "halide_onnx/compiler/emit_ir.h"
#include "inference.h"
#include <Halide.h>

namespace halide_onnx::compiler {
namespace {

void infer_activation(Graph& graph, Node& node) {
    inference::arity(node, 1, 1);
    inference::attributes(node, {});
    set_output_shape(graph, node, 0, inference::data(graph, node, 0).shape);
}

}

void infer_relu(Graph& graph, Node& node) {
    infer_activation(graph, node);
}

void infer_sigmoid(Graph& graph, Node& node) {
    infer_activation(graph, node);
}

void infer_exp(Graph& graph, Node& node) {
    infer_activation(graph, node);
}

void infer_clip(Graph& graph, Node& node) {
    inference::arity(node, 1, 3);
    inference::attributes(node, {});
    const auto& input = inference::data(graph, node, 0).shape;
    for (std::size_t idx = 1; idx < node.inputs.size(); ++idx) {
        if (!node.inputs[idx].empty()) {
            const auto& bound = inference::data(graph, node, idx).shape;
            if (!bound.empty()) {
                node_error(node, "Clip min/max bounds must be scalar FLOAT tensors");
            }
        }
    }
    set_output_shape(graph, node, 0, input);
}

Halide::Func emit_relu(Builder& builder, const Node& node) {
    auto output = builder.make_func(node.outputs[0]);
    const auto variables = builder.vars(node.outputs[0]);
    const std::vector<Halide::Expr> coordinates(variables.begin(), variables.end());
    define(output, variables, Halide::max(call(builder.func(node.inputs[0]), coordinates), 0.0f));
    schedule_pointwise(builder, node, output);
    builder.set_func(node.outputs[0], output);
    return output;
}

Halide::Func emit_sigmoid(Builder& builder, const Node& node) {
    auto output = builder.make_func(node.outputs[0]);
    const auto variables = builder.vars(node.outputs[0]);
    const std::vector<Halide::Expr> coordinates(variables.begin(), variables.end());
    const auto value = call(builder.func(node.inputs[0]), coordinates);
    define(output, variables, 1.0f / (1.0f + Halide::exp(-value)));
    schedule_pointwise(builder, node, output);
    builder.set_func(node.outputs[0], output);
    return output;
}
Halide::Func emit_exp(Builder& builder, const Node& node) {
    auto output = builder.make_func(node.outputs[0]);
    const auto variables = builder.vars(node.outputs[0]);
    const std::vector<Halide::Expr> coordinates(variables.begin(), variables.end());
    define(output, variables, Halide::exp(call(builder.func(node.inputs[0]), coordinates)));
    schedule_pointwise(builder, node, output);
    builder.set_func(node.outputs[0], output);
    return output;
}

Halide::Func emit_clip(Builder& builder, const Node& node) {
    auto output = builder.make_func(node.outputs[0]);
    const auto variables = builder.vars(node.outputs[0]);
    const std::vector<Halide::Expr> coordinates(variables.begin(), variables.end());
    Halide::Expr value = call(builder.func(node.inputs[0]), coordinates);
    if (node.inputs.size() >= 2 && !node.inputs[1].empty()) {
        value = Halide::max(value, call(builder.func(node.inputs[1]), {}));
    }
    if (node.inputs.size() >= 3 && !node.inputs[2].empty()) {
        value = Halide::min(value, call(builder.func(node.inputs[2]), {}));
    }
    define(output, variables, value);
    schedule_pointwise(builder, node, output);
    builder.set_func(node.outputs[0], output);
    return output;
}

}
