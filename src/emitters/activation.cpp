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

}
