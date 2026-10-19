#include "halide_onnx/compiler/emitters.h"
#include "inference.h"
#include "halide_onnx/compiler/builder.h"
#include "halide_onnx/compiler/emit_ir.h"
#include <Halide.h>

#include <algorithm>

namespace halide_onnx::compiler {

void infer_maxpool(Graph& graph, Node& node) {
    inference::arity(node, 1, 1, 2);
    inference::attributes(node, {"kernel_shape", "strides", "pads", "ceil_mode", "dilations", "auto_pad", "storage_order"});
    if (node.outputs.size() == 2 && !node.outputs[1].empty()) {
        node_error(node, "output[1] indices are unsupported; omit it or leave its position empty");
    }
    const auto& input = inference::data(graph, node, 0).shape;
    if (input.size() != 4) {
        node_error(node, "input[0] must have rank 4");
    }
    const auto& kernel = inference::required_integers(node, "kernel_shape");
    const auto& strides = inference::integers(node, "strides", {1, 1});
    const auto& pads = inference::integers(node, "pads", {0, 0, 0, 0});
    const auto& dilations = inference::integers(node, "dilations", {1, 1});
    if (kernel.size() != 2 || kernel[0] != 2 || kernel[1] != 2) {
        node_error(node, "attribute 'kernel_shape' must be [2,2]");
    }
    if (strides.size() != 2 || strides[0] != 2 || strides[1] != 2) {
        node_error(node, "attribute 'strides' must be [2,2]");
    }
    if (pads.size() != 4 || std::any_of(pads.begin(), pads.end(), [](auto value) { return value != 0; })) {
        node_error(node, "attribute 'pads' must be [0,0,0,0]");
    }
    if (dilations.size() != 2 || dilations[0] != 1 || dilations[1] != 1) {
        node_error(node, "attribute 'dilations' must be [1,1]");
    }
    if (inference::integer(node, "ceil_mode", 0) != 0) {
        node_error(node, "attribute 'ceil_mode' must be 0");
    }
    if (inference::integer(node, "storage_order", 0) != 0) {
        node_error(node, "attribute 'storage_order' must be 0");
    }
    if (inference::string(node, "auto_pad", "NOTSET") != "NOTSET") {
        node_error(node, "attribute 'auto_pad' must be NOTSET");
    }
    set_output_shape(graph, node, 0, {input[0], input[1], input[2] / 2, input[3] / 2});
}

Halide::Func emit_maxpool(Builder& builder, const Node& node) {
    const auto& output_name = node.outputs[0];
    auto output = builder.make_func(output_name);
    const auto variables = builder.vars(output_name);
    Halide::RDom window(0, 2, 0, 2);
    const auto ky = window.x;
    const auto kx = window.y;
    const std::vector<Halide::Expr> coordinates{
        variables[0],
        variables[1],
        variables[2] * 2 + ky,
        variables[3] * 2 + kx,
    };
    auto helper = builder.make_helper(output_name, "maximum");
    const auto reduced = Halide::maximum(window, call(builder.func(node.inputs[0]), coordinates), helper);
    define(output, variables, reduced);
    const auto& shape = builder.shape(output_name);
    const int width = shape[3];
    schedule_rank4(builder, node, output, shape[2] >= 160, std::max(1, std::min(8, width)));
    builder.record_reduction(node, output, helper, window, ReductionKind::MaxPool, {});
    builder.set_func(output_name, output);
    return output;
}

}
