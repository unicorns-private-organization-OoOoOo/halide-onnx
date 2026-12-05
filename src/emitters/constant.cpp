#include "halide_onnx/compiler/emitters.h"
#include "inference.h"
#include "halide_onnx/compiler/builder.h"

#include <utility>

namespace halide_onnx::compiler {

void infer_constant(Graph& graph, Node& node) {
    inference::arity(node, 0, 0, 1);
    inference::attributes(node, {"value", "value_float", "value_floats", "value_int", "value_ints"});
    if (node.attributes.size() != 1) {
        node_error(node, "Constant requires exactly one value* attribute");
    }
    Initializer initializer;
    initializer.name = node.outputs[0];
    if (const auto found = node.attributes.find("value"); found != node.attributes.end()) {
        if (!std::holds_alternative<Initializer>(found->second)) {
            node_error(node, "attribute 'value' must be a TensorProto");
        }
        const auto& src = std::get<Initializer>(found->second);
        initializer.shape = src.shape;
        initializer.values = src.values;
    } else if (const auto found_f = node.attributes.find("value_float"); found_f != node.attributes.end()) {
        initializer.values = std::vector<float>{std::get<float>(found_f->second)};
    } else if (const auto found_fs = node.attributes.find("value_floats"); found_fs != node.attributes.end()) {
        const auto& vals = std::get<std::vector<float>>(found_fs->second);
        initializer.shape = {static_cast<std::int32_t>(vals.size())};
        initializer.values = vals;
    } else if (const auto found_i = node.attributes.find("value_int"); found_i != node.attributes.end()) {
        initializer.values = std::vector<std::int64_t>{std::get<std::int64_t>(found_i->second)};
    } else if (const auto found_is = node.attributes.find("value_ints"); found_is != node.attributes.end()) {
        const auto& vals = std::get<std::vector<std::int64_t>>(found_is->second);
        initializer.shape = {static_cast<std::int32_t>(vals.size())};
        initializer.values = vals;
    } else {
        node_error(node, "Constant requires a supported value* attribute");
    }
    register_constant(graph, node, std::move(initializer));
}

Halide::Func emit_constant(Builder& builder, const Node& node) {
    const auto& output_name = node.outputs[0];
    if (tensor_info(builder.graph(), output_name).element_type == 1) {
        return builder.func(output_name);
    }
    return {};
}

}
