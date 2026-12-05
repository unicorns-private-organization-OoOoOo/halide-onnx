#include "halide_onnx/compiler/emitters.h"
#include "inference.h"

#include <utility>
#include <vector>

namespace halide_onnx::compiler {

void infer_shape(Graph& graph, Node& node) {
    inference::arity(node, 1, 1, 1);
    inference::attributes(node, {"start", "end"});
    const auto& data_name = node.inputs[0];
    const auto& data_info = tensor_info(graph, data_name);
    if (data_info.element_type != 1 && data_info.element_type != 7) {
        node_error(node, "Shape input[0] must be FLOAT or INT64");
    }
    const auto rank = static_cast<std::int64_t>(data_info.shape.size());
    auto start = inference::integer(node, "start", 0);
    auto end = inference::integer(node, "end", rank);
    if (start < 0) {
        start += rank;
    }
    if (end < 0) {
        end += rank;
    }
    if (start < 0) {
        start = 0;
    } else if (start > rank) {
        start = rank;
    }
    if (end < 0) {
        end = 0;
    } else if (end > rank) {
        end = rank;
    }
    std::vector<std::int64_t> values;
    if (end > start) {
        values.reserve(static_cast<std::size_t>(end - start));
        for (std::int64_t axis = start; axis < end; ++axis) {
            values.push_back(data_info.shape[static_cast<std::size_t>(axis)]);
        }
    }
    Initializer result;
    result.name = node.outputs[0];
    result.shape = {static_cast<std::int32_t>(values.size())};
    result.values = std::move(values);
    register_constant(graph, node, std::move(result));
}

Halide::Func emit_shape(Builder&, const Node&) {
    return {};
}

}
