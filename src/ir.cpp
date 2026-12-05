#include "halide_onnx/compiler/ir.h"
#include "halide_onnx/compiler/emitters.h"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace halide_onnx::compiler {
namespace {

constexpr std::array<Operator, 21> operators{{
    {"Relu", infer_relu, emit_relu},
    {"Sigmoid", infer_sigmoid, emit_sigmoid},
    {"Add", infer_add, emit_add},
    {"Conv", infer_conv, emit_conv},
    {"MaxPool", infer_maxpool, emit_maxpool},
    {"Reshape", infer_reshape, emit_reshape},
    {"Resize", infer_resize, emit_resize},
    {"Transpose", infer_transpose, emit_transpose},
    {"Constant", infer_constant, emit_constant},
    {"Gemm", infer_gemm, emit_gemm},
    {"Mul", infer_mul, emit_mul},
    {"Exp", infer_exp, emit_exp},
    {"Clip", infer_clip, emit_clip},
    {"Gather", infer_gather, emit_gather},
    {"Slice", infer_slice, emit_slice},
    {"MatMul", infer_matmul, emit_matmul},
    {"Unsqueeze", infer_unsqueeze, emit_unsqueeze},
    {"Shape", infer_shape, emit_shape},
    {"Concat", infer_concat, emit_concat},
    {"Expand", infer_expand, emit_expand},
    {"GRU", infer_gru, emit_gru},
}};

using NameSet = std::unordered_set<std::string, NameHash, std::equal_to<>>;

[[noreturn]] void fail(std::string_view context, std::string_view message) {
    throw std::runtime_error(std::string(context) + ": " + std::string(message));
}

void check_metadata(const TensorInfo& info, std::string_view name,
                    std::int32_t element_type, std::span<const std::int32_t> shape) {
    if (info.element_type != 0 && info.element_type != element_type) {
        fail(name, "declared element type " + std::to_string(info.element_type) +
                   " conflicts with inferred element type " + std::to_string(element_type));
    }
    if (!info.declared_shape) {
        return;
    }
    const auto& declared = *info.declared_shape;
    if (declared.size() != shape.size()) {
        fail(name, "declared rank " + std::to_string(declared.size()) +
                   " conflicts with inferred rank " + std::to_string(shape.size()));
    }
    for (std::size_t axis = 0; axis < shape.size(); ++axis) {
        if (declared[axis] && *declared[axis] != shape[axis]) {
            fail(name, "declared dimension " + std::to_string(axis) + " is " +
                       std::to_string(*declared[axis]) + ", inferred " + std::to_string(shape[axis]));
        }
    }
}

void validate(Graph& graph) {
    if (graph.ir_version < 3 || graph.ir_version > 14) {
        fail("model", "supported IR versions are 3..14, got " + std::to_string(graph.ir_version));
    }
    if (graph.opset < 11 || graph.opset > 28) {
        fail("model", "supported default-domain opsets are 11..28, got " + std::to_string(graph.opset));
    }
    if (graph.outputs.empty()) {
        fail("graph", "at least one output is required");
    }
    graph.initializer_indices.clear();
    graph.initializer_indices.reserve(graph.initializers.size());
    graph.live_nodes.clear();

    NameSet inputs;
    inputs.reserve(graph.inputs.size());
    for (const auto& name : graph.inputs) {
        if (name.empty() || !inputs.insert(name).second) {
            fail("graph", name.empty() ? "input names must not be empty" : "duplicate input name '" + name + "'");
        }
    }
    NameSet outputs;
    outputs.reserve(graph.outputs.size());
    for (const auto& name : graph.outputs) {
        if (name.empty() || !outputs.insert(name).second) {
            fail("graph", name.empty() ? "output names must not be empty" : "duplicate output name '" + name + "'");
        }
    }

    NameSet available;
    available.reserve(graph.inputs.size() + graph.initializers.size());
    for (std::size_t index = 0; index < graph.initializers.size(); ++index) {
        const auto& initializer = graph.initializers[index];
        const auto& name = initializer.name;
        if (name.empty() || !graph.initializer_indices.emplace(name, index).second) {
            fail("graph", name.empty() ? "initializer names must not be empty" : "duplicate initializer name '" + name + "'");
        }
        if (graph.ir_version < 4 && !inputs.contains(name)) {
            fail(name, "IR versions below 4 require every initializer to appear in graph inputs");
        }
        if (initializer.shape.size() > 255) {
            fail(name, "initializer rank exceeds the limit of 255");
        }
        const auto count = checked_element_count(initializer.shape, name, true);
        if (std::visit([](const auto& values) { return values.size(); }, initializer.values) != count) {
            fail(name, "initializer element count does not match its dimensions");
        }
        if (count != 0 && !initializer.shape.empty()) {
            validate_data_shape(initializer.shape, name);
        }
        const std::int32_t element_type = std::holds_alternative<std::vector<float>>(initializer.values) ? 1 : 7;
        auto& info = graph.tensors[name];
        check_metadata(info, name, element_type, initializer.shape);
        info.element_type = element_type;
        info.shape = initializer.shape;
        available.insert(name);
    }

    for (const auto& name : graph.inputs) {
        if (find_initializer(graph, name)) {
            continue;
        }
        const auto found = graph.tensors.find(name);
        if (found == graph.tensors.end()) {
            fail(name, "graph input has no tensor metadata");
        }
        auto& info = found->second;
        if (info.element_type != 1) {
            fail(name, "runtime graph inputs must declare FLOAT element type");
        }
        if (info.declared_shape) {
            const auto& declared = *info.declared_shape;
            if (declared.empty() || declared.size() > 255) {
                fail(name, "runtime graph input rank must be 1..255");
            }
            info.shape.clear();
            info.shape.reserve(declared.size());
            for (std::size_t axis = 0; axis < declared.size(); ++axis) {
                if (!declared[axis]) {
                    fail(name, "dynamic graph input dimension " + std::to_string(axis) + " is unsupported");
                }
                const auto dimension = *declared[axis];
                if (dimension <= 0 || dimension > std::numeric_limits<std::int32_t>::max()) {
                    fail(name, "graph input dimension " + std::to_string(axis) + " must be positive int32");
                }
                info.shape.push_back(static_cast<std::int32_t>(dimension));
            }
        } else if (info.shape.empty()) {
            fail(name, "runtime graph input shape must be fully concrete");
        }
        validate_data_shape(info.shape, name);
        available.insert(name);
    }

    for (std::size_t index = 0; index < graph.nodes.size(); ++index) {
        auto& node = graph.nodes[index];
        node.index = index;
        node.opset = graph.opset;
        if (!node.domain.empty()) {
            node_error(node, "unsupported domain '" + node.domain + "'");
        }
        const auto* operation = find_operator(node.op_type);
        if (!operation) {
            node_error(node, "unsupported operator");
        }
        for (std::size_t operand = 0; operand < node.inputs.size(); ++operand) {
            const auto& name = node.inputs[operand];
            if (!name.empty() && !available.contains(name)) {
                node_error(node, "input[" + std::to_string(operand) + "] '" + name +
                                 "' is not topologically available");
            }
        }
        for (const auto& name : node.outputs) {
            if (!name.empty() && !available.insert(name).second) {
                node_error(node, "output '" + name + "' collides with an input, initializer or previous output");
            }
        }
        operation->infer(graph, node);
    }

    for (const auto& name : graph.outputs) {
        if (!available.contains(name)) {
            fail(name, "graph output has no input, initializer or node producer");
        }
        const auto& info = tensor_info(graph, name);
        if (info.element_type != 1) {
            fail(name, "graph outputs must be FLOAT tensors");
        }
        validate_data_shape(info.shape, name);
    }

    NameSet required(graph.outputs.begin(), graph.outputs.end());
    for (std::size_t index = graph.nodes.size(); index != 0;) {
        const auto& node = graph.nodes[--index];
        const bool live = std::any_of(node.outputs.begin(), node.outputs.end(), [&](const auto& name) {
            return !name.empty() && required.contains(name);
        });
        if (live) {
            graph.live_nodes.push_back(index);
            for (const auto& name : node.inputs) {
                if (!name.empty()) {
                    required.insert(name);
                }
            }
        }
    }
    std::reverse(graph.live_nodes.begin(), graph.live_nodes.end());
    std::erase_if(graph.inputs, [&](const auto& name) { return find_initializer(graph, name) != nullptr; });
}

}

std::size_t NameHash::operator()(std::string_view name) const noexcept {
    return std::hash<std::string_view>{}(name);
}

std::span<const Operator> operator_registry() noexcept {
    return operators;
}

const Operator* find_operator(std::string_view op_type) noexcept {
    const auto found = std::find_if(operators.begin(), operators.end(), [&](const auto& operation) {
        return operation.op_type == op_type;
    });
    return found == operators.end() ? nullptr : &*found;
}

const Initializer* find_initializer(const Graph& graph, std::string_view name) {
    const auto found = graph.initializer_indices.find(name);
    return found == graph.initializer_indices.end() ? nullptr : &graph.initializers[found->second];
}

const TensorInfo& tensor_info(const Graph& graph, std::string_view name) {
    const auto found = graph.tensors.find(name);
    if (found == graph.tensors.end()) {
        fail(name, "tensor information is unavailable");
    }
    return found->second;
}

std::size_t checked_element_count(std::span<const std::int32_t> shape,
                                  std::string_view context, bool allow_empty) {
    bool empty = false;
    for (const auto dimension : shape) {
        if (dimension < 0 || (!allow_empty && dimension == 0)) {
            fail(context, allow_empty ? "tensor dimensions must be nonnegative" : "tensor dimensions must be positive");
        }
        empty = empty || dimension == 0;
    }
    if (empty) {
        return 0;
    }
    std::int64_t count = 1;
    for (const auto dimension : shape) {
        if (count > std::numeric_limits<std::int64_t>::max() / dimension) {
            fail(context, "tensor element count overflows int64 arithmetic");
        }
        count *= dimension;
    }
    if (static_cast<std::uint64_t>(count) > std::numeric_limits<std::size_t>::max()) {
        fail(context, "tensor element count exceeds addressable storage");
    }
    return static_cast<std::size_t>(count);
}

void validate_data_shape(std::span<const std::int32_t> shape, std::string_view context) {
    if (shape.empty() || shape.size() > 255) {
        fail(context, "data tensor rank must be 1..255");
    }
    if (checked_element_count(shape, context) > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        fail(context, "data tensor element count or contiguous strides exceed int32 indexing");
    }
}

void set_output_info(Graph& graph, const Node& node, std::size_t output_index, Shape shape,
                     std::int32_t element_type) {
    if (output_index >= node.outputs.size() || node.outputs[output_index].empty()) {
        node_error(node, "cannot infer an omitted output[" + std::to_string(output_index) + "]");
    }
    const auto& name = node.outputs[output_index];
    try {
        if (shape.size() > 255) {
            fail(name, "tensor rank exceeds the limit of 255");
        }
        if (checked_element_count(shape, name, true) >
            static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
            fail(name, "tensor element count exceeds int32 indexing");
        }
        auto& info = graph.tensors[name];
        check_metadata(info, name, element_type, shape);
        info.element_type = element_type;
        info.shape = std::move(shape);
    } catch (const std::runtime_error& error) {
        node_error(node, error.what());
    }
}

void set_output_shape(Graph& graph, const Node& node, std::size_t output_index, Shape shape) {
    set_output_info(graph, node, output_index, std::move(shape), 1);
}

void register_constant(Graph& graph, const Node& node, Initializer initializer) {
    const auto& name = initializer.name;
    if (name.empty()) {
        node_error(node, "cannot register constant with empty name");
    }
    const std::int32_t element_type = std::holds_alternative<std::vector<float>>(initializer.values) ? 1 : 7;
    auto shape = initializer.shape;
    set_output_info(graph, node, 0, std::move(shape), element_type);
    const auto index = graph.initializers.size();
    graph.initializer_indices.emplace(name, index);
    graph.initializers.push_back(std::move(initializer));
}

[[noreturn]] void node_error(const Node& node, std::string_view message) {
    throw std::runtime_error("node " + std::to_string(node.index) + " ('" + node.name + "', " + node.op_type +
                             ", opset " + std::to_string(node.opset) + "): " + std::string(message));
}

void validate_graph(Graph& graph) {
    try {
        validate(graph);
    } catch (const std::runtime_error& error) {
        if (graph.source.empty()) {
            throw;
        }
        throw std::runtime_error(graph.source.string() + ": " + error.what());
    }
}

}
