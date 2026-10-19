#include "inference.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace halide_onnx::compiler::inference {
namespace {

const std::string& input_name(const Node& node, std::size_t index) {
    if (index >= node.inputs.size() || node.inputs[index].empty()) {
        node_error(node, "input[" + std::to_string(index) + "] is required");
    }
    return node.inputs[index];
}

template<class T>
const T& attribute(const Node& node, std::string_view name) {
    const auto found = node.attributes.find(name);
    if (found == node.attributes.end()) {
        node_error(node, "missing required attribute '" + std::string(name) + "'");
    }
    const auto* value = std::get_if<T>(&found->second);
    if (!value) {
        node_error(node, "attribute '" + std::string(name) + "' has the wrong type");
    }
    return *value;
}

}

void attributes(const Node& node, std::initializer_list<std::string_view> allowed) {
    for (const auto& [name, value] : node.attributes) {
        if (std::find(allowed.begin(), allowed.end(), name) == allowed.end()) {
            node_error(node, "unsupported attribute '" + name + "'");
        }
    }
}

void arity(const Node& node, std::size_t min_inputs, std::size_t max_inputs,
           std::size_t max_outputs) {
    if (node.inputs.size() < min_inputs || node.inputs.size() > max_inputs) {
        node_error(node, "expected " + std::to_string(min_inputs) +
                         (min_inputs == max_inputs ? "" : ".." + std::to_string(max_inputs)) +
                         " inputs, got " + std::to_string(node.inputs.size()));
    }
    if (node.outputs.empty() || node.outputs.size() > max_outputs) {
        node_error(node, "expected 1" +
                         (max_outputs == 1 ? std::string{} : ".." + std::to_string(max_outputs)) +
                         " outputs, got " + std::to_string(node.outputs.size()));
    }
    if (node.outputs[0].empty()) {
        node_error(node, "output[0] must not be empty");
    }
}

const TensorInfo& data(const Graph& graph, const Node& node, std::size_t index) {
    const auto& name = input_name(node, index);
    const auto found = graph.tensors.find(name);
    if (found == graph.tensors.end()) {
        node_error(node, "input[" + std::to_string(index) + "] '" + name + "' has no tensor information");
    }
    const auto& info = found->second;
    if (info.element_type != 1) {
        node_error(node, "input[" + std::to_string(index) + "] '" + name + "' must be FLOAT");
    }
    if (info.shape.empty()) {
        const auto* initializer = find_initializer(graph, name);
        if (!initializer || !std::holds_alternative<std::vector<float>>(initializer->values) ||
            std::get<std::vector<float>>(initializer->values).size() != 1) {
            node_error(node, "input '" + name + "' is not a scalar FLOAT initializer");
        }
    } else {
        try {
            validate_data_shape(info.shape, name);
        } catch (const std::runtime_error& error) {
            node_error(node, error.what());
        }
    }
    return info;
}

const Initializer& constant(const Graph& graph, const Node& node,
                            std::size_t index, std::int32_t element_type) {
    const auto& name = input_name(node, index);
    const auto* initializer = find_initializer(graph, name);
    if (!initializer) {
        node_error(node, "input[" + std::to_string(index) + "] '" + name + "' must be a constant initializer");
    }
    const bool is_float = std::holds_alternative<std::vector<float>>(initializer->values);
    if ((element_type == 1) != is_float) {
        node_error(node, "input[" + std::to_string(index) + "] '" + name + "' must be a " +
                         (element_type == 1 ? "FLOAT" : "INT64") + " initializer");
    }
    return *initializer;
}

const std::vector<std::int64_t>& required_integers(const Node& node, std::string_view name) {
    return attribute<std::vector<std::int64_t>>(node, name);
}

std::int64_t integer(Node& node, std::string_view name, std::int64_t fallback) {
    if (node.attributes.find(name) == node.attributes.end()) {
        node.attributes.emplace(std::string(name), fallback);
    }
    return attribute<std::int64_t>(node, name);
}

float floating(Node& node, std::string_view name, float fallback) {
    if (node.attributes.find(name) == node.attributes.end()) {
        node.attributes.emplace(std::string(name), fallback);
    }
    return attribute<float>(node, name);
}

const std::string& string(Node& node, std::string_view name, std::string_view fallback) {
    if (node.attributes.find(name) == node.attributes.end()) {
        node.attributes.emplace(std::string(name), std::string(fallback));
    }
    return attribute<std::string>(node, name);
}

const std::vector<std::int64_t>& integers(
        Node& node, std::string_view name, std::initializer_list<std::int64_t> fallback) {
    if (node.attributes.find(name) == node.attributes.end()) {
        node.attributes.emplace(std::string(name), std::vector<std::int64_t>(fallback));
    }
    return attribute<std::vector<std::int64_t>>(node, name);
}

void positive_indices(const Node& node, std::string_view name,
                      std::span<const std::int64_t> values, std::size_t count) {
    if (values.size() != count) {
        node_error(node, "attribute '" + std::string(name) + "' must have " +
                         std::to_string(count) + " values");
    }
    for (const auto value : values) {
        if (value <= 0 || value > std::numeric_limits<std::int32_t>::max()) {
            node_error(node, "attribute '" + std::string(name) + "' must contain positive int32 values");
        }
    }
}

std::int64_t multiply(const Node& node, std::int64_t left, std::int64_t right,
                      std::string_view context) {
    if (left < 0 || right < 0 || (right && left > std::numeric_limits<std::int64_t>::max() / right)) {
        node_error(node, std::string(context) + " overflows int64 arithmetic");
    }
    return left * right;
}

std::int64_t add(const Node& node, std::int64_t left, std::int64_t right,
                 std::string_view context) {
    if (left < 0 || right < 0 || left > std::numeric_limits<std::int64_t>::max() - right) {
        node_error(node, std::string(context) + " overflows int64 arithmetic");
    }
    return left + right;
}

std::int32_t extent(const Node& node, std::int64_t value, std::string_view context) {
    if (value <= 0 || value > std::numeric_limits<std::int32_t>::max()) {
        node_error(node, std::string(context) + " must be positive and representable as int32");
    }
    return static_cast<std::int32_t>(value);
}

}
