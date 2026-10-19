#pragma once

#include "halide_onnx/compiler/ir.h"

#include <initializer_list>

namespace halide_onnx::compiler::inference {

void attributes(const Node& node, std::initializer_list<std::string_view> allowed);
void arity(const Node& node, std::size_t min_inputs, std::size_t max_inputs,
           std::size_t max_outputs = 1);
const TensorInfo& data(const Graph& graph, const Node& node, std::size_t index);
const Initializer& constant(const Graph& graph, const Node& node,
                            std::size_t index, std::int32_t element_type);
const std::vector<std::int64_t>& required_integers(const Node& node, std::string_view name);
std::int64_t integer(Node& node, std::string_view name, std::int64_t fallback);
float floating(Node& node, std::string_view name, float fallback);
const std::string& string(Node& node, std::string_view name, std::string_view fallback);
const std::vector<std::int64_t>& integers(
    Node& node, std::string_view name, std::initializer_list<std::int64_t> fallback);
void positive_indices(const Node& node, std::string_view name,
                      std::span<const std::int64_t> values, std::size_t count);
std::int64_t multiply(const Node& node, std::int64_t left, std::int64_t right,
                      std::string_view context);
std::int64_t add(const Node& node, std::int64_t left, std::int64_t right,
                 std::string_view context);
std::int32_t extent(const Node& node, std::int64_t value, std::string_view context);

}
