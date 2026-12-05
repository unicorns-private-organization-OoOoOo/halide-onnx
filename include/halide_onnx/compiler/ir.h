#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace halide_onnx::compiler {

struct NameHash {
    using is_transparent = void;
    std::size_t operator()(std::string_view name) const noexcept;
};

template<class T>
using NameMap = std::unordered_map<std::string, T, NameHash, std::equal_to<>>;
using Shape = std::vector<std::int32_t>;
using DeclaredShape = std::vector<std::optional<std::int64_t>>;
struct TensorInfo {
    std::int32_t element_type = 0;
    std::optional<DeclaredShape> declared_shape;
    Shape shape;
};

struct Initializer {
    std::string name;
    Shape shape;
    std::variant<std::vector<float>, std::vector<std::int64_t>> values;
};

using Attribute = std::variant<std::int64_t, float, std::string,
                               std::vector<std::int64_t>, std::vector<float>,
                               std::vector<std::string>, Initializer>;

struct Node {
    std::size_t index = 0;
    std::string name;
    std::string domain;
    std::string op_type;
    std::int64_t opset = 0;
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    NameMap<Attribute> attributes;
};

struct Graph {
    std::filesystem::path source;
    std::string name;
    std::int64_t ir_version = 0;
    std::int64_t opset = 0;
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    std::vector<Initializer> initializers;
    std::vector<Node> nodes;
    NameMap<TensorInfo> tensors;
    NameMap<std::size_t> initializer_indices;
    std::vector<std::size_t> live_nodes;
    std::optional<std::array<std::uint8_t, 32>> model_sha256;
};

Graph load_model(const std::filesystem::path& path);
void validate_graph(Graph& graph);
const Initializer* find_initializer(const Graph& graph, std::string_view name);
const TensorInfo& tensor_info(const Graph& graph, std::string_view name);
std::size_t checked_element_count(std::span<const std::int32_t> shape,
                                  std::string_view context, bool allow_empty = false);
void validate_data_shape(std::span<const std::int32_t> shape, std::string_view context);
void set_output_shape(Graph& graph, const Node& node, std::size_t output_index, Shape shape);
void set_output_info(Graph& graph, const Node& node, std::size_t output_index, Shape shape,
                     std::int32_t element_type);
void register_constant(Graph& graph, const Node& node, Initializer initializer);
[[noreturn]] void node_error(const Node& node, std::string_view message);

}
