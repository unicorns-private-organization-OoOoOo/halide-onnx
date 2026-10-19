#include "halide_onnx/compiler/ir.h"
#include "halide_onnx/detail/windows_job.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace {

using halide_onnx::compiler::Graph;
using halide_onnx::compiler::Initializer;
using halide_onnx::compiler::Shape;
using halide_onnx::compiler::load_model;
using halide_onnx::tests::TestSuite;
using halide_onnx::tests::require;
using Dims = std::vector<std::int64_t>;

template<class Function>
void run_case(TestSuite& suite, std::string_view name, Function&& function) {
    try {
        std::invoke(std::forward<Function>(function));
        suite.pass();
    } catch (const std::exception& error) {
        suite.fail(name, error.what());
    } catch (...) {
        suite.fail(name, "non-standard exception");
    }
}

std::string expect_model_error(const std::filesystem::path& path, std::string_view expected = {},
                               std::source_location location = std::source_location::current()) {
    try {
        (void)load_model(path);
    } catch (const std::exception& error) {
        return halide_onnx::tests::expect_error(error, expected, location);
    }
    require(false, "expected model loading to fail: " + path.string(), location);
    return {};
}

struct Wire {
    std::vector<std::byte> bytes;

    Wire() = default;
    Wire(std::initializer_list<unsigned> values) {
        for (const auto value : values) {
            bytes.push_back(static_cast<std::byte>(value));
        }
    }

    Wire& append(const Wire& value) {
        bytes.insert(bytes.end(), value.bytes.begin(), value.bytes.end());
        return *this;
    }

    Wire& varint(std::uint64_t value) {
        while (value >= 128) {
            bytes.push_back(static_cast<std::byte>((value & 127) | 128));
            value >>= 7;
        }
        bytes.push_back(static_cast<std::byte>(value));
        return *this;
    }

    Wire& tag(unsigned field, unsigned kind) {
        return varint((static_cast<std::uint64_t>(field) << 3) | kind);
    }

    Wire& integer(unsigned field, std::int64_t value) {
        return tag(field, 0).varint(static_cast<std::uint64_t>(value));
    }

    Wire& little(std::uint64_t value, unsigned count) {
        for (unsigned i = 0; i < count; ++i) {
            bytes.push_back(static_cast<std::byte>((value >> (8 * i)) & 255));
        }
        return *this;
    }

    Wire& fixed32(unsigned field, std::uint32_t bits) {
        return tag(field, 5).little(bits, 4);
    }

    Wire& fixed64(unsigned field, std::uint64_t bits) {
        return tag(field, 1).little(bits, 8);
    }

    Wire& real(unsigned field, float value) {
        return fixed32(field, std::bit_cast<std::uint32_t>(value));
    }

    Wire& message(unsigned field, const Wire& value) {
        tag(field, 2).varint(value.bytes.size());
        return append(value);
    }

    Wire& text(unsigned field, std::string_view value) {
        tag(field, 2).varint(value.size());
        for (const unsigned char byte : value) {
            bytes.push_back(static_cast<std::byte>(byte));
        }
        return *this;
    }

    Wire& packed_ints(unsigned field, std::span<const std::int64_t> values) {
        Wire packed;
        for (const auto value : values) {
            packed.varint(static_cast<std::uint64_t>(value));
        }
        return message(field, packed);
    }

    Wire& packed_ints(unsigned field, std::initializer_list<std::int64_t> values) {
        return packed_ints(field, std::span(values.begin(), values.size()));
    }

    Wire& packed_floats(unsigned field, std::span<const float> values) {
        Wire packed;
        for (const auto value : values) {
            packed.little(std::bit_cast<std::uint32_t>(value), 4);
        }
        return message(field, packed);
    }

    Wire& packed_floats(unsigned field, std::initializer_list<float> values) {
        return packed_floats(field, std::span(values.begin(), values.size()));
    }
};

Wire shape_proto(const Dims& dimensions) {
    Wire shape;
    for (const auto dimension : dimensions) {
        shape.message(1, Wire{}.integer(1, dimension));
    }
    return shape;
}

Wire tensor_type(const Wire& shape, std::int64_t element_type = 1) {
    return Wire{}.message(1, Wire{}.integer(1, element_type).message(2, shape));
}

Wire value(std::string_view name, const Dims& dimensions, std::int64_t element_type = 1) {
    return Wire{}.text(1, name).message(2, tensor_type(shape_proto(dimensions), element_type));
}

Wire named_value(std::string_view name) {
    return Wire{}.text(1, name);
}

Wire tensor_header(std::string_view name, const Dims& dimensions, std::int64_t type) {
    return Wire{}.packed_ints(1, dimensions).integer(2, type).text(8, name);
}

Wire float_tensor(std::string_view name, const Dims& dimensions,
                  const std::vector<float>& values, bool raw = false) {
    auto tensor = tensor_header(name, dimensions, 1);
    if (raw) {
        Wire data;
        for (const auto element : values) {
            data.little(std::bit_cast<std::uint32_t>(element), 4);
        }
        tensor.message(9, data);
    } else {
        tensor.packed_floats(4, values);
    }
    return tensor;
}

Wire filled_tensor(std::string_view name, const Dims& dimensions, float fill = 0.25f) {
    std::size_t count = 1;
    for (const auto extent : dimensions) {
        require(extent >= 0 && extent <= 1024, "invalid tiny test initializer extent");
        count *= static_cast<std::size_t>(extent);
    }
    require(count <= 4096, "tiny test initializer is not tiny");
    return float_tensor(name, dimensions, std::vector<float>(count, fill));
}

Wire int_tensor(std::string_view name, const Dims& dimensions,
                const std::vector<std::int64_t>& values, bool raw = false) {
    auto tensor = tensor_header(name, dimensions, 7);
    if (raw) {
        Wire data;
        for (const auto element : values) {
            data.little(static_cast<std::uint64_t>(element), 8);
        }
        tensor.message(9, data);
    } else {
        tensor.packed_ints(7, values);
    }
    return tensor;
}

Wire attr_int(std::string_view name, std::int64_t value) {
    return Wire{}.text(1, name).integer(20, 2).integer(3, value);
}

Wire attr_float(std::string_view name, float value) {
    return Wire{}.text(1, name).integer(20, 1).real(2, value);
}

Wire attr_string(std::string_view name, std::string_view value) {
    return Wire{}.text(1, name).integer(20, 3).text(4, value);
}

Wire attr_ints(std::string_view name, const Dims& values) {
    return Wire{}.text(1, name).integer(20, 7).packed_ints(8, values);
}

Wire node(std::string_view op, std::initializer_list<std::string_view> inputs,
          std::initializer_list<std::string_view> outputs,
          const std::vector<Wire>& attributes = {}, std::string_view name = {},
          std::string_view domain = {}) {
    Wire result;
    for (const auto input : inputs) {
        result.text(1, input);
    }
    for (const auto output : outputs) {
        result.text(2, output);
    }
    result.text(3, name).text(4, op);
    for (const auto& attribute : attributes) {
        result.message(5, attribute);
    }
    return result.text(7, domain);
}

Wire opset(std::int64_t version = 11, std::string_view domain = {}) {
    return Wire{}.text(1, domain).integer(2, version);
}

Wire model(const Wire& graph, std::int64_t ir = 8, std::int64_t version = 11) {
    return Wire{}.integer(1, ir).message(7, graph).message(8, opset(version));
}

struct Fixture {
    std::vector<Wire> inputs;
    std::vector<Wire> outputs;
    std::vector<Wire> initializers;
    std::vector<Wire> nodes;
    std::vector<Wire> annotations;
    Wire graph_extra;
    Wire model_extra;
    std::int64_t ir = 8;
    std::int64_t version = 11;

    Wire graph() const {
        Wire result;
        for (const auto& entry : nodes) {
            result.message(1, entry);
        }
        result.text(2, "independent_wire_fixture");
        for (const auto& entry : initializers) {
            result.message(5, entry);
        }
        for (const auto& entry : inputs) {
            result.message(11, entry);
        }
        for (const auto& entry : outputs) {
            result.message(12, entry);
        }
        for (const auto& entry : annotations) {
            result.message(13, entry);
        }
        return result.append(graph_extra);
    }

    Wire encode() const { return model(graph(), ir, version).append(model_extra); }
};

Fixture activation(std::string_view op = "Relu", const Dims& dimensions = {2, 3}) {
    Fixture fixture;
    fixture.inputs = {value("x", dimensions)};
    fixture.outputs = {value("y", dimensions)};
    fixture.nodes = {node(op, {"x"}, {"y"})};
    return fixture;
}

Fixture convolution(const std::vector<Wire>& attributes = {}) {
    Fixture fixture;
    fixture.inputs = {value("x", {1, 2, 7, 9})};
    fixture.initializers = {filled_tensor("w", {4, 2, 3, 3})};
    fixture.nodes = {node("Conv", {"x", "w", ""}, {"y"}, attributes)};
    fixture.outputs = {value("y", {1, 4, 5, 7})};
    return fixture;
}

Fixture pooling(const std::vector<Wire>& extra = {}) {
    Fixture fixture;
    fixture.inputs = {value("x", {1, 2, 5, 7})};
    auto attributes = std::vector<Wire>{attr_ints("kernel_shape", {2, 2}),
                                        attr_ints("strides", {2, 2})};
    attributes.insert(attributes.end(), extra.begin(), extra.end());
    fixture.nodes = {node("MaxPool", {"x"}, {"y", ""}, attributes)};
    fixture.outputs = {value("y", {1, 2, 2, 3})};
    return fixture;
}

Fixture reshape(const std::vector<std::int64_t>& target = {0, -1},
                const std::vector<Wire>& attributes = {}) {
    Fixture fixture;
    fixture.inputs = {value("x", {2, 3, 4})};
    fixture.initializers = {int_tensor("shape", {static_cast<std::int64_t>(target.size())}, target)};
    fixture.nodes = {node("Reshape", {"x", "shape"}, {"y"}, attributes)};
    fixture.outputs = {named_value("y")};
    return fixture;
}

Fixture resize(const std::vector<float>& scales = {1, 1, 2, 3},
               const std::vector<Wire>& extra = {}) {
    Fixture fixture;
    fixture.inputs = {value("x", {1, 2, 3, 4})};
    fixture.initializers = {float_tensor("roi", {0}, {}),
                            float_tensor("scales", {static_cast<std::int64_t>(scales.size())}, scales)};
    auto attributes = std::vector<Wire>{attr_string("mode", "nearest"),
                                        attr_string("coordinate_transformation_mode", "asymmetric"),
                                        attr_string("nearest_mode", "floor")};
    attributes.insert(attributes.end(), extra.begin(), extra.end());
    fixture.nodes = {node("Resize", {"x", "roi", "scales", ""}, {"y"}, attributes)};
    fixture.outputs = {named_value("y")};
    return fixture;
}

Fixture transpose(const Dims& permutation = {2, 0, 1}) {
    Fixture fixture;
    fixture.inputs = {value("x", {2, 3, 4})};
    fixture.nodes = {node("Transpose", {"x"}, {"y"}, {attr_ints("perm", permutation)})};
    fixture.outputs = {named_value("y")};
    return fixture;
}

Fixture addition(bool scalar = false) {
    Fixture fixture;
    fixture.inputs = {value("x", {2, 3})};
    fixture.initializers = {scalar ? float_tensor("c", {}, {2.0f})
                                  : float_tensor("c", {3}, {1.0f, 2.0f, 3.0f})};
    fixture.nodes = {node("Add", {"x", "c"}, {"y"})};
    fixture.outputs = {value("y", {2, 3})};
    return fixture;
}

const Initializer& initializer(const Graph& graph, std::string_view name) {
    const auto entry = graph.initializer_indices.find(name);
    require(entry != graph.initializer_indices.end(), "missing initializer: " + std::string(name));
    require(entry->second < graph.initializers.size(), "initializer index is out of range");
    const auto& result = graph.initializers[entry->second];
    require(result.name == name, "initializer index refers to the wrong tensor");
    return result;
}

void expect_shape(const Graph& graph, std::string_view name, const Shape& expected,
                  std::int32_t element_type = 1) {
    const auto entry = graph.tensors.find(name);
    require(entry != graph.tensors.end(), "missing tensor: " + std::string(name));
    require(entry->second.shape == expected, "incorrect inferred shape for " + std::string(name));
    require(entry->second.element_type == element_type,
            "incorrect element type for " + std::string(name));
}

void expect_floats(const Initializer& tensor, const std::vector<float>& expected) {
    const auto* actual = std::get_if<std::vector<float>>(&tensor.values);
    require(actual != nullptr, "initializer does not own FLOAT values: " + tensor.name);
    require(actual->size() == expected.size(), "wrong FLOAT count: " + tensor.name);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        require(std::bit_cast<std::uint32_t>((*actual)[i]) ==
                    std::bit_cast<std::uint32_t>(expected[i]),
                "wrong FLOAT bits in " + tensor.name + " at element " + std::to_string(i));
    }
}

void expect_ints(const Initializer& tensor, const std::vector<std::int64_t>& expected) {
    const auto* actual = std::get_if<std::vector<std::int64_t>>(&tensor.values);
    require(actual != nullptr, "initializer does not own INT64 values: " + tensor.name);
    require(*actual == expected, "wrong INT64 values: " + tensor.name);
}

class FixtureTests {
public:
    explicit FixtureTests(TestSuite& suite) : suite_(suite), temporary_("halide_onnx_ir") {}

    Graph load(const Wire& bytes) {
        const auto path = next_path();
        halide_onnx::tests::write_binary(path, bytes.bytes);
        auto graph = load_model(path);
        require(graph.source == path, "loader did not retain the source path");
        return graph;
    }

    template<class Check>
    void accept(std::string_view name, const Fixture& fixture, Check&& check) {
        accept_wire(name, fixture.encode(), std::forward<Check>(check));
    }

    void accept(std::string_view name, const Fixture& fixture) {
        accept(name, fixture, [](const Graph&) {});
    }

    template<class Check>
    void accept_wire(std::string_view name, const Wire& bytes, Check&& check) {
        run_case(suite_, name, [&] { std::invoke(std::forward<Check>(check), load(bytes)); });
    }

    void reject(std::string_view name, const Fixture& fixture,
                std::string_view expected = {}) {
        reject_wire(name, fixture.encode(), false, expected);
    }

    void reject_wire(std::string_view name, const Wire& bytes, bool wire_error = true,
                     std::string_view expected = {}) {
        run_case(suite_, name, [&] {
            const auto path = next_path();
            halide_onnx::tests::write_binary(path, bytes.bytes);
            const auto diagnostic = expect_model_error(path, expected);
            if (wire_error) {
                require(diagnostic.find(path.string()) != std::string::npos,
                        "wire error omitted source path: " + diagnostic);
                require(diagnostic.find("offset") != std::string::npos ||
                            diagnostic.find("byte") != std::string::npos,
                        "wire error omitted byte-offset context: " + diagnostic);
            }
        });
    }

    const halide_onnx::tests::TempDirectory& temporary() const noexcept { return temporary_; }

private:
    std::filesystem::path next_path() {
        return temporary_.file("model_" + std::to_string(next_++) + ".onnx");
    }

    TestSuite& suite_;
    halide_onnx::tests::TempDirectory temporary_;
    std::size_t next_ = 0;
};

void test_yunet(TestSuite& suite, const std::filesystem::path& path) {
    run_case(suite, "real YuNet public signature and inferred shapes", [&] {
        const auto graph = load_model(path);
        require(graph.ir_version == 6, "YuNet IR version is not 6");
        require(graph.opset == 11, "YuNet opset is not 11");
        require(graph.nodes.size() == 106, "YuNet must contain 106 nodes");
        require(graph.initializers.size() == 112, "YuNet must contain 112 initializers");
        require(graph.initializer_indices.size() == 112, "initializer lookup is incomplete");
        require(graph.inputs == std::vector<std::string>{"input"}, "incorrect YuNet runtime inputs");
        expect_shape(graph, "input", {1, 3, 640, 640});
        const std::vector<std::string> outputs{
            "cls_8", "cls_16", "cls_32", "obj_8", "obj_16", "obj_32",
            "bbox_8", "bbox_16", "bbox_32", "kps_8", "kps_16", "kps_32"};
        require(graph.outputs == outputs, "YuNet output names/order differ from the model contract");
        const std::array<int, 3> strides{8, 16, 32};
        const std::array<int, 4> channels{1, 1, 4, 10};
        for (std::size_t head = 0; head < channels.size(); ++head) {
            for (std::size_t scale = 0; scale < strides.size(); ++scale) {
                const auto side = 640 / strides[scale];
                expect_shape(graph, outputs[head * 3 + scale], {1, side * side, channels[head]});
            }
        }
        std::map<std::string, std::size_t> counts;
        for (std::size_t i = 0; i < graph.nodes.size(); ++i) {
            const auto& current = graph.nodes[i];
            require(current.index == i, "YuNet original node index was not preserved");
            require(current.opset == 11 && current.domain.empty(), "incorrect YuNet node domain/opset");
            ++counts[current.op_type];
        }
        const std::map<std::string, std::size_t> expected{
            {"Conv", 53}, {"Relu", 15}, {"MaxPool", 4}, {"Resize", 2},
            {"Add", 2}, {"Transpose", 12}, {"Reshape", 12}, {"Sigmoid", 6}};
        require(counts == expected, "YuNet operator inventory differs from the reference model");
        require(graph.live_nodes.size() == 106, "YuNet dependency closure lost a node");
        for (std::size_t i = 0; i < graph.live_nodes.size(); ++i) {
            require(graph.live_nodes[i] == i, "YuNet live nodes are not in original ascending order");
        }
        for (const auto& tensor : graph.initializers) {
            require(&initializer(graph, tensor.name) == &tensor, "initializer identity changed");
        }
    });
}

void test_branching(TestSuite& suite, const std::filesystem::path& path) {
    run_case(suite, "independent branching model signature and live closure", [&] {
        const auto graph = load_model(path);
        require(graph.ir_version == 8 && graph.opset == 11, "incorrect branching IR/opset");
        require(graph.nodes.size() == 5 && graph.initializers.size() == 2,
                "incorrect branching model inventory");
        require(graph.inputs == std::vector<std::string>{"image/data", "side-input"},
                "branching input names/order were not preserved");
        require(graph.outputs == std::vector<std::string>{"downsample", "a/b", "a.b"},
                "branching output names/order were not preserved");
        expect_shape(graph, "image/data", {1, 3, 16, 16});
        expect_shape(graph, "side-input", {1, 8, 16, 16});
        expect_shape(graph, "downsample", {1, 8, 8, 8});
        expect_shape(graph, "a/b", {1, 8, 16, 16});
        expect_shape(graph, "a.b", {1, 8, 16, 16});
        require(graph.live_nodes == std::vector<std::size_t>{0, 1, 2, 3},
                "dead branching Conv was retained or an exposed producer was lost");
        require(initializer(graph, "W").shape == Shape{8, 3, 1, 1}, "incorrect W shape");
        require(initializer(graph, "unused_W").shape == Shape{4, 3, 1, 1},
                "unused initializer was removed before full validation");
    });
}

void test_valid_graphs(FixtureTests& tests) {
    tests.accept("rank-one Relu preserves shape", activation("Relu", {7}), [](const Graph& graph) {
        expect_shape(graph, "y", {7});
        require(graph.live_nodes == std::vector<std::size_t>{0}, "missing live activation");
    });
    tests.accept("rank-one Sigmoid preserves shape", activation("Sigmoid", {5}), [](const Graph& graph) {
        expect_shape(graph, "y", {5});
    });
    tests.accept("Add broadcasts a vector initializer", addition(), [](const Graph& graph) {
        expect_shape(graph, "y", {2, 3});
        expect_floats(initializer(graph, "c"), {1, 2, 3});
    });
    tests.accept("Add broadcasts a scalar FLOAT initializer", addition(true), [](const Graph& graph) {
        require(initializer(graph, "c").shape.empty(), "scalar initializer acquired an axis");
        expect_floats(initializer(graph, "c"), {2});
        expect_shape(graph, "y", {2, 3});
    });
    auto broadcast = addition();
    broadcast.inputs = {value("x", {2, 1, 4}), value("other", {3, 1})};
    broadcast.initializers.clear();
    broadcast.nodes = {node("Add", {"x", "other"}, {"y"})};
    broadcast.outputs = {named_value("y")};
    tests.accept("Add right-aligns ranks and expands singleton axes", broadcast, [](const Graph& graph) {
        expect_shape(graph, "y", {2, 3, 4});
    });
    tests.accept("Conv defaults and empty bias position", convolution(), [](const Graph& graph) {
        expect_shape(graph, "y", {1, 4, 5, 7});
        require(graph.nodes[0].inputs == std::vector<std::string>{"x", "w", ""},
                "empty optional Conv input was removed");
        require(std::get<std::int64_t>(graph.nodes[0].attributes.at("group")) == 1,
                "Conv group default was not materialized");
        require(std::get<std::vector<std::int64_t>>(graph.nodes[0].attributes.at("strides")) ==
                    Dims{1, 1}, "Conv stride default was not materialized");
    });
    auto grouped = convolution();
    grouped.inputs = {value("x", {2, 4, 9, 11})};
    grouped.initializers = {filled_tensor("w", {6, 2, 3, 2}), filled_tensor("bias", {6})};
    grouped.nodes = {node("Conv", {"x", "w", "bias"}, {"y"},
                          {attr_int("group", 2), attr_ints("strides", {2, 3}),
                           attr_ints("dilations", {2, 1}), attr_ints("pads", {1, 0, 2, 1}),
                           attr_ints("kernel_shape", {3, 2})})};
    grouped.outputs = {named_value("y")};
    tests.accept("Conv infers grouped dilated asymmetric non-square shape", grouped, [](const Graph& graph) {
        expect_shape(graph, "y", {2, 6, 4, 4});
    });
    auto depthwise = convolution();
    depthwise.inputs = {value("x", {1, 3, 5, 7})};
    depthwise.initializers = {filled_tensor("w", {6, 1, 3, 3})};
    depthwise.nodes = {node("Conv", {"x", "w"}, {"y"},
                            {attr_int("group", 3), attr_ints("pads", {1, 1, 1, 1})})};
    depthwise.outputs = {named_value("y")};
    tests.accept("Conv infers depthwise multiplier channels", depthwise, [](const Graph& graph) {
        expect_shape(graph, "y", {1, 6, 5, 7});
    });
    auto pixel = convolution();
    pixel.inputs = {value("x", {1, 1, 1, 1})};
    pixel.initializers = {float_tensor("w", {1, 1, 1, 1}, {0}), float_tensor("b", {1}, {3})};
    pixel.nodes = {node("Conv", {"x", "w", "b"}, {"y"})};
    pixel.outputs = {named_value("y")};
    tests.accept("single-pixel Conv with zero weight and nonzero bias parses", pixel, [](const Graph& graph) {
        expect_shape(graph, "y", {1, 1, 1, 1});
        expect_floats(initializer(graph, "b"), {3});
    });
    tests.accept("MaxPool floors odd dimensions and preserves empty indices", pooling(), [](const Graph& graph) {
        expect_shape(graph, "y", {1, 2, 2, 3});
        require(graph.nodes[0].outputs == std::vector<std::string>{"y", ""},
                "empty optional MaxPool output was removed");
    });
    tests.accept("Reshape copies zero and infers minus one", reshape(), [](const Graph& graph) {
        expect_shape(graph, "y", {2, 12});
        expect_ints(initializer(graph, "shape"), {0, -1});
    });
    tests.accept("Reshape exactly conserves a fully specified shape", reshape({4, 6}), [](const Graph& graph) {
        expect_shape(graph, "y", {4, 6});
    });
    auto allowzero = reshape({0, -1}, {attr_int("allowzero", 0)});
    allowzero.version = 14;
    tests.accept("opset14 Reshape allows explicit allowzero zero", allowzero, [](const Graph& graph) {
        expect_shape(graph, "y", {2, 12});
    });
    tests.accept("Resize accepts empty FLOAT ROI and integral scales", resize(), [](const Graph& graph) {
        expect_shape(graph, "y", {1, 2, 6, 12});
        require(initializer(graph, "roi").shape == Shape{0}, "empty ROI shape was changed");
        expect_floats(initializer(graph, "roi"), {});
        require(graph.nodes[0].inputs == std::vector<std::string>{"x", "roi", "scales", ""},
                "Resize optional input positions were changed");
    });
    auto no_roi = resize({1, 1, 1, 1});
    no_roi.initializers.erase(no_roi.initializers.begin());
    no_roi.nodes = {node("Resize", {"x", "", "scales"}, {"y"},
                         {attr_string("mode", "nearest"),
                          attr_string("coordinate_transformation_mode", "asymmetric"),
                          attr_string("nearest_mode", "floor")})};
    tests.accept("Resize accepts an omitted ROI without shifting scales", no_roi, [](const Graph& graph) {
        expect_shape(graph, "y", {1, 2, 3, 4});
        require(graph.nodes[0].inputs[1].empty(), "empty ROI position was removed");
    });
    tests.accept("Transpose follows an explicit bijection", transpose(), [](const Graph& graph) {
        expect_shape(graph, "y", {4, 2, 3});
    });

    Fixture direct;
    direct.inputs = {value("x", {2, 3})};
    direct.outputs = {value("x", {2, 3})};
    tests.accept("zero-node graph directly exposes a runtime input", direct, [](const Graph& graph) {
        require(graph.nodes.empty() && graph.live_nodes.empty(), "zero-node graph acquired nodes");
        require(graph.inputs == std::vector<std::string>{"x"}, "direct input was removed");
        expect_shape(graph, "x", {2, 3});
    });
    direct.inputs.clear();
    direct.initializers = {float_tensor("fixed", {2}, {1.5f, -2.0f})};
    direct.outputs = {value("fixed", {2})};
    tests.accept("zero-node graph directly exposes a FLOAT initializer", direct, [](const Graph& graph) {
        require(graph.inputs.empty() && graph.live_nodes.empty(), "constant graph acquired runtime inputs/nodes");
        expect_shape(graph, "fixed", {2});
    });
    auto fixed_input = addition();
    fixed_input.inputs.push_back(value("c", {3}));
    tests.accept("initializer graph inputs become fixed constants", fixed_input, [](const Graph& graph) {
        require(graph.inputs == std::vector<std::string>{"x"}, "initializer remained a runtime input");
        require(graph.initializer_indices.contains("c"), "initializer lookup was not built");
    });
    fixed_input.ir = 3;
    tests.accept("IR3 accepts initializers listed as graph inputs", fixed_input);
    auto unused_input = activation();
    unused_input.inputs.push_back(value("unused/input", {1}));
    tests.accept("unused public inputs remain in the contract", unused_input, [](const Graph& graph) {
        require(graph.inputs == std::vector<std::string>{"x", "unused/input"},
                "unused runtime input was pruned");
    });

    auto closure = activation();
    closure.nodes = {node("Relu", {"x"}, {"a.b"}, {}, "same"),
                     node("Sigmoid", {"a.b"}, {"a/b"}, {}, "same"),
                     node("Relu", {"x"}, {"unused"})};
    closure.outputs = {named_value("a/b"), named_value("a.b"), value("x", {2, 3})};
    tests.accept("closure uses tensor identity not duplicate or empty node names", closure, [](const Graph& graph) {
        require(graph.nodes.size() == 3, "validation rewrote the original graph");
        require(graph.nodes[0].name == "same" && graph.nodes[1].name == "same" &&
                    graph.nodes[2].name.empty(), "node names were rewritten");
        require(graph.live_nodes == std::vector<std::size_t>{0, 1}, "incorrect output dependency closure");
        require(graph.outputs == std::vector<std::string>{"a/b", "a.b", "x"}, "output order was changed");
        expect_shape(graph, "a.b", {2, 3});
        expect_shape(graph, "a/b", {2, 3});
        expect_shape(graph, "unused", {2, 3});
    });
    auto symbolic = activation();
    symbolic.nodes = {node("Relu", {"x"}, {"middle"}), node("Sigmoid", {"middle"}, {"y"})};
    const auto symbolic_shape = Wire{}.message(1, Wire{}.text(2, "batch"))
                                      .message(1, Wire{}.integer(1, 3));
    symbolic.outputs = {named_value("y").message(2, tensor_type(symbolic_shape))};
    symbolic.annotations = {named_value("middle").message(2, tensor_type(
        Wire{}.message(1, Wire{}).message(1, Wire{}.text(2, "channels"))))};
    tests.accept("symbolic intermediate and output dimensions resolve by inference", symbolic, [](const Graph& graph) {
        expect_shape(graph, "middle", {2, 3});
        expect_shape(graph, "y", {2, 3});
        const auto& declaration = graph.tensors.at("y").declared_shape;
        require(declaration.has_value() && declaration->size() == 2 &&
                    !(*declaration)[0].has_value() && (*declaration)[1] == 3,
                "declared symbolic shape was not retained separately");
    });
    auto unannotated = activation();
    unannotated.nodes = {node("Relu", {"x"}, {"middle"}), node("Relu", {"middle"}, {"y"})};
    unannotated.outputs = {named_value("y")};
    unannotated.annotations = {named_value("middle")};
    tests.accept("missing intermediate and output metadata resolves by inference", unannotated, [](const Graph& graph) {
        expect_shape(graph, "middle", {2, 3});
        expect_shape(graph, "y", {2, 3});
    });
    auto compatible = activation();
    compatible.annotations = {value("x", {2, 3}), value("y", {2, 3})};
    tests.accept("compatible repeated metadata declarations agree", compatible);
    auto wide = activation("Relu", Dims(17, 1));
    tests.accept("rank17 remains legal in the CPU-neutral IR", wide, [](const Graph& graph) {
        expect_shape(graph, "y", Shape(17, 1));
    });
    wide = activation("Relu", Dims(255, 1));
    tests.accept("rank255 is accepted without imposing the CUDA transfer limit", wide, [](const Graph& graph) {
        expect_shape(graph, "y", Shape(255, 1));
    });
    Fixture largest;
    largest.inputs = {value("x", {std::numeric_limits<std::int32_t>::max()})};
    largest.outputs = {named_value("x")};
    tests.accept("int32 maximum element count is represented without allocation", largest, [](const Graph& graph) {
        expect_shape(graph, "x", {std::numeric_limits<std::int32_t>::max()});
    });
    for (const auto ir : {3, 14}) {
        auto version = activation();
        version.ir = ir;
        tests.accept("accepted IR boundary " + std::to_string(ir), version);
    }
    for (const auto version : {11, 28}) {
        auto boundary = activation();
        boundary.version = version;
        tests.accept("accepted opset boundary " + std::to_string(version), boundary,
                     [version](const Graph& graph) { require(graph.nodes[0].opset == version, "node opset was lost"); });
    }
}

Wire unknown_fields() {
    return Wire{}.integer(19001, -1).fixed32(19002, 0x10203040)
        .fixed64(19003, UINT64_C(0x0102030405060708))
        .message(19004, Wire{0, 255, 128})
        .tag(19005, 3).integer(1, 17).tag(19006, 3).text(2, "nested")
        .tag(19006, 4).tag(19005, 4);
}

Wire nested_groups(unsigned depth) {
    Wire result;
    for (unsigned i = 0; i < depth; ++i) {
        result.tag(100 + i, 3);
    }
    result.fixed32(1, 0x87654321);
    for (unsigned i = depth; i > 0; --i) {
        result.tag(99 + i, 4);
    }
    return result;
}

void test_wire_acceptance(FixtureTests& tests) {
    auto chunked = activation();
    auto mixed = Wire{}.packed_ints(1, {1}).integer(1, 2).packed_ints(1, {})
        .packed_ints(1, {1, 2}).packed_floats(4, {-0.0f, 1.25f})
        .real(4, -2.5f).packed_floats(4, {}).packed_floats(4, {4.0f})
        .text(8, "mixed").integer(2, 1);
    chunked.initializers = {mixed};
    tests.accept("packed unpacked and chunked Tensor dims and FLOAT data append in wire order", chunked,
                 [](const Graph& graph) {
                     const auto& tensor = initializer(graph, "mixed");
                     require(tensor.shape == Shape{1, 2, 1, 2}, "mixed dims did not append in wire order");
                     expect_floats(tensor, {-0.0f, 1.25f, -2.5f, 4.0f});
                 });
    auto unpacked = activation();
    unpacked.initializers = {Wire{}.integer(1, 3).real(4, 1.0f).real(4, -2.0f).real(4, 0.5f)
                                .integer(2, 1).text(8, "unpacked")};
    tests.accept("entirely unpacked FLOAT tensor fields are accepted", unpacked, [](const Graph& graph) {
        expect_floats(initializer(graph, "unpacked"), {1, -2, 0.5f});
    });
    auto raw = activation();
    const auto unusual = std::bit_cast<float>(std::uint32_t{0x3f800001});
    raw.initializers = {float_tensor("raw", {4}, {-0.0f, unusual, -13.5f, 0.0f}, true)};
    tests.accept("raw FLOAT data decodes exact little-endian IEEE bits", raw, [unusual](const Graph& graph) {
        expect_floats(initializer(graph, "raw"), {-0.0f, unusual, -13.5f, 0.0f});
    });
    auto signed_values = reshape();
    signed_values.initializers = {tensor_header("shape", {2}, 7).integer(7, 0).packed_ints(7, {})
                                     .packed_ints(7, {-1})};
    tests.accept("negative int64 minus one is two-complement varint not ZigZag", signed_values, [](const Graph& graph) {
        expect_ints(initializer(graph, "shape"), {0, -1});
        expect_shape(graph, "y", {2, 12});
    });
    auto extremes = activation();
    extremes.initializers = {tensor_header("signed", {5}, 7).integer(7, 0)
        .packed_ints(7, {-1, std::numeric_limits<std::int64_t>::min()})
        .integer(7, std::numeric_limits<std::int64_t>::max()).packed_ints(7, {7})};
    tests.accept("INT64 chunks preserve sign and all 64 value bits", extremes, [](const Graph& graph) {
        expect_ints(initializer(graph, "signed"), {0, -1, std::numeric_limits<std::int64_t>::min(),
                                                 std::numeric_limits<std::int64_t>::max(), 7});
    });
    extremes.initializers = {int_tensor("signed", {4},
        {0, -1, std::numeric_limits<std::int64_t>::min(), std::numeric_limits<std::int64_t>::max()}, true)};
    tests.accept("raw INT64 payload uses little-endian two-complement bits", extremes, [](const Graph& graph) {
        expect_ints(initializer(graph, "signed"), {0, -1, std::numeric_limits<std::int64_t>::min(),
                                                 std::numeric_limits<std::int64_t>::max()});
    });
    auto perm = transpose();
    auto perm_attr = Wire{}.integer(8, 2).packed_ints(8, {0}).packed_ints(8, {})
        .integer(8, 1).integer(20, 7).text(1, "perm");
    perm.nodes = {node("Transpose", {"x"}, {"y"}, {perm_attr})};
    tests.accept("Attribute ints append packed and unpacked chunks in order", perm, [](const Graph& graph) {
        expect_shape(graph, "y", {4, 2, 3});
        require(std::get<std::vector<std::int64_t>>(graph.nodes[0].attributes.at("perm")) == Dims{2, 0, 1},
                "permutation chunks were reordered");
    });

    auto unknown = resize();
    unknown.model_extra = unknown_fields();
    unknown.graph_extra = unknown_fields();
    unknown.nodes[0].append(unknown_fields());
    for (auto& tensor : unknown.initializers) {
        tensor.append(unknown_fields());
    }
    Wire input_shape;
    for (const auto dimension : {1, 2, 3, 4}) {
        input_shape.message(1, Wire{}.integer(1, dimension).append(unknown_fields()));
    }
    const auto input_tensor = Wire{}.integer(1, 1).message(2, input_shape.append(unknown_fields()))
                                  .append(unknown_fields());
    unknown.inputs = {named_value("x").message(2, Wire{}.message(1, input_tensor).append(unknown_fields()))
                                         .append(unknown_fields())};
    tests.accept("unknown fields of every wire type and matched groups are skipped in nested messages", unknown,
                 [](const Graph& graph) { expect_shape(graph, "y", {1, 2, 6, 12}); });
    auto at_limit = activation().encode().append(nested_groups(64));
    tests.accept_wire("64 matched unknown groups are accepted at the nesting limit", at_limit,
                      [](const Graph& graph) { expect_shape(graph, "y", {2, 3}); });

    auto last_tensor = activation();
    auto tensor = Wire{}.integer(2, 7).integer(2, 1).text(8, "old").text(8, "last")
        .integer(1, 1).integer(14, 1).integer(14, 0)
        .message(9, Wire{}.little(0, 8)).message(9, Wire{}.little(0x3fa00000, 4));
    last_tensor.initializers = {tensor};
    tests.accept("singular Tensor type name raw_data and data_location are last-wins", last_tensor,
                 [](const Graph& graph) {
                     require(!graph.initializer_indices.contains("old"), "earlier Tensor name survived");
                     expect_floats(initializer(graph, "last"), {1.25f});
                 });
    auto last_attrs = convolution();
    const auto group = Wire{}.text(1, "old").text(1, "group").integer(20, 2)
                             .integer(3, 0).integer(3, 1);
    const auto padding = Wire{}.text(1, "auto_pad").integer(20, 3)
                               .text(4, "SAME_UPPER").text(4, "NOTSET");
    last_attrs.nodes = {node("Conv", {"x", "w"}, {"y"}, {group, padding})};
    tests.accept("singular Attribute integer and string values are last-wins", last_attrs,
                 [](const Graph& graph) { expect_shape(graph, "y", {1, 4, 5, 7}); });
    auto last_float = resize();
    auto cubic = Wire{}.integer(20, 2).integer(20, 1).real(2, 0.0f).real(2, -0.75f)
        .text(1, "obsolete").text(1, "cubic_coeff_a");
    last_float.nodes[0].message(5, cubic);
    tests.accept("singular Attribute float name and discriminator are last-wins", last_float,
                 [](const Graph& graph) {
                     require(std::get<float>(graph.nodes[0].attributes.at("cubic_coeff_a")) == -0.75f,
                             "last FLOAT attribute did not win");
                 });

    const auto first_dimension = Wire{}.integer(1, 99).text(2, "symbol").integer(1, 2);
    const auto tensor_part_a = Wire{}.integer(1, 7).integer(1, 1)
        .message(2, Wire{}.message(1, first_dimension));
    const auto tensor_part_b = Wire{}.message(2, shape_proto({3}));
    const auto input = Wire{}.text(1, "old_input").text(1, "x")
        .message(2, Wire{}.message(1, tensor_part_a))
        .message(2, Wire{}.message(1, tensor_part_b));
    const auto graph_a = Wire{}.text(2, "old_graph").message(11, input);
    const auto repeated_node = Wire{}.text(4, "UnsupportedEarlierValue").text(4, "Relu")
        .text(7, "custom.earlier").text(7, "").text(3, "old_node").text(3, "final_node")
        .text(1, "x").text(2, "y");
    const auto graph_b = Wire{}.message(1, repeated_node).message(12, value("y", {2, 3}))
        .text(2, "final_graph");
    const auto merged = Wire{}.message(7, graph_a).integer(1, 2)
        .message(8, Wire{}.integer(2, 10).integer(2, 11).text(1, ""))
        .message(7, graph_b).integer(1, 8);
    tests.accept_wire("singular graph type tensor and shape messages merge across arbitrary field order", merged,
                      [](const Graph& graph) {
                          require(graph.name == "final_graph", "Graph name did not use its last value");
                          require(graph.inputs == std::vector<std::string>{"x"}, "ValueInfo name did not use its last value");
                          require(graph.nodes[0].name == "final_node" && graph.nodes[0].op_type == "Relu",
                                  "Node singular values did not use their last occurrence");
                          require(graph.ir_version == 8 && graph.opset == 11, "Model/opset singular values did not win");
                          expect_shape(graph, "x", {2, 3});
                          expect_shape(graph, "y", {2, 3});
                      });
    auto same_type = activation();
    const auto repeated_type = Wire{}.message(1, Wire{}.integer(1, 1).message(2, shape_proto({2})))
        .message(1, Wire{}.message(2, shape_proto({3})));
    same_type.inputs = {named_value("x").message(2, repeated_type)};
    tests.accept("repeated tensor_type oneof member merges rather than replaces", same_type,
                 [](const Graph& graph) { expect_shape(graph, "x", {2, 3}); });
    auto reset_type = activation();
    const auto reset = Wire{}.message(1, Wire{}.integer(1, 7).message(2, shape_proto({99})))
        .message(4, Wire{}).message(1, Wire{}.integer(1, 1).message(2, shape_proto({2, 3})));
    reset_type.inputs = {named_value("x").message(2, reset)};
    tests.accept("TypeProto oneof transitions clear superseded tensor metadata", reset_type,
                 [](const Graph& graph) { expect_shape(graph, "x", {2, 3}); });
    auto dimension_reset = activation();
    const auto output_shape = Wire{}.message(1, Wire{}.integer(1, 99).text(2, "unknown"))
        .message(1, Wire{}.integer(1, 3));
    dimension_reset.outputs = {named_value("y").message(2, tensor_type(output_shape))};
    tests.accept("Dimension symbol clears earlier concrete value before inference", dimension_reset,
                 [](const Graph& graph) {
                     expect_shape(graph, "y", {2, 3});
                     require(!(*graph.tensors.at("y").declared_shape)[0].has_value(),
                             "superseded concrete dimension remained declared");
                 });
    auto noncanonical = activation().encode().tag(1, 0).append(Wire{0x88, 0x00});
    tests.accept_wire("valid noncanonical uint64 varint is not treated as ZigZag", noncanonical,
                      [](const Graph& graph) { require(graph.ir_version == 8, "incorrect overlong varint value"); });
}

void test_wire_rejection(FixtureTests& tests, TestSuite& suite) {
    const auto valid = activation().encode();
    tests.reject_wire("empty model file reports path and byte offset", Wire{});
    tests.reject_wire("field number zero is invalid", Wire(valid).append(Wire{0}));
    tests.reject_wire("wire type six is invalid", Wire(valid).tag(100, 6));
    tests.reject_wire("wire type seven is invalid", Wire(valid).tag(100, 7));
    tests.reject_wire("truncated field tag is rejected", Wire(valid).append(Wire{0x80}));
    tests.reject_wire("truncated unknown varint is rejected", Wire(valid).tag(100, 0).append(Wire{0x80}));
    tests.reject_wire("truncated unknown fixed32 is rejected", Wire(valid).tag(100, 5).append(Wire{1, 2, 3}));
    tests.reject_wire("truncated unknown fixed64 is rejected", Wire(valid).tag(100, 1).append(Wire{1, 2, 3, 4, 5, 6, 7}));
    tests.reject_wire("truncated unknown length prefix is rejected", Wire(valid).tag(100, 2).append(Wire{0x80}));
    tests.reject_wire("unknown length beyond remaining span is rejected", Wire(valid).tag(100, 2).varint(5).append(Wire{1}));
    tests.reject_wire("uint64 maximum length cannot wrap span bounds", Wire(valid).tag(100, 2)
        .varint(std::numeric_limits<std::uint64_t>::max()));
    tests.reject_wire("ten-byte varint with overflowing tenth byte is rejected", Wire(valid).tag(100, 0)
        .append(Wire{255, 255, 255, 255, 255, 255, 255, 255, 255, 2}));
    tests.reject_wire("eleven-byte varint is rejected", Wire(valid).tag(100, 0)
        .append(Wire{128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 0}));
    tests.reject_wire("overflowed known integer field is rejected", Wire(valid).tag(1, 0)
        .append(Wire{255, 255, 255, 255, 255, 255, 255, 255, 255, 2}));
    tests.reject_wire("overflowed length varint is rejected", Wire(valid).tag(100, 2)
        .append(Wire{255, 255, 255, 255, 255, 255, 255, 255, 255, 2}));
    tests.reject_wire("unmatched end group at top level is rejected", Wire(valid).tag(100, 4));
    tests.reject_wire("unterminated unknown group is rejected", Wire(valid).tag(100, 3).integer(1, 7));
    tests.reject_wire("mismatched unknown group closing field is rejected", Wire(valid).tag(100, 3).tag(101, 4));
    tests.reject_wire("mismatched nested group is not hidden by outer group", Wire(valid)
        .tag(100, 3).tag(101, 3).tag(100, 4).tag(101, 4));
    tests.reject_wire("unknown groups exceeding nesting64 are rejected", Wire(valid).append(nested_groups(65)));
    tests.reject_wire("truncated nested graph length is rejected", Wire{}.integer(1, 8)
        .message(8, opset()).tag(7, 2).varint(100).append(Wire{8, 1}));
    auto truncated = activation();
    truncated.nodes[0].tag(1, 2).varint(4).append(Wire{120});
    tests.reject_wire("truncated Node input string reports a nested offset", truncated.encode());
    auto wrong_kind = activation();
    wrong_kind.nodes[0].integer(1, 1);
    tests.reject_wire("wrong wire type for a known string is rejected", wrong_kind.encode());
    tests.reject_wire("wrong wire type for a known singular integer is rejected", Wire(valid).text(1, "8"));
    auto packed = activation();
    packed.initializers = {tensor_header("broken", {1}, 1).message(4, Wire{1, 2, 3})};
    tests.reject_wire("packed FLOAT byte count must be divisible by four", packed.encode());
    packed.initializers = {tensor_header("broken", {1}, 7).message(7, Wire{0x80})};
    tests.reject_wire("packed INT64 chunk cannot end inside a varint", packed.encode());
    packed.initializers = {tensor_header("broken", {1}, 1).message(1, Wire{0x80})
        .packed_floats(4, {1})};
    tests.reject_wire("packed Tensor dims cannot end inside a varint", packed.encode());
    auto broken_attr = transpose();
    broken_attr.nodes = {node("Transpose", {"x"}, {"y"},
        {Wire{}.text(1, "perm").integer(20, 7).message(8, Wire{0x80})})};
    tests.reject_wire("packed Attribute ints cannot end inside a varint", broken_attr.encode());
    broken_attr = resize();
    broken_attr.nodes[0].message(5, Wire{}.text(1, "extra").integer(20, 6).message(7, Wire{0, 0, 0}));
    tests.reject_wire("packed Attribute FLOATS rejects truncated fixed32", broken_attr.encode());
    auto dimension = activation();
    dimension.inputs = {named_value("x").message(2, tensor_type(Wire{}.message(1, Wire{}.tag(1, 0)
        .append(Wire{255, 255, 255, 255, 255, 255, 255, 255, 255, 2}))))};
    tests.reject_wire("dimension integer overflow is rejected before inference", dimension.encode());

    run_case(suite, "missing model file reports its path", [&] {
        const auto path = tests.temporary().file("missing.onnx");
        const auto error = expect_model_error(path);
        require(error.find(path.string()) != std::string::npos, "missing-file error omitted the path");
    });
    run_case(suite, "directory cannot be read as a model file", [&] {
        const auto path = tests.temporary().path();
        const auto error = expect_model_error(path);
        require(error.find(path.string()) != std::string::npos, "unreadable-model error omitted the path");
    });
}

void test_model_rejection(FixtureTests& tests) {
    const auto graph = activation().graph();
    tests.reject_wire("missing Model graph is rejected", Wire{}.integer(1, 8).message(8, opset()), false);
    tests.reject_wire("missing IR version is rejected", Wire{}.message(7, graph).message(8, opset()), false);
    tests.reject_wire("missing opset is not silently replaced by eleven", Wire{}.integer(1, 8).message(7, graph), false);
    tests.reject_wire("nondefault opset cannot replace a default-domain import", Wire{}.integer(1, 8)
        .message(7, graph).message(8, opset(11, "custom")), false);
    tests.reject_wire("conflicting default-domain opsets are rejected", model(graph).message(8, opset(12)), false);
    tests.reject_wire("duplicate identical default-domain opsets are rejected", model(graph).message(8, opset(11)), false);
    for (const auto version : {-1, 0, 2, 15}) {
        auto fixture = activation();
        fixture.ir = version;
        tests.reject("unsupported IR version " + std::to_string(version), fixture);
    }
    for (const auto version : {0, 10, 29}) {
        auto fixture = activation();
        fixture.version = version;
        tests.reject("unsupported default opset " + std::to_string(version), fixture);
    }
    auto old_ir = addition();
    old_ir.ir = 3;
    tests.reject("IR3 initializer must also be a graph input", old_ir);
    auto feature = activation();
    feature.graph_extra.message(15, Wire{});
    tests.reject("sparse_initializer is rejected even when empty", feature);
    feature = activation();
    feature.model_extra.message(25, Wire{});
    tests.reject("model-local function definitions are unsupported", feature);
    feature = activation();
    feature.nodes[0].text(8, "specialization");
    tests.reject("nonempty Node overload is unsupported", feature);
    feature = activation();
    feature.nodes[0].text(8, "");
    tests.accept("empty Node overload remains a default operator", feature);
    for (const auto op : {"Identity", "MatMul", "Constant", "If"}) {
        auto fixture = activation(op);
        tests.reject("unsupported operator " + std::string(op), fixture, op);
    }
    feature = activation();
    feature.nodes = {node("Relu", {"x"}, {"y"}, {}, "named_node", "custom.domain")};
    tests.reject("nondefault computational domain is rejected", feature, "custom.domain");
    for (const auto field : {4u, 5u, 7u, 8u, 9u}) {
        auto fixture = activation();
        fixture.inputs = {named_value("x").message(2, Wire{}.message(field, Wire{}))};
        tests.reject("non-tensor TypeProto alternative " + std::to_string(field), fixture);
    }
    auto final_oneof = activation();
    final_oneof.inputs = {named_value("x").message(2,
        tensor_type(shape_proto({2, 3})).message(4, Wire{}))};
    tests.reject("final non-tensor oneof overrides earlier valid tensor", final_oneof);
    final_oneof.inputs = {named_value("x").message(2,
        tensor_type(shape_proto({2, 3})).message(4, Wire{})
            .message(1, Wire{}.integer(1, 1)))};
    tests.reject("TypeProto transition cannot retain superseded shape", final_oneof);
    for (const auto type : {0, 2, 7, 10, 11}) {
        auto fixture = activation();
        fixture.inputs = {value("x", {2, 3}, type)};
        tests.reject("non-FP32 runtime tensor type " + std::to_string(type), fixture);
    }
    auto wrong_metadata = activation();
    wrong_metadata.outputs = {value("y", {2, 3}, 7)};
    tests.reject("non-FP32 output annotation conflicts with inferred data", wrong_metadata);
    wrong_metadata = activation();
    wrong_metadata.annotations = {value("y", {2, 3}, 7)};
    tests.reject("non-FP32 intermediate annotation conflicts with inferred data", wrong_metadata);
}

void test_tensor_rejection(FixtureTests& tests) {
    for (const auto type : {0, 2, 6, 10, 11}) {
        auto fixture = activation();
        fixture.initializers = {tensor_header("bad", {1}, type).message(9, Wire{}.little(0, 4))};
        tests.reject("unsupported initializer data_type " + std::to_string(type), fixture);
    }
    auto fixture = activation();
    fixture.initializers = {Wire{}.integer(1, 1).text(8, "bad").packed_floats(4, {1})};
    tests.reject("initializer missing data_type is rejected", fixture);
    fixture.initializers = {float_tensor("bad", {2}, {1})};
    tests.reject("typed FLOAT count must match dimensions", fixture);
    fixture.initializers = {float_tensor("bad", {1}, {1, 2})};
    tests.reject("extra typed FLOAT elements are rejected", fixture);
    fixture.initializers = {tensor_header("bad", {1}, 1)};
    tests.reject("nonempty FLOAT initializer cannot omit its payload", fixture);
    fixture.initializers = {int_tensor("bad", {2}, {-1})};
    tests.reject("typed INT64 count must match dimensions", fixture);
    fixture.initializers = {tensor_header("bad", {1}, 1).message(9, Wire{0, 0, 0})};
    tests.reject("raw FLOAT byte count must match dimensions", fixture);
    fixture.initializers = {tensor_header("bad", {1}, 7).message(9, Wire{}.little(0, 4))};
    tests.reject("raw INT64 needs eight bytes per element", fixture);
    fixture.initializers = {float_tensor("bad", {1}, {1}).message(9, Wire{}.little(0x3f800000, 4))};
    tests.reject("raw and typed FLOAT encodings conflict", fixture);
    fixture.initializers = {int_tensor("bad", {1}, {1}).message(9, Wire{}.little(1, 8))};
    tests.reject("raw and typed INT64 encodings conflict", fixture);
    fixture.initializers = {tensor_header("bad", {1}, 1).packed_floats(4, {})
        .message(9, Wire{}.little(0x3f800000, 4))};
    tests.reject("empty typed chunk still conflicts with raw encoding", fixture);
    fixture.initializers = {tensor_header("bad", {1}, 1).integer(7, 1)};
    tests.reject("FLOAT cannot use INT64 typed payload", fixture);
    fixture.initializers = {tensor_header("bad", {1}, 7).real(4, 1)};
    tests.reject("INT64 cannot use FLOAT typed payload", fixture);
    for (const auto field : {5u, 6u, 10u, 11u}) {
        fixture.initializers = {float_tensor("bad", {1}, {1}).message(field, Wire{})};
        tests.reject("unsupported Tensor typed payload field " + std::to_string(field), fixture);
    }
    fixture.initializers = {float_tensor("bad", {}, {})};
    tests.reject("scalar FLOAT initializer requires exactly one value", fixture);
    fixture.initializers = {float_tensor("bad", {0}, {1})};
    tests.reject("empty initializer cannot contain values", fixture);
    fixture.initializers = {tensor_header("bad", {-1}, 1)};
    tests.reject("negative initializer dimension is rejected", fixture);
    fixture.initializers = {tensor_header("bad", {std::int64_t{1} << 31}, 1)};
    tests.reject("initializer extent cannot narrow beyond int32", fixture);
    fixture.initializers = {tensor_header("bad", {65536, 65536}, 1)};
    tests.reject("initializer count overflow is rejected before payload allocation", fixture);
    fixture.initializers = {tensor_header("bad", Dims(256, 1), 1).packed_floats(4, {1})};
    tests.reject("initializer rank256 exceeds the IR rank limit", fixture);
    for (const auto field : {3u, 13u}) {
        fixture.initializers = {float_tensor("bad", {1}, {1}).message(field, Wire{})};
        tests.reject("unsupported Tensor segment or external_data field " + std::to_string(field), fixture);
    }
    fixture.initializers = {float_tensor("bad", {1}, {1}).integer(14, 1)};
    tests.reject("external data_location is rejected", fixture);
    fixture.initializers = {float_tensor("bad", {1}, {1}).integer(14, 2)};
    tests.reject("unknown data_location is rejected", fixture);
    fixture.initializers = {float_tensor("", {1}, {1})};
    tests.reject("initializer name must be nonempty", fixture);
    fixture.initializers = {float_tensor("same", {1}, {1}), float_tensor("same", {1}, {2})};
    tests.reject("initializer names must be unique", fixture);
    fixture = addition();
    fixture.annotations = {value("c", {1})};
    tests.reject("initializer annotation must agree with its payload shape", fixture);
    fixture = addition();
    fixture.annotations = {value("c", {3}, 7)};
    tests.reject("initializer annotation must agree with its payload type", fixture);
}

void test_input_declaration_merging(FixtureTests& tests) {
    const auto symbolic = named_value("x").message(2, tensor_type(
        Wire{}.message(1, Wire{}.text(2, "N"))));
    const auto concrete = value("x", {1});
    const auto fixed = float_tensor("x", {1}, {1.25f});
    for (const auto field : {12u, 13u}) {
        const std::string annotation = field == 12 ? "output" : "value_info";
        for (const auto input_first : {true, false}) {
            const std::string order = input_first ? "input before annotation" : "annotation before input";
            Wire graph;
            if (field == 13) {
                graph.message(12, named_value("x"));
            }
            if (input_first) {
                graph.message(11, symbolic).message(field, concrete);
            } else {
                graph.message(field, concrete).message(11, symbolic);
            }
            tests.reject_wire("symbolic runtime input is not repaired by concrete " + annotation + " (" + order + ")",
                              model(graph), false);
            for (const auto initializer_first : {true, false}) {
                Wire constant_graph;
                if (initializer_first) {
                    constant_graph.message(5, fixed);
                }
                constant_graph.append(graph);
                if (!initializer_first) {
                    constant_graph.message(5, fixed);
                }
                const std::string initializer_order = initializer_first ? "initializer first" : "initializer last";
                tests.accept_wire("symbolic initializer input remains fixed with concrete " + annotation +
                                      " (" + order + ", " + initializer_order + ")",
                                  model(constant_graph), [](const Graph& result) {
                                      require(result.inputs.empty(), "symbolic initializer input remained a runtime input");
                                      require(result.outputs == std::vector<std::string>{"x"}, "direct constant output changed");
                                      require(result.nodes.empty() && result.live_nodes.empty(), "direct constant graph acquired nodes");
                                      expect_shape(result, "x", {1});
                                      require(initializer(result, "x").shape == Shape{1}, "initializer shape did not resolve symbolic metadata");
                                      expect_floats(initializer(result, "x"), {1.25f});
                                  });
            }
        }
    }
}

void test_graph_rejection(FixtureTests& tests) {
    auto fixture = activation();
    fixture.inputs.push_back(value("x", {2, 3}));
    tests.reject("graph input names must be unique", fixture);
    fixture = activation();
    fixture.outputs.push_back(value("y", {2, 3}));
    tests.reject("graph output names must be unique", fixture);
    fixture = activation();
    fixture.inputs = {value("", {2, 3})};
    tests.reject("graph input name must be nonempty", fixture);
    fixture = activation();
    fixture.outputs = {named_value("")};
    tests.reject("graph output name must be nonempty", fixture);
    fixture = activation();
    fixture.outputs.clear();
    tests.reject("graph must have at least one output", fixture);
    fixture = activation();
    fixture.outputs = {named_value("unknown")};
    tests.reject("graph output must resolve to an available tensor", fixture);
    fixture.nodes.clear();
    tests.reject("zero-node output must resolve directly to input or initializer", fixture);
    fixture = activation();
    fixture.nodes = {node("Relu", {"x"}, {"x"})};
    fixture.outputs = {value("x", {2, 3})};
    tests.reject("node output cannot overwrite a graph input", fixture);
    fixture = addition();
    fixture.nodes = {node("Relu", {"x"}, {"c"})};
    fixture.outputs = {value("c", {3})};
    tests.reject("node output cannot overwrite an initializer", fixture);
    fixture = activation();
    fixture.nodes.push_back(node("Sigmoid", {"x"}, {"y"}));
    tests.reject("node outputs cannot share a producer name", fixture);
    fixture = activation();
    fixture.nodes = {node("Relu", {"missing"}, {"y"})};
    tests.reject("unknown node operand is rejected", fixture);
    fixture = activation();
    fixture.nodes = {node("Relu", {"later"}, {"y"}), node("Relu", {"x"}, {"later"})};
    tests.reject("forward dependency is not topologically available", fixture);
    fixture = activation();
    fixture.nodes = {node("Relu", {"y"}, {"y"})};
    tests.reject("self-dependent node is rejected", fixture);
    fixture = activation();
    fixture.nodes = {node("Relu", {""}, {"y"})};
    tests.reject("required empty operand is not treated as an optional input", fixture);
    fixture = activation();
    fixture.nodes = {node("Relu", {}, {"y"})};
    tests.reject("missing required input is rejected", fixture);
    fixture = activation();
    fixture.nodes = {node("Relu", {"x"}, {""})};
    tests.reject("empty required output is rejected", fixture);
    fixture = activation();
    fixture.nodes = {node("Relu", {"x"}, {})};
    tests.reject("missing required output is rejected", fixture);
    fixture = activation();
    fixture.nodes.push_back(node("UnsupportedDeadOp", {"x"}, {"dead"}));
    tests.reject("dead unsupported nodes are validated before reachability", fixture, "UnsupportedDeadOp");
    fixture = activation();
    fixture.nodes.push_back(node("Relu", {"unavailable"}, {"dead"}));
    tests.reject("dead nodes do not bypass topological validation", fixture);
    fixture = activation();
    fixture.annotations = {value("y", {2, 4})};
    tests.reject("intermediate concrete annotation must agree with inference", fixture);
    fixture = activation();
    fixture.outputs = {value("y", {2, 4})};
    tests.reject("concrete output dimensions must agree with inference", fixture);
    fixture = activation();
    fixture.outputs = {value("y", {6})};
    tests.reject("concrete output rank must agree with inference", fixture);
    fixture = activation();
    fixture.annotations = {value("x", {2, 4})};
    tests.reject("repeated concrete input annotations cannot conflict", fixture);
    fixture = activation();
    fixture.annotations = {value("x", {6})};
    tests.reject("repeated input ranks cannot conflict", fixture);
    fixture = activation();
    fixture.annotations = {value("x", {2, 3}, 7)};
    tests.reject("repeated input element types cannot conflict", fixture);
    auto symbolic_input = Wire{}.message(1, Wire{}.text(2, "dynamic"))
        .message(1, Wire{}.integer(1, 3));
    fixture = activation();
    fixture.inputs = {named_value("x").message(2, tensor_type(symbolic_input))};
    tests.reject("symbolic graph inputs are not replaced by hardcoded extents", fixture);
    fixture.inputs = {named_value("x").message(2, tensor_type(
        Wire{}.message(1, Wire{}).message(1, Wire{}.integer(1, 3))))};
    tests.reject("unknown graph input dimension is rejected", fixture);
    fixture.inputs = {named_value("x").message(2, Wire{}.message(1, Wire{}.integer(1, 1)))};
    tests.reject("graph input requires a declared static shape", fixture);
    fixture.inputs = {named_value("x")};
    tests.reject("graph input requires FP32 type information", fixture);
    for (const auto& dimensions : std::vector<Dims>{{}, {0, 3}, {-1, 3}, {std::int64_t{1} << 31},
                                                    {std::numeric_limits<std::int64_t>::max()},
                                                    {46341, 46341}, {1, 65536, 65536}, Dims(256, 1)}) {
        auto invalid = activation("Relu", dimensions);
        tests.reject("runtime shape rejects scalar zero negative overflowing or rank256 dimensions (" +
                         std::to_string(dimensions.size()) + " axes)", invalid);
    }
    Fixture scalar_output;
    scalar_output.initializers = {float_tensor("scalar", {}, {1})};
    scalar_output.outputs = {named_value("scalar")};
    tests.reject("compile-time scalar cannot be exposed as rank-zero runtime output", scalar_output);
    scalar_output.initializers = {int_tensor("scalar", {1}, {1})};
    tests.reject("INT64 compile-time tensor cannot become a runtime output", scalar_output);
}

void test_attribute_rejection(FixtureTests& tests, TestSuite& suite) {
    auto fixture = transpose();
    fixture.nodes[0].message(5, attr_ints("perm", {0, 1, 2}));
    tests.reject("attribute names must be unique", fixture, "perm");
    fixture = convolution();
    fixture.nodes[0].message(5, attr_int("", 1));
    tests.reject("attribute name must be nonempty", fixture);
    fixture = convolution();
    fixture.nodes[0].message(5, Wire{}.text(1, "group").integer(3, 1));
    tests.reject("attribute type discriminator is required", fixture);
    for (const auto type : {0, 99}) {
        fixture = convolution();
        fixture.nodes[0].message(5, Wire{}.text(1, "group").integer(20, type).integer(3, 1));
        tests.reject("invalid attribute discriminator " + std::to_string(type), fixture);
    }
    fixture = convolution();
    fixture.nodes[0].message(5, Wire{}.text(1, "group").integer(20, 2));
    tests.reject("scalar attribute requires a matching payload", fixture);
    fixture = convolution();
    fixture.nodes[0].message(5, Wire{}.text(1, "group").integer(20, 2).real(2, 1));
    tests.reject("attribute discriminator must match its payload", fixture);
    fixture = convolution();
    fixture.nodes[0].message(5, Wire{}.text(1, "group").integer(20, 2).integer(3, 1).real(2, 1));
    tests.reject("multiple attribute payload families are rejected", fixture);
    fixture = transpose();
    fixture.nodes = {node("Transpose", {"x"}, {"y"}, {attr_int("perm", 0)})};
    tests.reject("scalar cannot replace an INTS permutation", fixture);
    fixture = convolution({attr_int("strides", 1)});
    tests.reject("scalar cannot replace Conv INTS strides", fixture);
    fixture = resize();
    fixture.nodes[0].message(5, Wire{}.text(1, "unknown_floats").integer(20, 6)
        .real(7, 1).packed_floats(7, {2, 3}).real(7, 4));
    tests.reject("FLOATS attribute cannot introduce unsupported behavior", fixture, "unknown_floats");
    fixture = resize();
    fixture.nodes[0].message(5, Wire{}.text(1, "unknown_strings").integer(20, 8)
        .text(9, "one").text(9, "two"));
    tests.reject("STRINGS attribute cannot introduce unsupported behavior", fixture, "unknown_strings");
    for (const auto reference : {"", "parent_attribute"}) {
        fixture = convolution();
        fixture.nodes[0].message(5, attr_int("group", 1).text(21, reference));
        tests.reject("attribute reference is unsupported (" + std::string(reference) + ")", fixture);
    }
    const std::array<std::pair<unsigned, int>, 8> unsupported{{
        {5, 4}, {6, 5}, {10, 9}, {11, 10}, {14, 13}, {15, 14}, {22, 11}, {23, 12}}};
    for (const auto [field, type] : unsupported) {
        fixture = activation();
        fixture.nodes[0].message(5, Wire{}.text(1, "unsupported").integer(20, type).message(field, Wire{}));
        tests.reject("tensor graph or type-valued attribute field " + std::to_string(field), fixture);
    }
    for (const auto op : {"Relu", "Sigmoid"}) {
        fixture = activation(op);
        fixture.nodes = {node(op, {"x"}, {"y"}, {attr_int("alpha", 1)})};
        tests.reject(std::string(op) + " has no supported attributes", fixture, "alpha");
    }
    fixture = addition();
    fixture.nodes[0].message(5, attr_int("broadcast", 1));
    tests.reject("Add rejects obsolete broadcast attribute", fixture, "broadcast");
    fixture = activation();
    fixture.nodes.push_back(node("Relu", {"x"}, {"unused"}, {attr_int("x", 1), attr_int("x", 2)}));
    tests.reject("dead nodes still reject duplicate attributes", fixture);
    run_case(suite, "inference diagnostic identifies original node name index operator opset and attribute", [&] {
        auto bad = activation();
        bad.nodes = {node("Relu", {"x"}, {"y"}, {attr_int("unsupported_attribute", 1)}, "bad/name")};
        const auto path = tests.temporary().file("node_context.onnx");
        const auto bytes = bad.encode();
        halide_onnx::tests::write_binary(path, bytes.bytes);
        const auto error = expect_model_error(path);
        for (const auto token : {"node 0", "bad/name", "Relu", "opset 11", "unsupported_attribute"}) {
            require(error.find(token) != std::string::npos, "node error omitted context '" + std::string(token) + "': " + error);
        }
    });
}

void test_operator_arities(FixtureTests& tests) {
    const std::vector<std::pair<std::string, Fixture>> operators{
        {"Relu", activation()}, {"Sigmoid", activation("Sigmoid")}, {"Add", addition()},
        {"Conv", convolution()}, {"MaxPool", pooling()}, {"Reshape", reshape()},
        {"Resize", resize()}, {"Transpose", transpose()}};
    for (const auto& [name, fixture] : operators) {
        auto too_many = fixture;
        too_many.nodes[0].text(1, "x");
        tests.reject(name + " rejects extra positional input", too_many);
        too_many = fixture;
        too_many.nodes[0].text(2, "extra_output");
        tests.reject(name + " rejects extra positional output", too_many);
    }
    auto fixture = convolution();
    fixture.nodes = {node("Conv", {"x"}, {"y"})};
    tests.reject("Conv requires a weight operand", fixture);
    fixture = reshape();
    fixture.nodes = {node("Reshape", {"x"}, {"y"})};
    tests.reject("Reshape requires a shape operand", fixture);
    fixture = addition();
    fixture.nodes = {node("Add", {"x"}, {"y"})};
    tests.reject("Add requires two operands", fixture);
    fixture = resize();
    fixture.nodes = {node("Resize", {"x", "scales"}, {"y"},
        {attr_string("coordinate_transformation_mode", "asymmetric"), attr_string("nearest_mode", "floor")})};
    tests.reject("Resize does not reinterpret a missing ROI slot as scales", fixture);
    fixture = pooling();
    fixture.nodes = {node("MaxPool", {"x"}, {"y", "indices"},
        {attr_ints("kernel_shape", {2, 2}), attr_ints("strides", {2, 2})})};
    tests.reject("MaxPool cannot provide a requested indices output", fixture);
}

void test_conv_rejection(FixtureTests& tests) {
    const std::vector<std::pair<std::string, Wire>> invalid{
        {"group zero", attr_int("group", 0)}, {"group negative", attr_int("group", -1)},
        {"group multiplication overflow", attr_int("group", std::numeric_limits<std::int64_t>::max())},
        {"stride zero", attr_ints("strides", {0, 1})},
        {"stride negative", attr_ints("strides", {1, -1})},
        {"stride wrong length", attr_ints("strides", {1})},
        {"dilation zero", attr_ints("dilations", {1, 0})},
        {"dilation negative", attr_ints("dilations", {-1, 1})},
        {"dilation wrong length", attr_ints("dilations", {1, 1, 1})},
        {"effective kernel overflow", attr_ints("dilations", {std::numeric_limits<std::int64_t>::max(), 1})},
        {"negative padding", attr_ints("pads", {-1, 0, 0, 0})},
        {"padding wrong length", attr_ints("pads", {0, 0, 0})},
        {"padded extent overflow", attr_ints("pads", {std::numeric_limits<std::int64_t>::max(), 0,
                                                        std::numeric_limits<std::int64_t>::max(), 0})},
        {"auto_pad SAME_UPPER", attr_string("auto_pad", "SAME_UPPER")},
        {"auto_pad VALID", attr_string("auto_pad", "VALID")},
        {"mismatched kernel_shape", attr_ints("kernel_shape", {2, 3})},
        {"kernel_shape wrong length", attr_ints("kernel_shape", {3})},
        {"unknown attribute", attr_int("unknown_conv_option", 1)}};
    for (const auto& [name, attribute] : invalid) {
        auto fixture = convolution({attribute});
        fixture.outputs = {named_value("y")};
        tests.reject("Conv rejects " + name, fixture);
    }
    auto fixture = convolution();
    fixture.inputs = {value("x", {2, 7, 9})};
    fixture.outputs = {named_value("y")};
    tests.reject("Conv requires rank4 input", fixture);
    fixture = convolution();
    fixture.initializers.clear();
    fixture.inputs.push_back(value("w", {4, 2, 3, 3}));
    tests.reject("Conv weight must be a constant initializer", fixture);
    fixture = convolution();
    fixture.initializers = {int_tensor("w", {4, 2, 3, 3}, std::vector<std::int64_t>(72, 1))};
    tests.reject("Conv weight initializer must be FLOAT", fixture);
    fixture = convolution();
    fixture.initializers = {filled_tensor("w", {4, 2, 3})};
    tests.reject("Conv weight must have OIHW rank4", fixture);
    fixture = convolution();
    fixture.initializers = {filled_tensor("w", {4, 1, 3, 3})};
    tests.reject("Conv input channels must match grouped weight channels", fixture);
    fixture = convolution({attr_int("group", 2)});
    fixture.initializers = {filled_tensor("w", {3, 1, 3, 3})};
    fixture.outputs = {named_value("y")};
    tests.reject("Conv output channels must be divisible by group", fixture);
    fixture = convolution();
    fixture.inputs = {value("x", {1, 2, 1, 1})};
    fixture.outputs = {named_value("y")};
    tests.reject("Conv output spatial extents must be positive", fixture);
    fixture = convolution();
    fixture.inputs.push_back(value("bias", {4}));
    fixture.nodes = {node("Conv", {"x", "w", "bias"}, {"y"})};
    tests.reject("Conv bias must be a constant initializer", fixture);
    fixture = convolution();
    fixture.nodes = {node("Conv", {"x", "w", "missing_bias"}, {"y"})};
    tests.reject("nonempty Conv bias must be topologically available", fixture);
    fixture = convolution();
    fixture.initializers.push_back(float_tensor("bias", {3}, {1, 2, 3}));
    fixture.nodes = {node("Conv", {"x", "w", "bias"}, {"y"})};
    tests.reject("Conv bias length must equal output channels", fixture);
    fixture.initializers.back() = filled_tensor("bias", {1, 4});
    tests.reject("Conv bias must have rank1", fixture);
    fixture.initializers.back() = int_tensor("bias", {4}, {1, 2, 3, 4});
    tests.reject("Conv bias must use FLOAT storage", fixture);
}

void test_pool_rejection(FixtureTests& tests) {
    struct InvalidAttribute {
        std::string_view key;
        Wire value;
        std::string_view reason;
    };
    const std::vector<InvalidAttribute> invalid{
        {"kernel_shape", attr_ints("kernel_shape", {3, 3}), "kernel other than2x2"},
        {"kernel_shape", attr_ints("kernel_shape", {2}), "kernel wrong length"},
        {"strides", attr_ints("strides", {1, 2}), "stride other than2x2"},
        {"strides", attr_ints("strides", {2}), "stride wrong length"},
        {"pads", attr_ints("pads", {0, 1, 0, 0}), "nonzero pads"},
        {"pads", attr_ints("pads", {0, 0}), "pads wrong length"},
        {"dilations", attr_ints("dilations", {2, 1}), "nonunit dilation"},
        {"ceil_mode", attr_int("ceil_mode", 1), "ceil mode"},
        {"storage_order", attr_int("storage_order", 1), "indices storage order"},
        {"auto_pad", attr_string("auto_pad", "SAME_UPPER"), "automatic padding"},
        {"unknown", attr_int("unknown", 1), "unknown attribute"}};
    for (const auto& entry : invalid) {
        auto fixture = pooling();
        std::vector<Wire> attributes;
        if (entry.key != "kernel_shape") {
            attributes.push_back(attr_ints("kernel_shape", {2, 2}));
        }
        if (entry.key != "strides") {
            attributes.push_back(attr_ints("strides", {2, 2}));
        }
        attributes.push_back(entry.value);
        fixture.nodes = {node("MaxPool", {"x"}, {"y"}, attributes)};
        fixture.outputs = {named_value("y")};
        tests.reject("MaxPool rejects " + std::string(entry.reason), fixture);
    }
    auto fixture = pooling();
    fixture.inputs = {value("x", {1, 2, 1, 7})};
    fixture.outputs = {named_value("y")};
    tests.reject("MaxPool rejects zero-height output", fixture);
    fixture = pooling();
    fixture.inputs = {value("x", {2, 5, 7})};
    fixture.outputs = {named_value("y")};
    tests.reject("MaxPool requires rank4 input", fixture);
    fixture = pooling();
    fixture.nodes = {node("MaxPool", {"x"}, {"y"}, {attr_ints("strides", {2, 2})})};
    tests.reject("MaxPool requires explicit kernel_shape", fixture);
    fixture.nodes = {node("MaxPool", {"x"}, {"y"}, {attr_ints("kernel_shape", {2, 2})})};
    tests.reject("MaxPool omitted stride defaults to unsupported stride1", fixture);
}

void test_reshape_transpose_add_rejection(FixtureTests& tests) {
    for (const auto& target : std::vector<Dims>{{-1, -1}, {-2, 12}, {5}, {5, -1}, {0, 0, 0, 0}, {},
                                               {std::int64_t{1} << 31}, Dims(256, 1)}) {
        tests.reject("Reshape rejects invalid target of length " + std::to_string(target.size()), reshape(target));
    }
    auto fixture = reshape({0, -1}, {attr_int("allowzero", 0)});
    tests.reject("Reshape allowzero attribute is unavailable before opset14", fixture);
    fixture.version = 14;
    fixture.nodes = {node("Reshape", {"x", "shape"}, {"y"}, {attr_int("allowzero", 1)})};
    tests.reject("Reshape rejects allowzero1", fixture);
    fixture.nodes = {node("Reshape", {"x", "shape"}, {"y"}, {attr_int("allowzero", 2)})};
    tests.reject("Reshape rejects invalid allowzero values", fixture);
    fixture = reshape();
    fixture.initializers = {float_tensor("shape", {2}, {0, -1})};
    tests.reject("Reshape target must use INT64 storage", fixture);
    fixture.initializers = {int_tensor("shape", {1, 2}, {0, -1})};
    tests.reject("Reshape target must be rank1", fixture);
    fixture.initializers = {int_tensor("shape", {}, {24})};
    tests.reject("Reshape scalar target storage is not a shape vector", fixture);
    fixture.initializers.clear();
    fixture.inputs.push_back(value("shape", {2}));
    tests.reject("Reshape target must be a constant initializer", fixture);
    fixture = reshape({0, -1}, {attr_int("unknown_reshape_option", 1)});
    tests.reject("Reshape rejects unknown attributes", fixture);
    for (const auto& permutation : std::vector<Dims>{{0, 0, 2}, {0, 1}, {0, 1, 3}, {-1, 1, 2}, {}}) {
        tests.reject("Transpose rejects invalid permutation of length " + std::to_string(permutation.size()),
                     transpose(permutation));
    }
    fixture = transpose();
    fixture.nodes = {node("Transpose", {"x"}, {"y"})};
    tests.reject("Transpose requires an explicit permutation", fixture);
    fixture = transpose();
    fixture.nodes[0].message(5, attr_int("unknown_transpose_option", 1));
    tests.reject("Transpose rejects unknown attributes", fixture);
    fixture = addition();
    fixture.initializers = {float_tensor("c", {4}, {1, 2, 3, 4})};
    tests.reject("Add rejects incompatible broadcast dimensions", fixture);
    fixture = addition();
    fixture.initializers = {int_tensor("c", {3}, {1, 2, 3})};
    tests.reject("Add data initializer must be FLOAT", fixture);
}

void test_resize_rejection(FixtureTests& tests) {
    const std::vector<std::pair<std::string, std::vector<float>>> invalid_scales{
        {"too few scales", {1, 1, 2}}, {"too many scales", {1, 1, 2, 3, 1}},
        {"zero scale", {1, 1, 0, 2}}, {"negative scale", {1, 1, -2, 2}},
        {"fractional upsample", {1, 1, 1.5f, 2}}, {"fractional downsample", {1, 1, 0.5f, 2}},
        {"batch scaling", {2, 1, 2, 2}}, {"channel scaling", {1, 2, 2, 2}},
        {"NaN scale", {1, 1, std::numeric_limits<float>::quiet_NaN(), 2}},
        {"infinite scale", {1, 1, 2, std::numeric_limits<float>::infinity()}},
        {"scale beyond int32", {1, 1, 2147483648.0f, 1}}};
    for (const auto& [name, scales] : invalid_scales) {
        tests.reject("Resize rejects " + name, resize(scales));
    }
    auto fixture = resize();
    fixture.initializers[1] = float_tensor("scales", {2, 2}, {1, 1, 2, 3});
    tests.reject("Resize scales must be rank1", fixture);
    fixture.initializers[1] = int_tensor("scales", {4}, {1, 1, 2, 3});
    tests.reject("Resize scales must use FLOAT storage", fixture);
    fixture = resize();
    fixture.initializers.pop_back();
    fixture.inputs.push_back(value("scales", {4}));
    tests.reject("Resize scales must be a constant initializer", fixture);
    fixture = resize();
    fixture.inputs = {value("x", {2, 3, 4})};
    tests.reject("Resize requires rank4 input", fixture);
    fixture = resize({1, 1, 2, 1});
    fixture.inputs = {value("x", {1, 1, std::numeric_limits<std::int32_t>::max(), 1})};
    tests.reject("Resize checks spatial multiplication before int32 narrowing", fixture);
    fixture.inputs = {value("x", {1, 1, 32768, 32768})};
    tests.reject("Resize checks total output element-count overflow", fixture);
    fixture = resize();
    fixture.initializers[0] = int_tensor("roi", {0}, {});
    tests.reject("nonempty-name Resize ROI must be a FLOAT initializer", fixture);
    fixture = resize();
    fixture.initializers.erase(fixture.initializers.begin());
    fixture.inputs.push_back(value("roi", {8}));
    tests.reject("nonempty-name Resize ROI must be constant", fixture);
    fixture = resize();
    fixture.initializers[0] = float_tensor("roi", {4}, {0, 0, 1, 1});
    tests.reject("Resize rank4 ROI must be empty or contain eight entries", fixture);
    fixture = resize();
    fixture.initializers = {float_tensor("roi", {0}, {}), int_tensor("sizes", {4}, {1, 2, 6, 12})};
    fixture.nodes = {node("Resize", {"x", "roi", "", "sizes"}, {"y"},
        {attr_string("mode", "nearest"), attr_string("coordinate_transformation_mode", "asymmetric"),
         attr_string("nearest_mode", "floor")})};
    tests.reject("Resize does not implement sizes-based scaling", fixture);
    fixture = resize();
    fixture.initializers.push_back(int_tensor("sizes", {4}, {1, 2, 6, 12}));
    fixture.nodes = {node("Resize", {"x", "roi", "scales", "sizes"}, {"y"},
        {attr_string("mode", "nearest"), attr_string("coordinate_transformation_mode", "asymmetric"),
         attr_string("nearest_mode", "floor")})};
    tests.reject("Resize cannot specify both nonempty scales and sizes", fixture);

    struct InvalidAttribute {
        std::string_view key;
        Wire value;
        std::string_view reason;
    };
    const std::vector<InvalidAttribute> invalid{
        {"mode", attr_string("mode", "linear"), "linear filtering"},
        {"mode", attr_int("mode", 1), "wrong mode attribute type"},
        {"coordinate_transformation_mode", attr_string("coordinate_transformation_mode", "half_pixel"), "half-pixel coordinates"},
        {"coordinate_transformation_mode", attr_string("coordinate_transformation_mode", "align_corners"), "aligned corners"},
        {"nearest_mode", attr_string("nearest_mode", "round_prefer_floor"), "rounded nearest samples"},
        {"nearest_mode", attr_string("nearest_mode", "ceil"), "ceil nearest samples"},
        {"axes", attr_ints("axes", {2, 3}), "partial axes"},
        {"antialias", attr_int("antialias", 1), "antialiasing"},
        {"keep_aspect_ratio_policy", attr_string("keep_aspect_ratio_policy", "not_larger"), "aspect-ratio preservation"},
        {"cubic_coeff_a", attr_int("cubic_coeff_a", -1), "wrong cubic coefficient attribute type"},
        {"unknown", attr_int("unknown", 1), "unknown attribute"}};
    for (const auto& entry : invalid) {
        auto bad = resize();
        bad.version = 18;
        std::vector<Wire> attributes;
        if (entry.key != "mode") {
            attributes.push_back(attr_string("mode", "nearest"));
        }
        if (entry.key != "coordinate_transformation_mode") {
            attributes.push_back(attr_string("coordinate_transformation_mode", "asymmetric"));
        }
        if (entry.key != "nearest_mode") {
            attributes.push_back(attr_string("nearest_mode", "floor"));
        }
        attributes.push_back(entry.value);
        bad.nodes = {node("Resize", {"x", "roi", "scales", ""}, {"y"}, attributes)};
        tests.reject("Resize rejects " + std::string(entry.reason), bad);
    }
    fixture = resize();
    fixture.nodes = {node("Resize", {"x", "roi", "scales"}, {"y"},
        {attr_string("mode", "nearest"), attr_string("nearest_mode", "floor")})};
    tests.reject("Resize omitted coordinate mode defaults to unsupported half_pixel", fixture);
    fixture.nodes = {node("Resize", {"x", "roi", "scales"}, {"y"},
        {attr_string("mode", "nearest"), attr_string("coordinate_transformation_mode", "asymmetric")})};
    tests.reject("Resize omitted nearest mode defaults to unsupported round_prefer_floor", fixture);
    fixture.nodes = {node("Resize", {"x", "roi", "scales"}, {"y"},
        {attr_string("coordinate_transformation_mode", "asymmetric"), attr_string("nearest_mode", "floor")})};
    tests.accept("Resize omitted filter mode correctly defaults to nearest", fixture, [](const Graph& graph) {
        expect_shape(graph, "y", {1, 2, 6, 12});
    });
    fixture = resize();
    fixture.initializers.push_back(int_tensor("sizes", {0}, {}));
    fixture.nodes = {node("Resize", {"x", "roi", "scales", "sizes"}, {"y"},
        {attr_string("coordinate_transformation_mode", "asymmetric"), attr_string("nearest_mode", "floor")})};
    tests.accept("Resize empty INT64 sizes initializer is an omitted optional argument", fixture, [](const Graph& graph) {
        expect_shape(graph, "y", {1, 2, 6, 12});
        expect_ints(initializer(graph, "sizes"), {});
        require(graph.nodes[0].inputs[3] == "sizes", "named empty sizes position was lost");
    });
    fixture = resize({1, 1, 2, 3}, {attr_ints("axes", {0, 1, 2, 3}),
        attr_int("antialias", 0), attr_string("keep_aspect_ratio_policy", "stretch")});
    fixture.version = 18;
    tests.accept("Resize accepts identity axes non-antialiased stretch in opset18", fixture,
                 [](const Graph& graph) { expect_shape(graph, "y", {1, 2, 6, 12}); });
}

} 

int main(int argc, char** argv) {
    try {
        halide_onnx::detail::verify_compiler_job();
        require(argc == 2 || argc == 3,
                "usage: halide_onnx_test_ir ABSOLUTE_YUNET_MODEL [ABSOLUTE_BRANCHING_MODEL]");
        const std::filesystem::path yunet_path(argv[1]);
        require(yunet_path.is_absolute(), "YuNet model path must be absolute");
        if (argc == 3) {
            require(std::filesystem::path(argv[2]).is_absolute(), "branching model path must be absolute");
        }
        TestSuite suite;
        FixtureTests fixtures(suite);
        test_yunet(suite, yunet_path);
        if (argc == 3) {
            test_branching(suite, std::filesystem::path(argv[2]));
        }
        test_valid_graphs(fixtures);
        test_wire_acceptance(fixtures);
        test_wire_rejection(fixtures, suite);
        test_model_rejection(fixtures);
        test_tensor_rejection(fixtures);
        test_input_declaration_merging(fixtures);
        test_graph_rejection(fixtures);
        test_attribute_rejection(fixtures, suite);
        test_operator_arities(fixtures);
        test_conv_rejection(fixtures);
        test_pool_rejection(fixtures);
        test_reshape_transpose_add_rejection(fixtures);
        test_resize_rejection(fixtures);
        return suite.finish();
    } catch (const std::exception& error) {
        std::cerr << "halide_onnx_test_ir: " << error.what() << '\n';
        return 1;
    }
}
