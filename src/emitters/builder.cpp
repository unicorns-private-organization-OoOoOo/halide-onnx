#include "halide_onnx/compiler/builder.h"

#include "halide_onnx/detail/windows_job.h"

#include <cstring>
#include <stdexcept>
#include <utility>

namespace halide_onnx::compiler {
namespace {

[[noreturn]] void fail(std::string_view message) {
    throw std::runtime_error(std::string(message));
}

std::string identifier(std::string_view text) {
    std::string result;
    result.reserve(text.size());
    for (const unsigned char character : text) {
        if ((character >= 'A' && character <= 'Z') || (character >= 'a' && character <= 'z') ||
            (character >= '0' && character <= '9')) {
            result.push_back(static_cast<char>(character));
        }
    }
    return result;
}

std::size_t owner_hash(std::string_view owner) {
    std::size_t hash = 0;
    for (const unsigned char character : owner) {
        hash = hash * 131 + character;
    }
    return hash;
}

const std::vector<float>& float_values(const Initializer& initializer) {
    if (!std::holds_alternative<std::vector<float>>(initializer.values)) {
        fail(initializer.name + ": initializer is not FLOAT");
    }
    return std::get<std::vector<float>>(initializer.values);
}

Shape physical_shape(const Initializer& initializer, WeightLayout layout) {
    if (layout == WeightLayout::Raw) {
        return initializer.shape;
    }
    const auto& shape = initializer.shape;
    if (layout == WeightLayout::Transposed2D) {
        // [N, K] or [1, N, K] (a single-direction RNN weight) -> [K, N].
        if (shape.size() != 2 && !(shape.size() == 3 && shape[0] == 1)) {
            fail(initializer.name + ": Transposed2D requires [N, K] or [1, N, K] weights");
        }
        return {shape[shape.size() - 1], shape[shape.size() - 2]};
    }
    if (layout == WeightLayout::PackedRows8) {
        if (shape.size() != 3 || shape[0] != 1 || shape[1] < 8 || shape[1] % 8 != 0) {
            fail(initializer.name + ": PackedRows8 requires [1, G, K] weights with G a positive multiple of 8");
        }
        return {shape[1] / 8, shape[2], 8};
    }
    if (shape.size() != 4 || shape[0] < 8 || shape[0] % 8 != 0) {
        fail(initializer.name + ": PackedOutput8 requires rank-4 weights whose output extent is a positive multiple of 8");
    }
    return {shape[0] / 8, shape[1], shape[2], shape[3], 8};
}

std::vector<float> transpose2d(const Shape& raw, const std::vector<float>& values) {
    const auto rows = static_cast<std::size_t>(raw[raw.size() - 2]);
    const auto columns = static_cast<std::size_t>(raw[raw.size() - 1]);
    std::vector<float> transposed(values.size());
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
            transposed[column * rows + row] = values[row * columns + column];
        }
    }
    return transposed;
}

std::vector<float> pack_output8(const Shape& raw, const std::vector<float>& values) {
    const auto output_channels = static_cast<std::size_t>(raw[0]);
    const auto channels = static_cast<std::size_t>(raw[1]);
    const auto kernel_h = static_cast<std::size_t>(raw[2]);
    const auto kernel_w = static_cast<std::size_t>(raw[3]);
    std::vector<float> packed(values.size());
    for (std::size_t outer = 0; outer < output_channels / 8; ++outer) {
        for (std::size_t channel = 0; channel < channels; ++channel) {
            for (std::size_t kh = 0; kh < kernel_h; ++kh) {
                for (std::size_t kw = 0; kw < kernel_w; ++kw) {
                    for (std::size_t inner = 0; inner < 8; ++inner) {
                        const auto source_channel = outer * 8 + inner;
                        const auto source = ((source_channel * channels + channel) * kernel_h + kh) * kernel_w + kw;
                        const auto destination = (((outer * channels + channel) * kernel_h + kh) * kernel_w + kw) * 8 + inner;
                        if (source >= values.size() || destination >= packed.size()) {
                            fail("packed weight index exceeds the initializer");
                        }
                        packed[destination] = values[source];
                    }
                }
            }
        }
    }
    return packed;
}

Halide::Buffer<float> host_buffer(const Shape& shape, const std::vector<float>& values, std::string_view name) {
    if (shape.empty()) {
        if (values.size() != 1) {
            fail(std::string(name) + ": scalar FLOAT storage must contain one value");
        }
        auto buffer = Halide::Buffer<float>::make_scalar();
        buffer() = values[0];
        buffer.set_host_dirty(true);
        return buffer;
    }
    std::vector<int> extents;
    extents.reserve(shape.size());
    for (std::size_t axis = shape.size(); axis > 0; --axis) {
        extents.push_back(shape[axis - 1]);
    }
    Halide::Buffer<float> buffer(extents);
    if (buffer.number_of_elements() != values.size()) {
        fail(std::string(name) + ": weight storage does not match its physical shape");
    }
    if (!values.empty()) {
        std::memcpy(buffer.data(), values.data(), values.size() * sizeof(float));
    }
    buffer.set_host_dirty(true);
    return buffer;
}

template<class T>
std::vector<T> reversed(std::span<const T> values) {
    std::vector<T> result;
    result.reserve(values.size());
    for (std::size_t index = values.size(); index > 0; --index) {
        result.push_back(values[index - 1]);
    }
    return result;
}

}
std::vector<Halide::Expr> reverse_axes(std::span<const Halide::Expr> onnx_order) {
    return reversed(onnx_order);
}

std::vector<Halide::Var> reverse_axes(std::span<const Halide::Var> onnx_order) {
    return reversed(onnx_order);
}

Halide::Expr call(const Halide::Func& func, std::span<const Halide::Expr> onnx_order) {
    const Halide::FuncRef reference = func(reverse_axes(onnx_order));
    return reference;
}

void define(Halide::Func& func, std::span<const Halide::Var> onnx_order, const Halide::Expr& value) {
    func(reverse_axes(onnx_order)) = value;
}

Builder::Builder(Graph graph, halide_onnx::Backend backend) : graph_(std::move(graph)), backend_(backend) {
    detail::verify_compiler_job();
    outputs_.reserve(graph_.outputs.size());
    for (const auto& name : graph_.outputs) {
        outputs_.insert(name);
    }
    for (const auto index : graph_.live_nodes) {
        if (index >= graph_.nodes.size()) {
            fail("live node index is outside the graph");
        }
        for (const auto& input : graph_.nodes[index].inputs) {
            if (!input.empty()) {
                consumers_[input] += 1;
            }
        }
    }
    inputs_.reserve(graph_.inputs.size());
    for (std::size_t index = 0; index < graph_.inputs.size(); ++index) {
        const auto& name = graph_.inputs[index];
        const auto found = graph_.tensors.find(name);
        if (found == graph_.tensors.end()) {
            fail(name + ": retained input has no tensor shape");
        }
        const auto& shape = found->second.shape;
        Halide::ImageParam parameter(Halide::Float(32), static_cast<int>(shape.size()), "i" + std::to_string(index));
        Halide::Func function("f" + std::to_string(index));
        const auto variables = vars(name);
        const std::vector<Halide::Expr> coordinates(variables.begin(), variables.end());
        define(function, variables, call(parameter, coordinates));
        funcs_.emplace(name, function);
        inputs_.push_back(InputBinding{name, parameter.name(), shape, parameter});
    }
}

const Graph& Builder::graph() const {
    return graph_;
}

halide_onnx::Backend Builder::backend() const {
    return backend_;
}

const Shape& Builder::shape(std::string_view name) const {
    const auto found = graph_.tensors.find(name);
    if (found == graph_.tensors.end()) {
        fail(std::string(name) + ": tensor shape is unknown");
    }
    return found->second.shape;
}

Halide::Func Builder::func(std::string_view name) {
    if (const auto found = funcs_.find(name); found != funcs_.end()) {
        return found->second;
    }
    if (const auto* initializer = find_initializer(graph_, name)) {
        if (!std::holds_alternative<std::vector<float>>(initializer->values)) {
            fail(std::string(name) + ": initializer is not a FLOAT data tensor");
        }
        return constant_func(name);
    }
    fail(std::string(name) + ": tensor has not been emitted");
}

Halide::Func Builder::make_func(std::string_view name) {
    if (const auto found = funcs_.find(name); found != funcs_.end()) {
        return found->second;
    }
    const Node* producer = nullptr;
    std::size_t slot = 0;
    for (const auto& node : graph_.nodes) {
        for (std::size_t index = 0; index < node.outputs.size(); ++index) {
            if (node.outputs[index] == name) {
                producer = &node;
                slot = index;
                break;
            }
        }
        if (producer != nullptr) {
            break;
        }
    }
    if (producer == nullptr) {
        fail(std::string(name) + ": cannot create a Func for a tensor with no producer");
    }
    Halide::Func function("n" + std::to_string(producer->index) + "o" + std::to_string(slot));
    funcs_.emplace(std::string(name), function);
    return function;
}

void Builder::set_func(std::string_view name, Halide::Func function) {
    funcs_.insert_or_assign(std::string(name), std::move(function));
}

std::vector<Halide::Var> Builder::vars(std::string_view name) {
    if (const auto found = vars_.find(name); found != vars_.end()) {
        return found->second;
    }
    const auto& extents = shape(name);
    const auto id = tensor_id(name);
    std::vector<Halide::Var> created;
    created.reserve(extents.size());
    for (std::size_t axis = 0; axis < extents.size(); ++axis) {
        created.emplace_back("v" + std::to_string(id) + "a" + std::to_string(axis));
    }
    vars_.emplace(std::string(name), created);
    return created;
}

Halide::ImageParam Builder::initializer_param(std::string_view name, WeightLayout layout) {
    const auto* initializer = find_initializer(graph_, name);
    if (initializer == nullptr) {
        fail(std::string(name) + ": weight is not an initializer");
    }
    const auto index_found = graph_.initializer_indices.find(name);
    if (index_found == graph_.initializer_indices.end()) {
        fail(std::string(name) + ": initializer index is missing");
    }
    const auto index = index_found->second;
    for (const auto& binding : weights_) {
        if (binding.initializer_index == index && binding.layout == layout) {
            return binding.parameter;
        }
    }
    const auto& values = float_values(*initializer);
    const auto shape = physical_shape(*initializer, layout);
    std::vector<float> storage;
    switch (layout) {
    case WeightLayout::Raw:
        storage = values;
        break;
    case WeightLayout::PackedOutput8:
        storage = pack_output8(initializer->shape, values);
        break;
    case WeightLayout::Transposed2D:
        storage = transpose2d(initializer->shape, values);
        break;
    case WeightLayout::PackedRows8:
        // Same interleave as conv output packing, with the gate rows as outputs and K as the channels.
        storage = pack_output8({initializer->shape[1], initializer->shape[2], 1, 1}, values);
        break;
    }
    if (shape.empty()) {
        if (storage.size() != 1) {
            fail(std::string(name) + ": scalar weight must contain one FLOAT value");
        }
    } else if (storage.size() != checked_element_count(shape, name, true)) {
        fail(std::string(name) + ": weight element count does not match its physical shape");
    }
    const auto suffix = layout == WeightLayout::PackedOutput8  ? "p"
                        : layout == WeightLayout::Transposed2D ? "t"
                        : layout == WeightLayout::PackedRows8  ? "g"
                                                               : "r";
    Halide::ImageParam parameter(Halide::Float(32), static_cast<int>(shape.size()),
                                 "w" + std::to_string(index) + suffix);
    auto backing = host_buffer(shape, storage, name);
    backing.set_host_dirty(true);
    parameter.set(backing);
    weights_.push_back(WeightBinding{std::string(name), parameter.name(), shape, index, layout, std::move(backing), parameter});
    return parameter;
}

Halide::Func Builder::make_helper(std::string_view owner, std::string_view role) {
    const auto name = "h" + std::to_string(helpers_.size()) + "x" + std::to_string(owner_hash(owner)) + identifier(role);
    Halide::Func function(name.empty() ? "h" + std::to_string(helpers_.size()) : name);
    helpers_.push_back(function);
    helper_owners_.emplace_back(owner);
    return function;
}

const std::vector<Halide::Func>& Builder::helpers() const {
    return helpers_;
}

const std::vector<std::string>& Builder::helper_owners() const {
    return helper_owners_;
}

void Builder::record_reduction(const Node& node, const Halide::Func& output, const Halide::Func& helper,
                               const Halide::RDom& domain, ReductionKind kind, ReductionEligibility eligibility) {
    if (!domain.defined()) {
        node_error(node, "reduction domain is undefined");
    }
    ReductionRecord record;
    record.node_index = node.index;
    for (const auto& name : node.outputs) {
        if (!name.empty()) {
            record.output_name = name;
            break;
        }
    }
    record.output_func_name = output.name();
    record.helper_func_name = helper.name();
    record.output = output;
    record.helper = helper;
    record.domain = domain;
    record.kind = kind;
    record.eligibility = eligibility;
    const auto dimensions = domain.dimensions();
    record.rvars.reserve(static_cast<std::size_t>(dimensions));
    record.rvar_names.reserve(static_cast<std::size_t>(dimensions));
    for (int axis = 0; axis < dimensions; ++axis) {
        const auto variable = domain[axis];
        record.rvar_names.push_back(variable.name());
        record.rvars.push_back(variable);
    }
    reductions_.push_back(std::move(record));
}

void Builder::record_gru(GruRecord record) {
    grus_.push_back(std::move(record));
}

const std::vector<GruRecord>& Builder::grus() const {
    return grus_;
}

void Builder::record_dot(const Halide::Func& output) {
    dots_.push_back(output);
}

const std::vector<Halide::Func>& Builder::dots() const {
    return dots_;
}

std::size_t Builder::consumers(std::string_view name) const {
    const auto found = consumers_.find(name);
    return found == consumers_.end() ? 0 : found->second;
}

bool Builder::is_output(std::string_view name) const {
    return outputs_.contains(name);
}

bool Builder::inline_ok(std::string_view name) const {
    return consumers(name) == 1 && !is_output(name);
}

std::vector<InputBinding>& Builder::input_bindings() {
    return inputs_;
}

const std::vector<InputBinding>& Builder::input_bindings() const {
    return inputs_;
}

std::vector<WeightBinding>& Builder::weight_bindings() {
    return weights_;
}

const std::vector<WeightBinding>& Builder::weight_bindings() const {
    return weights_;
}

const std::vector<ReductionRecord>& Builder::reductions() const {
    return reductions_;
}

std::size_t Builder::tensor_id(std::string_view name) {
    if (const auto found = tensor_ids_.find(name); found != tensor_ids_.end()) {
        return found->second;
    }
    const auto id = next_tensor_id_++;
    tensor_ids_.emplace(std::string(name), id);
    return id;
}

Halide::Func Builder::constant_func(std::string_view name) {
    const auto* initializer = find_initializer(graph_, name);
    if (initializer == nullptr) {
        fail(std::string(name) + ": constant data is not an initializer");
    }
    const auto& values = float_values(*initializer);
    const auto index = graph_.initializer_indices.at(std::string(name));
    Halide::Func function("c" + std::to_string(index));
    if (initializer->shape.empty()) {
        if (values.size() != 1) {
            fail(std::string(name) + ": scalar FLOAT initializer must contain one value");
        }
        define(function, {}, Halide::Expr(values[0]));
    } else {
        const auto parameter = initializer_param(name, WeightLayout::Raw);
        const auto variables = vars(name);
        const std::vector<Halide::Expr> coordinates(variables.begin(), variables.end());
        define(function, variables, call(parameter, coordinates));
    }
    funcs_.emplace(std::string(name), function);
    return function;
}

}
