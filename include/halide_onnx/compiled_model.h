#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

struct halide_buffer_t;

namespace halide_onnx {

enum class Backend { Cpu, Cuda };

struct TensorSpec {
    std::string_view name;
    std::span<const std::int32_t> shape;
};

struct WeightSpec {
    std::string_view initializer;
    std::span<const std::int32_t> shape;
    std::size_t offset_bytes;
    std::size_t element_count;
};

using Invoke = int (*)(halide_buffer_t* const* inputs,
                      halide_buffer_t* const* weights,
                      halide_buffer_t* const* outputs);

struct CompiledModel {
    std::string_view name;
    Backend backend;
    int cuda_capability;
    std::string_view target;
    std::span<const TensorSpec> inputs;
    std::span<const TensorSpec> outputs;
    std::span<const WeightSpec> weights;
    std::size_t weight_bytes;
    std::array<std::uint8_t, 32> model_sha256;
    std::array<std::uint8_t, 32> weights_sha256;
    std::string_view weights_filename;
    Invoke invoke;
};

}
