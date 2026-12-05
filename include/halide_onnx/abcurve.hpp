// Header-only C++20 wrapper over the abcurve C API (abcurve.h). It compiles into the caller, so it is safe in any
// build configuration; only plain C crosses the DLL boundary.
#pragma once

#if (defined(_MSVC_LANG) ? _MSVC_LANG : __cplusplus) < 202002L
#error "halide_onnx/abcurve.hpp needs C++20 (std::span); C and C++17 code can use halide_onnx/abcurve.h directly."
#endif

#include "halide_onnx/abcurve.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace abcurve {

enum class Model {
    Hazard = ABCURVE_MODEL_HAZARD,
    Brake = ABCURVE_MODEL_BRAKE,
    ChoiceSplit = ABCURVE_MODEL_CHOICE_SPLIT,
    Motor = ABCURVE_MODEL_MOTOR,
};

enum class Backend {
    Cpu = ABCURVE_BACKEND_CPU,
    Cuda = ABCURVE_BACKEND_CUDA,
};

using Timings = abcurve_timings;

class Error : public std::runtime_error {
public:
    Error(abcurve_status status, const char* message) : std::runtime_error(message), status_(status) {}
    abcurve_status status() const noexcept { return status_; }

private:
    abcurve_status status_;
};

inline void check(abcurve_status status)
{
    if (status != ABCURVE_OK) {
        throw Error(status, abcurve_last_error());
    }
}

inline std::string_view name(Model model) noexcept
{
    const char* const text = abcurve_model_name(static_cast<abcurve_model>(model));
    return text != nullptr ? text : "";
}

struct TensorInfo {
    std::string_view name;
    std::span<const std::int32_t> shape;
    std::size_t element_count;
};

class Buffers;

class Session {
public:
    Session(Model model, Backend backend)
    {
        check(abcurve_open(static_cast<abcurve_model>(model), static_cast<abcurve_backend>(backend), &handle_));
    }
    ~Session() { abcurve_close(handle_); }
    Session(Session&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    Session& operator=(Session&& other) noexcept
    {
        std::swap(handle_, other.handle_);
        return *this;
    }
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    std::size_t input_count() const noexcept { return abcurve_input_count(handle_); }
    std::size_t output_count() const noexcept { return abcurve_output_count(handle_); }

    TensorInfo input(std::size_t index) const
    {
        abcurve_tensor_info info{};
        check(abcurve_input_info(handle_, index, &info));
        return {info.name, {info.shape, info.rank}, info.element_count};
    }

    TensorInfo output(std::size_t index) const
    {
        abcurve_tensor_info info{};
        check(abcurve_output_info(handle_, index, &info));
        return {info.name, {info.shape, info.rank}, info.element_count};
    }

    // inputs[i] / outputs[i] in model order, each exactly that tensor's element_count floats.
    void run(std::span<const float* const> inputs, std::span<float* const> outputs, Timings* timings = nullptr)
    {
        check(abcurve_run(handle_, inputs.data(), inputs.size(), outputs.data(), outputs.size(), timings));
    }

    // motor.run({coarse, fine, dynamics}, {encoded, coefficients});
    void run(std::initializer_list<const float*> inputs, std::initializer_list<float*> outputs,
             Timings* timings = nullptr)
    {
        check(abcurve_run(handle_, inputs.begin(), inputs.size(), outputs.begin(), outputs.size(), timings));
    }

    void run(Buffers& buffers, Timings* timings = nullptr);

    abcurve_session* native() const noexcept { return handle_; }

private:
    abcurve_session* handle_ = nullptr;
};

// Correctly sized storage for every input and output of a session; run(Buffers&) reuses it without allocating.
class Buffers {
public:
    explicit Buffers(const Session& session)
    {
        std::size_t const inputs = session.input_count();
        std::size_t const outputs = session.output_count();
        inputs_.reserve(inputs);
        input_pointers_.reserve(inputs);
        for (std::size_t i = 0; i < inputs; ++i) {
            input_pointers_.push_back(inputs_.emplace_back(session.input(i).element_count).data());
        }
        outputs_.reserve(outputs);
        output_pointers_.reserve(outputs);
        for (std::size_t i = 0; i < outputs; ++i) {
            output_pointers_.push_back(outputs_.emplace_back(session.output(i).element_count).data());
        }
    }
    // Moving keeps every tensor's storage in place, so the pointer tables stay valid; a copy would not.
    Buffers(Buffers&&) noexcept = default;
    Buffers& operator=(Buffers&&) noexcept = default;
    Buffers(const Buffers&) = delete;
    Buffers& operator=(const Buffers&) = delete;

    std::span<float> input(std::size_t index) { return inputs_.at(index); }
    std::span<const float> output(std::size_t index) const { return outputs_.at(index); }
    std::span<const float* const> input_pointers() const noexcept { return input_pointers_; }
    std::span<float* const> output_pointers() const noexcept { return output_pointers_; }

private:
    std::vector<std::vector<float>> inputs_;
    std::vector<std::vector<float>> outputs_;
    std::vector<const float*> input_pointers_;
    std::vector<float*> output_pointers_;
};

inline void Session::run(Buffers& buffers, Timings* timings)
{
    run(buffers.input_pointers(), buffers.output_pointers(), timings);
}

}
