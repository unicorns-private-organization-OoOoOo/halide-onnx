#include "halide_onnx/session.h"

#include "halide_onnx/detail/hxm.h"
#include "halide_onnx/detail/sha256.h"

#include <HalideRuntime.h>
#include <HalideRuntimeCuda.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace halide_onnx {
namespace {

constexpr std::size_t max_rank = 255;
constexpr std::size_t max_cuda_rank = 16;

void report_halide_error(void*, const char* message) noexcept
{
    std::fputs(message, stderr);
    std::fputc('\n', stderr);
    std::fflush(stderr);
}

void install_error_handler()
{
    static std::once_flag once;
    std::call_once(once, [] { halide_set_error_handler(report_halide_error); });
}

std::mutex gpu_lease_mutex;
int gpu_lease_users = 0;

void acquire_gpu_lease()
{
    std::lock_guard lock(gpu_lease_mutex);
    ++gpu_lease_users;
}

void release_gpu_lease() noexcept
{
    std::lock_guard lock(gpu_lease_mutex);
    if (--gpu_lease_users == 0) {
        halide_device_release(nullptr, halide_cuda_device_interface());
    }
}

std::string context(const CompiledModel& model)
{
    return std::string(model.name) + (model.backend == Backend::Cuda ? " [cuda]" : " [cpu]");
}

[[noreturn]] void invalid(const CompiledModel& model, const std::string& message)
{
    throw std::invalid_argument(context(model) + ": " + message);
}

std::size_t checked_count(const CompiledModel& model, std::string_view name, std::span<const std::int32_t> shape,
                          bool allow_scalar)
{
    std::size_t const limit = model.backend == Backend::Cuda ? max_cuda_rank : max_rank;
    if ((shape.empty() && !allow_scalar) || shape.size() > limit) {
        invalid(model, "tensor '" + std::string(name) + "' has unsupported rank " + std::to_string(shape.size())
                           + " (limit " + std::to_string(limit) + ")");
    }
    std::int64_t count = 1;
    for (std::int32_t extent : shape) {
        if (extent <= 0) {
            invalid(model, "tensor '" + std::string(name) + "' has a nonpositive extent");
        }
        count *= extent;
        if (count > std::numeric_limits<std::int32_t>::max()) {
            invalid(model, "tensor '" + std::string(name) + "' exceeds int32 indexing");
        }
    }
    return static_cast<std::size_t>(count);
}

}

TensorView OwnedTensor::view() const noexcept
{
    return {spec, {storage.get(), storage ? element_count : 0}};
}

Session::Session(const CompiledModel& model, const std::filesystem::path& weights_path, const ModelKeys& keys)
    : model_(model)
{
    install_error_handler();
    if (model.backend != Backend::Cpu && model.backend != Backend::Cuda) {
        throw std::invalid_argument(std::string(model.name) + ": descriptor has an unknown backend");
    }
    if (model.invoke == nullptr) {
        invalid(model, "descriptor has no invoke entry");
    }
    if ((model.backend == Backend::Cpu) != (model.cuda_capability == 0) || model.cuda_capability < 0) {
        invalid(model, "descriptor backend and CUDA capability disagree");
    }
    if (model.outputs.empty()) {
        invalid(model, "descriptor has no outputs");
    }
    if (model.weights.empty() != (model.weight_bytes == 0) || model.weight_bytes % sizeof(float) != 0) {
        invalid(model, "descriptor weight table and byte size disagree");
    }

    std::size_t const input_count = model.inputs.size();
    std::size_t const weight_count = model.weights.size();
    std::size_t const total = input_count + weight_count + model.outputs.size();
    std::size_t rank_total = 0;
    element_counts_.reserve(total);
    for (const TensorSpec& spec : model.inputs) {
        element_counts_.push_back(checked_count(model, spec.name, spec.shape, false));
        rank_total += spec.shape.size();
    }
    for (const WeightSpec& spec : model.weights) {
        std::size_t const count = checked_count(model, spec.initializer, spec.shape, true);
        if (count != spec.element_count || spec.offset_bytes % sizeof(float) != 0
            || spec.offset_bytes > model.weight_bytes
            || count > (model.weight_bytes - spec.offset_bytes) / sizeof(float)) {
            invalid(model, "weight '" + std::string(spec.initializer) + "' has an invalid layout");
        }
        element_counts_.push_back(count);
        rank_total += spec.shape.size();
    }
    for (const TensorSpec& spec : model.outputs) {
        element_counts_.push_back(checked_count(model, spec.name, spec.shape, false));
        rank_total += spec.shape.size();
    }

    if (model.weight_bytes != 0) {
        std::ifstream file(weights_path, std::ios::binary | std::ios::ate);
        if (!file) {
            invalid(model, "cannot open weights file '" + weights_path.string() + "'");
        }
        std::streamoff const size = file.tellg();
        std::uintmax_t const sealed = detail::hxm_header_bytes + model.weight_bytes + detail::hxm_tag_bytes;
        if (size < 0 || (static_cast<std::uintmax_t>(size) != model.weight_bytes && static_cast<std::uintmax_t>(size) != sealed)) {
            invalid(model, "weights file '" + weights_path.string() + "' has the wrong length");
        }
        std::vector<std::byte> bytes(static_cast<std::size_t>(size));
        file.seekg(0);
        if (!file.read(reinterpret_cast<char*>(bytes.data()), size) || file.peek() != std::ifstream::traits_type::eof()) {
            invalid(model, "failed to read weights file '" + weights_path.string() + "' exactly");
        }
        weights_ = std::make_unique_for_overwrite<float[]>(model.weight_bytes / sizeof(float));
        const std::span<std::byte> plain(reinterpret_cast<std::byte*>(weights_.get()), model.weight_bytes);
        if (detail::is_hxm(bytes)) {
            try {
                detail::hxm_open(bytes, model.model_sha256, keys, plain);
            } catch (const std::exception& error) {
                invalid(model, "weights file '" + weights_path.string() + "': " + error.what());
            }
        } else if (bytes.size() == model.weight_bytes) {
            std::copy(bytes.begin(), bytes.end(), plain.begin());
        } else {
            invalid(model, "weights file '" + weights_path.string() + "' has the wrong length");
        }
        if (detail::sha256(plain) != model.weights_sha256) {
            invalid(model, "weights file '" + weights_path.string() + "' does not match the descriptor hash");
        }
    }

    dimensions_.reserve(rank_total);
    buffers_.resize(total);
    arguments_.reserve(total);
    bound_inputs_.resize(input_count);
    auto bind = [&](std::size_t index, std::span<const std::int32_t> shape) {
        halide_buffer_t& buffer = buffers_[index];
        buffer.type = {halide_type_float, 32, 1};
        buffer.dimensions = static_cast<std::int32_t>(shape.size());
        buffer.dim = dimensions_.data() + dimensions_.size();
        std::int32_t stride = 1;
        for (auto it = shape.rbegin(); it != shape.rend(); ++it) {
            dimensions_.push_back({0, *it, stride, 0});
            stride *= *it;
        }
        arguments_.push_back(&buffer);
    };
    for (std::size_t i = 0; i < input_count; ++i) {
        bind(i, model.inputs[i].shape);
    }
    for (std::size_t i = 0; i < weight_count; ++i) {
        const WeightSpec& spec = model.weights[i];
        bind(input_count + i, spec.shape);
        halide_buffer_t& buffer = buffers_[input_count + i];
        buffer.host = reinterpret_cast<std::uint8_t*>(weights_.get() + spec.offset_bytes / sizeof(float));
        if (model.backend == Backend::Cuda) {
            buffer.set_host_dirty(true);
        }
    }
    for (std::size_t i = 0; i < model.outputs.size(); ++i) {
        bind(input_count + weight_count + i, model.outputs[i].shape);
    }

    if (model.backend == Backend::Cuda) {
        acquire_gpu_lease();
        gpu_leased_ = true;
        int major = 0;
        int minor = 0;
        int const status = halide_cuda_device_interface()->compute_capability(nullptr, &major, &minor);
        int const actual = major * 10 + minor;
        if (status != 0 || actual == 0 || actual < model.cuda_capability) {
            release_gpu_lease();
            gpu_leased_ = false;
            std::string message = context(model) + ": ";
            if (status != 0 || actual == 0) {
                message += "CUDA is unavailable (Halide error code " + std::to_string(status) + ")";
            } else {
                message += "CUDA capability " + std::to_string(model.cuda_capability) + " required, detected "
                         + std::to_string(actual);
            }
            throw std::runtime_error(message);
        }
    }
    open_ = true;
}

Session::~Session() noexcept
{
    try {
        std::lock_guard lock(mutex_);
        CloseStatus const status = close_locked();
        if (status.code != 0) {
            std::fprintf(stderr, "halide_onnx session cleanup: %s failed with Halide error code %d\n", status.stage,
                         status.code);
        }
    } catch (...) {
        std::fputs("halide_onnx session cleanup failed\n", stderr);
    }
}

void Session::clear_host_pointers() noexcept
{
    std::ranges::fill(bound_inputs_, nullptr);
    std::size_t const weight_end = model_.inputs.size() + model_.weights.size();
    for (std::size_t i = 0; i < buffers_.size(); ++i) {
        if (i < model_.inputs.size() || i >= weight_end) {
            buffers_[i].host = nullptr;
            buffers_[i].set_host_dirty(false);
        }
    }
}

Session::CloseStatus Session::close_locked() noexcept
{
    CloseStatus result{0, nullptr};
    if (!open_ && !gpu_leased_) {
        return result;
    }
    open_ = false;
    clear_host_pointers();
    for (halide_buffer_t& buffer : buffers_) {
        if (buffer.device != 0) {
            int const status = halide_device_free(nullptr, &buffer);
            if (status != 0 && result.code == 0) {
                result = {status, "device free"};
            }
        }
        buffer.host = nullptr;
    }
    if (gpu_leased_) {
        gpu_leased_ = false;
        release_gpu_lease();
    }
    weights_.reset();
    return result;
}

void Session::fail_locked(const std::string& message)
{
    CloseStatus const status = close_locked();
    std::string full = context(model_) + ": " + message;
    if (status.code != 0) {
        full += "; cleanup " + std::string(status.stage) + " failed with Halide error code "
              + std::to_string(status.code);
    }
    throw std::runtime_error(full);
}

void Session::close()
{
    std::lock_guard lock(mutex_);
    CloseStatus const status = close_locked();
    if (status.code != 0) {
        throw std::runtime_error(context(model_) + ": " + status.stage + " failed with Halide error code "
                                 + std::to_string(status.code));
    }
}

std::vector<OwnedTensor> Session::run(std::span<const TensorView> inputs, RunTimings* timings)
{
    std::lock_guard lock(mutex_);
    if (!open_) {
        throw std::logic_error(context(model_) + ": session is closed");
    }
    std::size_t const input_count = model_.inputs.size();
    std::size_t const output_base = input_count + model_.weights.size();
    bool const cuda = model_.backend == Backend::Cuda;
    std::vector<OwnedTensor> results;
    try {
        if (inputs.size() != input_count) {
            invalid(model_, "expected " + std::to_string(input_count) + " inputs, received "
                                + std::to_string(inputs.size()));
        }
        for (const TensorView& view : inputs) {
            auto const found = std::ranges::find(model_.inputs, view.spec.name, &TensorSpec::name);
            if (found == model_.inputs.end()) {
                invalid(model_, "unknown input '" + std::string(view.spec.name) + "'");
            }
            std::size_t const index = static_cast<std::size_t>(found - model_.inputs.begin());
            if (bound_inputs_[index] != nullptr) {
                invalid(model_, "duplicate input '" + std::string(view.spec.name) + "'");
            }
            if (!std::ranges::equal(view.spec.shape, found->shape) || view.values.size() != element_counts_[index]
                || view.values.data() == nullptr) {
                invalid(model_, "input '" + std::string(view.spec.name) + "' has the wrong shape or element count");
            }
            bound_inputs_[index] = view.values.data();
        }
        results.reserve(model_.outputs.size());
        for (std::size_t i = 0; i < model_.outputs.size(); ++i) {
            std::size_t const count = element_counts_[output_base + i];
            results.push_back({model_.outputs[i], std::make_unique_for_overwrite<float[]>(count), count});
        }
    } catch (...) {
        clear_host_pointers();
        throw;
    }

    for (std::size_t i = 0; i < input_count; ++i) {
        halide_buffer_t& buffer = buffers_[i];
        buffer.host = reinterpret_cast<std::uint8_t*>(const_cast<float*>(bound_inputs_[i]));
        if (cuda) {
            buffer.set_device_dirty(false);
            buffer.set_host_dirty(true);
        }
    }
    for (std::size_t i = 0; i < results.size(); ++i) {
        halide_buffer_t& buffer = buffers_[output_base + i];
        buffer.host = reinterpret_cast<std::uint8_t*>(results[i].storage.get());
        buffer.set_host_dirty(false);
        buffer.set_device_dirty(false);
    }

    using Clock = std::chrono::steady_clock;
    auto const elapsed_ms = [](Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    auto started = Clock::now();
    if (cuda && timings) {
        for (std::size_t i = 0; i < input_count; ++i) {
            int const copied = halide_copy_to_device(nullptr, &buffers_[i], halide_cuda_device_interface());
            if (copied != 0) {
                fail_locked("copy to device of input '" + std::string(model_.inputs[i].name)
                            + "' failed with Halide error code " + std::to_string(copied));
            }
        }
        timings->upload_ms = elapsed_ms(started);
        started = Clock::now();
    }
    halide_buffer_t* const* const arguments = arguments_.data();
    int status = 0;
    try {
        status = model_.invoke(arguments, arguments + input_count, arguments + output_base);
    } catch (...) {
        CloseStatus const cleanup = close_locked();
        std::string message = context(model_) + ": invoke threw an exception";
        if (cleanup.code != 0) {
            message += "; cleanup " + std::string(cleanup.stage) + " failed with Halide error code "
                     + std::to_string(cleanup.code);
        }
        std::throw_with_nested(std::runtime_error(message));
    }
    if (status != 0) {
        fail_locked("invoke failed with Halide error code " + std::to_string(status));
    }
    if (cuda) {
        for (std::size_t i = output_base; i < buffers_.size(); ++i) {
            if (buffers_[i].device == 0 || !buffers_[i].device_dirty()) {
                fail_locked("output '" + std::string(model_.outputs[i - output_base].name)
                            + "' has no device-write evidence after a successful invoke");
            }
        }
        if (timings) {
            int const synced = halide_device_sync(nullptr, &buffers_[output_base]);
            if (synced != 0) {
                fail_locked("device synchronization failed with Halide error code " + std::to_string(synced));
            }
            timings->compute_ms = elapsed_ms(started);
            started = Clock::now();
        }
        for (std::size_t i = output_base; i < buffers_.size(); ++i) {
            int const copied = halide_copy_to_host(nullptr, &buffers_[i]);
            if (copied != 0) {
                fail_locked("copy to host of output '" + std::string(model_.outputs[i - output_base].name)
                            + "' failed with Halide error code " + std::to_string(copied));
            }
        }
        if (timings) {
            timings->download_ms = elapsed_ms(started);
        }
    } else if (timings) {
        timings->compute_ms = elapsed_ms(started);
    }
    clear_host_pointers();
    return results;
}

}
