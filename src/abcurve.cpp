#include "halide_onnx/abcurve.h"

#include "halide_onnx/session.h"

#include "abcurve_brake_cpu.model.h"
#include "abcurve_brake_cuda.model.h"
#include "abcurve_choice_split_cpu.model.h"
#include "abcurve_choice_split_cuda.model.h"
#include "abcurve_hazard_cpu.model.h"
#include "abcurve_hazard_cuda.model.h"
#include "abcurve_motor_cpu.model.h"
#include "abcurve_motor_cuda.model.h"

#include <cstddef>
#include <exception>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <Windows.h>

extern "C" IMAGE_DOS_HEADER __ImageBase;

namespace {

using halide_onnx::CompiledModel;

struct Entry {
    const char* name;
    const CompiledModel& (*cpu)() noexcept;
    const CompiledModel& (*cuda)() noexcept;
};

// Indexed by abcurve_model.
constexpr Entry entries[ABCURVE_MODEL_COUNT] = {
    {"hazard", halide_onnx::models::abcurve_hazard_cpu, halide_onnx::models::abcurve_hazard_cuda},
    {"brake", halide_onnx::models::abcurve_brake_cpu, halide_onnx::models::abcurve_brake_cuda},
    {"choice_split", halide_onnx::models::abcurve_choice_split_cpu, halide_onnx::models::abcurve_choice_split_cuda},
    {"motor", halide_onnx::models::abcurve_motor_cpu, halide_onnx::models::abcurve_motor_cuda},
};

thread_local std::string last_error;

abcurve_status fail(abcurve_status status, const char* message) noexcept
{
    try {
        last_error = message;
    } catch (...) {
        last_error.clear();
    }
    return status;
}

// The build embeds each weight blob as an RCDATA resource named after its stem: the weights file name up to its
// first '.', e.g. abcurve_motor_cuda.
std::span<const std::byte> embedded_weights(const CompiledModel& model)
{
    if (model.weight_bytes == 0) {
        return {};
    }
    std::string_view const file = model.weights_filename;
    std::string const stem(file.substr(0, file.find('.')));
    HMODULE const module = reinterpret_cast<HMODULE>(&__ImageBase);
    HRSRC const resource = FindResourceA(module, stem.c_str(), MAKEINTRESOURCEA(10) /* RT_RCDATA */);
    HGLOBAL const loaded = resource != nullptr ? LoadResource(module, resource) : nullptr;
    const void* const data = loaded != nullptr ? LockResource(loaded) : nullptr;
    if (data == nullptr) {
        throw std::runtime_error("abcurve.dll has no embedded weights named " + stem);
    }
    return {static_cast<const std::byte*>(data), SizeofResource(module, resource)};
}

abcurve_status tensor_info(const abcurve_session* session, std::size_t index, bool output,
                           abcurve_tensor_info* out_info) noexcept;

}

struct abcurve_session {
    explicit abcurve_session(const CompiledModel& compiled)
        : model(compiled), session(compiled, embedded_weights(compiled))
    {
        names.reserve(model.inputs.size() + model.outputs.size());
        for (const auto& spec : model.inputs) {
            names.emplace_back(spec.name);
        }
        for (const auto& spec : model.outputs) {
            names.emplace_back(spec.name);
        }
    }

    const CompiledModel& model;
    halide_onnx::Session session;
    std::vector<std::string> names; // NUL-terminated tensor names: inputs, then outputs
};

namespace {

abcurve_status tensor_info(const abcurve_session* session, std::size_t index, bool output,
                           abcurve_tensor_info* out_info) noexcept
{
    if (session == nullptr || out_info == nullptr) {
        return fail(ABCURVE_INVALID_ARGUMENT, "session or info pointer is null");
    }
    auto const specs = output ? session->model.outputs : session->model.inputs;
    if (index >= specs.size()) {
        return fail(ABCURVE_INVALID_ARGUMENT, output ? "output index out of range" : "input index out of range");
    }
    const auto& spec = specs[index];
    std::size_t count = 1;
    for (std::int32_t const extent : spec.shape) {
        count *= static_cast<std::size_t>(extent);
    }
    std::size_t const name_index = (output ? session->model.inputs.size() : 0) + index;
    *out_info = {session->names[name_index].c_str(), spec.shape.data(), spec.shape.size(), count};
    return ABCURVE_OK;
}

}

extern "C" {

uint32_t abcurve_abi_version(void)
{
    return ABCURVE_ABI_VERSION;
}

const char* abcurve_model_name(abcurve_model model)
{
    return static_cast<unsigned>(model) < ABCURVE_MODEL_COUNT ? entries[model].name : nullptr;
}

abcurve_status abcurve_open(abcurve_model model, abcurve_backend backend, abcurve_session** out_session)
{
    if (out_session == nullptr) {
        return fail(ABCURVE_INVALID_ARGUMENT, "out_session is null");
    }
    *out_session = nullptr;
    if (static_cast<unsigned>(model) >= ABCURVE_MODEL_COUNT) {
        return fail(ABCURVE_INVALID_ARGUMENT, "unknown abcurve_model");
    }
    if (backend != ABCURVE_BACKEND_CPU && backend != ABCURVE_BACKEND_CUDA) {
        return fail(ABCURVE_INVALID_ARGUMENT, "unknown abcurve_backend");
    }
    const Entry& entry = entries[model];
    try {
        *out_session = new abcurve_session((backend == ABCURVE_BACKEND_CUDA ? entry.cuda : entry.cpu)());
        return ABCURVE_OK;
    } catch (const std::exception& error) {
        return fail(ABCURVE_ERROR, error.what());
    } catch (...) {
        return fail(ABCURVE_ERROR, "unknown failure while opening the session");
    }
}

void abcurve_close(abcurve_session* session)
{
    delete session;
}

size_t abcurve_input_count(const abcurve_session* session)
{
    return session != nullptr ? session->model.inputs.size() : 0;
}

size_t abcurve_output_count(const abcurve_session* session)
{
    return session != nullptr ? session->model.outputs.size() : 0;
}

abcurve_status abcurve_input_info(const abcurve_session* session, size_t index, abcurve_tensor_info* out_info)
{
    return tensor_info(session, index, false, out_info);
}

abcurve_status abcurve_output_info(const abcurve_session* session, size_t index, abcurve_tensor_info* out_info)
{
    return tensor_info(session, index, true, out_info);
}

abcurve_status abcurve_run(abcurve_session* session, const float* const* inputs, size_t input_count,
                           float* const* outputs, size_t output_count, abcurve_timings* timings)
{
    if (session == nullptr) {
        return fail(ABCURVE_INVALID_ARGUMENT, "session is null");
    }
    if ((inputs == nullptr && input_count != 0) || (outputs == nullptr && output_count != 0)) {
        return fail(ABCURVE_INVALID_ARGUMENT, "tensor pointer table is null");
    }
    try {
        halide_onnx::RunTimings measured;
        session->session.run_into({inputs, input_count}, {outputs, output_count},
                                  timings != nullptr ? &measured : nullptr);
        if (timings != nullptr) {
            *timings = {measured.upload_ms, measured.compute_ms, measured.download_ms};
        }
        return ABCURVE_OK;
    } catch (const std::invalid_argument& error) {
        return fail(ABCURVE_INVALID_ARGUMENT, error.what());
    } catch (const std::exception& error) {
        return fail(ABCURVE_ERROR, error.what());
    } catch (...) {
        return fail(ABCURVE_ERROR, "unknown failure during the run");
    }
}

const char* abcurve_last_error(void)
{
    return last_error.c_str();
}

}
