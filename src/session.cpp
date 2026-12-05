#include "halide_onnx/session.h"

#include "halide_onnx/detail/hxm.h"
#include "halide_onnx/detail/sha256.h"

#include <HalideRuntime.h>
#include <HalideRuntimeCuda.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>

#ifdef _WIN32
#include <Windows.h>
#endif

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

struct CudaDriverApi {
    bool loaded = false;
    int(__stdcall* cuCtxPushCurrent)(void* ctx) = nullptr;
    int(__stdcall* cuCtxPopCurrent)(void** pctx) = nullptr;
    int(__stdcall* cuStreamCreate)(void** phStream, unsigned int flags) = nullptr;
    int(__stdcall* cuStreamDestroy)(void* hStream) = nullptr;
    int(__stdcall* cuStreamBeginCapture)(void* hStream, int mode) = nullptr;
    int(__stdcall* cuStreamEndCapture)(void* hStream, void** phGraph) = nullptr;
    int(__stdcall* cuGraphInstantiateWithFlags)(void** phGraphExec, void* hGraph, unsigned long long flags) = nullptr;
    int(__stdcall* cuGraphInstantiate)(void** phGraphExec, void* hGraph, void*, char*, std::size_t) = nullptr;
    int(__stdcall* cuGraphLaunch)(void* hGraphExec, void* hStream) = nullptr;
    int(__stdcall* cuGraphExecDestroy)(void* hGraphExec) = nullptr;
    int(__stdcall* cuGraphDestroy)(void* hGraph) = nullptr;
    // Mapped I/O (optional: graph runs fall back to driver copies without them).
    int(__stdcall* cuMemHostAlloc)(void** pp, std::size_t bytesize, unsigned int flags) = nullptr;
    int(__stdcall* cuMemHostGetDevicePointer)(std::uint64_t* pdptr, void* p, unsigned int flags) = nullptr;
    int(__stdcall* cuMemFreeHost)(void* p) = nullptr;
    int(__stdcall* cuModuleLoadData)(void** module, const void* image) = nullptr;
    int(__stdcall* cuModuleUnload)(void* module) = nullptr;
    int(__stdcall* cuModuleGetFunction)(void** hfunc, void* hmod, const char* name) = nullptr;
    int(__stdcall* cuLaunchKernel)(void* f, unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                   unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                   unsigned int sharedMemBytes, void* hStream, void** kernelParams,
                                   void** extra) = nullptr;
    int(__stdcall* cuStreamSynchronize)(void* hStream) = nullptr;
    bool mapped_io() const noexcept {
        return cuMemHostAlloc && cuMemHostGetDevicePointer && cuMemFreeHost && cuModuleLoadData && cuModuleUnload
            && cuModuleGetFunction && cuLaunchKernel && cuStreamSynchronize;
    }
};

// dst[i] = src[i] for i < count; one thread per element.
constexpr const char copy_f32_ptx[] = R"ptx(
.version 6.0
.target sm_50
.address_size 64

.visible .entry halide_onnx_copy_f32(
    .param .u64 dst_param,
    .param .u64 src_param,
    .param .u32 count_param)
{
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .f32 %f<2>;
    .reg .b64 %rd<8>;

    ld.param.u64 %rd1, [dst_param];
    ld.param.u64 %rd2, [src_param];
    ld.param.u32 %r1, [count_param];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.s32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra DONE;
    cvta.to.global.u64 %rd3, %rd1;
    cvta.to.global.u64 %rd4, %rd2;
    mul.wide.u32 %rd5, %r5, 4;
    add.s64 %rd6, %rd4, %rd5;
    ld.global.f32 %f1, [%rd6];
    add.s64 %rd7, %rd3, %rd5;
    st.global.f32 [%rd7], %f1;
DONE:
    ret;
}
)ptx";

const CudaDriverApi& cuda_driver() noexcept
{
    static CudaDriverApi api = [] {
        CudaDriverApi out;
#ifdef _WIN32
        HMODULE mod = GetModuleHandleW(L"nvcuda.dll");
        if (!mod) {
            mod = LoadLibraryW(L"nvcuda.dll");
        }
        if (!mod) {
            return out;
        }
        auto load = [mod](const char* name) { return reinterpret_cast<void*>(GetProcAddress(mod, name)); };
        out.cuCtxPushCurrent = reinterpret_cast<decltype(out.cuCtxPushCurrent)>(load("cuCtxPushCurrent_v2"));
        out.cuCtxPopCurrent = reinterpret_cast<decltype(out.cuCtxPopCurrent)>(load("cuCtxPopCurrent_v2"));
        out.cuStreamCreate = reinterpret_cast<decltype(out.cuStreamCreate)>(load("cuStreamCreate"));
        out.cuStreamDestroy = reinterpret_cast<decltype(out.cuStreamDestroy)>(load("cuStreamDestroy_v2"));
        out.cuStreamBeginCapture = reinterpret_cast<decltype(out.cuStreamBeginCapture)>(load("cuStreamBeginCapture_v2"));
        out.cuStreamEndCapture = reinterpret_cast<decltype(out.cuStreamEndCapture)>(load("cuStreamEndCapture"));
        out.cuGraphInstantiateWithFlags =
            reinterpret_cast<decltype(out.cuGraphInstantiateWithFlags)>(load("cuGraphInstantiateWithFlags"));
        out.cuGraphInstantiate = reinterpret_cast<decltype(out.cuGraphInstantiate)>(load("cuGraphInstantiate_v2"));
        if (!out.cuGraphInstantiate) {
            out.cuGraphInstantiate = reinterpret_cast<decltype(out.cuGraphInstantiate)>(load("cuGraphInstantiate"));
        }
        out.cuGraphLaunch = reinterpret_cast<decltype(out.cuGraphLaunch)>(load("cuGraphLaunch"));
        out.cuGraphExecDestroy = reinterpret_cast<decltype(out.cuGraphExecDestroy)>(load("cuGraphExecDestroy"));
        out.cuGraphDestroy = reinterpret_cast<decltype(out.cuGraphDestroy)>(load("cuGraphDestroy"));
        out.cuMemHostAlloc = reinterpret_cast<decltype(out.cuMemHostAlloc)>(load("cuMemHostAlloc"));
        out.cuMemHostGetDevicePointer =
            reinterpret_cast<decltype(out.cuMemHostGetDevicePointer)>(load("cuMemHostGetDevicePointer_v2"));
        out.cuMemFreeHost = reinterpret_cast<decltype(out.cuMemFreeHost)>(load("cuMemFreeHost"));
        out.cuModuleLoadData = reinterpret_cast<decltype(out.cuModuleLoadData)>(load("cuModuleLoadData"));
        out.cuModuleUnload = reinterpret_cast<decltype(out.cuModuleUnload)>(load("cuModuleUnload"));
        out.cuModuleGetFunction = reinterpret_cast<decltype(out.cuModuleGetFunction)>(load("cuModuleGetFunction"));
        out.cuLaunchKernel = reinterpret_cast<decltype(out.cuLaunchKernel)>(load("cuLaunchKernel"));
        out.cuStreamSynchronize = reinterpret_cast<decltype(out.cuStreamSynchronize)>(load("cuStreamSynchronize"));
        out.loaded = out.cuCtxPushCurrent && out.cuCtxPopCurrent
                  && out.cuStreamCreate && out.cuStreamDestroy
                  && out.cuStreamBeginCapture && out.cuStreamEndCapture
                  && (out.cuGraphInstantiateWithFlags || out.cuGraphInstantiate) && out.cuGraphLaunch
                  && out.cuGraphExecDestroy && out.cuGraphDestroy;
#endif
        return out;
    }();
    return api;
}

thread_local void* tls_cuda_stream = nullptr;
thread_local void* tls_cuda_ctx = nullptr;
halide_cuda_get_stream_t prev_cuda_get_stream = nullptr;

int session_cuda_get_stream(void* user_context, void* ctx, void** stream)
{
    if (ctx != nullptr) {
        tls_cuda_ctx = ctx;
    }
    if (tls_cuda_stream != nullptr) {
        *stream = tls_cuda_stream;
        return 0;
    }
    if (prev_cuda_get_stream != nullptr) {
        return prev_cuda_get_stream(user_context, ctx, stream);
    }
    *stream = nullptr;
    return 0;
}

void install_cuda_stream_hook()
{
    static std::once_flag once;
    std::call_once(once, [] {
        prev_cuda_get_stream = halide_set_cuda_get_stream(session_cuda_get_stream);
        halide_reuse_device_allocations(nullptr, true);
        // Halide's CUDA runtime JIT-compiles every kernel with a 64-register cap unless this is set; the
        // compiler's register-resident schedules (e.g. the GRU recurrence) spill badly under that cap. Lift it to
        // the hardware limit so ptxas allocates naturally, but respect an explicit user setting.
#ifdef _WIN32
        char* existing = nullptr;
        std::size_t length = 0;
        if (_dupenv_s(&existing, &length, "HL_CUDA_JIT_MAX_REGISTERS") == 0 && existing == nullptr) {
            _putenv_s("HL_CUDA_JIT_MAX_REGISTERS", "255");
        }
        std::free(existing);
#else
        setenv("HL_CUDA_JIT_MAX_REGISTERS", "255", 0);
#endif
    });
}

struct ActiveStreamGuard {
    void* prev_stream = nullptr;
    void* prev_ctx = nullptr;
    explicit ActiveStreamGuard(void* stream) noexcept
        : prev_stream(tls_cuda_stream), prev_ctx(tls_cuda_ctx) {
        tls_cuda_stream = stream;
        tls_cuda_ctx = nullptr;
    }
    ~ActiveStreamGuard() {
        tls_cuda_stream = prev_stream;
        tls_cuda_ctx = prev_ctx;
    }
};

struct CudaContextGuard {
    bool pushed = false;
    explicit CudaContextGuard(void* ctx) noexcept {
        if (ctx != nullptr && cuda_driver().loaded) {
            pushed = (cuda_driver().cuCtxPushCurrent(ctx) == 0);
        }
    }
    ~CudaContextGuard() {
        if (pushed) {
            void* popped = nullptr;
            cuda_driver().cuCtxPopCurrent(&popped);
        }
    }
};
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
        halide_cuda_release_unused_device_allocations(nullptr);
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

bool weights_length_ok(const CompiledModel& model, std::uintmax_t size) noexcept
{
    return size == model.weight_bytes
        || size == detail::hxm_header_bytes + model.weight_bytes + detail::hxm_tag_bytes;
}

std::vector<std::byte> read_weights_file(const CompiledModel& model, const std::filesystem::path& weights_path)
{
    if (model.weight_bytes == 0) {
        return {};
    }
    std::ifstream file(weights_path, std::ios::binary | std::ios::ate);
    if (!file) {
        invalid(model, "cannot open weights file '" + weights_path.string() + "'");
    }
    std::streamoff const size = file.tellg();
    if (size < 0 || !weights_length_ok(model, static_cast<std::uintmax_t>(size))) {
        invalid(model, "weights file '" + weights_path.string() + "' has the wrong length");
    }
    std::vector<std::byte> bytes(static_cast<std::size_t>(size));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(bytes.data()), size) || file.peek() != std::ifstream::traits_type::eof()) {
        invalid(model, "failed to read weights file '" + weights_path.string() + "' exactly");
    }
    return bytes;
}

}

TensorView OwnedTensor::view() const noexcept
{
    return {spec, {storage.get(), storage ? element_count : 0}};
}

struct Session::CudaArena {
    halide_buffer_t buffer{};
    halide_dimension_t dim{};
    std::unique_ptr<float[]> staging;
    float* mapped = nullptr;           // device-mapped pinned twin of staging (graph runs)
    std::uint64_t mapped_device = 0;   // its device address
    std::vector<std::size_t> offsets;
    std::size_t first = 0;   // index of the first wrapped tensor in buffers_
    std::size_t wrapped = 0; // tensors currently pointing into this arena
};

constexpr std::align_val_t weights_alignment{64};

void Session::AlignedFree::operator()(float* data) const noexcept
{
    ::operator delete[](data, weights_alignment);
}

Session::Session(const CompiledModel& model, const std::filesystem::path& weights_path, const ModelKeys& keys)
    : Session(model, read_weights_file(model, weights_path), "weights file '" + weights_path.string() + "'", keys)
{
}

Session::Session(const CompiledModel& model, std::span<const std::byte> weights, const ModelKeys& keys)
    : Session(model, weights, "in-memory weight blob", keys)
{
}

Session::Session(const CompiledModel& model, std::span<const std::byte> weights, std::string_view source,
                 const ModelKeys& keys)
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
        if (!weights_length_ok(model, weights.size())) {
            invalid(model, std::string(source) + " has the wrong length");
        }
        weights_.reset(static_cast<float*>(::operator new[](model.weight_bytes, weights_alignment)));
        const std::span<std::byte> plain(reinterpret_cast<std::byte*>(weights_.get()), model.weight_bytes);
        if (weights.size() == model.weight_bytes) {
            std::ranges::copy(weights, plain.begin());
        } else {
            try {
                detail::hxm_open(weights, model.model_sha256, keys, plain);
            } catch (const std::exception& error) {
                invalid(model, std::string(source) + ": " + error.what());
            }
        }
        if (detail::sha256(plain) != model.weights_sha256) {
            invalid(model, std::string(source) + " does not match the descriptor hash");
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
        install_cuda_stream_hook();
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
    {
        CudaContextGuard ctx_guard(cuda_ctx_);
        if (cuda_graph_exec_ != nullptr && cuda_driver().cuGraphExecDestroy) {
            cuda_driver().cuGraphExecDestroy(cuda_graph_exec_);
            cuda_graph_exec_ = nullptr;
        }
        if (cuda_graph_ != nullptr && cuda_driver().cuGraphDestroy) {
            cuda_driver().cuGraphDestroy(cuda_graph_);
            cuda_graph_ = nullptr;
        }
        if (cuda_stream_ != nullptr && cuda_driver().cuStreamDestroy) {
            cuda_driver().cuStreamDestroy(cuda_stream_);
            cuda_stream_ = nullptr;
        }
        release_mapped_io();
    }
    cuda_ctx_ = nullptr;
    cuda_runs_ = 0;
    clear_host_pointers();
    for (CudaArena* arena : {input_arena_.get(), output_arena_.get()}) {
        if (arena == nullptr) {
            continue;
        }
        for (std::size_t i = 0; i < arena->wrapped; ++i) {
            int const status = halide_cuda_detach_device_ptr(nullptr, &buffers_[arena->first + i]);
            if (status != 0 && result.code == 0) {
                result = {status, "device detach"};
            }
        }
        if (arena->buffer.device != 0) {
            int const status = halide_device_free(nullptr, &arena->buffer);
            if (status != 0 && result.code == 0) {
                result = {status, "device free"};
            }
        }
    }
    input_arena_.reset();
    output_arena_.reset();
    arenas_ready_ = false;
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
            buffers_[output_base + i].host = reinterpret_cast<std::uint8_t*>(results.back().storage.get());
        }
    } catch (...) {
        clear_host_pointers();
        throw;
    }
    execute_locked(timings);
    return results;
}

void Session::run_into(std::span<const float* const> inputs, std::span<float* const> outputs, RunTimings* timings)
{
    std::lock_guard lock(mutex_);
    if (!open_) {
        throw std::logic_error(context(model_) + ": session is closed");
    }
    std::size_t const input_count = model_.inputs.size();
    std::size_t const output_base = input_count + model_.weights.size();
    if (inputs.size() != input_count) {
        invalid(model_, "expected " + std::to_string(input_count) + " inputs, received " + std::to_string(inputs.size()));
    }
    if (outputs.size() != model_.outputs.size()) {
        invalid(model_, "expected " + std::to_string(model_.outputs.size()) + " outputs, received "
                            + std::to_string(outputs.size()));
    }
    for (std::size_t i = 0; i < input_count; ++i) {
        if (inputs[i] == nullptr) {
            invalid(model_, "input '" + std::string(model_.inputs[i].name) + "' is null");
        }
    }
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        if (outputs[i] == nullptr) {
            invalid(model_, "output '" + std::string(model_.outputs[i].name) + "' is null");
        }
    }
    std::ranges::copy(inputs, bound_inputs_.begin());
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        buffers_[output_base + i].host = reinterpret_cast<std::uint8_t*>(outputs[i]);
    }
    execute_locked(timings);
}

void Session::execute_locked(RunTimings* timings)
{
    std::size_t const input_count = model_.inputs.size();
    std::size_t const output_base = input_count + model_.weights.size();
    bool const cuda = model_.backend == Backend::Cuda;
    for (std::size_t i = 0; i < input_count; ++i) {
        halide_buffer_t& buffer = buffers_[i];
        buffer.host = reinterpret_cast<std::uint8_t*>(const_cast<float*>(bound_inputs_[i]));
        if (cuda) {
            buffer.set_device_dirty(false);
            buffer.set_host_dirty(true);
        }
    }
    for (std::size_t i = output_base; i < buffers_.size(); ++i) {
        buffers_[i].set_host_dirty(false);
        buffers_[i].set_device_dirty(false);
    }

    ActiveStreamGuard stream_guard(cuda ? cuda_stream_ : nullptr);
    using Clock = std::chrono::steady_clock;
    auto const elapsed_ms = [](Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    halide_buffer_t* const* const arguments = arguments_.data();
    int status = 0;
    bool used_graph = false;
    bool graph_path = cuda && !cuda_graph_disabled_ && cuda_runs_ >= 1 && cuda_ctx_ != nullptr;
    std::optional<CudaContextGuard> ctx_guard;
    if (graph_path) {
        ctx_guard.emplace(cuda_ctx_);
        if (!cuda_driver().loaded) {
            std::fprintf(stderr, "CUDA graph: driver not loaded\n");
            cuda_graph_disabled_ = true;
        } else if (cuda_stream_ == nullptr) {
            int const stream_rc = cuda_driver().cuStreamCreate(&cuda_stream_, 1);
            if (stream_rc == 0 && cuda_stream_ != nullptr) {
                tls_cuda_stream = cuda_stream_;
            } else {
                std::fprintf(stderr, "CUDA graph: cuStreamCreate failed: %d\n", stream_rc);
                cuda_stream_ = nullptr;
                cuda_graph_disabled_ = true;
            }
        }
        graph_path = !cuda_graph_disabled_;
    }
    // Set up on the first run so device handles never change afterwards (the graph also bakes them in).
    if (cuda && !arenas_ready_) {
        setup_cuda_arenas();
    }
    if (graph_path && cuda_graph_exec_ == nullptr && !mapped_io_tried_) {
        setup_mapped_io();
    }
    // Decided once, when the graph is captured: the copy kernels are part of it.
    bool const mapped = graph_path && mapped_io_;
    auto const copy_on_device = [&](std::uint64_t dst, std::uint64_t src, std::int32_t count) {
        if (count == 0) {
            return 0;
        }
        constexpr unsigned int block = 256;
        void* args[] = {&dst, &src, &count};
        return cuda_driver().cuLaunchKernel(io_copy_kernel_, (static_cast<unsigned int>(count) + block - 1) / block, 1,
                                            1, block, 1, 1, 0, cuda_stream_, args, nullptr);
    };
    auto started = Clock::now();
    if (mapped) {
        for (std::size_t i = 0; i < input_count; ++i) {
            std::memcpy(input_arena_->mapped + input_arena_->offsets[i], bound_inputs_[i],
                        element_counts_[i] * sizeof(float));
            buffers_[i].set_host_dirty(false);
            buffers_[i].set_device_dirty(false);
        }
    } else if (cuda) {
        // Uploading up front (also outside the graph path) keeps copies out of the captured pipeline call.
        upload_inputs();
    }
    if (cuda && timings) {
        timings->upload_ms = elapsed_ms(started);
        started = Clock::now();
    }
    if (graph_path) {
        if (cuda_graph_exec_ == nullptr) {
            int const cap_begin = cuda_driver().cuStreamBeginCapture(cuda_stream_, 2);
            if (cap_begin == 0) {
                int copied = 0;
                try {
                    if (mapped) {
                        copied = copy_on_device(halide_cuda_get_device_ptr(nullptr, &input_arena_->buffer),
                                                input_arena_->mapped_device, input_arena_->dim.extent);
                    }
                    if (copied == 0) {
                        status = model_.invoke(arguments, arguments + input_count, arguments + output_base);
                    }
                    if (mapped && copied == 0 && status == 0) {
                        copied = copy_on_device(output_arena_->mapped_device,
                                                halide_cuda_get_device_ptr(nullptr, &output_arena_->buffer),
                                                output_arena_->dim.extent);
                    }
                } catch (...) {
                    void* discarded = nullptr;
                    cuda_driver().cuStreamEndCapture(cuda_stream_, &discarded);
                    if (discarded) cuda_driver().cuGraphDestroy(discarded);
                    throw;
                }
                int const cap_end = cuda_driver().cuStreamEndCapture(cuda_stream_, &cuda_graph_);
                if (cap_end == 0 && copied == 0 && status == 0 && cuda_graph_ != nullptr) {
                    int inst = cuda_driver().cuGraphInstantiateWithFlags
                                   ? cuda_driver().cuGraphInstantiateWithFlags(&cuda_graph_exec_, cuda_graph_, 0)
                                   : cuda_driver().cuGraphInstantiate(&cuda_graph_exec_, cuda_graph_, nullptr, nullptr, 0);
                    if (inst != 0 || cuda_graph_exec_ == nullptr) {
                        std::fprintf(stderr, "CUDA graph instantiate failed: %d\n", inst);
                        cuda_driver().cuGraphDestroy(cuda_graph_);
                        cuda_graph_ = nullptr;
                        cuda_graph_exec_ = nullptr;
                        cuda_graph_disabled_ = true;
                    }
                } else {
                    std::fprintf(stderr, "CUDA graph end capture failed: cap_end=%d copy=%d status=%d\n", cap_end,
                                 copied, status);
                    if (cuda_graph_ != nullptr) {
                        cuda_driver().cuGraphDestroy(cuda_graph_);
                        cuda_graph_ = nullptr;
                    }
                    cuda_graph_disabled_ = true;
                }
            } else {
                std::fprintf(stderr, "CUDA graph begin capture failed: %d\n", cap_begin);
                cuda_graph_disabled_ = true;
            }
        }
        if (!cuda_graph_disabled_ && cuda_graph_exec_ != nullptr) {
            if (cuda_driver().cuGraphLaunch(cuda_graph_exec_, cuda_stream_) == 0) {
                for (std::size_t i = output_base; i < buffers_.size(); ++i) {
                    buffers_[i].set_device_dirty(true);
                }
                used_graph = true;
            } else {
                cuda_graph_disabled_ = true;
            }
        }
    }
    ctx_guard.reset();
    if (mapped && !used_graph) {
        // The graph (and its input copy) did not run: take the driver-copy path for this run.
        upload_inputs();
    }
    if (!used_graph) {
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
    }
    if (cuda) {
        if (cuda_ctx_ == nullptr && tls_cuda_ctx != nullptr) {
            cuda_ctx_ = tls_cuda_ctx;
        }
        ++cuda_runs_;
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
        if (used_graph && mapped) {
            CudaContextGuard sync_guard(cuda_ctx_);
            int const synced = cuda_driver().cuStreamSynchronize(cuda_stream_);
            if (synced != 0) {
                fail_locked("stream synchronization failed with CUDA error " + std::to_string(synced));
            }
            for (std::size_t i = output_base; i < buffers_.size(); ++i) {
                std::memcpy(buffers_[i].host, output_arena_->mapped + output_arena_->offsets[i - output_base],
                            element_counts_[i] * sizeof(float));
                buffers_[i].set_device_dirty(false);
            }
        } else {
            download_outputs();
        }
        if (timings) {
            timings->download_ms = elapsed_ms(started);
        }
    } else if (timings) {
        timings->compute_ms = elapsed_ms(started);
    }
    clear_host_pointers();
}

void Session::setup_cuda_arenas()
{
    // 64 floats = 256 bytes keeps every tensor at least as aligned as a standalone device allocation would be.
    constexpr std::size_t alignment = 64;
    auto build = [this](std::unique_ptr<CudaArena>& slot, std::size_t first, std::size_t count) {
        slot = std::make_unique<CudaArena>();
        CudaArena& arena = *slot;
        arena.first = first;
        std::size_t total = 0;
        for (std::size_t i = 0; i < count; ++i) {
            arena.offsets.push_back(total);
            total += (element_counts_[first + i] + alignment - 1) / alignment * alignment;
        }
        arena.staging = std::make_unique<float[]>(total);
        arena.dim = {0, static_cast<std::int32_t>(total), 1, 0};
        arena.buffer.type = {halide_type_float, 32, 1};
        arena.buffer.dimensions = 1;
        arena.buffer.dim = &arena.dim;
        arena.buffer.host = reinterpret_cast<std::uint8_t*>(arena.staging.get());
        int const allocated = halide_device_malloc(nullptr, &arena.buffer, halide_cuda_device_interface());
        if (allocated != 0) {
            fail_locked("device allocation of the I/O arena failed with Halide error code " + std::to_string(allocated));
        }
        std::uint64_t const base = halide_cuda_get_device_ptr(nullptr, &arena.buffer);
        for (std::size_t i = 0; i < count; ++i) {
            halide_buffer_t& buffer = buffers_[first + i];
            if (buffer.device != 0) {
                int const freed = halide_device_free(nullptr, &buffer);
                if (freed != 0) {
                    fail_locked("device free failed with Halide error code " + std::to_string(freed));
                }
            }
            int const wrapped = halide_cuda_wrap_device_ptr(nullptr, &buffer, base + arena.offsets[i] * sizeof(float));
            if (wrapped != 0) {
                fail_locked("wrapping an I/O arena slice failed with Halide error code " + std::to_string(wrapped));
            }
            arena.wrapped = i + 1;
        }
    };
    std::size_t const input_count = model_.inputs.size();
    arenas_ready_ = true;
    build(input_arena_, 0, input_count);
    build(output_arena_, input_count + model_.weights.size(), model_.outputs.size());
}

void Session::setup_mapped_io() noexcept
{
    // Called with the session context current. Best effort: without it graph runs keep the driver copies.
    mapped_io_tried_ = true;
    auto const& driver = cuda_driver();
    if (!arenas_ready_ || !driver.mapped_io()) {
        return;
    }
    if (driver.cuModuleLoadData(&io_module_, copy_f32_ptx) != 0
        || driver.cuModuleGetFunction(&io_copy_kernel_, io_module_, "halide_onnx_copy_f32") != 0) {
        release_mapped_io();
        return;
    }
    constexpr unsigned int devicemap = 0x02; // CU_MEMHOSTALLOC_DEVICEMAP
    for (CudaArena* arena : {input_arena_.get(), output_arena_.get()}) {
        void* host = nullptr;
        std::size_t const bytes = std::max<std::size_t>(arena->dim.extent, 1) * sizeof(float);
        if (driver.cuMemHostAlloc(&host, bytes, devicemap) != 0 || host == nullptr) {
            release_mapped_io();
            return;
        }
        arena->mapped = static_cast<float*>(host);
        if (driver.cuMemHostGetDevicePointer(&arena->mapped_device, host, 0) != 0) {
            release_mapped_io();
            return;
        }
    }
    mapped_io_ = true;
}

void Session::release_mapped_io() noexcept
{
    // Called with the session context current.
    auto const& driver = cuda_driver();
    for (CudaArena* arena : {input_arena_.get(), output_arena_.get()}) {
        if (arena != nullptr && arena->mapped != nullptr) {
            driver.cuMemFreeHost(arena->mapped);
            arena->mapped = nullptr;
            arena->mapped_device = 0;
        }
    }
    if (io_module_ != nullptr) {
        driver.cuModuleUnload(io_module_);
        io_module_ = nullptr;
    }
    io_copy_kernel_ = nullptr;
    mapped_io_ = false;
}

void Session::upload_inputs()
{
    std::size_t const input_count = model_.inputs.size();
    if (!arenas_ready_) {
        for (std::size_t i = 0; i < input_count; ++i) {
            int const copied = halide_copy_to_device(nullptr, &buffers_[i], halide_cuda_device_interface());
            if (copied != 0) {
                fail_locked("copy to device of input '" + std::string(model_.inputs[i].name)
                            + "' failed with Halide error code " + std::to_string(copied));
            }
        }
        return;
    }
    for (std::size_t i = 0; i < input_count; ++i) {
        std::memcpy(input_arena_->staging.get() + input_arena_->offsets[i], bound_inputs_[i],
                    element_counts_[i] * sizeof(float));
    }
    input_arena_->buffer.set_host_dirty(true);
    int const copied = halide_copy_to_device(nullptr, &input_arena_->buffer, halide_cuda_device_interface());
    if (copied != 0) {
        fail_locked("copy to device of the inputs failed with Halide error code " + std::to_string(copied));
    }
    for (std::size_t i = 0; i < input_count; ++i) {
        buffers_[i].set_host_dirty(false);
        buffers_[i].set_device_dirty(false);
    }
}

void Session::download_outputs()
{
    std::size_t const output_base = model_.inputs.size() + model_.weights.size();
    if (!arenas_ready_) {
        for (std::size_t i = output_base; i < buffers_.size(); ++i) {
            int const copied = halide_copy_to_host(nullptr, &buffers_[i]);
            if (copied != 0) {
                fail_locked("copy to host of output '" + std::string(model_.outputs[i - output_base].name)
                            + "' failed with Halide error code " + std::to_string(copied));
            }
        }
        return;
    }
    output_arena_->buffer.set_host_dirty(false);
    output_arena_->buffer.set_device_dirty(true);
    int const copied = halide_copy_to_host(nullptr, &output_arena_->buffer);
    if (copied != 0) {
        fail_locked("copy to host of the outputs failed with Halide error code " + std::to_string(copied));
    }
    for (std::size_t i = output_base; i < buffers_.size(); ++i) {
        std::memcpy(buffers_[i].host, output_arena_->staging.get() + output_arena_->offsets[i - output_base],
                    element_counts_[i] * sizeof(float));
        buffers_[i].set_device_dirty(false);
    }
}

}

extern "C" void halide_onnx_ensure_cuda_hook()
{
    halide_onnx::install_cuda_stream_hook();
}
