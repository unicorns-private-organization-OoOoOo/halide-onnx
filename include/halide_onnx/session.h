#pragma once

#include "halide_onnx/compiled_model.h"
#include "halide_onnx/model_keys.h"

#include <cstddef>
#include <string>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

struct halide_dimension_t;

namespace halide_onnx {

struct TensorView {
    TensorSpec spec;
    std::span<const float> values;
};

struct OwnedTensor {
    TensorSpec spec;
    std::unique_ptr<float[]> storage;
    std::size_t element_count = 0;
    TensorView view() const noexcept;
};

struct RunTimings {
    double upload_ms = 0;
    double compute_ms = 0;
    double download_ms = 0;
};

class Session {
public:
    Session(const CompiledModel& model, const std::filesystem::path& weights_path,
            const ModelKeys& keys = embedded_keys());
    ~Session() noexcept;
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    Session(Session&&) = delete;
    Session& operator=(Session&&) = delete;
    std::vector<OwnedTensor> run(std::span<const TensorView> inputs, RunTimings* timings = nullptr);
    void close();

private:
    struct CloseStatus {
        int code;
        const char* stage;
    };

    CloseStatus close_locked() noexcept;
    [[noreturn]] void fail_locked(const std::string& message);
    void clear_host_pointers() noexcept;
    void setup_cuda_arenas();
    void setup_mapped_io() noexcept;
    void release_mapped_io() noexcept;
    void upload_inputs();
    void download_outputs(std::vector<OwnedTensor>& results);

    // One device allocation (and one host staging block) for all inputs, and one for all outputs, so each run
    // moves its inputs and outputs with a single copy each instead of one per tensor.
    struct CudaArena;

    const CompiledModel& model_;
    std::mutex mutex_;
    // Cache-line aligned: tensor offsets in the weights file are multiples of 64 bytes, so every weight tensor starts
    // on a cache line and vector loads never split one (with new[]'s 16-byte alignment, run time varied by heap state).
    struct AlignedFree {
        void operator()(float* data) const noexcept;
    };
    std::unique_ptr<float[], AlignedFree> weights_;
    std::vector<halide_dimension_t> dimensions_;
    std::vector<halide_buffer_t> buffers_;
    std::vector<halide_buffer_t*> arguments_;
    std::vector<std::size_t> element_counts_;
    std::vector<const float*> bound_inputs_;
    bool open_ = false;
    bool gpu_leased_ = false;
    void* cuda_ctx_ = nullptr;
    void* cuda_stream_ = nullptr;
    void* cuda_graph_ = nullptr;
    void* cuda_graph_exec_ = nullptr;
    std::size_t cuda_runs_ = 0;
    bool cuda_graph_disabled_ = false;
    std::unique_ptr<CudaArena> input_arena_;
    std::unique_ptr<CudaArena> output_arena_;
    bool arenas_ready_ = false;
    // Graph runs move inputs/outputs through device-mapped pinned host blocks, copied on the device by a kernel at
    // each end of the captured graph: no driver copy calls per run.
    bool mapped_io_ = false;
    bool mapped_io_tried_ = false;
    void* io_module_ = nullptr;
    void* io_copy_kernel_ = nullptr;
};

}
