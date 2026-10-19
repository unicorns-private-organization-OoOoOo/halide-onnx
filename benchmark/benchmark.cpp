#include "video_reader.h"

#include "halide_onnx/image.h"
#include "halide_onnx/session.h"
#include "halide_onnx/yunet.h"

#include "yunet_cpu.model.h"
#include "yunet_cuda.model.h"

#if HALIDE_ONNX_BENCHMARK_DEPTH >= 4
#include "yunet_profile_cpu.model.h"
#include "yunet_profile_cuda.model.h"
#include <HalideRuntime.h>
#endif

#if HALIDE_ONNX_BENCHMARK_DEPTH >= 5
#include "halide_onnx/compiler/emit_ir.h"
#endif

#include <windows.h>
#include <psapi.h>
#if HALIDE_ONNX_BENCHMARK_DEPTH >= 3
#include <dxgi1_4.h>
#include <wrl/client.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

namespace {

namespace fs = std::filesystem;
using namespace halide_onnx;
using Clock = std::chrono::steady_clock;

constexpr int depth = HALIDE_ONNX_BENCHMARK_DEPTH;

constexpr const char* usage =
    "Usage: halide_onnx_benchmark [--media PATH] [--backend cpu|cuda|both] [--frames N] [--warmup N]\n"
    "                             [--decode-threads N] [--score-threshold VALUE] [--node-iterations N]\n"
    "                             [--pipelined 0|1] [--hw-decode 0|1]\n"
    "--decode-threads 0 lets FFmpeg pick (default). --hw-decode 1 decodes on NVDEC and downloads NV12 frames.\n"
    "Runs YuNet over every decoded video frame (or the first N after warmup) on each backend.\n"
    "Detail is fixed at build time by BENCHMARK_DEPTH (0..5):\n"
    "  0 end-to-end FPS            1 per-stage latency statistics\n"
    "  2 upload/compute/download   3 memory, GPU memory and CPU utilisation\n"
    "  4 Halide profiler per Func  5 per-ONNX-node isolated JIT timing\n";

struct Options {
    fs::path media = HALIDE_ONNX_BENCHMARK_MEDIA;
    std::vector<Backend> backends{Backend::Cpu, Backend::Cuda};
    std::size_t frames = 0;
    std::size_t warmup = 5;
    int decode_threads = 0;
    bool hw_decode = false;
    double confidence = DetectorOptions{}.confidence;
    std::size_t node_iterations = 20;
    bool pipelined = false;
};

std::size_t parse_count(std::wstring_view text, const char* option)
{
    std::size_t value = 0;
    if (text.empty())
        throw std::invalid_argument(std::string(option) + " requires a non-negative integer");
    for (wchar_t c : text) {
        if (c < L'0' || c > L'9' || value > 100'000'000)
            throw std::invalid_argument(std::string(option) + " requires a non-negative integer");
        value = value * 10 + static_cast<std::size_t>(c - L'0');
    }
    return value;
}

Options parse_options(int argc, wchar_t** argv)
{
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::wstring_view arg = argv[i];
        if (i + 1 >= argc)
            throw std::invalid_argument("missing value or unknown option");
        const std::wstring_view value = argv[++i];
        if (arg == L"--media") {
            options.media = fs::absolute(fs::path(value));
        } else if (arg == L"--backend") {
            if (value == L"cpu")
                options.backends = {Backend::Cpu};
            else if (value == L"cuda")
                options.backends = {Backend::Cuda};
            else if (value != L"both")
                throw std::invalid_argument("--backend must be cpu, cuda or both");
        } else if (arg == L"--frames") {
            options.frames = parse_count(value, "--frames");
        } else if (arg == L"--warmup") {
            options.warmup = parse_count(value, "--warmup");
        } else if (arg == L"--decode-threads") {
            options.decode_threads = static_cast<int>(std::min<std::size_t>(parse_count(value, "--decode-threads"), 64));
        } else if (arg == L"--pipelined") {
            options.pipelined = parse_count(value, "--pipelined") != 0;
        } else if (arg == L"--hw-decode") {
            options.hw_decode = parse_count(value, "--hw-decode") != 0;
        } else if (arg == L"--node-iterations") {
            options.node_iterations = std::max<std::size_t>(parse_count(value, "--node-iterations"), 1);
        } else if (arg == L"--score-threshold") {
            options.confidence = std::stod(std::wstring(value));
            if (!std::isfinite(options.confidence) || options.confidence < 0 || options.confidence > 1)
                throw std::invalid_argument("--score-threshold must be in [0,1]");
        } else {
            throw std::invalid_argument("unknown option");
        }
    }
    return options;
}

fs::path executable_directory()
{
    std::wstring buffer(32768, L'\0');
    const DWORD length = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    if (length == 0 || length >= buffer.size())
        throw std::runtime_error("GetModuleFileNameW failed");
    buffer.resize(length);
    return fs::path(buffer).parent_path();
}

const char* backend_name(Backend backend)
{
    return backend == Backend::Cuda ? "cuda" : "cpu";
}

double since_ms(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Series {
    std::vector<double> values;

    void add(double value) { values.push_back(value); }

    void print(const char* label) const
    {
        if (values.empty())
            return;
        std::vector<double> sorted = values;
        std::ranges::sort(sorted);
        double sum = 0;
        for (double v : sorted)
            sum += v;
        auto at = [&](double q) { return sorted[static_cast<std::size_t>(q * static_cast<double>(sorted.size() - 1) + 0.5)]; };
        std::printf("  %-12s mean %9.3f  p50 %9.3f  p95 %9.3f  p99 %9.3f  max %9.3f ms\n", label,
                    sum / static_cast<double>(sorted.size()), at(0.5), at(0.95), at(0.99), sorted.back());
    }
};

struct Resources {
    std::uint64_t peak_private = 0;
    std::uint64_t peak_working_set = 0;
    std::uint64_t gpu_before = 0;
    std::uint64_t gpu_peak = 0;
    std::uint64_t gpu_after = 0;
    double cpu_ms = 0;
};

#if HALIDE_ONNX_BENCHMARK_DEPTH >= 3
class GpuMemory {
public:
    GpuMemory()
    {
        Microsoft::WRL::ComPtr<IDXGIFactory4> factory;
        if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))))
            return;
        Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
        for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
            DXGI_ADAPTER_DESC1 desc{};
            if (SUCCEEDED(adapter->GetDesc1(&desc)) && desc.VendorId == 0x10DE && SUCCEEDED(adapter.As(&adapter_)))
                return;
        }
    }

    std::uint64_t usage() const
    {
        DXGI_QUERY_VIDEO_MEMORY_INFO info{};
        if (!adapter_ || FAILED(adapter_->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info)))
            return 0;
        return info.CurrentUsage;
    }

private:
    Microsoft::WRL::ComPtr<IDXGIAdapter3> adapter_;
};

double process_cpu_ms()
{
    FILETIME created, exited, kernel, user;
    GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user);
    auto value = [](FILETIME t) { return (static_cast<std::uint64_t>(t.dwHighDateTime) << 32) | t.dwLowDateTime; };
    return static_cast<double>(value(kernel) + value(user)) / 10'000.0;
}
#endif

void sample_memory(Resources& resources, [[maybe_unused]] const void* gpu)
{
#if HALIDE_ONNX_BENCHMARK_DEPTH >= 3
    PROCESS_MEMORY_COUNTERS_EX counters{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters), sizeof(counters))) {
        resources.peak_private = std::max<std::uint64_t>(resources.peak_private, counters.PrivateUsage);
        resources.peak_working_set = std::max<std::uint64_t>(resources.peak_working_set, counters.PeakWorkingSetSize);
    }
    resources.gpu_peak = std::max(resources.gpu_peak, static_cast<const GpuMemory*>(gpu)->usage());
#else
    (void)resources;
#endif
}

struct PassResult {
    std::size_t frames = 0;
    std::size_t detections = 0;
    double wall_ms = 0;
    double first_frame_ms = 0;
    int width = 0;
    int height = 0;
    double source_fps = 0;
    Series decode, convert, preprocess, inference, post, total, upload, compute, download;
    Resources resources;
};

PassResult run_pass(const CompiledModel& model, const fs::path& weights, const Options& options)
{
    PassResult result;
#if HALIDE_ONNX_BENCHMARK_DEPTH >= 3
    GpuMemory gpu;
    result.resources.gpu_before = gpu.usage();
    const double cpu_start = process_cpu_ms();
    const void* gpu_handle = &gpu;
#else
    const void* gpu_handle = nullptr;
#endif
    benchmark::VideoReader reader(options.media, options.decode_threads, options.hw_decode);
    result.width = reader.width();
    result.height = reader.height();
    result.source_fps = reader.frame_rate();
    BgrConverter converter;
    Session session(model, weights);
    DetectorOptions detector;
    detector.confidence = options.confidence;
    RunTimings timings;
    std::vector<TensorView> views;
    Clock::time_point measured_start;
    for (std::size_t index = 0;; ++index) {
        if (index == options.warmup)
            measured_start = Clock::now();
        if (options.frames != 0 && index >= options.warmup + options.frames)
            break;
        const auto frame_start = Clock::now();
        const AVFrame* frame = reader.next();
        if (!frame)
            break;
        const double decode_ms = since_ms(frame_start);
        auto stage = Clock::now();
        const BgrImage image = converter.convert(*frame);
        const double convert_ms = since_ms(stage);
        stage = Clock::now();
        const OwnedTensor input = preprocess_yunet(image.view(), model.inputs[0]);
        const double preprocess_ms = since_ms(stage);
        stage = Clock::now();
        const TensorView input_view = input.view();
        const auto outputs = session.run({&input_view, 1}, depth >= 2 ? &timings : nullptr);
        const double inference_ms = since_ms(stage);
        stage = Clock::now();
        views.clear();
        for (const auto& output : outputs)
            views.push_back(output.view());
        const auto detections = decode_yunet(views, image.width(), image.height(), detector);
        const double post_ms = since_ms(stage);
        const double total_ms = since_ms(frame_start);
        if (index == 0)
            result.first_frame_ms = total_ms;
        if (index < options.warmup)
            continue;
        ++result.frames;
        result.detections += detections.size();
        result.decode.add(decode_ms);
        result.convert.add(convert_ms);
        result.preprocess.add(preprocess_ms);
        result.inference.add(inference_ms);
        result.post.add(post_ms);
        result.total.add(total_ms);
        if (depth >= 2) {
            if (model.backend == Backend::Cuda)
                result.upload.add(timings.upload_ms);
            result.compute.add(timings.compute_ms);
            if (model.backend == Backend::Cuda)
                result.download.add(timings.download_ms);
        }
        if (depth >= 3)
            sample_memory(result.resources, gpu_handle);
    }
    if (result.frames != 0)
        result.wall_ms = since_ms(measured_start);
    session.close();
#if HALIDE_ONNX_BENCHMARK_DEPTH >= 3
    result.resources.cpu_ms = process_cpu_ms() - cpu_start;
    result.resources.gpu_after = gpu.usage();
#endif
    return result;
}

void report_pass(const CompiledModel& model, const PassResult& result)
{
    std::printf("\n[%s] %s: %dx%d source %.3f fps, %zu measured frames, %zu detections\n", backend_name(model.backend),
                std::string(model.name).c_str(), result.width, result.height, result.source_fps, result.frames,
                result.detections);
    if (result.frames == 0) {
        std::printf("  no frames measured (warmup consumed every frame)\n");
        return;
    }
    const double inference_sum = [&] {
        double sum = 0;
        for (double v : result.inference.values)
            sum += v;
        return sum;
    }();
    std::printf("  end-to-end   %.2f fps (%.3f ms/frame)\n", 1000.0 * static_cast<double>(result.frames) / result.wall_ms,
                result.wall_ms / static_cast<double>(result.frames));
    std::printf("  inference    %.2f fps\n", 1000.0 * static_cast<double>(result.frames) / inference_sum);
    if (depth >= 1) {
        std::printf("  first frame  %.3f ms (cold, excluded)\n", result.first_frame_ms);
        result.decode.print("decode");
        result.convert.print("to-bgr");
        result.preprocess.print("preprocess");
        result.inference.print("inference");
        result.post.print("decode+nms");
        result.total.print("frame");
    }
    if (depth >= 2) {
        result.upload.print("upload");
        result.compute.print("compute");
        result.download.print("download");
    }
    if (depth >= 3) {
        const auto& r = result.resources;
        std::printf("  memory       private peak %.1f MiB, working set peak %.1f MiB\n",
                    static_cast<double>(r.peak_private) / 1048576.0, static_cast<double>(r.peak_working_set) / 1048576.0);
        std::printf("  gpu memory   before %.1f MiB, peak %.1f MiB, after close %.1f MiB (process-local, DXGI)\n",
                    static_cast<double>(r.gpu_before) / 1048576.0, static_cast<double>(r.gpu_peak) / 1048576.0,
                    static_cast<double>(r.gpu_after) / 1048576.0);
        std::printf("  cpu          %.2f cores average over the pass\n", r.cpu_ms / (result.wall_ms + result.first_frame_ms));
    }
}

#if HALIDE_ONNX_BENCHMARK_DEPTH >= 4
struct FuncLabel {
    std::size_t node = 0;
    std::string op;
    std::string name;
};

std::map<std::string, FuncLabel, std::less<>> read_labels(const fs::path& path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("cannot open Func labels " + path.string());
    std::map<std::string, FuncLabel, std::less<>> labels;
    for (std::string line; std::getline(file, line);) {
        const auto a = line.find('\t');
        const auto b = line.find('\t', a + 1);
        const auto c = line.find('\t', b + 1);
        if (a == std::string::npos || b == std::string::npos || c == std::string::npos)
            throw std::runtime_error("malformed Func label line in " + path.string());
        labels[line.substr(0, a)] = {std::stoull(line.substr(a + 1, b - a - 1)), line.substr(b + 1, c - b - 1),
                                     line.substr(c + 1)};
    }
    return labels;
}

void report_profile(Backend backend, const fs::path& labels_path)
{
    const auto labels = read_labels(labels_path);
    struct Row {
        double ms = 0;
        std::string op;
        std::string name;
    };
    std::map<std::size_t, Row> nodes;
    std::map<std::string, double> ops;
    std::vector<std::pair<std::string, double>> unmapped;
    double pipeline_ms = 0;
    int runs = 0;
    halide_profiler_state* state = halide_profiler_get_state();
    halide_profiler_lock(state);
    for (auto* p = state->pipelines; p; p = static_cast<halide_profiler_pipeline_stats*>(p->next)) {
        if (p->runs == 0)
            continue;
        runs = p->runs;
        pipeline_ms += static_cast<double>(p->time) / 1e6 / p->runs;
        for (int i = 0; i < p->num_funcs; ++i) {
            const auto& f = p->funcs[i];
            const double ms = static_cast<double>(f.time) / 1e6 / p->runs;
            if (ms <= 0)
                continue;
            if (const auto found = labels.find(std::string_view(f.name)); found != labels.end()) {
                auto& row = nodes[found->second.node];
                row.ms += ms;
                row.op = found->second.op;
                row.name = found->second.name;
                ops[found->second.op] += ms;
            } else {
                unmapped.emplace_back(f.name, ms);
            }
        }
    }
    halide_profiler_unlock(state);
    halide_profiler_reset();
    std::printf("\n[%s] Halide sampling profiler: %d runs, %.3f ms/run inside the pipeline\n", backend_name(backend),
                runs, pipeline_ms);
    if (backend == Backend::Cuda)
        std::printf("  note: GPU kernels are asynchronous; samples land on the Func that waits, see depth 5 for isolated kernels\n");
    std::vector<std::pair<std::string, double>> by_op(ops.begin(), ops.end());
    std::ranges::sort(by_op, std::greater<>{}, &std::pair<std::string, double>::second);
    for (const auto& [op, ms] : by_op)
        std::printf("  %-10s %9.3f ms/run  %5.1f%%\n", op.c_str(), ms, 100.0 * ms / pipeline_ms);
    std::vector<std::pair<std::size_t, Row>> rows(nodes.begin(), nodes.end());
    std::ranges::sort(rows, std::greater<>{}, [](const auto& r) { return r.second.ms; });
    for (const auto& [index, row] : rows)
        std::printf("  node %3zu %-10s %9.3f ms/run  %s\n", index, row.op.c_str(), row.ms, row.name.c_str());
    for (const auto& [name, ms] : unmapped)
        std::printf("  func %-24s %9.3f ms/run  (no ONNX node)\n", name.c_str(), ms);
}
#endif

#if HALIDE_ONNX_BENCHMARK_DEPTH >= 5
compiler::Graph node_graph(const compiler::Graph& full, const compiler::Node& node)
{
    compiler::Graph graph;
    graph.source = full.source;
    graph.name = node.name;
    graph.ir_version = full.ir_version;
    graph.opset = full.opset;
    for (const auto& name : node.inputs) {
        if (name.empty())
            continue;
        if (const auto* initializer = compiler::find_initializer(full, name)) {
            if (std::ranges::find(graph.initializers, name, &compiler::Initializer::name) == graph.initializers.end())
                graph.initializers.push_back(*initializer);
        } else if (std::ranges::find(graph.inputs, name) == graph.inputs.end()) {
            graph.inputs.push_back(name);
            const auto& shape = compiler::tensor_info(full, name).shape;
            graph.tensors[name] = {1, compiler::DeclaredShape(shape.begin(), shape.end()), shape};
        }
    }
    for (const auto& name : node.outputs) {
        if (!name.empty())
            graph.outputs.push_back(name);
    }
    graph.nodes.push_back(node);
    graph.nodes.back().index = 0;
    compiler::validate_graph(graph);
    return graph;
}

Halide::Buffer<float> make_buffer(const compiler::Shape& shape)
{
    std::vector<int> extents(shape.rbegin(), shape.rend());
    return Halide::Buffer<float>(extents);
}

double time_node(const compiler::Graph& full, const compiler::Node& node, Backend backend, const Options& options)
{
    compiler::BuildOptions build{backend};
    if (backend == Backend::Cuda) {
        build.cuda_capability = HALIDE_ONNX_CUDA_CAPABILITY;
        build.autoscheduler_plugin = HALIDE_ONNX_AUTOSCHEDULER_PLUGIN;
    }
    auto built = compiler::assemble(node_graph(full, node), build);
    const bool cuda = backend == Backend::Cuda;
    std::vector<Halide::Buffer<float>> buffers;
    for (auto& binding : built.builder->input_bindings()) {
        auto buffer = make_buffer(binding.shape);
        float* data = buffer.data();
        for (std::size_t i = 0; i < buffer.number_of_elements(); ++i)
            data[i] = static_cast<float>(static_cast<int>((i * 37 + 17) % 257) - 128) / 64.0f;
        buffer.set_host_dirty(true);
        binding.parameter.set(buffer);
        buffers.push_back(buffer);
    }
    for (auto& binding : built.builder->weight_bindings()) {
        binding.backing.set_host_dirty(true);
        binding.parameter.set(binding.backing);
        buffers.push_back(binding.backing);
    }
    std::vector<Halide::Buffer<void>> outputs;
    for (const auto& output : built.outputs)
        outputs.push_back(make_buffer(output.shape));
    Halide::Realization realization(outputs);
    auto realize = [&] {
        built.pipeline.realize(realization, built.target);
        if (cuda) {
            for (auto& output : outputs) {
                if (output.device_sync() != 0)
                    throw std::runtime_error("device synchronization failed");
            }
        }
    };
    realize();
    realize();
    std::vector<double> samples;
    for (std::size_t i = 0; i < options.node_iterations; ++i) {
        const auto start = Clock::now();
        realize();
        samples.push_back(since_ms(start));
    }
    for (auto& buffer : buffers)
        buffer.device_free();
    for (auto& output : outputs)
        output.device_free();
    std::ranges::sort(samples);
    return samples[samples.size() / 2];
}

void report_nodes(Backend backend, const Options& options)
{
    const auto full = compiler::load_model(HALIDE_ONNX_BENCHMARK_MODEL);
    std::printf("\n[%s] isolated per-node JIT timing (median of %zu, synthetic inputs, device-resident on CUDA)\n",
                backend_name(backend), options.node_iterations);
    std::map<std::string, double> ops;
    double total = 0;
    for (const auto index : full.live_nodes) {
        const auto& node = full.nodes[index];
        const double ms = time_node(full, node, backend, options);
        total += ms;
        ops[node.op_type] += ms;
        std::printf("  node %3zu %-10s %9.3f ms  %s\n", index, node.op_type.c_str(), ms, node.name.c_str());
        std::fflush(stdout);
    }
    std::vector<std::pair<std::string, double>> by_op(ops.begin(), ops.end());
    std::ranges::sort(by_op, std::greater<>{}, &std::pair<std::string, double>::second);
    std::printf("  sum of isolated nodes %.3f ms\n", total);
    for (const auto& [op, ms] : by_op)
        std::printf("  %-10s %9.3f ms  %5.1f%%\n", op.c_str(), ms, 100.0 * ms / total);
}
#endif

struct Prepared {
    OwnedTensor input;
    int width = 0;
    int height = 0;
};

void run_pipelined(const CompiledModel& model, const fs::path& weights, const Options& options)
{
    Session session(model, weights);
    DetectorOptions detector;
    detector.confidence = options.confidence;
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<Prepared> queue;
    bool finished = false;
    bool stop = false;
    std::exception_ptr failure;
    const std::size_t limit = options.frames == 0 ? 0 : options.warmup + options.frames;
    std::thread producer([&] {
        try {
            benchmark::VideoReader reader(options.media, options.decode_threads, options.hw_decode);
            BgrConverter converter;
            for (std::size_t index = 0; limit == 0 || index < limit; ++index) {
                const AVFrame* frame = reader.next();
                if (!frame)
                    break;
                const BgrImage image = converter.convert(*frame);
                Prepared prepared{preprocess_yunet(image.view(), model.inputs[0]), image.width(), image.height()};
                std::unique_lock lock(mutex);
                changed.wait(lock, [&] { return queue.size() < 2 || stop; });
                if (stop)
                    break;
                queue.push_back(std::move(prepared));
                changed.notify_all();
            }
        } catch (...) {
            std::lock_guard lock(mutex);
            failure = std::current_exception();
        }
        std::lock_guard lock(mutex);
        finished = true;
        changed.notify_all();
    });
    std::size_t frames = 0;
    std::size_t detections = 0;
    Clock::time_point measured_start;
    std::vector<TensorView> views;
    try {
        for (std::size_t index = 0;; ++index) {
            Prepared prepared;
            {
                std::unique_lock lock(mutex);
                changed.wait(lock, [&] { return !queue.empty() || finished; });
                if (queue.empty())
                    break;
                prepared = std::move(queue.front());
                queue.pop_front();
                changed.notify_all();
            }
            if (index == options.warmup)
                measured_start = Clock::now();
            const TensorView input_view = prepared.input.view();
            const auto outputs = session.run({&input_view, 1});
            views.clear();
            for (const auto& output : outputs)
                views.push_back(output.view());
            const auto found = decode_yunet(views, prepared.width, prepared.height, detector);
            if (index >= options.warmup) {
                ++frames;
                detections += found.size();
            }
        }
    } catch (...) {
        {
            std::lock_guard lock(mutex);
            stop = true;
            changed.notify_all();
        }
        producer.join();
        throw;
    }
    const double wall_ms = frames == 0 ? 0 : since_ms(measured_start);
    producer.join();
    session.close();
    if (failure)
        std::rethrow_exception(failure);
    std::printf("\n[%s] pipelined (decode+convert+preprocess on a producer thread, queue depth 2): %zu frames, "
                "%zu detections\n  throughput   %.2f fps (%.3f ms/frame)\n",
                backend_name(model.backend), frames, detections,
                frames == 0 ? 0.0 : 1000.0 * static_cast<double>(frames) / wall_ms,
                frames == 0 ? 0.0 : wall_ms / static_cast<double>(frames));
}

const CompiledModel& model_for(Backend backend)
{
    return backend == Backend::Cuda ? models::yunet_cuda() : models::yunet_cpu();
}

int run(const Options& options)
{
    const fs::path directory = executable_directory();
    std::printf("media: %s\nBENCHMARK_DEPTH: %d, warmup %zu, frames %s, decode threads %d\n",
                options.media.string().c_str(), depth, options.warmup,
                options.frames == 0 ? "all" : std::to_string(options.frames).c_str(), options.decode_threads);
    for (const Backend backend : options.backends) {
        const CompiledModel& model = model_for(backend);
        report_pass(model, run_pass(model, directory / fs::path(model.weights_filename), options));
        if (options.pipelined)
            run_pipelined(model, directory / fs::path(model.weights_filename), options);
#if HALIDE_ONNX_BENCHMARK_DEPTH >= 4
        const CompiledModel& profiled = backend == Backend::Cuda ? models::yunet_profile_cuda() : models::yunet_profile_cpu();
        halide_profiler_reset();
        run_pass(profiled, directory / fs::path(profiled.weights_filename), options);
        report_profile(backend, backend == Backend::Cuda ? HALIDE_ONNX_PROFILE_LABELS_CUDA : HALIDE_ONNX_PROFILE_LABELS_CPU);
#endif
#if HALIDE_ONNX_BENCHMARK_DEPTH >= 5
        report_nodes(backend, options);
#endif
    }
#if HALIDE_ONNX_BENCHMARK_DEPTH >= 4
    halide_profiler_shutdown();
#endif
    return 0;
}

}

int wmain(int argc, wchar_t** argv)
{
    if (argc == 2 && std::wstring_view(argv[1]) == L"--help") {
        std::fputs(usage, stdout);
        return 0;
    }
    try {
        return run(parse_options(argc, argv));
    } catch (const std::invalid_argument& error) {
        std::fprintf(stderr, "halide_onnx_benchmark: %s\n%s", error.what(), usage);
        return 2;
#if HALIDE_ONNX_BENCHMARK_DEPTH >= 5
    } catch (const Halide::Error& error) {
        std::fprintf(stderr, "halide_onnx_benchmark: Halide error: %s\n", error.what());
        return 1;
#endif
    } catch (const std::exception& error) {
        std::fprintf(stderr, "halide_onnx_benchmark: %s\n", error.what());
        return 1;
    }
}
