#include <windows.h>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavcodec/bsf.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>
#include <libavutil/mastering_display_metadata.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
}

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "HalideBuffer.h"
#include "HalideRuntimeCuda.h"
#include "budget_controls.h"
#include "gpu_color.h"
#include "sa_budget.h"
#include "sa_deband.h"
#include "sa_detail_jd4.h"
#include "sa_detail_pre.h"
#include "sa_encode_pq.h"
#include "sa_cutdetect.h"
#include "sa_formation.h"
#include "sa_formation_v4.h"
#include "sa_formation_v4_noptw.h"
#include "sa_pq_p010.h"
#include "sa_project.h"
#include "sa_ptw_premap.h"
#include "sa_scene_white.h"
#include "sa_scene_white_frame.h"
#include "shot_white.h"
#include "halide_onnx/yunet.h"
#include "yunet_cpu.model.h"

namespace {

using Clock = std::chrono::steady_clock;
using Image = Halide::Runtime::Buffer<float, 3>;
using Stats = Halide::Runtime::Buffer<float, 1>;

struct FormatDeleter {
    void operator()(AVFormatContext* context) const noexcept { avformat_close_input(&context); }
};
struct OutputDeleter {
    void operator()(AVFormatContext* context) const noexcept
    {
        if (context->pb)
            avio_closep(&context->pb);
        avformat_free_context(context);
    }
};
struct CodecDeleter {
    void operator()(AVCodecContext* context) const noexcept { avcodec_free_context(&context); }
};
struct PacketDeleter {
    void operator()(AVPacket* packet) const noexcept { av_packet_free(&packet); }
};
struct FrameDeleter {
    void operator()(AVFrame* frame) const noexcept { av_frame_free(&frame); }
};
struct BufferDeleter {
    void operator()(AVBufferRef* buffer) const noexcept { av_buffer_unref(&buffer); }
};
struct BsfDeleter {
    void operator()(AVBSFContext* context) const noexcept { av_bsf_free(&context); }
};

using Packet = std::unique_ptr<AVPacket, PacketDeleter>;
using Frame = std::unique_ptr<AVFrame, FrameDeleter>;

[[noreturn]] void fail(const char* what, int code)
{
    char message[AV_ERROR_MAX_STRING_SIZE] = {};
    av_strerror(code, message, sizeof(message));
    throw std::runtime_error(std::string(what) + ": " + message);
}

void check(const char* what, int code)
{
    if (code < 0)
        fail(what, code);
}

void check_halide(const char* what, int code)
{
    if (code != 0)
        throw std::runtime_error(std::string(what) + ": halide error " + std::to_string(code));
}

struct Options {
    std::string input;
    std::string output;
    std::string order = "D>J>V";
    double start = 0;
    double seconds = -1;
    int width = 1920;
    std::optional<state_aware::GpuCrop> crop;
    float gain = 1.6f;
    float deband_floor = 4.0f;
    float emult = 1.0f;
    float look = 1.25f;
    float amp_max = 1500.0f;
    float budget_factor = 1.6f;
    float display_peak = 1000.0f;
    std::string v4_fixes = "ptw,taper,sky";
    std::string white = "shot";
    std::string dump_pq;
    std::string dump_p010;
    float skin_look = 0.86f;
    bool face_detect = true;
    int face_every = 12;
    float face_max_coverage = 0.5f;
    float face_smooth = 0.5f;
};

Options parse(int argc, char** argv)
{
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--face-detect") { o.face_detect = true; continue; }
        if (key == "--no-face-detect") { o.face_detect = false; continue; }
        if (i + 1 >= argc)
            throw std::runtime_error("missing value for " + key);
        const std::string value = argv[++i];
        if (key == "--input") o.input = value;
        else if (key == "--output") o.output = value;
        else if (key == "--order") o.order = value;
        else if (key == "--start") o.start = std::stod(value);
        else if (key == "--seconds") o.seconds = std::stod(value);
        else if (key == "--width") o.width = std::stoi(value);
        else if (key == "--gain") o.gain = std::stof(value);
        else if (key == "--deband-floor") o.deband_floor = std::stof(value);
        else if (key == "--emult") o.emult = std::stof(value);
        else if (key == "--look") o.look = std::stof(value);
        else if (key == "--amp-max") { if (!state_aware::ParseBudgetScalar(value, o.amp_max)) throw std::runtime_error("--amp-max must be a finite number"); }
        else if (key == "--budget-factor") { if (!state_aware::ParseBudgetScalar(value, o.budget_factor)) throw std::runtime_error("--budget-factor must be a finite number"); }
        else if (key == "--display-peak") { if (!state_aware::ParseBudgetScalar(value, o.display_peak)) throw std::runtime_error("--display-peak must be a finite number"); }
        else if (key == "--v4-fixes") o.v4_fixes = value;
        else if (key == "--white") o.white = value;
        else if (key == "--dump-pq") o.dump_pq = value;
        else if (key == "--dump-p010") o.dump_p010 = value;
        else if (key == "--skin-look") { if (!state_aware::ParseBudgetScalar(value, o.skin_look)) throw std::runtime_error("--skin-look must be a finite number"); }
        else if (key == "--face-every") o.face_every = std::stoi(value);
        else if (key == "--face-max-coverage") o.face_max_coverage = std::stof(value);
        else if (key == "--face-smooth") o.face_smooth = std::stof(value);
        else if (key == "--crop") {
            state_aware::GpuCrop c{};
            if (std::sscanf(value.c_str(), "%d:%d:%d:%d", &c.width, &c.height, &c.x, &c.y) != 4)
                throw std::runtime_error("--crop expects W:H:X:Y");
            o.crop = c;
        } else
            throw std::runtime_error("unknown option " + key);
    }
    if (o.input.empty() || o.output.empty())
        throw std::runtime_error("usage: state_aware_gpu --input PATH --output PATH.mkv [--order D>J>V|D>J>F|F|E>F] [--start s] "
                                 "[--seconds s] [--width 1920] [--crop W:H:X:Y] [--gain 1.6] [--deband-floor 4] [--emult 1] "
                                 "[--look 1.25] [--amp-max 1500] [--budget-factor 1.6] [--display-peak 1000] [--v4-fixes ptw,taper,sky|none] [--white shot|frame] "
                                 "[--dump-pq PATH] [--dump-p010 PATH] [--skin-look 0..1 (default 0.86; 0 = off, byte-identical)] [--face-detect|--no-face-detect (default on)] [--face-every N] [--face-max-coverage 0..1] [--face-smooth 0..1] "
                                 "--budget-factor: finite >= 1 with float32 factor*203 finite; --amp-max: finite >= 203 with float32 5*(amp_max-203) finite; --display-peak: finite > 203 and <= 10000");
    if (o.white != "shot" && o.white != "frame")
        throw std::runtime_error("--white must be shot or frame");
    if (o.width <= 0 || o.width % 2)
        throw std::runtime_error("--width must be positive and even");
    if (o.face_every <= 0)
        throw std::runtime_error("--face-every must be positive");
    if (!(o.face_max_coverage >= 0.0f && o.face_max_coverage <= 1.0f))
        throw std::runtime_error("--face-max-coverage must be in [0,1]");
    if (!(o.face_smooth >= 0.0f && o.face_smooth <= 1.0f))
        throw std::runtime_error("--face-smooth must be in [0,1]");
    if (!(o.skin_look >= 0.0f && o.skin_look <= 1.0f))
        throw std::runtime_error("--skin-look must be in [0,1]");
    if (o.skin_look == 0.0f)
        o.face_detect = false;
    if (o.start < 0 || (o.seconds <= 0 && o.seconds != -1))
        throw std::runtime_error("--start must be >= 0 and --seconds > 0");
    if (!std::isfinite(o.start) || !std::isfinite(o.seconds) || !std::isfinite(o.emult) ||
        o.emult < 0.0f || o.emult > 1.5f)
        throw std::runtime_error("timestamps must be finite and --emult must be in [0,1.5]");
    {
        std::string reject;
        if (!state_aware::ValidateBudgetFactor(o.budget_factor, reject) ||
            !state_aware::ValidateAmpMax(o.amp_max, reject) || !state_aware::ValidateDisplayPeak(o.display_peak, reject))
            throw std::runtime_error(reject);
    }
    return o;
}

std::vector<std::string> parse_order(const std::string& order)
{
    std::vector<std::string> stages;
    for (size_t start = 0; start <= order.size();) {
        size_t end = order.find('>', start);
        if (end == std::string::npos)
            end = order.size();
        stages.push_back(order.substr(start, end - start));
        start = end + 1;
    }
    bool formed = false;
    for (const auto& s : stages) {
        if (s != "D" && s != "E" && s != "J" && s != "F" && s != "V")
            throw std::runtime_error("unknown stage " + s);
        formed |= s == "F" || s == "V";
    }
    if (!formed)
        throw std::runtime_error("order must contain F or V");
    return stages;
}

AVCUDADeviceContext* g_cuda = nullptr;

int acquire_context(void*, void** context, bool)
{
    *context = g_cuda->cuda_ctx;
    return 0;
}

int release_context(void*)
{
    return 0;
}

int get_stream(void*, void*, void** stream)
{
    *stream = g_cuda->stream;
    return 0;
}

struct Driver {
    using PushFn = CUresult(CUDAAPI*)(CUcontext);
    using PopFn = CUresult(CUDAAPI*)(CUcontext*);
    using SyncFn = CUresult(CUDAAPI*)(CUstream);
    HMODULE module = LoadLibraryW(L"nvcuda.dll");
    PushFn push = nullptr;
    PopFn pop = nullptr;
    SyncFn sync = nullptr;

    Driver()
    {
        if (!module)
            throw std::runtime_error("cannot load nvcuda.dll");
        push = reinterpret_cast<PushFn>(GetProcAddress(module, "cuCtxPushCurrent_v2"));
        pop = reinterpret_cast<PopFn>(GetProcAddress(module, "cuCtxPopCurrent_v2"));
        sync = reinterpret_cast<SyncFn>(GetProcAddress(module, "cuStreamSynchronize"));
        if (!push || !pop || !sync)
            throw std::runtime_error("nvcuda.dll lacks context/stream entry points");
    }
    Driver(const Driver&) = delete;
    Driver& operator=(const Driver&) = delete;
    ~Driver() { FreeLibrary(module); }

    void synchronize(const AVCUDADeviceContext& cuda) const
    {
        if (push(cuda.cuda_ctx) != CUDA_SUCCESS)
            throw std::runtime_error("cuCtxPushCurrent failed");
        const CUresult result = sync(cuda.stream);
        CUcontext popped = nullptr;
        pop(&popped);
        if (result != CUDA_SUCCESS)
            throw std::runtime_error("cuStreamSynchronize failed: " + std::to_string(int(result)));
    }
};

struct HalideCudaScope {
    halide_cuda_acquire_context_t old_acquire = halide_set_cuda_acquire_context(acquire_context);
    halide_cuda_release_context_t old_release = halide_set_cuda_release_context(release_context);
    halide_cuda_get_stream_t old_stream = halide_set_cuda_get_stream(get_stream);

    HalideCudaScope() = default;
    HalideCudaScope(const HalideCudaScope&) = delete;
    HalideCudaScope& operator=(const HalideCudaScope&) = delete;
    ~HalideCudaScope()
    {
        halide_device_release(nullptr, halide_cuda_device_interface());
        halide_set_cuda_acquire_context(old_acquire);
        halide_set_cuda_release_context(old_release);
        halide_set_cuda_get_stream(old_stream);
        g_cuda = nullptr;
    }
};

class DeviceView {
public:
    DeviceView(const uint8_t* pointer, halide_type_t type, int width, int height, int linesize, bool input)
    {
        const int element = type.bytes();
        if (linesize % element)
            throw std::runtime_error("plane pitch is not a multiple of the element size");
        dims_[0] = {0, width, 1, 0};
        dims_[1] = {0, height, linesize / element, 0};
        buffer_.type = type;
        buffer_.dimensions = 2;
        buffer_.dim = dims_;
        check_halide("cannot wrap device plane",
                     halide_cuda_wrap_device_ptr(nullptr, &buffer_, reinterpret_cast<uint64_t>(pointer)));
        if (input)
            buffer_.set_device_dirty(true);
    }
    DeviceView(const DeviceView&) = delete;
    DeviceView& operator=(const DeviceView&) = delete;
    ~DeviceView()
    {
        if (buffer_.device)
            halide_cuda_detach_device_ptr(nullptr, &buffer_);
    }

    halide_buffer_t* get() { return &buffer_; }

    void detach()
    {
        check_halide("cannot detach device plane", halide_cuda_detach_device_ptr(nullptr, &buffer_));
    }

private:
    halide_dimension_t dims_[2] = {};
    halide_buffer_t buffer_ = {};
};

class DemuxQueue {
public:
    explicit DemuxQueue(size_t capacity) : capacity_(capacity) {}

    void push(AVPacket* packet)
    {
        std::unique_lock<std::mutex> lock(mutex_);
        not_full_.wait(lock, [&] { return queue_.size() < capacity_ || closed_; });
        if (closed_) {
            av_packet_unref(packet);
            return;
        }
        AVPacket* owned = av_packet_clone(packet);
        if (!owned)
            fail("packet clone failed", AVERROR(ENOMEM));
        queue_.push(owned);
        lock.unlock();
        not_empty_.notify_one();
    }

    AVPacket* pop()
    {
        std::unique_lock<std::mutex> lock(mutex_);
        not_empty_.wait(lock, [&] { return !queue_.empty() || closed_; });
        if (queue_.empty())
            return nullptr;
        AVPacket* packet = queue_.front();
        queue_.pop();
        lock.unlock();
        not_full_.notify_one();
        return packet;
    }

    void close()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true;
        not_empty_.notify_all();
        not_full_.notify_all();
    }

    void store_error(std::exception_ptr error)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!error_)
            error_ = error;
    }

    void rethrow_if_failed()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (error_)
            std::rethrow_exception(error_);
    }

private:
    std::mutex mutex_;
    std::condition_variable not_empty_;
    std::condition_variable not_full_;
    std::queue<AVPacket*> queue_;
    size_t capacity_;
    bool closed_ = false;
    std::exception_ptr error_;
};

struct EncodeSlot {
    Frame frame;
    bool end_of_stream = false;
};

class EncodeQueue {
public:
    explicit EncodeQueue(size_t capacity) : capacity_(capacity) {}

    void push(EncodeSlot slot)
    {
        std::unique_lock<std::mutex> lock(mutex_);
        not_full_.wait(lock, [&] { return queue_.size() < capacity_ || closed_; });
        if (closed_)
            return;
        queue_.push(std::move(slot));
        lock.unlock();
        not_empty_.notify_one();
    }

    bool pop(EncodeSlot& slot)
    {
        std::unique_lock<std::mutex> lock(mutex_);
        not_empty_.wait(lock, [&] { return !queue_.empty() || closed_; });
        if (queue_.empty())
            return false;
        slot = std::move(queue_.front());
        queue_.pop();
        lock.unlock();
        not_full_.notify_one();
        return true;
    }

    void close()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true;
        not_empty_.notify_all();
        not_full_.notify_all();
    }

private:
    std::mutex mutex_;
    std::condition_variable not_empty_;
    std::condition_variable not_full_;
    std::queue<EncodeSlot> queue_;
    size_t capacity_;
    bool closed_ = false;
};

struct Spool {
    std::string path;
    FILE* file = nullptr;

    Spool()
        : path((std::filesystem::temp_directory_path() /
                ("state-aware-gpu-" + std::to_string(GetCurrentProcessId()) + "-" +
                 std::to_string(Clock::now().time_since_epoch().count()) + ".packets")).string())
    {
        file = std::fopen(path.c_str(), "w+b");
        if (!file)
            throw std::runtime_error("cannot create packet spool " + path);
        static char buffer[1 << 20];
        std::setvbuf(file, buffer, _IOFBF, sizeof(buffer));
    }
    Spool(const Spool&) = delete;
    Spool& operator=(const Spool&) = delete;
    ~Spool()
    {
        std::fclose(file);
        std::remove(path.c_str());
    }

    void write(const void* data, size_t size)
    {
        if (std::fwrite(data, 1, size, file) != size)
            throw std::runtime_error("packet spool write failed");
    }

    bool read(void* data, size_t size, bool allow_eof)
    {
        const size_t got = std::fread(data, 1, size, file);
        if (got == size)
            return true;
        if (allow_eof && got == 0 && std::feof(file))
            return false;
        throw std::runtime_error("packet spool truncated");
    }
};

struct SpoolHeader {
    int64_t pts;
    int64_t dts;
    int64_t duration;
    int32_t flags;
    int32_t size;
};

std::vector<uint8_t> sei_nal(int payload_type, const std::vector<uint8_t>& payload)
{
    std::vector<uint8_t> body;
    for (size_t value : {size_t(payload_type), payload.size()}) {
        for (; value >= 255; value -= 255)
            body.push_back(0xFF);
        body.push_back(uint8_t(value));
    }
    body.insert(body.end(), payload.begin(), payload.end());
    body.push_back(0x80);
    std::vector<uint8_t> nal = {0x00, 0x00, 0x00, 0x01, 0x4e, 0x01};
    int zeros = 0;
    for (uint8_t byte : body) {
        if (zeros >= 2 && byte <= 3) {
            nal.push_back(3);
            zeros = 0;
        }
        nal.push_back(byte);
        zeros = byte == 0 ? zeros + 1 : 0;
    }
    return nal;
}

constexpr double kPrimaries[3][2] = {{0.708, 0.292}, {0.170, 0.797}, {0.131, 0.046}};
constexpr double kWhite[2] = {0.3127, 0.3290};
constexpr double kMinNits = 0.0001;

std::vector<uint8_t> hdr10_sei(unsigned max_cll, unsigned max_fall, float display_peak)
{
    std::vector<uint8_t> mastering;
    const auto put = [&](uint64_t value, int bytes) {
        for (int i = bytes - 1; i >= 0; --i)
            mastering.push_back(uint8_t(value >> (8 * i)));
    };
    const auto q = [](double v) { return uint64_t(std::llround(v * 50000)); };
    for (int c : {1, 2, 0}) {
        put(q(kPrimaries[c][0]), 2);
        put(q(kPrimaries[c][1]), 2);
    }
    put(q(kWhite[0]), 2);
    put(q(kWhite[1]), 2);
    put(uint64_t(std::llround(double(display_peak) * 10000)), 4);
    put(uint64_t(std::llround(kMinNits * 10000)), 4);
    const std::vector<uint8_t> light = {uint8_t(max_cll >> 8), uint8_t(max_cll), uint8_t(max_fall >> 8), uint8_t(max_fall)};
    std::vector<uint8_t> out = sei_nal(137, mastering);
    const std::vector<uint8_t> second = sei_nal(144, light);
    out.insert(out.end(), second.begin(), second.end());
    return out;
}

std::vector<uint8_t> insert_sei(const uint8_t* stream, size_t size, const std::vector<uint8_t>& sei)
{
    std::vector<uint8_t> out;
    out.reserve(size + sei.size());
    size_t previous = 0;
    for (size_t i = 0; i + 3 < size; ++i) {
        if (stream[i] || stream[i + 1] || stream[i + 2] != 1)
            continue;
        const size_t header = i + 3;
        const int nal_type = (stream[header] >> 1) & 0x3F;
        const bool first_slice = header + 2 < size && (stream[header + 2] & 0x80);
        if (nal_type >= 16 && nal_type <= 21 && first_slice) {
            const size_t begin = i > 0 && stream[i - 1] == 0 ? i - 1 : i;
            out.insert(out.end(), stream + previous, stream + begin);
            out.insert(out.end(), sei.begin(), sei.end());
            previous = begin;
        }
    }
    out.insert(out.end(), stream + previous, stream + size);
    return out;
}

AVPixelFormat choose_cuda(AVCodecContext*, const AVPixelFormat* formats)
{
    for (const AVPixelFormat* format = formats; *format != AV_PIX_FMT_NONE; ++format) {
        if (*format == AV_PIX_FMT_CUDA)
            return *format;
    }
    std::fprintf(stderr, "decoder offers no CUDA output format for this stream (unsupported by NVDEC)\n");
    return AV_PIX_FMT_NONE;
}


double seconds_between(Clock::time_point a, Clock::time_point b)
{
    return std::chrono::duration<double>(b - a).count();
}

void rasterize_face_mask(Halide::Runtime::Buffer<float, 2>& mask, const std::vector<halide_onnx::Detection>& dets,
                         int W, int H, const state_aware::GpuCrop& crop, float max_coverage)
{
    const int mw = mask.width(), mh = mask.height();
    const size_t n = size_t(mw) * mh;
    const double sx = double(W) / crop.width, sy = double(H) / crop.height;
    std::vector<const halide_onnx::Detection*> ordered;
    for (const auto& d : dets) ordered.push_back(&d);
    std::sort(ordered.begin(), ordered.end(),
              [](const halide_onnx::Detection* a, const halide_onnx::Detection* b) { return a->score > b->score; });
    // rasterize one face into buf at a given expansion scale; returns union coverage (>0.3)
    std::vector<float> buf(n, 0.0f), trial(n, 0.0f);
    auto raster = [&](const halide_onnx::Detection& d, double s, std::vector<float>& out) {
        const double cx = ((d.xyxy[0] + d.xyxy[2]) * 0.5 - crop.x) * sx;
        const double cy = ((d.xyxy[1] + d.xyxy[3]) * 0.5 - crop.y) * sy;
        const double bw = (d.xyxy[2] - d.xyxy[0]) * 1.5 * s * sx;
        const double bh = (d.xyxy[3] - d.xyxy[1]) * 1.7 * s * sy;
        for (int y = 0; y < mh; ++y) {
            const double dy = std::abs((y + 0.5) * H / mh - cy) / (bh * 0.5);
            for (int x = 0; x < mw; ++x) {
                const double dx = std::abs((x + 0.5) * W / mw - cx) / (bw * 0.5);
                const double v = std::clamp(1.0 - (std::max(dx, dy) - 0.7) / 0.5, 0.0, 1.0);
                float& cell = out[size_t(y) * mw + x];
                cell = std::max(cell, float(v));
            }
        }
    };
    auto coverage = [&](const std::vector<float>& b) {
        size_t c = 0;
        for (float v : b) c += v > 0.3f ? 1 : 0;
        return double(c) / double(n);
    };
    const bool capped = max_coverage > 0.0f && max_coverage < 1.0f;
    for (size_t i = 0; i < ordered.size(); ++i) {
        const auto& d = *ordered[i];
        double scale = 1.0;
        if (capped && i == 0) {
            // shrink the first (highest-confidence) face's expansion until it fits the budget
            trial = buf;
            raster(d, scale, trial);
            while (coverage(trial) > max_coverage && scale > 0.5) {
                scale *= 0.8;
                trial = buf;
                raster(d, scale, trial);
            }
        } else {
            trial = buf;
            raster(d, scale, trial);
            if (capped && coverage(trial) > max_coverage) break;
        }
        buf = trial;
    }
    for (int y = 0; y < mh; ++y)
        for (int x = 0; x < mw; ++x)
            mask(x, y) = buf[size_t(y) * mw + x];
    mask.set_host_dirty();
}

int run(const Options& o, Clock::time_point started)
{
    const std::vector<std::string> stages = parse_order(o.order);
    const float egain = 1.0f + (o.gain - 1.0f) * o.emult;
    const bool v4 = std::find(stages.begin(), stages.end(), "V") != stages.end();
    const bool ptw = o.v4_fixes.find("ptw") != std::string::npos;
    const bool taper = o.v4_fixes.find("taper") != std::string::npos;
    const bool sky = o.v4_fixes.find("sky") != std::string::npos;
    const bool shot_white = o.white == "shot";

    AVFormatContext* raw_input = nullptr;
    check("cannot open input", avformat_open_input(&raw_input, o.input.c_str(), nullptr, nullptr));
    std::unique_ptr<AVFormatContext, FormatDeleter> input(raw_input);
    check("cannot read stream information", avformat_find_stream_info(raw_input, nullptr));
    const int stream_index = av_find_best_stream(raw_input, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    check("no video stream", stream_index);
    AVStream* in_stream = raw_input->streams[stream_index];
    const AVCodecParameters* in_par = in_stream->codecpar;
    if (in_par->color_trc == AVCOL_TRC_SMPTE2084 || in_par->color_trc == AVCOL_TRC_ARIB_STD_B67 ||
        in_par->color_primaries == AVCOL_PRI_BT2020)
        throw std::runtime_error("HDR/BT.2020 input is unsupported: SDR BT.709 sources only");
    AVRational fps = in_stream->avg_frame_rate;
    if (fps.num <= 0 || fps.den <= 0)
        fps = in_stream->r_frame_rate;
    if (fps.num <= 0 || fps.den <= 0)
        throw std::runtime_error("input stream declares no frame rate");
    const AVRational tb = in_stream->time_base;

    const AVCodec* decoder_codec = avcodec_find_decoder(in_par->codec_id);
    if (!decoder_codec)
        throw std::runtime_error("no decoder for video stream");
    std::unique_ptr<AVCodecContext, CodecDeleter> decoder(avcodec_alloc_context3(decoder_codec));
    if (!decoder)
        fail("decoder allocation failed", AVERROR(ENOMEM));
    check("cannot copy codec parameters", avcodec_parameters_to_context(decoder.get(), in_par));
    decoder->thread_count = 1;

    AVBufferRef* raw_device = nullptr;
    check("cannot create CUDA device", av_hwdevice_ctx_create(&raw_device, AV_HWDEVICE_TYPE_CUDA, nullptr, nullptr, 0));
    std::unique_ptr<AVBufferRef, BufferDeleter> device(raw_device);
    g_cuda = static_cast<AVCUDADeviceContext*>(reinterpret_cast<AVHWDeviceContext*>(device->data)->hwctx);
    const Driver driver;
    const HalideCudaScope halide_scope;

    decoder->hw_device_ctx = av_buffer_ref(device.get());
    if (!decoder->hw_device_ctx)
        fail("decode device reference failed", AVERROR(ENOMEM));
    decoder->get_format = choose_cuda;
    decoder->hwaccel_flags |= AV_HWACCEL_FLAG_UNSAFE_OUTPUT;
    check("cannot open decoder", avcodec_open2(decoder.get(), decoder_codec, nullptr));

    const int source_width = decoder->width, source_height = decoder->height;
    const state_aware::GpuCrop crop = o.crop.value_or(state_aware::GpuCrop{0, 0, source_width, source_height});
    if (crop.width <= 0 || crop.height <= 0 || crop.x < 0 || crop.y < 0 || crop.x + crop.width > source_width ||
        crop.y + crop.height > source_height)
        throw std::runtime_error("crop lies outside the decoded frame");
    if ((crop.x | crop.y | crop.width | crop.height) & 1)
        throw std::runtime_error("4:2:0 crop dimensions and offsets must be even");
    const int W = o.width;
    const int H = int(std::nearbyint(double(crop.height) * W / crop.width / 2)) * 2;
    if (H <= 0)
        throw std::runtime_error("output height is zero");

    std::unique_ptr<AVBufferRef, BufferDeleter> frames(av_hwframe_ctx_alloc(device.get()));
    if (!frames)
        fail("output frames context allocation failed", AVERROR(ENOMEM));
    auto* frames_ctx = reinterpret_cast<AVHWFramesContext*>(frames->data);
    frames_ctx->format = AV_PIX_FMT_CUDA;
    frames_ctx->sw_format = AV_PIX_FMT_P010;
    frames_ctx->width = W;
    frames_ctx->height = H;
    frames_ctx->initial_pool_size = 8;
    check("cannot initialise output frames context", av_hwframe_ctx_init(frames.get()));

    const AVCodec* encoder_codec = avcodec_find_encoder_by_name("hevc_nvenc");
    if (!encoder_codec)
        throw std::runtime_error("hevc_nvenc encoder unavailable");
    std::unique_ptr<AVCodecContext, CodecDeleter> encoder(avcodec_alloc_context3(encoder_codec));
    if (!encoder)
        fail("encoder allocation failed", AVERROR(ENOMEM));
    encoder->width = W;
    encoder->height = H;
    encoder->pix_fmt = AV_PIX_FMT_CUDA;
    encoder->sw_pix_fmt = AV_PIX_FMT_P010;
    encoder->time_base = tb;
    encoder->framerate = fps;
    encoder->sample_aspect_ratio = {1, 1};
    encoder->bit_rate = 0;
    encoder->max_b_frames = 0;
    encoder->color_primaries = AVCOL_PRI_BT2020;
    encoder->color_trc = AVCOL_TRC_SMPTE2084;
    encoder->colorspace = AVCOL_SPC_BT2020_NCL;
    encoder->color_range = AVCOL_RANGE_MPEG;
    encoder->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    encoder->hw_frames_ctx = av_buffer_ref(frames.get());
    if (!encoder->hw_frames_ctx)
        fail("encoder frames reference failed", AVERROR(ENOMEM));
    check("cannot set preset", av_opt_set(encoder->priv_data, "preset", "p7", 0));
    check("cannot set profile", av_opt_set(encoder->priv_data, "profile", "main10", 0));
    check("cannot set rate control", av_opt_set(encoder->priv_data, "rc", "vbr", 0));
    check("cannot set cq", av_opt_set(encoder->priv_data, "cq", "16", 0));
    check("cannot open hevc_nvenc", avcodec_open2(encoder.get(), encoder_codec, nullptr));

    const AVBitStreamFilter* metadata_filter = av_bsf_get_by_name("hevc_metadata");
    if (!metadata_filter)
        throw std::runtime_error("hevc_metadata bitstream filter unavailable");
    AVBSFContext* raw_bsf = nullptr;
    check("cannot allocate hevc_metadata", av_bsf_alloc(metadata_filter, &raw_bsf));
    std::unique_ptr<AVBSFContext, BsfDeleter> bsf(raw_bsf);
    check("cannot copy encoder parameters", avcodec_parameters_from_context(bsf->par_in, encoder.get()));
    bsf->time_base_in = encoder->time_base;
    check("cannot set colour_primaries", av_opt_set(bsf->priv_data, "colour_primaries", "9", 0));
    check("cannot set transfer_characteristics", av_opt_set(bsf->priv_data, "transfer_characteristics", "16", 0));
    check("cannot set matrix_coefficients", av_opt_set(bsf->priv_data, "matrix_coefficients", "9", 0));
    check("cannot set video_full_range_flag", av_opt_set(bsf->priv_data, "video_full_range_flag", "0", 0));
    check("cannot initialise hevc_metadata", av_bsf_init(bsf.get()));

    Spool spool;

    const halide_device_interface_t* cuda = halide_cuda_device_interface();
    Image x0(nullptr, W, H, 3), ping(nullptr, W, H, 3), pong(nullptr, W, H, 3), result(nullptr, W, H, 3);
    for (Image* b : {&x0, &ping, &pong, &result})
        check_halide("cannot allocate stage buffer", b->device_malloc(cuda));
    Stats budget(1);
    check_halide("cannot allocate budget", budget.device_malloc(cuda));
    Image premap(nullptr, W, H, 5);
    const int maskW = (W + 3) / 4, maskH = (H + 3) / 4;
    Halide::Runtime::Buffer<float, 2> face_mask(maskW, maskH);
    face_mask.fill(1.0f);
    face_mask.set_host_dirty();
    check_halide("cannot allocate face mask", face_mask.device_malloc(cuda));
    Halide::Runtime::Buffer<float, 2> face_smooth(maskW, maskH);
    face_smooth.fill(1.0f);
    bool face_smooth_init = false;
    std::unique_ptr<halide_onnx::YunetDetector> detector;
    halide_onnx::BgrConverter bgr_converter;
    Frame detect_frame(av_frame_alloc());
    std::vector<halide_onnx::Detection> detections;
    if (o.face_detect) {
        halide_onnx::DetectorOptions dopts;
        dopts.confidence = 0.4;
        wchar_t exe_path[MAX_PATH];
        GetModuleFileNameW(nullptr, exe_path, MAX_PATH);
        const std::filesystem::path weights = std::filesystem::path(exe_path).parent_path() / "yunet_cpu.hxm";
        detector = std::make_unique<halide_onnx::YunetDetector>(halide_onnx::models::yunet_cpu(), weights, dopts);
    }
    const int gridW = (W + 15) / 16, gridH = (H + 15) / 16;
    Halide::Runtime::Buffer<float, 2> prev_grid_a(gridW, gridH), prev_grid_b(gridW, gridH);
    Stats white(16), cut(66), previous_hist(64), hist_next(64), held_state(7), held_next(7);
    int64_t device_syncs = 0;
    if (v4) {
        check_halide("cannot allocate premap", premap.device_malloc(cuda));
        check_halide("cannot allocate prev grid a", prev_grid_a.device_malloc(cuda));
        check_halide("cannot allocate prev grid b", prev_grid_b.device_malloc(cuda));
        check_halide("cannot allocate white", white.device_malloc(cuda));
        check_halide("cannot allocate cut", cut.device_malloc(cuda));
        check_halide("cannot allocate hist-next", hist_next.device_malloc(cuda));
        check_halide("cannot allocate held-next", held_next.device_malloc(cuda));
        previous_hist.fill(0.0f);
        held_state.fill(0.0f);
        held_state.set_host_dirty();
        check_halide("cannot upload held state", held_state.copy_to_device(cuda));
    }
    state_aware::ShotWhite shot;
    int64_t v4_frames = 0;
    Stats stats_a(2), stats_b(2);
    stats_a.fill(0.0f);
    stats_a.set_host_dirty();
    check_halide("cannot upload initial stats", stats_a.copy_to_device(cuda));
    check_halide("cannot allocate stats", stats_b.device_malloc(cuda));
    Stats* previous_stats = &stats_a;
    Stats* next_stats = &stats_b;
    Halide::Runtime::Buffer<float, 2> detail_map(1, 1);
    detail_map.fill(0.0f);
    std::optional<Halide::Runtime::Buffer<uint16_t, 3>> dump_planes;
    FILE* dump = nullptr;
    std::unique_ptr<FILE, int (*)(FILE*)> dump_owner(nullptr, std::fclose);
    if (!o.dump_pq.empty()) {
        dump = std::fopen(o.dump_pq.c_str(), "wb");
        if (!dump)
            throw std::runtime_error("cannot open --dump-pq output");
        dump_owner.reset(dump);
        dump_planes.emplace(W, H, 3);
        check_halide("cannot allocate dump planes", dump_planes->device_malloc(cuda));
    }
    Frame p010_download;
    std::unique_ptr<FILE, int (*)(FILE*)> p010_dump(nullptr, std::fclose);
    if (!o.dump_p010.empty()) {
        p010_dump.reset(std::fopen(o.dump_p010.c_str(), "wb"));
        p010_download.reset(av_frame_alloc());
        if (!p010_dump || !p010_download)
            throw std::runtime_error("cannot initialise --dump-p010 output");
        p010_download->format = AV_PIX_FMT_P010;
        p010_download->width = W;
        p010_download->height = H;
        check("cannot allocate diagnostic P010 frame", av_frame_get_buffer(p010_download.get(), 0));
    }
    std::optional<state_aware::GpuScalePlan> plan;

    Packet packet(av_packet_alloc()), encoded(av_packet_alloc()), filtered(av_packet_alloc());
    Frame decoded(av_frame_alloc());
    if (!packet || !encoded || !filtered || !decoded)
        fail("allocation failed", AVERROR(ENOMEM));

    const int64_t origin = raw_input->start_time == AV_NOPTS_VALUE ? 0 : raw_input->start_time;
    const int64_t start_pts = av_rescale_q(origin + int64_t(std::llround(o.start * AV_TIME_BASE)), AV_TIME_BASE_Q, tb);
    const bool bounded = o.seconds > 0;
    const int64_t end_pts = bounded
        ? av_rescale_q(origin + int64_t(std::llround((o.start + o.seconds) * AV_TIME_BASE)), AV_TIME_BASE_Q, tb)
        : 0;

    const auto pipeline_started = Clock::now();
    if (o.start > 0)
        check("seek failed", av_seek_frame(raw_input, stream_index, start_pts, AVSEEK_FLAG_BACKWARD));

    int64_t frames_out = 0, packets_spooled = 0, frame_host_transfers = 0;
    int64_t first_pts = AV_NOPTS_VALUE;
    std::string input_sw_format;
    int source_pitch_y = 0, source_pitch_uv = 0, output_pitch_y = 0, output_pitch_uv = 0;
    bool p010 = false;

    const auto spool_filtered = [&] {
        for (;;) {
            const int r = av_bsf_receive_packet(bsf.get(), filtered.get());
            if (r == AVERROR(EAGAIN) || r == AVERROR_EOF)
                return;
            check("hevc_metadata failed", r);
            const SpoolHeader header{filtered->pts, filtered->dts, filtered->duration, filtered->flags, filtered->size};
            spool.write(&header, sizeof(header));
            spool.write(filtered->data, size_t(filtered->size));
            ++packets_spooled;
            av_packet_unref(filtered.get());
        }
    };
    const auto drain_encoder = [&] {
        for (;;) {
            const int r = avcodec_receive_packet(encoder.get(), encoded.get());
            if (r == AVERROR(EAGAIN) || r == AVERROR_EOF)
                return;
            check("encoding failed", r);
            check("hevc_metadata send failed", av_bsf_send_packet(bsf.get(), encoded.get()));
            spool_filtered();
        }
    };

    EncodeQueue encode_queue(4);
    std::atomic<bool> encode_failed{false};
    std::exception_ptr encode_error;
    std::mutex encode_error_mutex;
    std::thread encoder_thread([&] {
        try {
            EncodeSlot slot;
            while (encode_queue.pop(slot)) {
                if (slot.end_of_stream)
                    break;
                for (;;) {
                    const int r = avcodec_send_frame(encoder.get(), slot.frame.get());
                    if (r == AVERROR(EAGAIN)) {
                        drain_encoder();
                        continue;
                    }
                    check("cannot send frame to encoder", r);
                    break;
                }
                slot.frame.reset();
                drain_encoder();
            }
            check("encoder flush failed", avcodec_send_frame(encoder.get(), nullptr));
            drain_encoder();
            check("hevc_metadata flush failed", av_bsf_send_packet(bsf.get(), nullptr));
            spool_filtered();
        } catch (...) {
            std::lock_guard<std::mutex> lock(encode_error_mutex);
            if (!encode_error)
                encode_error = std::current_exception();
        }
    });
    const auto process = [&](AVFrame* frame) {
        if (frame->format != AV_PIX_FMT_CUDA || !frame->hw_frames_ctx)
            throw std::runtime_error("decoder returned a non-CUDA frame; software decoding is not supported");
        const auto* source_frames = reinterpret_cast<const AVHWFramesContext*>(frame->hw_frames_ctx->data);
        const AVHWDeviceContext* source_device = source_frames->device_ctx;
        if (!source_device || source_device->type != AV_HWDEVICE_TYPE_CUDA || !source_device->hwctx ||
            static_cast<const AVCUDADeviceContext*>(source_device->hwctx)->cuda_ctx != g_cuda->cuda_ctx)
            throw std::runtime_error("decoder surface does not belong to the shared CUDA context");
        if (source_frames->sw_format != AV_PIX_FMT_NV12 && source_frames->sw_format != AV_PIX_FMT_P010) {
            const char* name = av_get_pix_fmt_name(source_frames->sw_format);
            throw std::runtime_error(std::string("unsupported decoded format ") + (name ? name : "unknown") +
                                     ": only 4:2:0 NV12 and P010 are supported");
        }
        if (frame->width != source_width || frame->height != source_height)
            throw std::runtime_error("decoded frame size changed mid-stream");
        if (frame->color_trc == AVCOL_TRC_SMPTE2084 || frame->color_trc == AVCOL_TRC_ARIB_STD_B67)
            throw std::runtime_error("HDR input is unsupported: SDR BT.709 sources only");
        const bool frame_p010 = source_frames->sw_format == AV_PIX_FMT_P010;
        const bool full_range = frame->color_range == AVCOL_RANGE_JPEG;
        if (!plan) {
            plan.emplace(source_width, source_height, crop, W, H, 128, 128);
            p010 = frame_p010;
            input_sw_format = av_get_pix_fmt_name(source_frames->sw_format);
            source_pitch_y = frame->linesize[0];
            source_pitch_uv = frame->linesize[1];
        } else if (frame_p010 != p010)
            throw std::runtime_error("decoded format changed mid-stream");

        const halide_type_t element = p010 ? halide_type_of<uint16_t>() : halide_type_of<uint8_t>();
        const int chroma_height = (source_height + 1) / 2;
        DeviceView y(frame->data[0], element, source_width, source_height, frame->linesize[0], true);
        DeviceView uv(frame->data[1], element, source_width, chroma_height, frame->linesize[1], true);
        check_halide("linearize failed", plan->linearize(y.get(), uv.get(), p010, full_range, x0));
        if (detector && (v4_frames % o.face_every == 0)) {
            av_frame_unref(detect_frame.get());
            detect_frame->format = source_frames->sw_format;
            detect_frame->width = source_width;
            detect_frame->height = source_height;
            detect_frame->color_range = frame->color_range;
            detect_frame->colorspace = frame->colorspace;
            check("face frame alloc failed", av_frame_get_buffer(detect_frame.get(), 0));
            check("face download failed", av_hwframe_transfer_data(detect_frame.get(), frame, 0));
            const halide_onnx::BgrImage bgr = bgr_converter.convert(*detect_frame);
            detections = detector->detect(bgr.view());
            rasterize_face_mask(face_mask, detections, W, H, crop, o.face_max_coverage);
            // temporal EMA: blend new mask into the held mask so an empty/missed detection decays
            // gradually instead of snapping to zero (kills the 0<->mask pop)
            const float a = o.face_smooth;
            for (int y = 0; y < maskH; ++y)
                for (int x = 0; x < maskW; ++x) {
                    const float prev = face_smooth_init ? face_smooth(x, y) : face_mask(x, y);
                    face_smooth(x, y) = a * face_mask(x, y) + (1.0f - a) * prev;
                }
            face_smooth_init = true;
            // re-enforce the coverage budget on the smoothed mask: EMA blending near the 0.3
            // threshold can push union coverage above the cap, so trim lowest values to fit
            if (o.face_max_coverage > 0.0f && o.face_max_coverage < 1.0f) {
                const size_t total = size_t(maskW) * maskH;
                std::vector<float> vals(total);
                size_t covered = 0;
                for (size_t i = 0; i < total; ++i) {
                    vals[i] = face_smooth(int(i % maskW), int(i / maskW));
                    covered += vals[i] > 0.3f ? 1 : 0;
                }
                const size_t budget = size_t(o.face_max_coverage * float(total));
                if (covered > budget && budget > 0) {
                    std::vector<float> sorted = vals;
                    std::nth_element(sorted.begin(), sorted.begin() + (total - budget), sorted.end());
                    const float thresh = sorted[total - budget];
                    for (int y = 0; y < maskH; ++y)
                        for (int x = 0; x < maskW; ++x)
                            if (face_smooth(x, y) < thresh) face_smooth(x, y) = 0.0f;
                }
            }
            for (int y = 0; y < maskH; ++y)
                for (int x = 0; x < maskW; ++x)
                    face_mask(x, y) = face_smooth(x, y);
            face_mask.set_host_dirty();
            check_halide("face mask upload failed", face_mask.copy_to_device(cuda));
        }
        check_halide("budget failed", sa_budget(x0, o.budget_factor, budget));
        if (v4 && ptw && shot_white) {
            Stats &hist_in = (v4_frames & 1) ? hist_next : previous_hist;
            Stats &hist_out = (v4_frames & 1) ? previous_hist : hist_next;
            Halide::Runtime::Buffer<float, 2> &grid_in = (v4_frames & 1) ? prev_grid_b : prev_grid_a;
            Halide::Runtime::Buffer<float, 2> &grid_out = (v4_frames & 1) ? prev_grid_a : prev_grid_b;
            check_halide("cutdetect failed",
                         sa_cutdetect(x0, grid_in, hist_in, cut, hist_out, grid_out));
        }
        Image* current = &x0;
        for (const auto& s : stages) {
            Image* next = current == &ping ? &pong : &ping;
            if (s == "D") check_halide("deband failed", sa_deband(*current, 1.0f, o.deband_floor, *next));
            else if (s == "E") check_halide("detail failed", sa_detail_pre(*current, o.gain, detail_map, o.display_peak, *next));
            else if (s == "J") check_halide("detail_jd4 failed", sa_detail_jd4(*current, x0, egain, 3.5f, o.budget_factor, o.amp_max, o.display_peak, *next));
            else if (s == "F") check_halide("formation failed", sa_formation(*current, budget, o.look, o.amp_max, o.display_peak, *next));
            else if (ptw) {
                Stats &held_in = (v4_frames & 1) ? held_next : held_state;
                Stats &held_out = (v4_frames & 1) ? held_state : held_next;
                if (shot_white)
                    check_halide("scene_white failed", sa_scene_white(*current, cut, held_in, white, held_out));
                else
                    check_halide("scene_white failed", sa_scene_white_frame(*current, cut, held_in, white, held_out));
                check_halide("premap failed", sa_ptw_premap(*current, budget, white, o.look, o.amp_max, o.display_peak, premap));
                check_halide("formation_v4 failed",
                             sa_formation_v4(premap, budget, o.look, o.amp_max, o.display_peak, taper, sky, o.skin_look, face_mask, *next));
            } else
                check_halide("formation_v4 failed",
                             sa_formation_v4_noptw(*current, budget, o.look, o.amp_max, o.display_peak, taper, sky, o.skin_look, face_mask, *next));
            current = next;
        }
        ++v4_frames;
        check_halide("project failed", sa_project(*current, budget, o.display_peak, result));

        EncodeSlot slot;
        slot.frame.reset(av_frame_alloc());
        if (!slot.frame)
            fail("output frame allocation failed", AVERROR(ENOMEM));
        check("cannot get output frame", av_hwframe_get_buffer(frames.get(), slot.frame.get(), 0));
        slot.frame->pts = frame->best_effort_timestamp - first_pts;
        slot.frame->duration = frame->duration;
        slot.frame->color_primaries = AVCOL_PRI_BT2020;
        slot.frame->color_trc = AVCOL_TRC_SMPTE2084;
        slot.frame->colorspace = AVCOL_SPC_BT2020_NCL;
        slot.frame->color_range = AVCOL_RANGE_MPEG;
        if (!output_pitch_y) {
            output_pitch_y = slot.frame->linesize[0];
            output_pitch_uv = slot.frame->linesize[1];
        }
        {
            DeviceView y_out(slot.frame->data[0], halide_type_of<uint16_t>(), W, H, slot.frame->linesize[0], false);
            DeviceView uv_out(slot.frame->data[1], halide_type_of<uint16_t>(), W, H / 2, slot.frame->linesize[1], false);
            check_halide("pq_p010 failed", sa_pq_p010(result, *previous_stats, y_out.get(), uv_out.get(), *next_stats));
            driver.synchronize(*g_cuda);
            y_out.detach();
            uv_out.detach();
        }
        y.detach();
        uv.detach();
        std::swap(previous_stats, next_stats);

        if (dump) {
            check_halide("encode_pq failed", sa_encode_pq(result, *dump_planes));
            check_halide("dump download failed", dump_planes->copy_to_host());
            ++frame_host_transfers;
            const size_t bytes = size_t(W) * H * 3 * sizeof(uint16_t);
            if (std::fwrite(dump_planes->data(), 1, bytes, dump) != bytes)
                throw std::runtime_error("--dump-pq write failed");
        }
        if (p010_dump) {
            check("P010 diagnostic download failed", av_hwframe_transfer_data(p010_download.get(), slot.frame.get(), 0));
            ++frame_host_transfers;
            for (int plane = 0; plane < 2; ++plane) {
                const int rows = plane == 0 ? H : H / 2;
                for (int row = 0; row < rows; ++row) {
                    const uint8_t* data = p010_download->data[plane] + row * p010_download->linesize[plane];
                    if (std::fwrite(data, 2, size_t(W), p010_dump.get()) != size_t(W))
                        throw std::runtime_error("--dump-p010 write failed");
                }
            }
        }

        encode_queue.push(std::move(slot));
        ++frames_out;
    };

    DemuxQueue demux(3);
    std::thread feeder([&] {
        try {
            for (;;) {
                const int r = av_read_frame(raw_input, packet.get());
                if (r == AVERROR_EOF)
                    break;
                check("cannot read packet", r);
                if (packet->stream_index == stream_index)
                    demux.push(packet.get());
                av_packet_unref(packet.get());
            }
        } catch (...) {
            demux.store_error(std::current_exception());
        }
        demux.close();
    });
    bool draining = false;
    std::exception_ptr feeder_error;
    try {
        for (;;) {
            AVPacket* next = demux.pop();
            if (!next)
                break;
            const int r = avcodec_send_packet(decoder.get(), next);
            const int64_t packet_pos = next->pos;
            av_packet_unref(next);
            if (r == AVERROR_INVALIDDATA) {
                std::fprintf(stderr, "state_aware_gpu: skipped corrupt packet at byte %lld\n", static_cast<long long>(packet_pos));
                continue;
            }
            check("decoding failed", r);
            bool got_frame = false;
            for (;;) {
                const int got = avcodec_receive_frame(decoder.get(), decoded.get());
                if (got == AVERROR(EAGAIN))
                    break;
                if (got == AVERROR_EOF) {
                    draining = true;
                    break;
                }
                check("decoding failed", got);
                got_frame = true;
                const int64_t pts = decoded->best_effort_timestamp;
                if (pts == AV_NOPTS_VALUE)
                    throw std::runtime_error("decoded frame has no timestamp");
                if (bounded && pts >= end_pts) {
                    draining = true;
                    av_frame_unref(decoded.get());
                    break;
                }
                if (pts >= start_pts) {
                    if (first_pts == AV_NOPTS_VALUE)
                        first_pts = pts;
                    if (pts < first_pts)
                        throw std::runtime_error("decoded timestamps went backwards");
                    process(decoded.get());
                }
                av_frame_unref(decoded.get());
            }
            if (draining)
                break;
            // Keep NVDEC fed while the GPU works: if the decoder went dry,
            // queue the next packet now so decode of N+1 overlaps process(N).
            // (Single send only - the receive loop above drains what's ready;
            // no EAGAIN spin.)
            if (!got_frame) {
                demux.rethrow_if_failed();
                continue;
            }
            demux.rethrow_if_failed();
        }
        demux.rethrow_if_failed();        if (!draining) {
            check("decoder flush failed", avcodec_send_packet(decoder.get(), nullptr));
            for (;;) {
                const int got = avcodec_receive_frame(decoder.get(), decoded.get());
                if (got == AVERROR_EOF || got == AVERROR(EAGAIN))
                    break;
                check("decoding failed", got);
                const int64_t pts = decoded->best_effort_timestamp;
                if (pts == AV_NOPTS_VALUE)
                    throw std::runtime_error("decoded frame has no timestamp");
                if (!bounded || pts < end_pts) {
                    if (pts >= start_pts) {
                        if (first_pts == AV_NOPTS_VALUE)
                            first_pts = pts;
                        if (pts < first_pts)
                            throw std::runtime_error("decoded timestamps went backwards");
                        process(decoded.get());
                    }
                }
                av_frame_unref(decoded.get());
            }
        }
    } catch (...) {
        feeder_error = std::current_exception();
    }
    demux.close();
    feeder.join();
    if (feeder_error || frames_out == 0) {
        encode_queue.close();
        encoder_thread.join();
        if (feeder_error)
            std::rethrow_exception(feeder_error);
        throw std::runtime_error("no frames in the requested interval");
    }

    {
        EncodeSlot end_of_stream;
        end_of_stream.end_of_stream = true;
        encode_queue.push(std::move(end_of_stream));
    }
    encode_queue.close();
    encoder_thread.join();
    {
        std::lock_guard<std::mutex> lock(encode_error_mutex);
        if (encode_error)
            std::rethrow_exception(encode_error);
    }
    if (packets_spooled != frames_out)
        throw std::runtime_error("encoder produced " + std::to_string(packets_spooled) + " packets for " +
                                 std::to_string(frames_out) + " frames");
    check_halide("stats download failed", previous_stats->copy_to_host());
    driver.synchronize(*g_cuda);
    if (detector)
        detector->close();
    const auto pipeline_finished = Clock::now();

    const unsigned max_cll = unsigned(std::min(65535.0, std::ceil(double((*previous_stats)(0)))));
    const unsigned max_fall = unsigned(std::min(65535.0, std::ceil(double((*previous_stats)(1)))));
    const std::vector<uint8_t> sei = hdr10_sei(max_cll, max_fall, o.display_peak);

    AVFormatContext* raw_output = nullptr;
    check("cannot create Matroska muxer",
          avformat_alloc_output_context2(&raw_output, nullptr, "matroska", o.output.c_str()));
    std::unique_ptr<AVFormatContext, OutputDeleter> muxer(raw_output);
    AVStream* out_stream = avformat_new_stream(raw_output, nullptr);
    if (!out_stream)
        fail("cannot create output stream", AVERROR(ENOMEM));
    check("cannot copy filtered parameters", avcodec_parameters_copy(out_stream->codecpar, bsf->par_out));
    out_stream->codecpar->codec_tag = 0;
    out_stream->time_base = bsf->time_base_out;
    out_stream->avg_frame_rate = fps;
    out_stream->r_frame_rate = fps;

    AVPacketSideData* mastering_data =
        av_packet_side_data_new(&out_stream->codecpar->coded_side_data, &out_stream->codecpar->nb_coded_side_data,
                                AV_PKT_DATA_MASTERING_DISPLAY_METADATA, sizeof(AVMasteringDisplayMetadata), 0);
    if (!mastering_data)
        fail("cannot attach mastering display metadata", AVERROR(ENOMEM));
    auto* mastering = reinterpret_cast<AVMasteringDisplayMetadata*>(mastering_data->data);
    std::memset(mastering, 0, sizeof(*mastering));
    for (int c = 0; c < 3; ++c) {
        mastering->display_primaries[c][0] = av_make_q(int(std::llround(kPrimaries[c][0] * 50000)), 50000);
        mastering->display_primaries[c][1] = av_make_q(int(std::llround(kPrimaries[c][1] * 50000)), 50000);
    }
    mastering->white_point[0] = av_make_q(int(std::llround(kWhite[0] * 50000)), 50000);
    mastering->white_point[1] = av_make_q(int(std::llround(kWhite[1] * 50000)), 50000);
    mastering->max_luminance = av_make_q(int(std::llround(double(o.display_peak) * 10000)), 10000);
    mastering->min_luminance = av_make_q(int(std::llround(kMinNits * 10000)), 10000);
    mastering->has_primaries = 1;
    mastering->has_luminance = 1;
    AVPacketSideData* light_data =
        av_packet_side_data_new(&out_stream->codecpar->coded_side_data, &out_stream->codecpar->nb_coded_side_data,
                                AV_PKT_DATA_CONTENT_LIGHT_LEVEL, sizeof(AVContentLightMetadata), 0);
    if (!light_data)
        fail("cannot attach content light metadata", AVERROR(ENOMEM));
    auto* light = reinterpret_cast<AVContentLightMetadata*>(light_data->data);
    light->MaxCLL = max_cll;
    light->MaxFALL = max_fall;

    if (!(raw_output->oformat->flags & AVFMT_NOFILE))
        check("cannot open output", avio_open(&raw_output->pb, o.output.c_str(), AVIO_FLAG_WRITE));
    check("cannot write Matroska header", avformat_write_header(raw_output, nullptr));

    if (std::fflush(spool.file) || std::fseek(spool.file, 0, SEEK_SET))
        throw std::runtime_error("cannot rewind packet spool");
    int64_t packets_muxed = 0;
    for (SpoolHeader header{}; spool.read(&header, sizeof(header), true);) {
        if (header.size <= 0)
            throw std::runtime_error("packet spool corrupt");
        check("cannot allocate packet", av_new_packet(packet.get(), header.size));
        spool.read(packet->data, size_t(packet->size), false);
        if (header.flags & AV_PKT_FLAG_KEY) {
            const std::vector<uint8_t> data = insert_sei(packet->data, size_t(packet->size), sei);
            check("cannot grow SEI packet", av_grow_packet(packet.get(), int(data.size()) - packet->size));
            std::memcpy(packet->data, data.data(), data.size());
        }
        packet->pts = header.pts;
        packet->dts = header.dts;
        packet->duration = header.duration;
        packet->flags = header.flags;
        packet->stream_index = out_stream->index;
        av_packet_rescale_ts(packet.get(), bsf->time_base_out, out_stream->time_base);
        check("cannot mux packet", av_interleaved_write_frame(raw_output, packet.get()));
        ++packets_muxed;
    }
    if (packets_muxed != packets_spooled)
        throw std::runtime_error("packet spool lost packets");
    check("cannot write Matroska trailer", av_write_trailer(raw_output));
    check("cannot close output", avio_closep(&raw_output->pb));
    const auto finished = Clock::now();

    std::printf("{\"frames\": %lld, \"width\": %d, \"height\": %d, \"source_width\": %d, \"source_height\": %d, "
                "\"crop\": [%d, %d, %d, %d], \"input_sw_format\": \"%s\", \"fps_num\": %d, \"fps_den\": %d, "
                "\"first_input_pts\": %lld, \"timebase_num\": %d, \"timebase_den\": %d, \"order\": \"%s\", "
                "\"pipeline_seconds\": %.6f, \"mux_seconds\": %.6f, \"total_seconds\": %.6f, "
                "\"max_cll\": %u, \"max_fall\": %u, \"frame_host_transfers\": %lld, \"device_syncs\": %lld, \"metadata_host_bytes\": 8, "
                "\"source_pitch_y\": %d, \"source_pitch_uv\": %d, \"output_pitch_y\": %d, \"output_pitch_uv\": %d, "
                "\"resample_chroma_hpos\": 128, \"resample_chroma_vpos\": 128, \"shared_cuda_context\": true, "
                "\"initial_stats_upload_bytes\": 8, \"direct_nvdec_surface\": true, "
                "\"decode_surface\": \"cuda\", \"encode_surface\": \"cuda\", \"packets\": %lld}\n",
                static_cast<long long>(frames_out), W, H, source_width, source_height, crop.width, crop.height, crop.x,
                crop.y, input_sw_format.c_str(), fps.num, fps.den, static_cast<long long>(first_pts), tb.num, tb.den,
                o.order.c_str(), seconds_between(pipeline_started, pipeline_finished),
                seconds_between(pipeline_finished, finished), seconds_between(started, finished), max_cll, max_fall,
                static_cast<long long>(frame_host_transfers), static_cast<long long>(device_syncs), source_pitch_y, source_pitch_uv,
                output_pitch_y, output_pitch_uv, static_cast<long long>(packets_muxed));
    std::fflush(stdout);
    return 0;
}

}

int main(int argc, char** argv)
{
    const auto started = Clock::now();
    try {
        return run(parse(argc, argv), started);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "state_aware_gpu: %s\n", error.what());
        return 1;
    }
}
