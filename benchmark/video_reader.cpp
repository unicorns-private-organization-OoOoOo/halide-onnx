#include "video_reader.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>
}

#include <stdexcept>
#include <string>

namespace halide_onnx::benchmark {
namespace {

struct FormatDeleter {
    void operator()(AVFormatContext* context) const noexcept { avformat_close_input(&context); }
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

[[noreturn]] void fail(const std::string& path, const char* what, int code)
{
    char message[AV_ERROR_MAX_STRING_SIZE] = {};
    av_strerror(code, message, sizeof(message));
    throw std::runtime_error(path + ": " + what + ": " + message);
}

void check(const std::string& path, const char* what, int code)
{
    if (code < 0)
        fail(path, what, code);
}

}

struct BufferDeleter {
    void operator()(AVBufferRef* buffer) const noexcept { av_buffer_unref(&buffer); }
};

AVPixelFormat choose_cuda(AVCodecContext*, const AVPixelFormat* formats)
{
    for (const AVPixelFormat* format = formats; *format != AV_PIX_FMT_NONE; ++format) {
        if (*format == AV_PIX_FMT_CUDA)
            return *format;
    }
    return AV_PIX_FMT_NONE;
}

struct VideoReader::State {
    std::string path;
    std::unique_ptr<AVFormatContext, FormatDeleter> format;
    std::unique_ptr<AVCodecContext, CodecDeleter> decoder;
    std::unique_ptr<AVBufferRef, BufferDeleter> device;
    std::unique_ptr<AVPacket, PacketDeleter> packet{av_packet_alloc()};
    std::unique_ptr<AVFrame, FrameDeleter> frame{av_frame_alloc()};
    std::unique_ptr<AVFrame, FrameDeleter> download{av_frame_alloc()};
    int stream = -1;
    double rate = 0;
    bool draining = false;
    bool finished = false;
};

VideoReader::VideoReader(const std::filesystem::path& path, int decode_threads, bool hardware)
    : state_(std::make_unique<State>())
{
    auto& s = *state_;
    const auto text = path.u8string();
    s.path.assign(reinterpret_cast<const char*>(text.data()), text.size());
    if (!s.packet || !s.frame || !s.download)
        fail(s.path, "allocation failed", AVERROR(ENOMEM));
    AVFormatContext* raw = nullptr;
    check(s.path, "cannot open input", avformat_open_input(&raw, s.path.c_str(), nullptr, nullptr));
    s.format.reset(raw);
    check(s.path, "cannot read stream information", avformat_find_stream_info(raw, nullptr));
    s.stream = av_find_best_stream(raw, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    check(s.path, "no video stream", s.stream);
    const AVStream* stream = raw->streams[s.stream];
    const AVCodec* codec = avcodec_find_decoder(stream->codecpar->codec_id);
    if (!codec)
        throw std::runtime_error(s.path + ": no decoder for video stream");
    s.decoder.reset(avcodec_alloc_context3(codec));
    if (!s.decoder)
        fail(s.path, "decoder allocation failed", AVERROR(ENOMEM));
    check(s.path, "cannot copy codec parameters", avcodec_parameters_to_context(s.decoder.get(), stream->codecpar));
    s.decoder->thread_count = decode_threads;
    if (hardware) {
        AVBufferRef* device = nullptr;
        check(s.path, "cannot create CUDA decode device",
              av_hwdevice_ctx_create(&device, AV_HWDEVICE_TYPE_CUDA, nullptr, nullptr, 0));
        s.device.reset(device);
        s.decoder->hw_device_ctx = av_buffer_ref(device);
        if (!s.decoder->hw_device_ctx)
            fail(s.path, "decode device reference failed", AVERROR(ENOMEM));
        s.decoder->get_format = choose_cuda;
    }
    check(s.path, "cannot open decoder", avcodec_open2(s.decoder.get(), codec, nullptr));
    s.rate = av_q2d(av_guess_frame_rate(raw, const_cast<AVStream*>(stream), nullptr));
}

VideoReader::~VideoReader() noexcept = default;

const AVFrame* VideoReader::next()
{
    auto& s = *state_;
    while (!s.finished) {
        int result = avcodec_receive_frame(s.decoder.get(), s.frame.get());
        if (result >= 0) {
            if (s.frame->format != AV_PIX_FMT_CUDA)
                return s.frame.get();
            av_frame_unref(s.download.get());
            check(s.path, "cannot download decoded frame", av_hwframe_transfer_data(s.download.get(), s.frame.get(), 0));
            check(s.path, "cannot copy frame properties", av_frame_copy_props(s.download.get(), s.frame.get()));
            return s.download.get();
        }
        if (result == AVERROR_EOF) {
            s.finished = true;
            break;
        }
        if (result != AVERROR(EAGAIN) || s.draining)
            fail(s.path, "decoding failed", result);
        result = av_read_frame(s.format.get(), s.packet.get());
        if (result == AVERROR_EOF) {
            check(s.path, "decoder flush failed", avcodec_send_packet(s.decoder.get(), nullptr));
            s.draining = true;
            continue;
        }
        check(s.path, "cannot read packet", result);
        if (s.packet->stream_index == s.stream)
            check(s.path, "decoding failed", avcodec_send_packet(s.decoder.get(), s.packet.get()));
        av_packet_unref(s.packet.get());
    }
    return nullptr;
}

int VideoReader::width() const noexcept
{
    return state_->decoder->width;
}

int VideoReader::height() const noexcept
{
    return state_->decoder->height;
}

double VideoReader::frame_rate() const noexcept
{
    return state_->rate;
}

}
