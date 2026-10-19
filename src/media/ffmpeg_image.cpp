#include "halide_onnx/image.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/error.h>
#include <libavutil/frame.h>
#include <libavutil/opt.h>
#include <libswscale/swscale.h>
}

#include <algorithm>
#include <cctype>
#include <fstream>
#include <stdexcept>
#include <string>

namespace halide_onnx {

void detail::FrameDeleter::operator()(AVFrame* frame) const noexcept
{
    av_frame_free(&frame);
}

void detail::ScalerDeleter::operator()(SwsContext* context) const noexcept
{
    sws_free_context(&context);
}

namespace {

using FramePtr = std::unique_ptr<AVFrame, detail::FrameDeleter>;

struct PacketDeleter {
    void operator()(AVPacket* packet) const noexcept { av_packet_free(&packet); }
};
struct CodecDeleter {
    void operator()(AVCodecContext* context) const noexcept { avcodec_free_context(&context); }
};
struct FormatDeleter {
    void operator()(AVFormatContext* context) const noexcept { avformat_close_input(&context); }
};

using PacketPtr = std::unique_ptr<AVPacket, PacketDeleter>;
using CodecPtr = std::unique_ptr<AVCodecContext, CodecDeleter>;
using FormatPtr = std::unique_ptr<AVFormatContext, FormatDeleter>;
using ScalerPtr = std::unique_ptr<SwsContext, detail::ScalerDeleter>;

std::string utf8(const std::filesystem::path& path)
{
    const auto text = path.u8string();
    return {reinterpret_cast<const char*>(text.data()), text.size()};
}

[[noreturn]] void fail(const std::filesystem::path& path, const char* what, int code)
{
    char message[AV_ERROR_MAX_STRING_SIZE] = {};
    av_strerror(code, message, sizeof(message));
    throw std::runtime_error(utf8(path) + ": " + what + ": " + message);
}

[[noreturn]] void fail(const std::filesystem::path& path, const char* what)
{
    throw std::runtime_error(utf8(path) + ": " + what);
}

void check(const std::filesystem::path& path, const char* what, int code)
{
    if (code < 0)
        fail(path, what, code);
}

FramePtr alloc_frame(const std::filesystem::path& path)
{
    FramePtr frame(av_frame_alloc());
    if (!frame)
        fail(path, "frame allocation failed", AVERROR(ENOMEM));
    return frame;
}

ScalerPtr make_scaler(const std::filesystem::path& path)
{
    ScalerPtr scaler(sws_alloc_context());
    if (!scaler)
        fail(path, "scaler allocation failed", AVERROR(ENOMEM));
    check(path, "cannot set scaler threads", av_opt_set_int(scaler.get(), "threads", 0, 0));
    check(path, "cannot set scaler flags",
          av_opt_set_int(scaler.get(), "sws_flags", SWS_BILINEAR | SWS_ACCURATE_RND | SWS_BITEXACT, 0));
    return scaler;
}

FramePtr convert(const std::filesystem::path& path, const AVFrame& source, AVPixelFormat format,
                 AVColorSpace space, AVColorRange range, SwsContext& scaler)
{
    FramePtr target = alloc_frame(path);
    target->format = format;
    target->width = source.width;
    target->height = source.height;
    target->colorspace = space;
    target->color_range = range;
    target->color_primaries = source.color_primaries;
    target->color_trc = source.color_trc;
    check(path, "frame buffer allocation failed", av_frame_get_buffer(target.get(), 0));
    check(path, "pixel conversion failed", sws_scale_frame(&scaler, target.get(), &source));
    return target;
}

const std::filesystem::path frame_label = "AVFrame";

std::string lower_extension(const std::filesystem::path& path)
{
    auto text = utf8(path.extension());
    std::ranges::transform(text, text.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

}

BgrImage::BgrImage(std::int32_t width, std::int32_t height)
{
    if (width <= 0 || height <= 0)
        throw std::invalid_argument("BgrImage dimensions must be positive");
    FramePtr frame(av_frame_alloc());
    if (!frame)
        throw std::bad_alloc();
    frame->format = AV_PIX_FMT_BGR24;
    frame->width = width;
    frame->height = height;
    frame->colorspace = AVCOL_SPC_RGB;
    frame->color_range = AVCOL_RANGE_JPEG;
    if (av_frame_get_buffer(frame.get(), 0) < 0)
        throw std::bad_alloc();
    frame_ = std::move(frame);
}

BgrConverter::BgrConverter() : scaler_(make_scaler(frame_label)) {}
BgrConverter::~BgrConverter() noexcept = default;
BgrConverter::BgrConverter(BgrConverter&&) noexcept = default;
BgrConverter& BgrConverter::operator=(BgrConverter&&) noexcept = default;

BgrImage BgrConverter::convert(const AVFrame& frame)
{
    if (frame.width <= 0 || frame.height <= 0)
        fail(frame_label, "frame has invalid dimensions");
    if (frame.format != AV_PIX_FMT_BGR24)
        return BgrImage(halide_onnx::convert(frame_label, frame, AV_PIX_FMT_BGR24, AVCOL_SPC_RGB,
                                             AVCOL_RANGE_JPEG, *scaler_));
    FramePtr copy(av_frame_clone(&frame));
    if (!copy)
        fail(frame_label, "frame reference failed", AVERROR(ENOMEM));
    copy->colorspace = AVCOL_SPC_RGB;
    copy->color_range = AVCOL_RANGE_JPEG;
    return BgrImage(std::move(copy));
}

BgrImage::BgrImage(std::unique_ptr<AVFrame, detail::FrameDeleter> frame) : frame_(std::move(frame)) {}

BgrImage::~BgrImage() noexcept = default;
BgrImage::BgrImage(BgrImage&&) noexcept = default;
BgrImage& BgrImage::operator=(BgrImage&&) noexcept = default;

std::int32_t BgrImage::width() const noexcept
{
    return frame_ ? frame_->width : 0;
}

std::int32_t BgrImage::height() const noexcept
{
    return frame_ ? frame_->height : 0;
}

BgrView BgrImage::view() const noexcept
{
    if (!frame_)
        return {nullptr, 0, 0, 0};
    return {frame_->data[0], frame_->width, frame_->height, frame_->linesize[0]};
}

void BgrImage::make_writable()
{
    if (!frame_)
        throw std::logic_error("BgrImage is empty");
    if (av_frame_make_writable(frame_.get()) < 0)
        throw std::runtime_error("BgrImage could not be made writable");
}

std::span<std::uint8_t> BgrImage::row(std::int32_t y)
{
    if (!frame_ || y < 0 || y >= frame_->height)
        throw std::out_of_range("BgrImage row out of range");
    return {frame_->data[0] + static_cast<std::ptrdiff_t>(y) * frame_->linesize[0],
            static_cast<std::size_t>(frame_->width) * 3};
}

std::span<const std::uint8_t> BgrImage::row(std::int32_t y) const
{
    if (!frame_ || y < 0 || y >= frame_->height)
        throw std::out_of_range("BgrImage row out of range");
    return {frame_->data[0] + static_cast<std::ptrdiff_t>(y) * frame_->linesize[0],
            static_cast<std::size_t>(frame_->width) * 3};
}

BgrImage read_image(const std::filesystem::path& path)
{
    const std::string name = utf8(path);
    AVFormatContext* raw_format = nullptr;
    check(path, "cannot open input", avformat_open_input(&raw_format, name.c_str(), nullptr, nullptr));
    FormatPtr format(raw_format);
    check(path, "cannot read stream information", avformat_find_stream_info(format.get(), nullptr));
    const int stream = av_find_best_stream(format.get(), AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    check(path, "no image stream", stream);
    const AVCodecParameters* parameters = format->streams[stream]->codecpar;
    const AVCodec* codec = avcodec_find_decoder(parameters->codec_id);
    if (!codec)
        fail(path, "no decoder for image stream");
    CodecPtr decoder(avcodec_alloc_context3(codec));
    if (!decoder)
        fail(path, "decoder allocation failed", AVERROR(ENOMEM));
    check(path, "cannot copy codec parameters", avcodec_parameters_to_context(decoder.get(), parameters));
    decoder->thread_count = 1;
    check(path, "cannot open decoder", avcodec_open2(decoder.get(), codec, nullptr));

    PacketPtr packet(av_packet_alloc());
    if (!packet)
        fail(path, "packet allocation failed", AVERROR(ENOMEM));
    FramePtr frame = alloc_frame(path);
    bool pending = false;
    bool draining = false;
    for (;;) {
        int result = avcodec_receive_frame(decoder.get(), frame.get());
        if (result >= 0)
            break;
        if (result == AVERROR_EOF)
            fail(path, "no decoded image");
        if (result != AVERROR(EAGAIN) || draining)
            fail(path, "decoding failed", result);
        if (!pending) {
            result = av_read_frame(format.get(), packet.get());
            if (result == AVERROR_EOF) {
                check(path, "decoder flush failed", avcodec_send_packet(decoder.get(), nullptr));
                draining = true;
                continue;
            }
            check(path, "cannot read packet", result);
            if (packet->stream_index != stream) {
                av_packet_unref(packet.get());
                continue;
            }
            pending = true;
        }
        result = avcodec_send_packet(decoder.get(), packet.get());
        if (result == AVERROR(EAGAIN))
            continue;
        check(path, "decoding failed", result);
        av_packet_unref(packet.get());
        pending = false;
    }

    if (frame->width <= 0 || frame->height <= 0)
        fail(path, "decoded image has invalid dimensions");
    return BgrConverter().convert(*frame);
}

void write_image(const std::filesystem::path& path, const BgrImage& image)
{
    if (!image.frame_)
        fail(path, "cannot encode an empty image");
    const std::string extension = lower_extension(path);
    const bool png = extension == ".png";
    if (!png && extension != ".jpg" && extension != ".jpeg")
        fail(path, "unsupported output extension");
    const AVPixelFormat pixel_format = png ? AV_PIX_FMT_RGB24 : AV_PIX_FMT_YUV444P;
    const AVColorSpace space = png ? AVCOL_SPC_RGB : AVCOL_SPC_BT470BG;
    const AVFrame& source = *image.frame_;

    const AVCodec* codec = avcodec_find_encoder(png ? AV_CODEC_ID_PNG : AV_CODEC_ID_MJPEG);
    if (!codec)
        fail(path, "encoder unavailable");
    CodecPtr encoder(avcodec_alloc_context3(codec));
    if (!encoder)
        fail(path, "encoder allocation failed", AVERROR(ENOMEM));
    encoder->width = source.width;
    encoder->height = source.height;
    encoder->pix_fmt = pixel_format;
    encoder->time_base = {1, 1};
    encoder->thread_count = 1;
    encoder->color_range = AVCOL_RANGE_JPEG;
    encoder->colorspace = space;
    encoder->color_primaries = source.color_primaries;
    encoder->color_trc = source.color_trc;
    if (!png) {
        encoder->flags |= AV_CODEC_FLAG_QSCALE;
        encoder->global_quality = 2 * FF_QP2LAMBDA;
    }
    check(path, "cannot open encoder", avcodec_open2(encoder.get(), codec, nullptr));

    FramePtr frame = convert(path, source, pixel_format, space, AVCOL_RANGE_JPEG, *make_scaler(path));
    frame->pts = 0;
    if (!png)
        frame->quality = encoder->global_quality;

    if (const auto parent = path.parent_path(); !parent.empty())
        std::filesystem::create_directories(parent);
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file)
        fail(path, "cannot open output file");

    PacketPtr packet(av_packet_alloc());
    if (!packet)
        fail(path, "packet allocation failed", AVERROR(ENOMEM));
    const auto drain = [&] {
        for (;;) {
            const int result = avcodec_receive_packet(encoder.get(), packet.get());
            if (result == AVERROR(EAGAIN) || result == AVERROR_EOF)
                return result;
            check(path, "encoding failed", result);
            file.write(reinterpret_cast<const char*>(packet->data), packet->size);
            av_packet_unref(packet.get());
            if (!file)
                fail(path, "write failed");
        }
    };
    const auto submit = [&](const AVFrame* input) {
        for (;;) {
            const int result = avcodec_send_frame(encoder.get(), input);
            if (result != AVERROR(EAGAIN)) {
                check(path, "encoding failed", result);
                return;
            }
            if (drain() == AVERROR_EOF)
                fail(path, "encoder ended before accepting input");
        }
    };
    submit(frame.get());
    drain();
    submit(nullptr);
    if (drain() != AVERROR_EOF)
        fail(path, "encoder did not finish");
    file.close();
    if (!file)
        fail(path, "write failed");
}

}
