#pragma once

#include <filesystem>
#include <memory>

struct AVFrame;

namespace halide_onnx::benchmark {

class VideoReader {
public:
    VideoReader(const std::filesystem::path& path, int decode_threads, bool hardware);
    ~VideoReader() noexcept;
    VideoReader(const VideoReader&) = delete;
    VideoReader& operator=(const VideoReader&) = delete;

    const AVFrame* next();
    int width() const noexcept;
    int height() const noexcept;
    double frame_rate() const noexcept;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}
