#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

struct AVFrame;
struct SwsContext;

namespace halide_onnx {

struct BgrView {
    const std::uint8_t* data;
    std::int32_t width;
    std::int32_t height;
    std::ptrdiff_t row_stride;
};

namespace detail {
struct FrameDeleter {
    void operator()(AVFrame* frame) const noexcept;
};
struct ScalerDeleter {
    void operator()(SwsContext* context) const noexcept;
};
}

class BgrImage {
public:
    BgrImage(std::int32_t width, std::int32_t height);
    ~BgrImage() noexcept;
    BgrImage(const BgrImage&) = delete;
    BgrImage& operator=(const BgrImage&) = delete;
    BgrImage(BgrImage&&) noexcept;
    BgrImage& operator=(BgrImage&&) noexcept;

    std::int32_t width() const noexcept;
    std::int32_t height() const noexcept;
    BgrView view() const noexcept;
    void make_writable();
    std::span<std::uint8_t> row(std::int32_t y);
    std::span<const std::uint8_t> row(std::int32_t y) const;

private:
    explicit BgrImage(std::unique_ptr<AVFrame, detail::FrameDeleter> frame);
    std::unique_ptr<AVFrame, detail::FrameDeleter> frame_;
    friend class BgrConverter;
    friend void write_image(const std::filesystem::path& path, const BgrImage& image);
};

class BgrConverter {
public:
    BgrConverter();
    ~BgrConverter() noexcept;
    BgrConverter(const BgrConverter&) = delete;
    BgrConverter& operator=(const BgrConverter&) = delete;
    BgrConverter(BgrConverter&&) noexcept;
    BgrConverter& operator=(BgrConverter&&) noexcept;

    BgrImage convert(const AVFrame& frame);

private:
    std::unique_ptr<SwsContext, detail::ScalerDeleter> scaler_;
};

BgrImage read_image(const std::filesystem::path& path);
void write_image(const std::filesystem::path& path, const BgrImage& image);

}
