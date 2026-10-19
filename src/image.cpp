#include "halide_onnx/yunet.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <execution>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <cstdlib>
#include <limits>

namespace halide_onnx {

namespace {

constexpr std::int32_t yunet_size = 640;

struct AxisSample {
    std::int32_t low;
    std::int32_t high;
    double weight;
};

std::array<AxisSample, yunet_size> axis_samples(std::int32_t source_extent) {
    std::array<AxisSample, yunet_size> samples;
    for (std::int32_t i = 0; i < yunet_size; ++i) {
        const double position = ((i + 0.5) * source_extent) / yunet_size - 0.5;
        const double base = std::floor(position);
        const auto index = static_cast<std::int64_t>(base);
        const auto clamp = [source_extent](std::int64_t value) {
            return static_cast<std::int32_t>(std::clamp<std::int64_t>(value, 0, source_extent - 1));
        };
        samples[i] = {clamp(index), clamp(index + 1), position - base};
    }
    return samples;
}

}

OwnedTensor preprocess_yunet(BgrView image, const TensorSpec& input) {
    constexpr std::array<std::int32_t, 4> expected{1, 3, yunet_size, yunet_size};
    if (!std::ranges::equal(input.shape, expected)) {
        throw std::invalid_argument("YuNet input must have shape [1,3,640,640]");
    }
    if (image.data == nullptr || image.width <= 0 || image.height <= 0 ||
        image.row_stride == std::numeric_limits<std::ptrdiff_t>::min() ||
        std::abs(image.row_stride) < static_cast<std::ptrdiff_t>(image.width) * 3 ||
        image.height - 1 > (std::numeric_limits<std::ptrdiff_t>::max() -
                            static_cast<std::ptrdiff_t>(image.width) * 3) /
                               std::abs(image.row_stride)) {
        throw std::invalid_argument("YuNet preprocessing requires a nonempty BGR image");
    }
    const auto xs = axis_samples(image.width);
    const auto ys = axis_samples(image.height);
    constexpr std::size_t plane = static_cast<std::size_t>(yunet_size) * yunet_size;
    OwnedTensor tensor{input, std::make_unique_for_overwrite<float[]>(plane * 3), plane * 3};
    float* const planes[3] = {tensor.storage.get(), tensor.storage.get() + plane,
                              tensor.storage.get() + 2 * plane};
    std::array<std::int32_t, yunet_size> rows;
    std::iota(rows.begin(), rows.end(), 0);
    std::for_each(std::execution::par, rows.begin(), rows.end(), [&](std::int32_t y) {
        const AxisSample& sy = ys[y];
        const std::uint8_t* top = image.data + sy.low * image.row_stride;
        const std::uint8_t* bottom = image.data + sy.high * image.row_stride;
        const std::size_t offset = static_cast<std::size_t>(y) * yunet_size;
        for (std::int32_t x = 0; x < yunet_size; ++x) {
            const AxisSample& sx = xs[x];
            const std::ptrdiff_t left = static_cast<std::ptrdiff_t>(sx.low) * 3;
            const std::ptrdiff_t right = static_cast<std::ptrdiff_t>(sx.high) * 3;
            for (int c = 0; c < 3; ++c) {
                const double upper = top[left + c] * (1.0 - sx.weight) + top[right + c] * sx.weight;
                const double lower =
                    bottom[left + c] * (1.0 - sx.weight) + bottom[right + c] * sx.weight;
                const double value = std::floor(upper * (1.0 - sy.weight) + lower * sy.weight + 0.5);
                planes[c][offset + x] = static_cast<float>(std::clamp(value, 0.0, 255.0));
            }
        }
    });
    return tensor;
}

}
