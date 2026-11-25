#include "gpu_color.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "HalideRuntimeCuda.h"
#include "sa_nv12_linearize.h"
#include "sa_p010_linearize.h"
#include "rc_p010_decode.h"

namespace state_aware {

namespace {

constexpr double kLanczosTaps = 3.0;
constexpr double kPi = 3.14159265358979323846;

double lanczos(double distance) {
    if (distance == 0.0) return 1.0;
    if (distance >= kLanczosTaps) return 0.0;
    const double angle = kPi * distance;
    return kLanczosTaps * std::sin(angle) * std::sin(angle / kLanczosTaps) / (angle * angle);
}

template <typename T>
void upload(Halide::Runtime::Buffer<T, 2> &buffer) {
    buffer.set_host_dirty();
    if (buffer.copy_to_device(halide_cuda_device_interface()) != 0)
        throw std::runtime_error("GpuScalePlan: table upload failed");
}

}

GpuScalePlan::Axis GpuScalePlan::buildAxis(int output_size, int crop_luma_size, int subsampling, int plane_offset,
                                           int position, int weight_scale) {
    const int samples = crop_luma_size / subsampling;
    const double step = static_cast<double>(crop_luma_size) / output_size;
    const double filterScale = std::max(1.0, step / subsampling);
    const double radius = kLanczosTaps * filterScale;
    const int taps = static_cast<int>(std::ceil(2.0 * radius)) + 1;

    Axis axis{Halide::Runtime::Buffer<int32_t, 2>(taps, output_size), Halide::Runtime::Buffer<float, 2>(taps, output_size),
              std::numeric_limits<int>::max(), std::numeric_limits<int>::min()};
    std::vector<double> weights(taps);
    for (int o = 0; o < output_size; ++o) {
        const double lumaCenter = (o + 0.5) * step - 0.5;
        const double center = (lumaCenter - position / 256.0) / subsampling;
        const int start = static_cast<int>(std::floor(center - radius)) + 1;
        double total = 0.0;
        for (int t = 0; t < taps; ++t) {
            weights[t] = lanczos(std::abs(start + t - center) / filterScale);
            total += weights[t];
            axis.index(t, o) = plane_offset + std::clamp(start + t, 0, samples - 1);
            if (t && axis.index(t, o) == axis.index(t - 1, o)) {
                weights[t] += weights[t - 1];
                weights[t - 1] = 0.0;
            }
        }
        double error = 0.0;
        for (int t = 0; t < taps; ++t) {
            const double scaled = weights[t] * weight_scale / total + error;
            const long quantized = std::lround(scaled);
            error = scaled - quantized;
            axis.weight(t, o) = static_cast<float>(quantized) / weight_scale;
            if (quantized != 0) {
                axis.first = std::min(axis.first, axis.index(t, o));
                axis.last = std::max(axis.last, axis.index(t, o));
            }
        }
    }
    upload(axis.index);
    upload(axis.weight);
    return axis;
}

GpuScalePlan::GpuScalePlan(int source_width, int source_height, GpuCrop crop, int output_width, int output_height,
                           int chroma_hpos, int chroma_vpos) {
    if ((crop.x | crop.y | crop.width | crop.height | output_width | output_height) & 1)
        throw std::invalid_argument("GpuScalePlan: 4:2:0 crop and output dimensions must be even");
    if (crop.x < 0 || crop.y < 0 || crop.width < 2 || crop.height < 2 || crop.x + crop.width > source_width ||
        crop.y + crop.height > source_height)
        throw std::invalid_argument("GpuScalePlan: crop outside source");
    if (output_width <= 0 || output_height <= 0) throw std::invalid_argument("GpuScalePlan: empty output");

    luma_x_ = buildAxis(output_width, crop.width, 1, crop.x, 0, 1 << 14);
    luma_y_ = buildAxis(output_height, crop.height, 1, crop.y, 0, 1 << 12);
    chroma_x_ = buildAxis(output_width, crop.width, 2, crop.x / 2, chroma_hpos, 1 << 14);
    chroma_y_ = buildAxis(output_height, crop.height, 2, crop.y / 2, chroma_vpos, 1 << 12);
}

int GpuScalePlan::linearize(halide_buffer_t *y, halide_buffer_t *uv, bool p010, bool full_range,
                            Halide::Runtime::Buffer<float, 3> &output) {
    const auto run = p010 ? sa_p010_linearize : sa_nv12_linearize;
    return run(y, uv, full_range, luma_x_.index.raw_buffer(), luma_x_.weight.raw_buffer(), luma_y_.index.raw_buffer(),
               luma_y_.weight.raw_buffer(), chroma_x_.index.raw_buffer(), chroma_x_.weight.raw_buffer(),
               chroma_y_.index.raw_buffer(), chroma_y_.weight.raw_buffer(), luma_y_.first, luma_y_.last,
               chroma_y_.first, chroma_y_.last, output.raw_buffer());
}

int GpuScalePlan::reconstruct(halide_buffer_t *y, halide_buffer_t *uv,
                              Halide::Runtime::Buffer<float, 3> &output) {
    return rc_p010_decode(y,uv,false,luma_x_.index.raw_buffer(),luma_x_.weight.raw_buffer(),
        luma_y_.index.raw_buffer(),luma_y_.weight.raw_buffer(),chroma_x_.index.raw_buffer(),
        chroma_x_.weight.raw_buffer(),chroma_y_.index.raw_buffer(),chroma_y_.weight.raw_buffer(),
        luma_y_.first,luma_y_.last,chroma_y_.first,chroma_y_.last,output.raw_buffer());
}

}
