#pragma once

#include <cstdint>

#include "HalideBuffer.h"

namespace state_aware {

struct GpuCrop {
    int x, y, width, height;
};

class GpuScalePlan {
public:
    GpuScalePlan(int source_width, int source_height, GpuCrop crop, int output_width, int output_height,
                 int chroma_hpos = 128, int chroma_vpos = 128);

    int linearize(halide_buffer_t *y, halide_buffer_t *uv, bool p010, bool full_range,
                  Halide::Runtime::Buffer<float, 3> &output);
    int reconstruct(halide_buffer_t *y, halide_buffer_t *uv,
                    Halide::Runtime::Buffer<float, 3> &output);

private:
    struct Axis {
        Halide::Runtime::Buffer<int32_t, 2> index;
        Halide::Runtime::Buffer<float, 2> weight;
        int first;
        int last;
    };

    static Axis buildAxis(int output_size, int crop_luma_size, int subsampling, int plane_offset, int position,
                          int weight_scale);

    Axis luma_x_, luma_y_, chroma_x_, chroma_y_;
};

}
