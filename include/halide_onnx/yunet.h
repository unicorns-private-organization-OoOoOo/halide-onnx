#pragma once

#include "halide_onnx/image.h"
#include "halide_onnx/session.h"

#include <array>
#include <cstddef>
#include <span>
#include <vector>

namespace halide_onnx {

struct DetectorOptions {
    double confidence = 0.6;
    double iou_threshold = 0.3;
    std::size_t top_k = 5000;
};

struct Detection {
    std::array<double, 4> xyxy;
    double score;
    std::array<std::array<float, 2>, 5> landmarks;
};

OwnedTensor preprocess_yunet(BgrView image, const TensorSpec& input);
std::vector<Detection> decode_yunet(std::span<const TensorView> outputs, int image_width,
                                    int image_height, const DetectorOptions& options);
void draw_boxes(BgrImage& image, std::span<const Detection> detections);

}
