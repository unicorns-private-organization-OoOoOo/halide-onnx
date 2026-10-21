#pragma once

#include "halide_onnx/image.h"
#include "halide_onnx/session.h"

#include <array>
#include <filesystem>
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

struct Annotated {
    BgrImage image;
    std::vector<Detection> detections;
};

class YunetDetector {
public:
    YunetDetector(const CompiledModel& model, const std::filesystem::path& weights, DetectorOptions options = {},
                  const ModelKeys& keys = embedded_keys());
    std::vector<Detection> detect(BgrView image);
    Annotated annotate(const AVFrame& frame);
    void close();

private:
    const CompiledModel& model_;
    DetectorOptions options_;
    Session session_;
    BgrConverter converter_;
};

}
