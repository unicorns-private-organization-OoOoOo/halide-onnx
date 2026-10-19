#pragma once

#include "halide_onnx/yunet.h"

#include <array>
#include <cstddef>
#include <vector>

namespace halide_onnx::detail {

struct YunetCandidate {
    std::array<double, 4> xywh;
    double score;
    std::size_t anchor;
};

double iou(const std::array<double, 4>& first, const std::array<double, 4>& second) noexcept;
void nms(std::vector<YunetCandidate>& candidates, const DetectorOptions& options);

}
