#include "halide_onnx/yunet.h"

#include "halide_onnx/detail/yunet_post.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace halide_onnx {

namespace detail {

double iou(const std::array<double, 4>& first, const std::array<double, 4>& second) noexcept {
    const double x1 = std::max(first[0], second[0]);
    const double y1 = std::max(first[1], second[1]);
    const double x2 = std::min(first[0] + first[2], second[0] + second[2]);
    const double y2 = std::min(first[1] + first[3], second[1] + second[3]);
    const double inter = std::max(0.0, x2 - x1) * std::max(0.0, y2 - y1);
    const double area_union = first[2] * first[3] + second[2] * second[3] - inter;
    return area_union > 0.0 ? inter / std::max(area_union, 1e-12) : 0.0;
}

void nms(std::vector<YunetCandidate>& candidates, const DetectorOptions& options) {
    for (const YunetCandidate& candidate : candidates) {
        if (!std::isfinite(candidate.score) ||
            !std::ranges::all_of(candidate.xywh, [](double v) { return std::isfinite(v); })) {
            throw std::invalid_argument("YuNet candidate has non-finite score or geometry");
        }
    }
    std::erase_if(candidates, [&](const YunetCandidate& candidate) {
        return candidate.score < options.confidence;
    });
    std::ranges::stable_sort(candidates, [](const YunetCandidate& a, const YunetCandidate& b) {
        return a.score > b.score;
    });
    if (candidates.size() > options.top_k) {
        candidates.resize(options.top_k);
    }
    std::size_t kept = 0;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const bool suppressed = std::any_of(candidates.begin(), candidates.begin() + kept,
                                            [&](const YunetCandidate& prior) {
                                                return iou(prior.xywh, candidates[i].xywh) >
                                                       options.iou_threshold;
                                            });
        if (!suppressed) {
            candidates[kept++] = candidates[i];
        }
    }
    candidates.resize(kept);
}

}

namespace {

constexpr int yunet_size = 640;
constexpr std::array<int, 3> strides{8, 16, 32};

struct StrideHeads {
    const float* cls;
    const float* obj;
    const float* bbox;
    const float* kps;
    std::size_t anchor_base;
};

const float* find_head(std::span<const TensorView> outputs, const std::string& name,
                       std::int32_t anchors, std::int32_t channels) {
    const TensorView* found = nullptr;
    for (const TensorView& view : outputs) {
        if (view.spec.name != name) {
            continue;
        }
        if (found != nullptr) {
            throw std::invalid_argument("duplicate YuNet output " + name);
        }
        found = &view;
    }
    if (found == nullptr) {
        throw std::invalid_argument("missing YuNet output " + name);
    }
    const std::array<std::int32_t, 3> expected{1, anchors, channels};
    if (!std::ranges::equal(found->spec.shape, expected) ||
        found->values.size() != static_cast<std::size_t>(anchors) * channels) {
        throw std::invalid_argument("YuNet output " + name + " has an unexpected shape");
    }
    return found->values.data();
}

void require_finite(double value) {
    if (!std::isfinite(value)) {
        throw std::runtime_error("YuNet decoding produced a non-finite value");
    }
}

}

std::vector<Detection> decode_yunet(std::span<const TensorView> outputs, int image_width,
                                    int image_height, const DetectorOptions& options) {
    if (image_width <= 0 || image_height <= 0) {
        throw std::invalid_argument("YuNet decoding requires positive image dimensions");
    }
    if (!std::isfinite(options.confidence) || !std::isfinite(options.iou_threshold)) {
        throw std::invalid_argument("YuNet detector thresholds must be finite");
    }
    std::array<StrideHeads, 3> heads{};
    std::size_t anchor_count = 0;
    for (std::size_t i = 0; i < strides.size(); ++i) {
        const int cols = yunet_size / strides[i];
        const int anchors = cols * cols;
        const std::string suffix = "_" + std::to_string(strides[i]);
        heads[i] = {find_head(outputs, "cls" + suffix, anchors, 1),
                    find_head(outputs, "obj" + suffix, anchors, 1),
                    find_head(outputs, "bbox" + suffix, anchors, 4),
                    find_head(outputs, "kps" + suffix, anchors, 10), anchor_count};
        anchor_count += static_cast<std::size_t>(anchors);
    }
    std::vector<detail::YunetCandidate> candidates;
    candidates.reserve(anchor_count);
    for (std::size_t i = 0; i < strides.size(); ++i) {
        const double stride = strides[i];
        const int cols = yunet_size / strides[i];
        const StrideHeads& head = heads[i];
        for (int index = 0; index < cols * cols; ++index) {
            const double cls = std::clamp(static_cast<double>(head.cls[index]), 0.0, 1.0);
            const double obj = std::clamp(static_cast<double>(head.obj[index]), 0.0, 1.0);
            const double score = std::sqrt(cls * obj);
            require_finite(score);
            const float* box = head.bbox + static_cast<std::size_t>(index) * 4;
            const double cx = (index % cols + static_cast<double>(box[0])) * stride;
            const double cy = (index / cols + static_cast<double>(box[1])) * stride;
            const double w = std::exp(static_cast<double>(box[2])) * stride;
            const double h = std::exp(static_cast<double>(box[3])) * stride;
            const std::array<double, 4> xywh{cx - w / 2, cy - h / 2, w, h};
            for (double value : xywh) {
                require_finite(value);
            }
            candidates.push_back({xywh, score, head.anchor_base + static_cast<std::size_t>(index)});
        }
    }
    detail::nms(candidates, options);
    const double sx = static_cast<double>(image_width) / yunet_size;
    const double sy = static_cast<double>(image_height) / yunet_size;
    std::vector<Detection> detections;
    detections.reserve(candidates.size());
    for (const detail::YunetCandidate& candidate : candidates) {
        std::size_t stride_index = 0;
        while (stride_index + 1 < strides.size() &&
               candidate.anchor >= heads[stride_index + 1].anchor_base) {
            ++stride_index;
        }
        const double stride = strides[stride_index];
        const int cols = yunet_size / strides[stride_index];
        const std::size_t index = candidate.anchor - heads[stride_index].anchor_base;
        const double col = static_cast<double>(index % cols);
        const double row = static_cast<double>(index / cols);
        const auto& [x, y, w, h] = candidate.xywh;
        const double left = x * sx;
        const double top = y * sy;
        const double scaled_width = w * sx;
        const double scaled_height = h * sy;
        const double right = left + scaled_width;
        const double bottom = top + scaled_height;
        for (double value : {left, top, scaled_width, scaled_height, right, bottom}) {
            require_finite(value);
        }
        Detection detection{{std::max(0.0, left), std::max(0.0, top),
                             std::min(static_cast<double>(image_width), right),
                             std::min(static_cast<double>(image_height), bottom)},
                            candidate.score,
                            {}};
        const float* kps = heads[stride_index].kps + index * 10;
        for (std::size_t k = 0; k < 5; ++k) {
            const double kx = (static_cast<double>(kps[2 * k]) + col) * stride * sx;
            const double ky = (static_cast<double>(kps[2 * k + 1]) + row) * stride * sy;
            require_finite(kx);
            require_finite(ky);
            detection.landmarks[k] = {
                static_cast<float>(std::clamp(kx, 0.0, static_cast<double>(image_width))),
                static_cast<float>(std::clamp(ky, 0.0, static_cast<double>(image_height)))};
        }
        detections.push_back(detection);
    }
    return detections;
}

void draw_boxes(BgrImage& image, std::span<const Detection> detections) {
    if (detections.empty()) {
        return;
    }
    image.make_writable();
    const std::int32_t width = image.width();
    const std::int32_t height = image.height();
    const auto paint = [&](std::int32_t x0, std::int32_t x1, std::int32_t y0, std::int32_t y1) {
        for (std::int32_t y = y0; y <= y1; ++y) {
            const std::span<std::uint8_t> row = image.row(y);
            for (std::int32_t x = x0; x <= x1; ++x) {
                row[static_cast<std::size_t>(x) * 3] = 0;
                row[static_cast<std::size_t>(x) * 3 + 1] = 0;
                row[static_cast<std::size_t>(x) * 3 + 2] = 255;
            }
        }
    };
    for (const Detection& detection : detections) {
        const auto& [x1, y1, x2, y2] = detection.xyxy;
        if (!std::isfinite(x1) || !std::isfinite(y1) || !std::isfinite(x2) || !std::isfinite(y2)) {
            throw std::invalid_argument("YuNet detection has non-finite coordinates");
        }
        if (x2 <= x1 || y2 <= y1) {
            continue;
        }
        const double left_raw = std::floor(x1);
        const double top_raw = std::floor(y1);
        const double right_raw = std::ceil(x2) - 1.0;
        const double bottom_raw = std::ceil(y2) - 1.0;
        if (right_raw < 0.0 || bottom_raw < 0.0 || left_raw >= width || top_raw >= height) {
            continue;
        }
        const auto left = static_cast<std::int32_t>(std::max(left_raw, 0.0));
        const auto top = static_cast<std::int32_t>(std::max(top_raw, 0.0));
        const auto right = static_cast<std::int32_t>(std::min(right_raw, width - 1.0));
        const auto bottom = static_cast<std::int32_t>(std::min(bottom_raw, height - 1.0));
        if (left > right || top > bottom) {
            continue;
        }
        paint(left, right, top, std::min(bottom, top + 2));
        paint(left, right, std::max(top, bottom - 2), bottom);
        paint(left, std::min(right, left + 2), top, bottom);
        paint(std::max(left, right - 2), right, top, bottom);
    }
}

YunetDetector::YunetDetector(const CompiledModel& model, const std::filesystem::path& weights, DetectorOptions options,
                             const ModelKeys& keys)
    : model_(model), options_(options), session_(model, weights, keys)
{
    if (model.inputs.size() != 1) {
        throw std::invalid_argument(std::string(model.name) + ": YuNet descriptor must declare exactly one input");
    }
}

std::vector<Detection> YunetDetector::detect(BgrView image)
{
    const OwnedTensor input = preprocess_yunet(image, model_.inputs[0]);
    const TensorView view = input.view();
    const std::vector<OwnedTensor> outputs = session_.run({&view, 1});
    std::vector<TensorView> views;
    views.reserve(outputs.size());
    for (const OwnedTensor& output : outputs) {
        views.push_back(output.view());
    }
    return decode_yunet(views, image.width, image.height, options_);
}

Annotated YunetDetector::annotate(const AVFrame& frame)
{
    Annotated result{converter_.convert(frame), {}};
    result.detections = detect(result.image.view());
    result.image.make_writable();
    draw_boxes(result.image, result.detections);
    return result;
}

void YunetDetector::close()
{
    session_.close();
}

}
