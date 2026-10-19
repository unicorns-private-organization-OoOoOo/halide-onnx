#include "halide_onnx/detail/yunet_post.h"
#include "halide_onnx/image.h"
#include "halide_onnx/yunet.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using halide_onnx::BgrImage;
using halide_onnx::Detection;
using halide_onnx::DetectorOptions;
using halide_onnx::TensorSpec;
using halide_onnx::TensorView;
using halide_onnx::decode_yunet;
using halide_onnx::draw_boxes;
using halide_onnx::detail::YunetCandidate;
using halide_onnx::tests::TestSuite;
using halide_onnx::tests::expect_error;
using halide_onnx::tests::require;

constexpr std::array<int, 3> strides{8, 16, 32};
constexpr std::array<int, 4> channels{1, 1, 4, 10};
constexpr std::array<const char*, 4> kinds{"cls", "obj", "bbox", "kps"};
enum Kind { Cls = 0, Obj = 1, Bbox = 2, Kps = 3 };

template<class Function>
void run_case(TestSuite& suite, std::string_view name, Function&& function) {
    try {
        function();
        suite.pass();
    } catch (const std::exception& error) {
        suite.fail(name, error.what());
    } catch (...) {
        suite.fail(name, "non-standard exception");
    }
}

class HeadSet {
public:
    HeadSet();
    HeadSet(const HeadSet&) = delete;
    HeadSet& operator=(const HeadSet&) = delete;

    void score(int stride_index, int anchor, float cls, float obj);
    void box(int stride_index, int anchor, std::array<float, 4> deltas);
    void landmarks(int stride_index, int anchor, std::array<float, 10> offsets);
    std::vector<float>& values(Kind kind, int stride_index);
    std::array<std::int32_t, 3>& shape(Kind kind, int stride_index);
    std::string& name(Kind kind, int stride_index);
    std::vector<TensorView> views() const;

private:
    std::array<std::string, 12> names_;
    std::array<std::array<std::int32_t, 3>, 12> shapes_;
    std::array<std::vector<float>, 12> values_;
};

int anchors(int stride_index) {
    const int cols = 640 / strides[static_cast<std::size_t>(stride_index)];
    return cols * cols;
}

HeadSet::HeadSet() {
    for (int kind = 0; kind < 4; ++kind) {
        for (int s = 0; s < 3; ++s) {
            const auto index = static_cast<std::size_t>(kind * 3 + s);
            names_[index] = std::string(kinds[static_cast<std::size_t>(kind)]) + "_" +
                             std::to_string(strides[static_cast<std::size_t>(s)]);
            shapes_[index] = {1, anchors(s), channels[static_cast<std::size_t>(kind)]};
            values_[index].assign(static_cast<std::size_t>(anchors(s) * channels[static_cast<std::size_t>(kind)]),
                                  0.0f);
        }
    }
}

std::vector<float>& HeadSet::values(Kind kind, int stride_index) {
    return values_[static_cast<std::size_t>(kind * 3 + stride_index)];
}

std::array<std::int32_t, 3>& HeadSet::shape(Kind kind, int stride_index) {
    return shapes_[static_cast<std::size_t>(kind * 3 + stride_index)];
}

std::string& HeadSet::name(Kind kind, int stride_index) {
    return names_[static_cast<std::size_t>(kind * 3 + stride_index)];
}

void HeadSet::score(int stride_index, int anchor, float cls, float obj) {
    values(Cls, stride_index)[static_cast<std::size_t>(anchor)] = cls;
    values(Obj, stride_index)[static_cast<std::size_t>(anchor)] = obj;
}

void HeadSet::box(int stride_index, int anchor, std::array<float, 4> deltas) {
    std::copy(deltas.begin(), deltas.end(), values(Bbox, stride_index).begin() + anchor * 4);
}

void HeadSet::landmarks(int stride_index, int anchor, std::array<float, 10> offsets) {
    std::copy(offsets.begin(), offsets.end(), values(Kps, stride_index).begin() + anchor * 10);
}

std::vector<TensorView> HeadSet::views() const {
    std::vector<TensorView> result;
    result.reserve(12);
    for (std::size_t i = 0; i < 12; ++i) {
        result.push_back({{names_[i], shapes_[i]}, values_[i]});
    }
    return result;
}

void near(double actual, double expected, std::string_view what, double tolerance = 1e-9) {
    require(std::abs(actual - expected) <= tolerance,
            std::string(what) + ": expected " + std::to_string(expected) + ", received " +
                std::to_string(actual));
}

void exact(double actual, double expected, std::string_view what) {
    require(actual == expected, std::string(what) + ": expected " + std::to_string(expected) +
                                    ", received " + std::to_string(actual));
}

void check_box(const Detection& detection, std::array<double, 4> expected, double score) {
    for (std::size_t i = 0; i < 4; ++i) {
        near(detection.xyxy[i], expected[i], "box coordinate " + std::to_string(i));
    }
    near(detection.score, score, "score", 1e-7);
}

void check_landmarks(const Detection& detection, std::array<std::array<float, 2>, 5> expected) {
    for (std::size_t i = 0; i < 5; ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
            near(detection.landmarks[i][j], expected[i][j],
                 "landmark " + std::to_string(i) + "," + std::to_string(j), 1e-4);
        }
    }
}

std::vector<Detection> decode(const HeadSet& heads, int width, int height, double confidence) {
    DetectorOptions options;
    options.confidence = confidence;
    const auto views = heads.views();
    return decode_yunet(views, width, height, options);
}

void fill_stride_heads(HeadSet& heads) {
    heads.score(0, 2 * 80 + 3, 2.0f, 0.25f);
    heads.box(0, 2 * 80 + 3, {0.5f, 0.25f, 1.0f, 0.0f});
    heads.landmarks(0, 2 * 80 + 3, {0.0f, 0.0f, 0.5f, -0.25f, 1.0f, -0.5f, 1.5f, -0.75f, 2.0f, -1.0f});
    heads.score(1, 5 * 40 + 7, 1.0f, 1.0f);
    heads.landmarks(1, 5 * 40 + 7, {0.5f, 0.5f, 1.0f, 0.5f, 0.5f, 1.0f, -0.5f, 0.0f, 0.0f, -0.5f});
    heads.score(2, 10 * 20 + 4, 0.5625f, 1.0f);
    heads.box(2, 10 * 20 + 4, {0.0f, 0.5f, -1.0f, 1.0f});
    heads.score(0, 0, 1.0f, -3.0f);
    heads.score(1, 0, -1.0f, 1.0f);
    heads.score(2, 399, 0.2499f, 1.0f);
}

void check_stride_detections(const std::vector<Detection>& detections) {
    require(detections.size() == 3, "expected exactly three detections");
    check_box(detections[0], {104.0, 72.0, 120.0, 88.0}, 1.0);
    check_landmarks(detections[0], {{{120.0f, 88.0f}, {128.0f, 88.0f}, {120.0f, 96.0f},
                                     {104.0f, 80.0f}, {112.0f, 72.0f}}});
    const double w32 = std::exp(-1.0) * 32.0;
    const double h32 = std::exp(1.0) * 32.0;
    check_box(detections[1], {128.0 - w32 / 2.0, 336.0 - h32 / 2.0, 128.0 + w32 / 2.0, 336.0 + h32 / 2.0},
              0.75);
    check_landmarks(detections[1], {{{128.0f, 320.0f}, {128.0f, 320.0f}, {128.0f, 320.0f},
                                     {128.0f, 320.0f}, {128.0f, 320.0f}}});
    const double w8 = std::exp(1.0) * 8.0;
    check_box(detections[2], {28.0 - w8 / 2.0, 14.0, 28.0 + w8 / 2.0, 22.0}, 0.5);
    check_landmarks(detections[2], {{{24.0f, 16.0f}, {28.0f, 14.0f}, {32.0f, 12.0f},
                                     {36.0f, 10.0f}, {40.0f, 8.0f}}});
}

void test_decode(TestSuite& suite) {
    run_case(suite, "decode all strides with exponential sizes and landmarks", [] {
        HeadSet heads;
        fill_stride_heads(heads);
        check_stride_detections(decode(heads, 640, 640, 0.5));
    });
    run_case(suite, "decode clamps cls/obj and uses inclusive sqrt score", [] {
        HeadSet heads;
        fill_stride_heads(heads);
        const auto strict = decode(heads, 640, 640, 0.5000001);
        require(strict.size() == 2, "score exactly 0.5 must be excluded above threshold");
        const auto all = decode(heads, 640, 640, 0.0);
        require(all.size() >= 4, "zero threshold must include the 0.2499 candidate");
        near(all[3].score, 0.49989998999799957, "unclamped sqrt score", 1e-7);
    });
    run_case(suite, "decode accepts outputs in shuffled order", [] {
        HeadSet heads;
        fill_stride_heads(heads);
        auto views = heads.views();
        std::reverse(views.begin(), views.end());
        std::rotate(views.begin(), views.begin() + 5, views.end());
        DetectorOptions options;
        options.confidence = 0.5;
        check_stride_detections(decode_yunet(views, 640, 640, options));
    });
    run_case(suite, "decode maps and clips asymmetrically", [] {
        HeadSet heads;
        heads.score(2, 399, 1.0f, 1.0f);
        heads.box(2, 399, {1.0f, 1.0f, 0.0f, 0.0f});
        heads.landmarks(2, 399, {2.0f, 2.0f, 0.0f, 0.0f, 2.0f, -19.0f, -19.0f, 2.0f, 0.5f, 0.5f});
        heads.score(2, 0, 0.5625f, 1.0f);
        heads.landmarks(2, 0, {-1.0f, -1.0f, 0.5f, 0.5f, 0.0f, 0.0f, 30.0f, 30.0f, 1.0f, 0.0f});
        heads.score(1, 0, 0.25f, 1.0f);
        heads.box(1, 0, {-10.0f, 0.0f, 0.0f, 0.0f});
        const auto detections = decode(heads, 1280, 320, 0.5);
        require(detections.size() == 3, "off-image candidates must remain selected");
        check_box(detections[0], {1248.0, 312.0, 1280.0, 320.0}, 1.0);
        check_landmarks(detections[0], {{{1280.0f, 320.0f}, {1216.0f, 304.0f}, {1280.0f, 0.0f},
                                         {0.0f, 320.0f}, {1248.0f, 312.0f}}});
        check_box(detections[1], {0.0, 0.0, 32.0, 8.0}, 0.75);
        check_landmarks(detections[1], {{{0.0f, 0.0f}, {32.0f, 8.0f}, {0.0f, 0.0f},
                                         {1280.0f, 320.0f}, {64.0f, 0.0f}}});
        check_box(detections[2], {0.0, 0.0, -304.0, 4.0}, 0.5);
    });
}

void expect_decode_rejected(std::vector<TensorView> views, std::string_view what) {
    DetectorOptions options;
    options.confidence = 0.5;
    bool rejected = false;
    try {
        decode_yunet(views, 640, 640, options);
    } catch (const std::exception& error) {
        expect_error(error);
        rejected = true;
    }
    require(rejected, std::string(what) + " must be rejected");
}

template<class Function>
void expect_rejected(Function&& function, std::string_view what) {
    bool rejected = false;
    try {
        function();
    } catch (const std::exception& error) {
        expect_error(error);
        rejected = true;
    }
    require(rejected, std::string(what) + " must be rejected");
}

void test_validation(TestSuite& suite) {
    run_case(suite, "decode rejects missing output", [] {
        HeadSet heads;
        auto views = heads.views();
        views.erase(views.begin() + 7);
        expect_decode_rejected(views, "missing bbox_16");
    });
    run_case(suite, "decode rejects duplicate output", [] {
        HeadSet heads;
        auto views = heads.views();
        views.push_back(views[0]);
        expect_decode_rejected(views, "duplicate cls_8");
    });
    run_case(suite, "decode rejects duplicate replacing another output", [] {
        HeadSet heads;
        auto views = heads.views();
        views[1] = views[0];
        expect_decode_rejected(views, "cls_8 replacing cls_16");
    });
    run_case(suite, "decode rejects unknown output name", [] {
        HeadSet heads;
        heads.name(Kps, 2) = "kps_64";
        expect_decode_rejected(heads.views(), "unknown kps_64");
    });
    run_case(suite, "decode rejects wrong channel extent", [] {
        HeadSet heads;
        heads.shape(Bbox, 0)[2] = 5;
        heads.values(Bbox, 0).resize(6400 * 5);
        expect_decode_rejected(heads.views(), "bbox_8 [1,6400,5]");
    });
    run_case(suite, "decode rejects wrong anchor extent", [] {
        HeadSet heads;
        heads.shape(Obj, 1)[1] = 1601;
        heads.values(Obj, 1).resize(1601);
        expect_decode_rejected(heads.views(), "obj_16 [1,1601,1]");
    });
    run_case(suite, "decode rejects wrong batch extent", [] {
        HeadSet heads;
        heads.shape(Cls, 2) = {2, 200, 1};
        expect_decode_rejected(heads.views(), "cls_32 [2,200,1]");
    });
    run_case(suite, "decode rejects value count mismatching shape", [] {
        HeadSet heads;
        heads.values(Kps, 0).pop_back();
        expect_decode_rejected(heads.views(), "short kps_8 values");
    });
    run_case(suite, "decode rejects non-finite selected box", [] {
        HeadSet heads;
        heads.score(1, 10, 1.0f, 1.0f);
        heads.box(1, 10, {0.0f, std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f});
        expect_decode_rejected(heads.views(), "NaN bbox");
    });
    run_case(suite, "decode rejects infinite selected size", [] {
        HeadSet heads;
        heads.score(0, 10, 1.0f, 1.0f);
        heads.box(0, 10, {0.0f, 0.0f, std::numeric_limits<float>::infinity(), 0.0f});
        expect_decode_rejected(heads.views(), "infinite width");
    });
    run_case(suite, "decode rejects width overflowing after image scaling", [] {
        HeadSet heads;
        heads.score(0, 10, 1.0f, 1.0f);
        heads.box(0, 10, {0.0f, 0.0f, 707.0f, 0.0f});
        require(std::isfinite(std::exp(707.0) * 8.0), "raw decoded width must be finite");
        expect_rejected([&] { decode(heads, 1920, 1080, 0.5); }, "scaled width overflow");
    });
    run_case(suite, "decode rejects non-finite selected landmark", [] {
        HeadSet heads;
        heads.score(2, 10, 1.0f, 1.0f);
        auto offsets = std::array<float, 10>{};
        offsets[7] = std::numeric_limits<float>::infinity();
        heads.landmarks(2, 10, offsets);
        expect_decode_rejected(heads.views(), "infinite landmark");
    });
}

YunetCandidate candidate(std::array<double, 4> xywh, double score, std::size_t anchor) {
    return {xywh, score, anchor};
}

DetectorOptions nms_options(double confidence, double iou_threshold, std::size_t top_k = 5000) {
    DetectorOptions options;
    options.confidence = confidence;
    options.iou_threshold = iou_threshold;
    options.top_k = top_k;
    return options;
}

void check_anchors(const std::vector<YunetCandidate>& candidates, std::vector<std::size_t> expected) {
    require(candidates.size() == expected.size(), "kept candidate count " +
                                                      std::to_string(candidates.size()) + " != " +
                                                      std::to_string(expected.size()));
    for (std::size_t i = 0; i < expected.size(); ++i) {
        require(candidates[i].anchor == expected[i],
                "kept position " + std::to_string(i) + " has anchor " +
                    std::to_string(candidates[i].anchor));
    }
}

void test_nms(TestSuite& suite) {
    using halide_onnx::detail::iou;
    using halide_onnx::detail::nms;
    run_case(suite, "iou exact half-unit geometry", [] {
        exact(iou({0.0, 0.0, 2.0, 2.0}, {1.0, 0.0, 2.0, 2.0}), 2.0 / 6.0, "shifted squares");
        exact(iou({0.5, 0.5, 1.0, 1.0}, {1.0, 0.5, 1.0, 1.0}), 0.5 / 1.5, "half-unit shift");
        exact(iou({0.0, 0.0, 2.0, 1.0}, {0.0, 0.0, 1.0, 1.0}), 0.5, "contained half");
        exact(iou({0.5, 0.5, 1.5, 1.5}, {0.5, 0.5, 1.5, 1.5}), 1.0, "identical");
        exact(iou({0.0, 0.0, 1.0, 1.0}, {1.0, 0.0, 1.0, 1.0}), 0.0, "touching");
        exact(iou({3.0, 3.0, 0.0, 0.0}, {3.0, 3.0, 0.0, 0.0}), 0.0, "zero union");
        exact(iou({0.0, 0.0, 0.0, 4.0}, {0.0, 0.0, 0.0, 2.0}), 0.0, "zero-area lines");
    });
    run_case(suite, "nms empty input", [] {
        std::vector<YunetCandidate> candidates;
        nms(candidates, nms_options(0.0, 0.3));
        require(candidates.empty(), "empty input must stay empty");
    });
    run_case(suite, "nms sorts descending and keeps zero-area candidates", [] {
        std::vector<YunetCandidate> candidates{
            candidate({0.0, 0.0, 1.0, 1.0}, 0.25, 0), candidate({10.0, 0.0, 1.0, 1.0}, 0.875, 1),
            candidate({20.0, 0.0, 1.0, 1.0}, 0.5, 2), candidate({5.0, 5.0, 0.0, 0.0}, 0.75, 3),
            candidate({5.0, 5.0, 0.0, 0.0}, 0.625, 4)};
        nms(candidates, nms_options(0.0, 0.3));
        check_anchors(candidates, {1, 3, 4, 2, 0});
    });
    run_case(suite, "nms keeps equal scores stable", [] {
        std::vector<YunetCandidate> candidates{
            candidate({0.0, 0.0, 1.0, 1.0}, 0.5, 2), candidate({4.0, 0.0, 1.0, 1.0}, 0.5, 5),
            candidate({4.0, 0.0, 1.0, 1.0}, 0.5, 6), candidate({8.0, 0.0, 1.0, 1.0}, 0.5, 9),
            candidate({8.0, 8.0, 1.0, 1.0}, 0.75, 11)};
        nms(candidates, nms_options(0.0, 0.3));
        check_anchors(candidates, {11, 2, 5, 9});
    });
    run_case(suite, "nms score threshold is inclusive", [] {
        const double below = 0.5 - 1.0 / 1048576.0;
        std::vector<YunetCandidate> candidates{candidate({0.0, 0.0, 1.0, 1.0}, below, 0),
                                               candidate({4.0, 0.0, 1.0, 1.0}, 0.5, 1),
                                               candidate({8.0, 0.0, 1.0, 1.0}, 1.0, 2)};
        nms(candidates, nms_options(0.5, 0.3));
        check_anchors(candidates, {2, 1});
    });
    run_case(suite, "nms suppresses only above equal IoU", [] {
        const std::vector<YunetCandidate> source{candidate({0.0, 0.0, 2.0, 1.0}, 0.875, 0),
                                                 candidate({0.0, 0.0, 1.0, 1.0}, 0.75, 1)};
        auto equal = source;
        nms(equal, nms_options(0.0, 0.5));
        check_anchors(equal, {0, 1});
        auto above = source;
        nms(above, nms_options(0.0, 0.25));
        check_anchors(above, {0});
    });
    run_case(suite, "nms suppressed candidates do not suppress others", [] {
        std::vector<YunetCandidate> candidates{candidate({0.0, 0.0, 2.0, 2.0}, 0.875, 0),
                                               candidate({1.0, 0.0, 2.0, 2.0}, 0.75, 1),
                                               candidate({2.0, 0.0, 2.0, 2.0}, 0.625, 2)};
        nms(candidates, nms_options(0.0, 0.25));
        check_anchors(candidates, {0, 2});
    });
    run_case(suite, "nms applies top_k before suppression", [] {
        std::vector<YunetCandidate> candidates{candidate({0.0, 0.0, 2.0, 2.0}, 0.875, 0),
                                               candidate({0.0, 0.0, 2.0, 2.0}, 0.75, 1),
                                               candidate({10.0, 0.0, 2.0, 2.0}, 0.625, 2)};
        nms(candidates, nms_options(0.0, 0.3, 2));
        check_anchors(candidates, {0});
    });
    run_case(suite, "nms rejects non-finite scores and geometry", [] {
        const std::array<YunetCandidate, 4> bad{
            candidate({0.0, 0.0, 1.0, 1.0}, std::numeric_limits<double>::quiet_NaN(), 0), candidate({std::numeric_limits<double>::infinity(), 0.0, 1.0, 1.0}, 0.75, 1),
            candidate({0.0, std::numeric_limits<double>::quiet_NaN(), 1.0, 1.0}, 0.75, 2), candidate({0.0, 0.0, 1.0, std::numeric_limits<double>::infinity()}, 0.75, 3)};
        for (const auto& item : bad) {
            std::vector<YunetCandidate> candidates{candidate({4.0, 4.0, 1.0, 1.0}, 0.875, 9), item};
            expect_rejected([&] { nms(candidates, nms_options(0.0, 0.3)); },
                            "non-finite candidate " + std::to_string(item.anchor));
        }
    });
    run_case(suite, "nms applies threshold before top_k", [] {
        std::vector<YunetCandidate> candidates{candidate({0.0, 0.0, 1.0, 1.0}, 0.25, 0),
                                               candidate({4.0, 0.0, 1.0, 1.0}, 0.75, 1),
                                               candidate({8.0, 0.0, 1.0, 1.0}, 0.625, 2)};
        nms(candidates, nms_options(0.5, 0.3, 1));
        check_anchors(candidates, {1});
    });
}

constexpr std::array<std::uint8_t, 3> background{10, 20, 30};
constexpr std::array<std::uint8_t, 3> red{0, 0, 255};

BgrImage filled_image(std::int32_t width, std::int32_t height) {
    BgrImage image(width, height);
    image.make_writable();
    for (std::int32_t y = 0; y < height; ++y) {
        auto row = image.row(y);
        require(row.size() == static_cast<std::size_t>(width) * 3, "row span size");
        for (std::int32_t x = 0; x < width; ++x) {
            std::copy(background.begin(), background.end(), row.begin() + x * 3);
        }
    }
    return image;
}

std::array<std::uint8_t, 3> pixel(const BgrImage& image, std::int32_t x, std::int32_t y) {
    const auto row = image.row(y);
    return {row[static_cast<std::size_t>(x * 3)], row[static_cast<std::size_t>(x * 3 + 1)],
            row[static_cast<std::size_t>(x * 3 + 2)]};
}

Detection detection(std::array<double, 4> xyxy) {
    return {xyxy, 1.0, {}};
}

void check_pixel(const BgrImage& image, std::int32_t x, std::int32_t y,
                 const std::array<std::uint8_t, 3>& expected) {
    require(pixel(image, x, y) == expected,
            "pixel " + std::to_string(x) + "," + std::to_string(y) + " has unexpected value");
}

void test_drawing(TestSuite& suite) {
    run_case(suite, "draw exact three-pixel inward border", [] {
        auto image = filled_image(12, 10);
        const std::array<Detection, 1> detections{detection({2.5, 1.2, 9.0, 8.0})};
        draw_boxes(image, detections);
        require(image.width() == 12 && image.height() == 10, "dimensions unchanged");
        for (std::int32_t y = 0; y < 10; ++y) {
            for (std::int32_t x = 0; x < 12; ++x) {
                const bool inside = x >= 2 && x <= 8 && y >= 1 && y <= 7;
                const bool border = inside && (x < 5 || x > 5 || y < 4 || y > 4);
                check_pixel(image, x, y, border ? red : background);
            }
        }
    });
    run_case(suite, "draw clips raster bounds before inward border", [] {
        auto image = filled_image(12, 10);
        const std::array<Detection, 1> detections{detection({-5.0, -5.0, 7.5, 100.0})};
        draw_boxes(image, detections);
        for (std::int32_t y = 0; y < 10; ++y) {
            for (std::int32_t x = 0; x < 12; ++x) {
                const bool border = x <= 7 && (x <= 2 || x >= 5 || y <= 2 || y >= 7);
                check_pixel(image, x, y, border ? red : background);
            }
        }
    });
    run_case(suite, "draw skips empty and off-image rectangles", [] {
        auto image = filled_image(8, 6);
        const std::array<Detection, 7> detections{
            detection({4.0, 4.0, 4.0, 4.0}),   detection({-10.0, -10.0, -2.0, -2.0}),
            detection({20.0, 1.0, 30.0, 5.0}), detection({1.0, 7.0, 5.0, 12.0}),
            detection({0.0, 0.0, -304.0, 4.0}), detection({5.0, 1.0, 2.0, 4.0}),
            detection({1.0, 0.0, 6.0, 0.0})};
        draw_boxes(image, detections);
        for (std::int32_t y = 0; y < 6; ++y) {
            for (std::int32_t x = 0; x < 8; ++x) {
                check_pixel(image, x, y, background);
            }
        }
    });
    run_case(suite, "draw oversize rectangle borders the canvas", [] {
        auto image = filled_image(10, 9);
        const std::array<Detection, 1> detections{detection({-3.0, -2.0, 13.0, 12.0})};
        draw_boxes(image, detections);
        for (std::int32_t y = 0; y < 9; ++y) {
            for (std::int32_t x = 0; x < 10; ++x) {
                const bool border = x <= 2 || x >= 7 || y <= 2 || y >= 6;
                check_pixel(image, x, y, border ? red : background);
            }
        }
    });
    run_case(suite, "draw rejects non-finite coordinates", [] {
        const std::array<std::array<double, 4>, 4> bad{{
            {std::numeric_limits<double>::quiet_NaN(), 0.0, 2.0, 2.0}, {0.0, std::numeric_limits<double>::infinity(), 2.0, 2.0},
            {0.0, 0.0, -std::numeric_limits<double>::infinity(), 2.0}, {0.0, 0.0, 2.0, std::numeric_limits<double>::quiet_NaN()}}};
        for (const auto& xyxy : bad) {
            auto image = filled_image(4, 4);
            const std::array<Detection, 1> detections{detection(xyxy)};
            expect_rejected([&] { draw_boxes(image, detections); }, "non-finite rectangle");
        }
    });
}

}

int main() {
    try {
        TestSuite suite;
        test_decode(suite);
        test_validation(suite);
        test_nms(suite);
        test_drawing(suite);
        return suite.finish();
    } catch (const std::exception& error) {
        std::cerr << "halide_onnx_test_yunet: " << error.what() << '\n';
        return 1;
    }
}
