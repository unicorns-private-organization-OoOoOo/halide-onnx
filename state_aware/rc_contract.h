#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace state_aware::rc {

inline constexpr std::string_view schema = "sd-rc/1";
inline constexpr int feature_channels = 12;
inline constexpr int feature_width = 120;
inline constexpr int feature_height = 68;

inline void bounded(double value, double low, double high, const char* field) {
    if (!std::isfinite(value) || value < low || value > high) throw std::invalid_argument(field);
}

struct Intent {
    float amount = 1.0f;
    float chroma = 1.25f;
    bool ptw = true;
    float ptw_strength = 0.25f;
    float ceiling = 1000.0f;
    bool shadow = true;
    bool sky = true;

    void validate() const {
        bounded(amount, 0, 1, "Highlight Expansion outside [0,1]");
        bounded(chroma, 1, 1.5, "Chroma Expansion outside [1,1.5]");
        bounded(ptw_strength, 0, 1, "PTW strength outside [0,1]");
        bounded(ceiling, 500, 2000, "ceiling outside candidate evaluation domain [500,2000]");
    }

    std::array<float, 7> tensor() const {
        validate();
        return {amount, (chroma - 1) * 2, float(ptw), ptw_strength, std::log2(ceiling / 1000),
                float(shadow), float(sky)};
    }
};

struct OperatingPoint {
    float endpoint;
    float detail;

    static OperatingPoint decode(std::span<const float> output, const Intent& intent) {
        intent.validate();
        if (output.size() != 2) throw std::invalid_argument("operating point requires two scalars");
        bounded(output[0], 0, 1, "invalid endpoint output");
        bounded(output[1], 0, 1, "invalid detail output");
        if (intent.amount == 0) return {203, 1};
        return {203 + 1297 * output[0], 1 + 0.6f * output[1]};
    }
};

struct FrameFlags {
    bool cut = false;
    bool flash = false;
};

using Histogram = std::array<float, 64>;

inline double total_variation(const Histogram& a, const Histogram& b) {
    double difference = 0;
    for (size_t i = 0; i < a.size(); ++i) difference += std::abs(double(a[i]) - b[i]);
    return difference * 0.5;
}

inline std::vector<FrameFlags> timeline(std::span<const Histogram> histograms) {
    for (const auto& histogram : histograms) {
        double sum = 0;
        for (float value : histogram) {
            bounded(value, 0, 1, "invalid histogram count");
            sum += value;
        }
        if (std::abs(sum - 1) > 1e-5) throw std::invalid_argument("histogram is not normalized");
    }
    std::vector<FrameFlags> result(histograms.size());
    if (result.empty()) return result;
    result[0].cut = true;
    for (size_t i = 1; i < result.size(); ++i) {
        if (total_variation(histograms[i - 1], histograms[i]) <= 0.35) continue;
        size_t returned = i + 1;
        for (; returned < result.size() && returned <= i + 3; ++returned)
            if (total_variation(histograms[i - 1], histograms[returned]) <= 0.35) break;
        if (returned < result.size() && returned <= i + 3) {
            for (size_t frame = i; frame < returned; ++frame) result[frame].flash = true;
            i = returned;
        } else {
            result[i].cut = true;
        }
    }
    return result;
}

struct SourceHistory {
    bool valid = false;
    double previous_time = 0;
    double shot_start = 0;
    double duration = 0;
    std::array<double, 2> previous{};
    std::array<double, 2> integral{};

    void reset() { *this = {}; }

    std::array<float, 12> advance(double time, double frame_duration, double mean_y, double mean_y5,
                                  double histogram_l1, double grid_score, FrameFlags flags) {
        if (!std::isfinite(time) || !std::isfinite(frame_duration) || frame_duration <= 0)
            throw std::invalid_argument("invalid source time");
        if (valid && time <= previous_time) throw std::invalid_argument("non-increasing source time");
        bounded(mean_y, 0, 1, "invalid source mean Y");
        bounded(mean_y5, 0, 1, "invalid source fifth moment");
        bounded(histogram_l1, 0, 2.00001, "invalid histogram distance");
        bounded(grid_score, 0, 3.00001, "invalid source grid distance");
        if (mean_y5 > mean_y + 1e-6) throw std::invalid_argument("inconsistent source moments");
        const double dt = valid ? time - previous_time : frame_duration;
        if (flags.cut) reset();
        if (!valid) shot_start = time;
        const double age = time - shot_start;
        std::array<float, 12> value{
            float(mean_y), float(mean_y5), float(valid ? previous[0] : mean_y),
            float(valid ? previous[1] : mean_y5), float(duration > 0 ? integral[0] / duration : mean_y),
            float(duration > 0 ? integral[1] / duration : mean_y5), float(histogram_l1 * 0.5),
            float(grid_score / 3), float(dt / (1 + dt)), float(age / (1 + age)),
            float(valid), float(flags.flash && !flags.cut)};
        if (!flags.flash || flags.cut || !valid) {
            integral[0] += mean_y * frame_duration;
            integral[1] += mean_y5 * frame_duration;
            duration += frame_duration;
        }
        previous = {mean_y, mean_y5};
        previous_time = time;
        valid = true;
        return value;
    }
};

inline void validate_features(std::span<const float> features, int width, int height) {
    if (width < 240 || height < 136 || features.size() != feature_channels * feature_width * feature_height)
        throw std::invalid_argument("invalid RC feature dimensions");
    for (float value : features)
        bounded(value, 0, 1.00001, "non-finite or out-of-domain RC feature");
}

}
