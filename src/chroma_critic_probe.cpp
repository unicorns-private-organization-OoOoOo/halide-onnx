#include <halide_onnx/chroma_critic.h>
#include <halide_onnx/image.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

using namespace halide_onnx;

const char* name(Unavailable reason) {
    switch (reason) {
    case Unavailable::none: return "none";
    case Unavailable::missing_config: return "missing_config";
    case Unavailable::unsupported_profile: return "unsupported_profile";
    case Unavailable::invalid_background: return "invalid_background";
    case Unavailable::invalid_descriptor: return "invalid_descriptor";
    case Unavailable::invalid_region: return "invalid_region";
    case Unavailable::insufficient_coverage: return "insufficient_coverage";
    case Unavailable::invalid_regularizer: return "invalid_regularizer";
    case Unavailable::invalid_radius: return "invalid_radius";
    case Unavailable::no_reliable_pairs: return "no_reliable_pairs";
    }
    return "unknown";
}

const char* name(ProfileSetStatus status) {
    switch (status) {
    case ProfileSetStatus::all_subthreshold: return "all_subthreshold";
    case ProfileSetStatus::all_suprathreshold: return "all_suprathreshold";
    case ProfileSetStatus::uncertain: return "uncertain";
    case ProfileSetStatus::unavailable: return "unavailable";
    }
    return "unknown";
}

std::ostream& operator<<(std::ostream& out, const Avail<double>& value) {
    if (value.available()) return out << *value.value;
    return out << "unavailable(" << name(value.reason) << ')';
}

std::size_t dimension(std::string_view text) {
    std::size_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || value == 0)
        throw std::invalid_argument("raw dimensions must be positive integers");
    return value;
}

std::ifstream raw_file(const char* path, std::size_t count) {
    if (count > static_cast<std::size_t>(std::numeric_limits<std::streamoff>::max()) / 4)
        throw std::invalid_argument("raw dimensions are too large");
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("cannot open raw file");
    if (file.tellg() != static_cast<std::streamoff>(count * 4))
        throw std::invalid_argument("raw file size does not match dimensions");
    file.seekg(0);
    return file;
}

double raw_float(std::ifstream& file) {
    std::array<unsigned char, 4> bytes{};
    if (!file.read(reinterpret_cast<char*>(bytes.data()), 4)) throw std::runtime_error("cannot read raw float");
    const std::uint32_t bits = std::uint32_t(bytes[0]) | (std::uint32_t(bytes[1]) << 8)
                             | (std::uint32_t(bytes[2]) << 16) | (std::uint32_t(bytes[3]) << 24);
    const double value = std::bit_cast<float>(bits);
    if (!std::isfinite(value)) throw std::invalid_argument("raw values must be finite");
    return value;
}

std::vector<Rgb> raw_rgb(const char* path, std::size_t count, double gain) {
    auto file = raw_file(path, count * 3);
    std::vector<Rgb> result(count);
    for (auto& rgb : result) {
        rgb = {raw_float(file), raw_float(file), raw_float(file)};
        if (gain != 1) {
            const double luma = 0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b;
            rgb = {luma + gain * (rgb.r - luma), luma + gain * (rgb.g - luma), luma + gain * (rgb.b - luma)};
        }
    }
    return result;
}

void json_value(std::ostream& out, const Avail<double>& value) {
    if (value.available() && std::isfinite(*value.value)) out << *value.value;
    else out << "null";
}

void json_region(std::ostream& out, const RegionEvidence& region) {
    const auto score = visibility_score(region);
    out << "{\"visibility\":{\"peak\":";
    json_value(out, score.peak);
    out << ",\"exceedance_fraction\":";
    json_value(out, score.exceedance_fraction);
    out << ",\"profile_set_status\":\"" << name(score.profile_set_status)
        << "\",\"masked_response_mean\":";
    json_value(out, region.visibility.masked_response_mean);
    out << "},\"radial\":{\"signed_mean\":";
    json_value(out, region.radial.signed_mean);
    out << ",\"positive_mean\":";
    json_value(out, region.radial.positive_mean);
    out << ",\"regularized_log_mean\":";
    json_value(out, region.radial.regularized_log_mean);
    out << "},\"hue\":{\"chord_mean\":";
    json_value(out, region.hue.chord_mean);
    out << ",\"reliable_abs_angle_mean\":";
    json_value(out, region.hue.reliable_abs_angle_mean);
    out << ",\"absolute_difference_mean\":";
    json_value(out, region.hue.absolute_difference_mean);
    out << "},\"coverage\":";
    json_value(out, region.coverage);
    if (!region.coverage.available()) out << ",\"reason\":\"" << name(region.coverage.reason) << '"';
    out << '}';
}

std::vector<Rgb> linear_rgb(BgrView image, double peak, double gain) {
    std::array<double, 256> linear;
    for (std::size_t i = 0; i < linear.size(); ++i) {
        const double s = static_cast<double>(i) / 255.0;
        linear[i] = peak * (s <= 0.04045 ? s / 12.92 : std::pow((s + 0.055) / 1.055, 2.4));
    }
    std::vector<Rgb> result(static_cast<std::size_t>(image.width) * image.height);
    for (std::int32_t y = 0; y < image.height; ++y) {
        const auto* row = image.data + y * image.row_stride;
        auto* dst = result.data() + static_cast<std::size_t>(y) * image.width;
        for (std::int32_t x = 0; x < image.width; ++x, row += 3) {
            Rgb rgb{linear[row[2]], linear[row[1]], linear[row[0]]};
            if (gain != 1) {
                const double luma = 0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b;
                rgb = {std::clamp(luma + gain * (rgb.r - luma), 0.0, peak),
                       std::clamp(luma + gain * (rgb.g - luma), 0.0, peak),
                       std::clamp(luma + gain * (rgb.b - luma), 0.0, peak)};
            }
            dst[x] = rgb;
        }
    }
    return result;
}

CriticConfig nominal_config(double peak) {
    CriticConfig config;
    config.hcal = {{{1688.0 / 4096, 2146.0 / 4096, 262.0 / 4096},
                    {683.0 / 4096, 2951.0 / 4096, 462.0 / 4096},
                    {99.0 / 4096, 309.0 / 4096, 3688.0 / 4096}}};
    config.profiles = {{peak, 2, 10, 0, 0, 90}};
    config.chroma_scale = 1;
    config.reliability_threshold = 0.01;
    config.log_regularizer = 0.01;
    config.disc_radius = 1;
    config.band_masking = {1, 0};
    config.coarse_masking = {1, 0};
    config.roundoff_u = 0x1p-53;
    config.roundoff_eta = 1e-12;
    config.mode = ComparisonMode::source_appearance;
    return config;
}

}

int main(int argc, char** argv) {
    if (argc < 3 || argc > 13) {
        std::cerr << "Usage: " << argv[0]
                  << " <source> <render> [--raw <W> <H>] [--peak <nits>] [--chroma-gain <g>] [--skin <mask>] [--json]\n";
        return 1;
    }
    try {
        double peak = 100, gain = 1;
        bool have_peak = false, have_gain = false, json = false;
        const char* skin_path = nullptr;
        std::size_t width = 0, height = 0;
        for (int i = 3; i < argc; ++i) {
            const std::string_view option(argv[i]);
            if (option == "--json") {
                if (json) throw std::invalid_argument("expected unique --json");
                json = true;
                continue;
            }
            if (option == "--raw") {
                if (width || i + 2 >= argc) throw std::invalid_argument("expected unique --raw <W> <H>");
                width = dimension(argv[++i]);
                height = dimension(argv[++i]);
                if (width > std::numeric_limits<std::size_t>::max() / height / 3)
                    throw std::invalid_argument("raw dimensions are too large");
                continue;
            }
            if (++i == argc) throw std::invalid_argument("missing option value");
            const std::string_view text(argv[i]);
            if (option == "--skin") {
                if (skin_path) throw std::invalid_argument("expected unique --skin <mask_image>");
                skin_path = argv[i];
                continue;
            }
            double value = 0;
            const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
            if (error != std::errc{} || end != text.data() + text.size() || !std::isfinite(value))
                throw std::invalid_argument("option value must be a finite number");
            if (option == "--peak" && !have_peak && value > 0) {
                peak = value;
                have_peak = true;
            } else if (option == "--chroma-gain" && !have_gain && value >= 0) {
                gain = value;
                have_gain = true;
            } else {
                throw std::invalid_argument("expected unique --peak > 0, --chroma-gain >= 0, or --skin <mask_image>");
            }
        }
        std::vector<Rgb> reference, candidate;
        std::vector<double> skin_weights;
        if (width) {
            const auto count = width * height;
            reference = raw_rgb(argv[1], count, 1);
            candidate = raw_rgb(argv[2], count, gain);
            if (skin_path) {
                auto file = raw_file(skin_path, count);
                skin_weights.resize(count);
                for (auto& weight : skin_weights) {
                    weight = raw_float(file);
                    if (weight < 0 || weight > 1) throw std::invalid_argument("raw skin weights must be in [0,1]");
                }
            }
            peak = 100;
        } else {
            const auto source = halide_onnx::read_image(argv[1]);
            const auto render = halide_onnx::read_image(argv[2]);
            if (source.width() != render.width() || source.height() != render.height())
                throw std::invalid_argument("source and render image dimensions must match");
            reference = linear_rgb(source.view(), peak, 1);
            candidate = linear_rgb(render.view(), peak, gain);
            if (skin_path) {
                const auto mask = halide_onnx::read_image(skin_path);
                if (mask.width() != source.width() || mask.height() != source.height())
                    throw std::invalid_argument("skin mask and source/render image dimensions must match");
                const auto view = mask.view();
                skin_weights.resize(reference.size());
                for (std::int32_t y = 0; y < view.height; ++y) {
                    const auto* pixel = view.data + y * view.row_stride;
                    auto* weights = skin_weights.data() + static_cast<std::size_t>(y) * view.width;
                    for (std::int32_t x = 0; x < view.width; ++x, pixel += 3)
                        weights[x] = std::clamp((0.2126 * pixel[2] + 0.7152 * pixel[1] + 0.0722 * pixel[0]) / 255.0, 0.0, 1.0);
                }
            }
        }
        const auto evidence = halide_onnx::evaluate_critic(nominal_config(peak), reference, candidate, skin_weights);
        if (json) {
            std::cout << std::setprecision(17) << "{\"population\":" << evidence.population
                      << ",\"mode\":\""
                      << (evidence.mode == ComparisonMode::source_appearance ? "source_appearance" : "tone_matched_baseline")
                      << "\",\"global\":";
            json_region(std::cout, evidence.global);
            std::cout << ",\"skin\":";
            json_region(std::cout, evidence.skin);
            std::cout << "}\n";
            return 0;
        }
        const auto score = halide_onnx::visibility_score(evidence.global);
        const auto& radial = evidence.global.radial;
        const auto& hue = evidence.global.hue;
        std::cout << std::setprecision(10)
                  << "config: nominal research, not calibrated; mode=source_appearance; profile_luminance_nits=" << peak
                  << "; input=" << (width ? "raw_absolute_linear (--peak ignored)" : "sRGB")
                  << "; synthetic_render_chroma_gain=" << gain
                  << (width ? " (linear luma split, unclamped)" : " (linear luma split, clamped to display range)")
                  << "\npopulation: " << evidence.population
                  << "\nglobal visibility_score: peak=" << score.peak
                  << " exceedance_fraction=" << score.exceedance_fraction
                  << " profile_set_status=" << name(score.profile_set_status)
                  << "\nglobal radial_growth: signed_mean=" << radial.signed_mean
                  << " positive_mean=" << radial.positive_mean
                  << " log_mean=" << radial.regularized_log_mean
                  << "\nglobal hue_change: chord_mean=" << hue.chord_mean
                  << " reliable_angle_mean=" << hue.reliable_abs_angle_mean
                  << " absolute_difference_mean=" << hue.absolute_difference_mean << '\n';
        if (evidence.skin.coverage.available()) {
            const auto skin_score = halide_onnx::visibility_score(evidence.skin);
            const auto& skin_radial = evidence.skin.radial;
            const auto& skin_hue = evidence.skin.hue;
            std::cout << "skin visibility_score: peak=" << skin_score.peak
                      << " exceedance_fraction=" << skin_score.exceedance_fraction
                      << " profile_set_status=" << name(skin_score.profile_set_status)
                      << "\nskin radial_growth: signed_mean=" << skin_radial.signed_mean
                      << " positive_mean=" << skin_radial.positive_mean
                      << " log_mean=" << skin_radial.regularized_log_mean
                      << "\nskin hue_change: chord_mean=" << skin_hue.chord_mean
                      << " reliable_angle_mean=" << skin_hue.reliable_abs_angle_mean
                      << " absolute_difference_mean=" << skin_hue.absolute_difference_mean << '\n';
        } else {
            std::cout << "skin region: coverage=" << evidence.skin.coverage << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
