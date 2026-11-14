#include <halide_onnx/chroma_critic.h>
#include <halide_onnx/image.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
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
    if (argc < 3 || argc > 7 || argc % 2 == 0) {
        std::cerr << "Usage: " << argv[0]
                  << " <source_image> <render_image> [--peak <nits>] [--chroma-gain <g>]\n";
        return 1;
    }
    try {
        double peak = 100, gain = 1;
        bool have_peak = false, have_gain = false;
        for (int i = 3; i < argc; i += 2) {
            const std::string_view option(argv[i]), text(argv[i + 1]);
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
                throw std::invalid_argument("expected unique --peak > 0 or --chroma-gain >= 0");
            }
        }
        const auto source = halide_onnx::read_image(argv[1]);
        const auto render = halide_onnx::read_image(argv[2]);
        if (source.width() != render.width() || source.height() != render.height())
            throw std::invalid_argument("source and render image dimensions must match");
        const auto reference = linear_rgb(source.view(), peak, 1);
        const auto candidate = linear_rgb(render.view(), peak, gain);
        const auto evidence = halide_onnx::evaluate_critic(nominal_config(peak), reference, candidate, {});
        const auto score = halide_onnx::visibility_score(evidence.global);
        const auto& radial = evidence.global.radial;
        const auto& hue = evidence.global.hue;
        std::cout << std::setprecision(10)
                  << "config: nominal research, not calibrated; mode=source_appearance; peak_nits=" << peak
                  << "; synthetic_render_chroma_gain=" << gain << " (linear luma split, clamped to display range)"
                  << "\npopulation: " << evidence.population
                  << "\nglobal visibility_score: peak=" << score.peak
                  << " exceedance_fraction=" << score.exceedance_fraction
                  << " profile_set_status=" << name(score.profile_set_status)
                  << "\nglobal radial_growth: signed_mean=" << radial.signed_mean
                  << " positive_mean=" << radial.positive_mean
                  << " log_mean=" << radial.regularized_log_mean
                  << "\nglobal hue_change: chord_mean=" << hue.chord_mean
                  << " reliable_angle_mean=" << hue.reliable_abs_angle_mean
                  << " absolute_difference_mean=" << hue.absolute_difference_mean
                  << "\nskin region: coverage=" << evidence.skin.coverage << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
