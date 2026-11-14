#include "halide_onnx/chroma_critic.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using halide_onnx::Avail;
using halide_onnx::Chroma2;
using halide_onnx::ComparisonMode;
using halide_onnx::CriticConfig;
using halide_onnx::ProfileSetStatus;
using halide_onnx::RegionEvidence;
using halide_onnx::Rgb;
using halide_onnx::Unavailable;
using halide_onnx::ViewingProfile;
using halide_onnx::chroma_norm;
using halide_onnx::evaluate_critic;
using halide_onnx::hue_chord;
using halide_onnx::ictcp_descriptor;
using halide_onnx::radial_growth;
using halide_onnx::reliable_angle;
using halide_onnx::tests::TestSuite;
using halide_onnx::tests::require;

constexpr double pi = 3.14159265358979323846;
constexpr Rgb gray{50.0, 50.0, 50.0};
constexpr Rgb neutral_white{10000.0, 10000.0, 10000.0};
constexpr Rgb red{100.0, 20.0, 20.0};
constexpr Rgb green{20.0, 100.0, 20.0};
constexpr Rgb blue{20.0, 20.0, 100.0};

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

void near(double actual, double expected, std::string_view what, double tolerance = 1e-9) {
    require(std::abs(actual - expected) <= tolerance,
            std::string(what) + ": expected " + std::to_string(expected) + ", received " +
                std::to_string(actual));
}

double avail(const Avail<double>& value, std::string_view what) {
    require(value.available(), std::string(what) + ": expected an available value");
    require(std::isfinite(*value.value), std::string(what) + ": value must be finite");
    return *value.value;
}

void unavail(const Avail<double>& value, std::string_view what) {
    require(!value.available(), std::string(what) + ": expected unavailable");
    require(value.reason != Unavailable::none, std::string(what) + ": unavailable needs a reason");
}

void expect_reason(const Avail<double>& value, Unavailable expected, std::string_view what) {
    unavail(value, what);
    require(value.reason == expected, std::string(what) + ": wrong unavailable reason");
}

void fraction_range(const Avail<double>& value, std::string_view what) {
    double fraction = avail(value, what);
    require(fraction >= 0.0 && fraction <= 1.0, std::string(what) + ": fraction outside [0,1]");
}

CriticConfig base_config() {
    CriticConfig config;
    config.hcal = {{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
    config.chroma_scale = 1.0;
    config.reliability_threshold = 0.01;
    config.log_regularizer = 0.01;
    config.global_coverage_min = 0.0;
    config.skin_coverage_min = 0.5;
    config.angle_coverage_min = 0.5;
    config.tail_absolute = 0.05;
    config.tail_chord = 0.05;
    config.tail_angle = 0.2;
    config.disc_radius = 1.0;
    config.roundoff_u = 0x1p-53;
    config.roundoff_eta = 1e-12;
    config.profiles.push_back({100.0, 2.0, 10.0, 0.0, 0.0, 90.0});
    return config;
}

std::vector<Rgb> uniform(Rgb color, std::size_t count) {
    return std::vector<Rgb>(count, color);
}

std::vector<Rgb> scaled(const std::vector<Rgb>& field, double gain) {
    std::vector<Rgb> result;
    result.reserve(field.size());
    for (Rgb pixel : field) {
        result.push_back({gain * pixel.r, gain * pixel.g, gain * pixel.b});
    }
    return result;
}

double angle_value(Chroma2 u, Chroma2 v, double threshold) {
    auto angle = reliable_angle(u, v, threshold);
    require(angle.available(), "expected a reliable angle");
    return *angle.value;
}

void test_gain_no_hue() {
    for (double gain : {0.0, 0.25, 1.0, 2.0, 3.5}) {
        for (Chroma2 u : {Chroma2{1.0, 0.0}, Chroma2{3.0, 4.0}}) {
            Chroma2 v{gain * u.ct, gain * u.cp};
            near(hue_chord(u, v), 0.0, "gain hue chord", 1e-12);
            near(radial_growth(u, v), (gain - 1.0) * chroma_norm(u), "gain radial growth");
        }
    }
}

void test_rotation_no_radial() {
    for (double theta : {pi / 6.0, pi / 2.0, 2.0 * pi / 3.0, pi, -pi / 2.0}) {
        for (Chroma2 u : {Chroma2{2.0, 0.0}, Chroma2{1.0, 2.0}}) {
            Chroma2 v{std::cos(theta) * u.ct - std::sin(theta) * u.cp,
                      std::sin(theta) * u.ct + std::cos(theta) * u.cp};
            near(radial_growth(u, v), 0.0, "rotation radial growth", 1e-12);
            near(hue_chord(u, v), std::sqrt(2.0 - 2.0 * std::cos(theta)) * chroma_norm(u),
                 "rotation hue chord");
            double absolute = chroma_norm({v.ct - u.ct, v.cp - u.cp});
            double growth = radial_growth(u, v);
            double chord = hue_chord(u, v);
            near(absolute * absolute, growth * growth + chord * chord, "chord split identity");
        }
    }
    Chroma2 u{3.0, 4.0};
    near(hue_chord(u, {-u.ct, -u.cp}), 2.0 * chroma_norm(u), "antipodal chord");
}

void test_reliable_angle_policy() {
    Chroma2 u{1.0, 0.0};
    near(angle_value(u, {0.0, 1.0}, 0.5), pi / 2.0, "quarter-turn angle");
    near(angle_value(u, {std::cos(-pi / 3.0), std::sin(-pi / 3.0)}, 0.5), -pi / 3.0,
         "negative principal angle");
    near(angle_value(u, {-1.0, 0.0}, 0.5), pi, "antipodal principal angle");
    near(angle_value({0.5, 0.0}, {0.0, 0.5}, 0.5), pi / 2.0, "threshold-boundary angle");
    unavail(reliable_angle({0.0, 0.0}, {1.0, 0.0}, 0.5), "neutral reference angle");
    unavail(reliable_angle({1.0, 0.0}, {0.0, 0.0}, 0.5), "neutral candidate angle");
    unavail(reliable_angle({0.49, 0.0}, {1.0, 0.0}, 0.5), "near-neutral reference angle");
    unavail(reliable_angle({1.0, 0.0}, {0.0, 0.49}, 0.5), "near-neutral candidate angle");
    unavail(reliable_angle(u, {0.0, 1.0}, 0.0), "zero-threshold angle");
    unavail(reliable_angle(u, {0.0, 1.0}, -0.5), "negative-threshold angle");
}

void test_descriptor_basics() {
    Chroma2 neutral = ictcp_descriptor(gray);
    near(neutral.ct, 0.0, "neutral Ct", 1e-12);
    near(neutral.cp, 0.0, "neutral Cp", 1e-12);
    Chroma2 exact_neutral = ictcp_descriptor(neutral_white);
    require(exact_neutral.ct == 0.0 && exact_neutral.cp == 0.0,
            "PQ endpoint white must provide an exact-neutral pooling fixture");
    near(hue_chord({0.0, 0.0}, {3.0, 4.0}), 0.0, "exact neutral reference chord", 0.0);
    near(hue_chord({3.0, 4.0}, {0.0, 0.0}), 0.0, "exact neutral candidate chord", 0.0);
    const Chroma2 red_chroma = ictcp_descriptor(red);
    const double near_neutral_chord = hue_chord(red_chroma, neutral);
    require(near_neutral_chord <= 2.0 * std::sqrt(chroma_norm(red_chroma) * chroma_norm(neutral)),
            "near-neutral RGB chord must obey the finite-chroma bound");
    near(chroma_norm({3.0, 4.0}), 5.0, "chroma norm");
    require(chroma_norm(ictcp_descriptor(red)) > 0.05, "saturated reference chroma");
    Chroma2 cast = ictcp_descriptor({60.0, 50.0, 40.0});
    require(std::isfinite(cast.ct) && std::isfinite(cast.cp), "finite descriptor");
}

void test_masking_asymptote() {
    CriticConfig config = base_config();
    config.band_masking = {4.0, 0.0};
    config.coarse_masking = {4.0, 0.0};
    auto contrast_field = [](double gain) {
        std::vector<Rgb> field;
        for (double sign : {-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0}) {
            field.push_back({50.0 + sign * gain * 10.0,
                             50.0 - sign * gain * 10.0,
                             50.0 + sign * gain * 5.0});
        }
        return field;
    };
    auto reference = contrast_field(1.0);
    auto candidate = contrast_field(2.0);
    for (std::size_t i = 0; i < reference.size(); ++i) {
        near(reference[i].r + reference[i].g, 100.0, "fixed reference LMS luminance");
        near(candidate[i].r + candidate[i].g, 100.0, "fixed candidate LMS luminance");
    }
    auto subthreshold = evaluate_critic(config, reference, candidate, {});
    double peak = avail(subthreshold.global.visibility.masked_response_peak, "P3 peak");
    const double asymptote = std::sqrt(2.0) / std::sqrt(config.band_masking.lambda);
    require(peak > 0.0 && peak < asymptote && asymptote < 1.0,
            "two-channel g=2 response must stay below sqrt(2)/sqrt(lambda)");
    require(peak > 0.99 * asymptote,
            "both chromatic channels must approach their saturation limits");
    near(avail(subthreshold.global.visibility.exceedance_fraction, "P3 exceedance"), 0.0,
         "P3 exceedance fraction");
    require(subthreshold.global.visibility.profile_set_status == ProfileSetStatus::all_subthreshold,
            "P3 profile set status");
    require(subthreshold.global.visibility.profile_response_peaks.size() == 1,
            "P3 per-profile peak count");
    near(avail(subthreshold.global.visibility.profile_response_peaks[0], "P3 profile peak"),
         peak, "P3 per-profile peak");
    for (double scale : {0.5, 1.0, 4.0}) {
        config.chroma_scale = scale;
        auto evidence = evaluate_critic(config, reference, candidate, {});
        near(avail(evidence.global.visibility.masked_response_peak, "P3 scale peak"), peak,
             "chroma_scale independence", 1e-12);
    }
    config.chroma_scale = 1.0;
    double previous = 0.0;
    for (double amplitude : {0.25, 0.5, 1.0}) {
        auto evidence = evaluate_critic(config, contrast_field(amplitude),
                                       contrast_field(2.0 * amplitude), {});
        double response = avail(evidence.global.visibility.masked_response_peak, "P3 contrast peak");
        require(response > previous && response < asymptote,
                "fixed-context contrast gain must approach the two-channel asymptote from below");
        previous = response;
    }
    auto super = evaluate_critic(config, reference, contrast_field(4.0), {});
    double super_peak = avail(super.global.visibility.masked_response_peak, "P3 super peak");
    near(super_peak, 3.0 * peak, "frozen-reference multiplicative error response");
    require(super_peak > 1.0, "g=4 controlled contrast error must exceed threshold");
    require(super.global.visibility.profile_set_status == ProfileSetStatus::all_suprathreshold,
            "P3 suprathreshold profile set status");
    near(avail(super.global.visibility.exceedance_fraction, "P3 super exceedance"), 1.0,
         "P3 suprathreshold exceedance");
    config.band_masking = {0.0, 0.0};
    config.coarse_masking = {0.0, 0.0};
    auto unmasked = evaluate_critic(config, reference, candidate, {});
    require(avail(unmasked.global.visibility.masked_response_peak, "P3 unmasked peak") > 1.0,
            "unmasked control must be suprathreshold");
}

void test_uniform_cast() {
    CriticConfig config = base_config();
    auto reference = uniform(gray, 8);
    auto candidate = uniform(Rgb{60.0, 50.0, 40.0}, 8);
    auto evidence = evaluate_critic(config, reference, candidate, {});
    require(avail(evidence.global.visibility.masked_response_mean, "P5 mean") > 0.0,
            "uniform cast must retain positive mean energy");
    require(avail(evidence.global.visibility.masked_response_peak, "P5 peak") > 0.0,
            "uniform cast must retain positive peak energy");
    require(evidence.global.visibility.profile_response_peaks.size() == config.profiles.size(),
            "P5 per-profile peak count");
    for (const auto& profile_peak : evidence.global.visibility.profile_response_peaks) {
        require(avail(profile_peak, "P5 profile peak") > 0.0, "uniform cast profile energy");
    }
    require(avail(evidence.global.hue.chord_mean, "P5 chord") > 0.0, "uniform cast hue change");
}

void test_no_amplification() {
    CriticConfig config = base_config();
    auto reference = uniform(Rgb{80.0, 30.0, 30.0}, 8);
    auto candidate = scaled(reference, 1.5);
    std::vector<double> weights{1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.0, 0.0};
    auto unmasked = evaluate_critic(config, reference, candidate, weights);
    auto check = [&](const RegionEvidence& before, const RegionEvidence& after) {
        require(avail(after.visibility.masked_response_mean, "P6 mean") <=
                    avail(before.visibility.masked_response_mean, "P6 base mean") + 1e-12,
                "masking must not raise the mean response");
        require(avail(after.visibility.masked_response_peak, "P6 peak") <=
                    avail(before.visibility.masked_response_peak, "P6 base peak") + 1e-12,
                "masking must not raise the peak response");
        require(avail(after.visibility.exceedance_fraction, "P6 exceedance") <=
                    avail(before.visibility.exceedance_fraction, "P6 base exceedance") + 1e-12,
                "masking must not raise the exceedance fraction");
        require(after.visibility.profile_response_peaks.size() ==
                    before.visibility.profile_response_peaks.size(),
                "P6 profile peak count");
        for (std::size_t p = 0; p < after.visibility.profile_response_peaks.size(); ++p) {
            require(avail(after.visibility.profile_response_peaks[p], "P6 profile peak") <=
                        avail(before.visibility.profile_response_peaks[p], "P6 base profile peak") +
                            1e-12,
                    "masking must not raise a per-profile peak");
        }
    };
    config.band_masking = {4.0, 1.0};
    config.coarse_masking = {4.0, 1.0};
    config.chroma_scale = 0.2;
    auto masked = evaluate_critic(config, reference, candidate, weights);
    check(unmasked.global, masked.global);
    check(unmasked.skin, masked.skin);
    config.band_masking = {0.0, 4.0};
    config.coarse_masking = {0.0, 4.0};
    auto pedestal = evaluate_critic(config, reference, candidate, weights);
    check(unmasked.global, pedestal.global);
    check(unmasked.skin, pedestal.skin);
}

void test_guards() {
    CriticConfig config = base_config();
    auto reference = uniform(red, 4);
    auto candidate = scaled(reference, 1.5);

    auto empty = evaluate_critic(config, {}, {}, {});
    require(empty.population == 0, "empty population count");
    unavail(empty.global.visibility.masked_response_mean, "empty global visibility");
    unavail(empty.global.coverage, "empty global coverage");
    unavail(empty.skin.visibility.masked_response_mean, "empty skin visibility");
    unavail(empty.skin.coverage, "empty skin coverage");

    CriticConfig missing;
    auto no_config = evaluate_critic(missing, reference, candidate, {});
    expect_reason(no_config.global.visibility.masked_response_mean, Unavailable::unsupported_profile,
                  "empty default profile set");
    missing = base_config();
    missing.chroma_scale = 0.0;
    auto missing_scale = evaluate_critic(missing, reference, candidate, {});
    expect_reason(missing_scale.global.visibility.masked_response_mean, Unavailable::missing_config,
                  "missing chroma scale");

    auto dark = evaluate_critic(config, uniform(Rgb{0.0, 50.0, 50.0}, 4),
                                uniform(Rgb{10.0, 60.0, 60.0}, 4), {});
    expect_reason(dark.global.visibility.masked_response_mean, Unavailable::invalid_background,
                  "invalid background");
    require(dark.global.visibility.profile_set_status == ProfileSetStatus::unavailable,
            "invalid background profile status");

    for (ViewingProfile bad : {ViewingProfile{0.0, 2.0, 10.0, 0.0, 0.0, 90.0},
                               ViewingProfile{100.0, 0.0, 10.0, 0.0, 0.0, 90.0},
                               ViewingProfile{100.0, 2.0, 0.0, 0.0, 0.0, 90.0},
                               ViewingProfile{100.0, 2.0, 10.0, 0.0, 0.0, 360.0}}) {
        config.profiles = {bad};
        auto evidence = evaluate_critic(config, reference, candidate, {});
        expect_reason(evidence.global.visibility.masked_response_mean,
                      Unavailable::unsupported_profile, "unsupported profile");
        require(evidence.global.visibility.profile_set_status == ProfileSetStatus::unavailable,
                "unsupported profile status");
    }
    config.profiles = {base_config().profiles[0], ViewingProfile{0.0, 2.0, 10.0, 0.0, 0.0, 90.0}};
    auto mixed = evaluate_critic(config, reference, candidate, {});
    unavail(mixed.global.visibility.masked_response_mean, "partially unsupported profile set");
    config.profiles = base_config().profiles;

    config.log_regularizer = 0.0;
    expect_reason(evaluate_critic(config, reference, candidate, {}).global.radial.regularized_log_mean,
                  Unavailable::invalid_regularizer, "zero log regularizer");
    config.log_regularizer = -1.0;
    expect_reason(evaluate_critic(config, reference, candidate, {}).global.radial.regularized_log_mean,
                  Unavailable::invalid_regularizer, "negative log regularizer");
    config.log_regularizer = 0.01;

    config.chroma_scale = 0.0;
    unavail(evaluate_critic(config, reference, candidate, {}).global.visibility.masked_response_mean,
            "zero chroma scale");
    config.chroma_scale = 1.0;

    config.disc_radius = 0.0;
    expect_reason(evaluate_critic(config, reference, candidate, {}).global.visibility.masked_response_mean,
                  Unavailable::invalid_radius, "zero disc radius");
    config.disc_radius = -1.0;
    expect_reason(evaluate_critic(config, reference, candidate, {}).global.visibility.masked_response_mean,
                  Unavailable::invalid_radius, "negative disc radius");
    config.disc_radius = 1.0;

    config.reliability_threshold = 0.0;
    unavail(evaluate_critic(config, reference, candidate, {}).global.hue.reliable_abs_angle_mean,
            "zero reliability threshold");
    config.reliability_threshold = 0.01;

    auto zero_skin = evaluate_critic(config, reference, candidate, std::vector<double>(4, 0.0));
    near(avail(zero_skin.skin.coverage, "zero skin coverage"), 0.0, "zero skin coverage value");
    expect_reason(zero_skin.skin.visibility.masked_response_mean, Unavailable::insufficient_coverage,
                  "absent skin visibility");
    expect_reason(zero_skin.skin.hue.chord_mean, Unavailable::insufficient_coverage,
                  "absent skin hue");
    require(zero_skin.global.visibility.masked_response_mean.available(),
            "global must survive absent skin");

    config.skin_coverage_min = 2.0;
    auto thin_skin = evaluate_critic(config, reference, candidate, std::vector<double>(4, 0.25));
    expect_reason(thin_skin.skin.visibility.masked_response_mean, Unavailable::insufficient_coverage,
                  "insufficient skin coverage");
    config.skin_coverage_min = 0.5;

    auto negative = evaluate_critic(config, reference, candidate,
                                    std::vector<double>{1.0, 1.0, 1.0, -1.0});
    unavail(negative.skin.visibility.masked_response_mean, "negative skin weight");

    auto mismatched = evaluate_critic(config, reference, std::vector<Rgb>(3, red), {});
    unavail(mismatched.global.visibility.masked_response_mean, "mismatched population sizes");
    auto bad_weights = evaluate_critic(config, reference, candidate, std::vector<double>(3, 1.0));
    expect_reason(bad_weights.skin.visibility.masked_response_mean, Unavailable::invalid_region,
                  "mismatched skin weights");
    require(bad_weights.global.visibility.masked_response_mean.available(),
            "global must survive invalid skin weights");
}

void test_pooling_fractions() {
    CriticConfig config = base_config();
    std::vector<Rgb> reference{neutral_white, neutral_white, red, red};
    std::vector<Rgb> candidate{neutral_white, red, neutral_white, blue};
    std::vector<double> weights{1.0, 0.5, 0.0, 0.25};
    auto evidence = evaluate_critic(config, reference, candidate, weights);
    require(evidence.population == 4, "population count");
    require(evidence.mode == ComparisonMode::source_appearance, "default comparison mode");
    near(avail(evidence.global.coverage, "global coverage"), 1.0, "global coverage value");
    near(avail(evidence.skin.coverage, "skin coverage"), 1.75 / 4.0, "skin coverage value");

    const auto& fractions = evidence.global.hue.populations;
    near(avail(fractions.both_neutral, "both neutral"), 0.25, "both-neutral fraction");
    near(avail(fractions.new_chroma, "new chroma"), 0.25, "new-chroma fraction");
    near(avail(fractions.lost_chroma, "lost chroma"), 0.25, "lost-chroma fraction");
    near(avail(fractions.persistent_chroma, "persistent chroma"), 0.25, "persistent fraction");
    near(avail(fractions.both_neutral, "partition both") + avail(fractions.new_chroma, "partition new") +
             avail(fractions.lost_chroma, "partition lost") +
             avail(fractions.persistent_chroma, "partition persistent"),
         1.0, "exact-neutral partition sum", 1e-12);
    near(avail(fractions.reference_near_neutral, "reference near neutral"), 0.5,
         "reference near-neutral fraction");
    near(avail(fractions.candidate_near_neutral, "candidate near neutral"), 0.5,
         "candidate near-neutral fraction");
    near(avail(fractions.angle_reliable, "angle reliable"), 0.25, "angle-reliable fraction");
    near(avail(fractions.angle_excluded, "angle excluded"), 0.75, "angle-excluded fraction");
    for (const auto* event : {&fractions.both_neutral, &fractions.new_chroma, &fractions.lost_chroma,
                              &fractions.persistent_chroma, &fractions.reference_near_neutral,
                              &fractions.candidate_near_neutral, &fractions.angle_reliable,
                              &fractions.angle_excluded}) {
        fraction_range(*event, "global event fraction");
    }

    const auto& skin = evidence.skin.hue.populations;
    near(avail(skin.both_neutral, "skin both neutral"), 1.0 / 1.75, "skin both-neutral fraction");
    near(avail(skin.new_chroma, "skin new chroma"), 0.5 / 1.75, "skin new-chroma fraction");
    near(avail(skin.lost_chroma, "skin lost chroma"), 0.0, "absent skin event is zero");
    near(avail(skin.persistent_chroma, "skin persistent"), 0.25 / 1.75, "skin persistent fraction");

    auto chromatic = evaluate_critic(config, uniform(red, 4), uniform(blue, 4), {});
    const auto& absent = chromatic.global.hue.populations;
    near(avail(absent.both_neutral, "absent both neutral"), 0.0, "absent both-neutral event");
    near(avail(absent.new_chroma, "absent new chroma"), 0.0, "absent new-chroma event");
    near(avail(absent.lost_chroma, "absent lost chroma"), 0.0, "absent lost-chroma event");
    near(avail(absent.persistent_chroma, "all persistent"), 1.0, "fully persistent fraction");

    config.mode = ComparisonMode::tone_matched_baseline;
    auto toned = evaluate_critic(config, reference, candidate, weights);
    require(toned.mode == ComparisonMode::tone_matched_baseline, "comparison mode preserved");
}

void test_pooling_means() {
    CriticConfig config = base_config();
    std::vector<Rgb> reference{red, red, red, red};
    std::vector<Rgb> candidate{gray, Rgb{200.0, 40.0, 40.0}, blue, green};
    std::vector<double> weights{1.0, 0.5, 0.25, 0.75};
    auto evidence = evaluate_critic(config, reference, candidate, weights);

    auto check_region = [&](const RegionEvidence& region, const std::vector<double>& w) {
        double total = 0.0;
        double chord_sum = 0.0;
        double growth_sum = 0.0;
        double positive_sum = 0.0;
        double absolute_sum = 0.0;
        double angle_sum = 0.0;
        double angle_weight = 0.0;
        std::vector<double> chords;
        std::vector<double> growths;
        std::vector<double> absolutes;
        for (std::size_t i = 0; i < reference.size(); ++i) {
            Chroma2 u = ictcp_descriptor(reference[i]);
            Chroma2 v = ictcp_descriptor(candidate[i]);
            double chord = hue_chord(u, v);
            double growth = radial_growth(u, v);
            double absolute = chroma_norm({v.ct - u.ct, v.cp - u.cp});
            total += w[i];
            chord_sum += w[i] * chord;
            growth_sum += w[i] * growth;
            positive_sum += w[i] * std::max(0.0, growth);
            absolute_sum += w[i] * absolute;
            chords.push_back(chord);
            growths.push_back(growth);
            absolutes.push_back(absolute);
            auto angle = reliable_angle(u, v, config.reliability_threshold);
            if (angle.available()) {
                angle_sum += w[i] * std::abs(*angle.value);
                angle_weight += w[i];
            }
        }
        double chord_mean = avail(region.hue.chord_mean, "pooled chord mean");
        double signed_mean = avail(region.radial.signed_mean, "pooled signed mean");
        double absolute_mean = avail(region.hue.absolute_difference_mean, "pooled absolute mean");
        near(chord_mean, chord_sum / total, "weighted chord mean");
        near(signed_mean, growth_sum / total, "weighted signed growth mean");
        near(avail(region.radial.positive_mean, "pooled positive mean"), positive_sum / total,
             "weighted positive growth mean");
        near(absolute_mean, absolute_sum / total, "weighted absolute difference mean");
        require(*std::min_element(chords.begin(), chords.end()) <= chord_mean + 1e-12 &&
                    chord_mean <= *std::max_element(chords.begin(), chords.end()) + 1e-12,
                "chord mean within [min,max]");
        require(*std::min_element(growths.begin(), growths.end()) <= signed_mean + 1e-12 &&
                    signed_mean <= *std::max_element(growths.begin(), growths.end()) + 1e-12,
                "signed mean within [min,max]");
        require(*std::min_element(absolutes.begin(), absolutes.end()) <= absolute_mean + 1e-12 &&
                    absolute_mean <= *std::max_element(absolutes.begin(), absolutes.end()) + 1e-12,
                "absolute mean within [min,max]");
        if (angle_weight > 0.0) {
            double angle_mean = avail(region.hue.reliable_abs_angle_mean, "pooled angle mean");
            near(angle_mean, angle_sum / angle_weight, "weighted reliable angle mean");
            require(angle_mean >= 0.0 && angle_mean <= pi, "angle mean within [0,pi]");
        }
        require(avail(region.radial.visible_positive_mean, "visible positive mean") <=
                    avail(region.radial.positive_mean, "positive mean bound") + 1e-12,
                "visibility attribution cannot exceed the ungated statistic");
        require(avail(region.hue.visible_chord_mean, "visible chord mean") <=
                    chord_mean + 1e-12,
                "visible chord attribution cannot exceed the chord mean");
    };
    check_region(evidence.global, std::vector<double>(4, 1.0));
    check_region(evidence.skin, weights);

    auto loss = evaluate_critic(config, uniform(red, 4), uniform(neutral_white, 4), {});
    require(avail(loss.global.radial.signed_mean, "loss signed mean") < 0.0,
            "signed growth must not be clamped to zero");
    near(avail(loss.global.radial.positive_mean, "loss positive mean"), 0.0, "loss positive mean");
    near(avail(loss.global.hue.chord_mean, "loss chord mean"), 0.0, "neutral chord mean", 1e-12);

    std::vector<Rgb> hue_reference{red, red, red, red};
    std::vector<Rgb> hue_candidate{blue, green, Rgb{100.0, 100.0, 20.0}, Rgb{20.0, 100.0, 100.0}};
    config.tail_absolute = 0.0;
    config.tail_chord = 0.0;
    config.tail_angle = 0.0;
    auto tails = evaluate_critic(config, hue_reference, hue_candidate, {});
    const auto& hue = tails.global.hue;
    near(avail(hue.chord_tail.fraction, "chord tail fraction"), 1.0, "zero-cutoff chord fraction");
    near(avail(hue.chord_tail.excess, "chord tail excess"), avail(hue.chord_mean, "tail chord mean"),
         "zero-cutoff chord excess");
    near(avail(hue.reliable_angle_tail.fraction, "angle tail fraction"), 1.0,
         "zero-cutoff angle fraction");
    near(avail(hue.reliable_angle_tail.excess, "angle tail excess"),
         avail(hue.reliable_abs_angle_mean, "tail angle mean"), "zero-cutoff angle excess");
    near(avail(hue.absolute_difference_tail.fraction, "absolute tail fraction"), 1.0,
         "zero-cutoff absolute fraction");
    near(avail(hue.absolute_difference_tail.excess, "absolute tail excess"),
         avail(hue.absolute_difference_mean, "tail absolute mean"), "zero-cutoff absolute excess");
    fraction_range(hue.chord_tail.fraction, "chord tail fraction range");
    fraction_range(hue.reliable_angle_tail.fraction, "angle tail fraction range");
    fraction_range(hue.absolute_difference_tail.fraction, "absolute tail fraction range");
    double exceedance = avail(tails.global.visibility.exceedance_fraction, "exceedance fraction");
    require(exceedance >= 0.0 && exceedance <= 1.0, "exceedance fraction within [0,1]");
    require(tails.global.visibility.profile_set_status == ProfileSetStatus::all_suprathreshold,
            "large unmasked error profile status");
    auto margin = tails.global.visibility.margin;
    if (margin.available()) {
        require(std::isfinite(*margin.value) && *margin.value >= 0.0, "margin must be nonnegative");
    }

    config.tail_absolute = 1e6;
    config.tail_chord = 1e6;
    config.tail_angle = 1e6;
    auto capped = evaluate_critic(config, hue_reference, hue_candidate, {});
    near(avail(capped.global.hue.chord_tail.fraction, "capped chord fraction"), 0.0,
         "large-cutoff chord fraction");
    near(avail(capped.global.hue.chord_tail.excess, "capped chord excess"), 0.0,
         "large-cutoff chord excess");
    near(avail(capped.global.hue.reliable_angle_tail.fraction, "capped angle fraction"), 0.0,
         "large-cutoff angle fraction");
    near(avail(capped.global.hue.reliable_angle_tail.excess, "capped angle excess"), 0.0,
         "large-cutoff angle excess");
    near(avail(capped.global.hue.absolute_difference_tail.fraction, "capped absolute fraction"), 0.0,
         "large-cutoff absolute fraction");
    near(avail(capped.global.hue.absolute_difference_tail.excess, "capped absolute excess"), 0.0,
         "large-cutoff absolute excess");
}

}

int main() {
    try {
        TestSuite suite;
        run_case(suite, "gain_no_hue", test_gain_no_hue);
        run_case(suite, "rotation_no_radial", test_rotation_no_radial);
        run_case(suite, "reliable_angle_policy", test_reliable_angle_policy);
        run_case(suite, "descriptor_basics", test_descriptor_basics);
        run_case(suite, "masking_asymptote", test_masking_asymptote);
        run_case(suite, "uniform_cast", test_uniform_cast);
        run_case(suite, "no_amplification", test_no_amplification);
        run_case(suite, "guards", test_guards);
        run_case(suite, "pooling_fractions", test_pooling_fractions);
        run_case(suite, "pooling_means", test_pooling_means);
        return suite.finish();
    } catch (const std::exception& error) {
        std::cerr << "halide_onnx_test_chroma_critic: " << error.what() << '\n';
        return 1;
    }
}
