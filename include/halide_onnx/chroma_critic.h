#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace halide_onnx {

struct Rgb {
    double r, g, b;
};

struct Chroma2 {
    double ct, cp;
};

struct ViewingProfile {
    double luminance;
    double spatial_frequency;
    double area;
    double temporal_frequency;
    double eccentricity;
    double meridian;
};

enum class ComparisonMode { source_appearance, tone_matched_baseline };

enum class Unavailable {
    none,
    missing_config,
    unsupported_profile,
    invalid_background,
    invalid_descriptor,
    invalid_region,
    insufficient_coverage,
    invalid_regularizer,
    invalid_radius,
    no_reliable_pairs,
};

template <class T>
struct Avail {
    std::optional<T> value;
    Unavailable reason = Unavailable::none;
    bool available() const noexcept { return value.has_value(); }
    static Avail ok(T v) { return {std::move(v), Unavailable::none}; }
    static Avail no(Unavailable r) { return {std::nullopt, r}; }
};

struct MaskingParams {
    double lambda = 0.0;
    double mu = 0.0;
};

struct CriticConfig {
    std::array<std::array<double, 3>, 3> hcal{};
    double chroma_scale = 0.0;
    double reliability_threshold = 0.0;
    double log_regularizer = 0.0;
    double global_coverage_min = 0.0;
    double skin_coverage_min = 0.0;
    double angle_coverage_min = 0.0;
    double tail_absolute = 0.0;
    double tail_chord = 0.0;
    double tail_angle = 0.0;
    double disc_radius = 0.0;
    MaskingParams band_masking;
    MaskingParams coarse_masking;
    double roundoff_u = 0.0;
    double roundoff_eta = 0.0;
    ComparisonMode mode = ComparisonMode::source_appearance;
    std::vector<ViewingProfile> profiles;
};

struct Tail {
    Avail<double> fraction;
    Avail<double> excess;
};

enum class ProfileSetStatus { all_subthreshold, all_suprathreshold, uncertain, unavailable };

struct VisibilityEvidence {
    Avail<double> masked_response_mean;
    Avail<double> masked_response_peak;
    Avail<double> exceedance_fraction;
    Avail<double> margin;
    std::vector<Avail<double>> profile_response_peaks;
    ProfileSetStatus profile_set_status = ProfileSetStatus::unavailable;
};

struct RadialEvidence {
    Avail<double> signed_mean;
    Avail<double> positive_mean;
    Avail<double> visible_positive_mean;
    Avail<double> regularized_log_mean;
};

struct PopulationFractions {
    Avail<double> both_neutral;
    Avail<double> new_chroma;
    Avail<double> lost_chroma;
    Avail<double> persistent_chroma;
    Avail<double> reference_near_neutral;
    Avail<double> candidate_near_neutral;
    Avail<double> angle_reliable;
    Avail<double> angle_excluded;
};

struct HueEvidence {
    Avail<double> chord_mean;
    Avail<double> visible_chord_mean;
    Avail<double> reliable_abs_angle_mean;
    Avail<double> absolute_difference_mean;
    Tail chord_tail;
    Tail reliable_angle_tail;
    Tail absolute_difference_tail;
    PopulationFractions populations;
};

struct RegionEvidence {
    VisibilityEvidence visibility;
    RadialEvidence radial;
    HueEvidence hue;
    Avail<double> coverage;
};

struct CriticEvidence {
    RegionEvidence global;
    RegionEvidence skin;
    ComparisonMode mode = ComparisonMode::source_appearance;
    std::size_t population = 0;
};

CriticEvidence evaluate_critic(const CriticConfig& config, std::span<const Rgb> reference,
                               std::span<const Rgb> candidate, std::span<const double> skin_weights);


Chroma2 ictcp_descriptor(Rgb absolute_linear);
double chroma_norm(Chroma2 u);
double radial_growth(Chroma2 u, Chroma2 v);
double hue_chord(Chroma2 u, Chroma2 v);
Avail<double> reliable_angle(Chroma2 u, Chroma2 v, double threshold);

struct VisibilityScore {
    Avail<double> peak;
    Avail<double> exceedance_fraction;
    ProfileSetStatus profile_set_status = ProfileSetStatus::unavailable;
};

VisibilityScore visibility_score(const RegionEvidence& region);
}
