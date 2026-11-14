#include <halide_onnx/chroma_critic.h>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace halide_onnx {
namespace {

constexpr double pi = std::numbers::pi;
constexpr double disc_area = 2.42437;
constexpr double disc_beta = 3.01142;

bool pos(double x) { return std::isfinite(x) && x > 0.0; }
bool nonneg(double x) { return std::isfinite(x) && x >= 0.0; }

double pq(double l) {
    const double y = std::pow(l / 10000.0, 2610.0 / 16384.0);
    return std::pow((3424.0 / 4096.0 + (2413.0 / 128.0) * y) /
                        (1.0 + (2392.0 / 128.0) * y),
                    2523.0 / 32.0);
}

struct Csf {
    double a, b, gamma, fm, bw, a0, f0, sigma, beta, dt, dn, ht, hn;
};

constexpr Csf rg{681.434, 38.0038, 0.480386, 0.0178364, 2.42104, 2816.44,
                 0.0711058, 16.4325, 1.15591, 0.0591402, 0.0000289615,
                 2.04986e-69, 0.18108};
constexpr Csf yv{166.683, 62.8974, 0.41193, 0.00425753, 2.68197, 28278900.0,
                 0.000635093, 7.15012, 0.969123, 0.00356865, 5.85804e-141,
                 0.00806631, 0.0110662};

double meridian_mix(double t, double n, double phi) {
    const double w = std::min(1.0, std::abs(phi - 180.0) / 90.0);
    return w * t + (1.0 - w) * n;
}

double castle(const Csf& p, double f, double omega, double lum, double area,
              double ecc, double phi) {
    const double t = std::max(0.0, std::log10(f / p.fm));
    const double ac = p.a0 / (1.0 + (f / p.f0) * (f / p.f0));
    return p.a * std::pow(1.0 + p.b / lum, -p.gamma) *
           std::pow(10.0, -t * t / std::pow(2.0, p.bw)) * f *
           std::sqrt(ac * area / (ac + area)) *
           std::exp(-std::pow(omega, p.beta) / p.sigma) *
           std::pow(10.0, -(meridian_mix(p.dt, p.dn, phi) +
                            f * meridian_mix(p.ht, p.hn, phi)) *
                           ecc);
}

using Vec3 = std::array<double, 3>;

Vec3 add(Vec3 a, Vec3 b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
Vec3 sub(Vec3 a, Vec3 b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vec3 scale(Vec3 a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }

Vec3 matvec(const std::array<std::array<double, 3>, 3>& m, Vec3 x) {
    Vec3 y{};
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j) y[i] += m[i][j] * x[j];
    return y;
}

bool finite3(Vec3 x) {
    return std::isfinite(x[0]) && std::isfinite(x[1]) && std::isfinite(x[2]);
}

double dot2(Chroma2 u, Chroma2 v) { return u.ct * v.ct + u.cp * v.cp; }

struct Pixel {
    double cs, ch, g, gplus, ell, a, h, theta;
    bool reliable;
};

RegionEvidence blocked_region(Unavailable r, std::size_t profiles) {
    const auto a = Avail<double>::no(r);
    RegionEvidence e;
    e.visibility.masked_response_mean = a;
    e.visibility.masked_response_peak = a;
    e.visibility.exceedance_fraction = a;
    e.visibility.margin = a;
    e.visibility.profile_response_peaks.assign(profiles, a);
    e.radial = {a, a, a, a};
    e.hue.chord_mean = a;
    e.hue.visible_chord_mean = a;
    e.hue.reliable_abs_angle_mean = a;
    e.hue.absolute_difference_mean = a;
    e.hue.chord_tail = {a, a};
    e.hue.reliable_angle_tail = {a, a};
    e.hue.absolute_difference_tail = {a, a};
    e.hue.populations = {a, a, a, a, a, a, a, a};
    e.coverage = a;
    return e;
}

}

Chroma2 ictcp_descriptor(Rgb x) {
    const Vec3 lms{(1688.0 * x.r + 2146.0 * x.g + 262.0 * x.b) / 4096.0,
                   (683.0 * x.r + 2951.0 * x.g + 462.0 * x.b) / 4096.0,
                   (99.0 * x.r + 309.0 * x.g + 3688.0 * x.b) / 4096.0};
    const double l = pq(lms[0]), m = pq(lms[1]), s = pq(lms[2]);
    return {(6610.0 * l - 13613.0 * m + 7003.0 * s) / 4096.0,
            (17933.0 * l - 17390.0 * m - 543.0 * s) / 4096.0};
}

double chroma_norm(Chroma2 u) { return std::hypot(u.ct, u.cp); }

double radial_growth(Chroma2 u, Chroma2 v) {
    return chroma_norm(v) - chroma_norm(u);
}

double hue_chord(Chroma2 u, Chroma2 v) {
    return std::sqrt(std::max(
        0.0, 2.0 * (chroma_norm(u) * chroma_norm(v) - dot2(u, v))));
}

Avail<double> reliable_angle(Chroma2 u, Chroma2 v, double threshold) {
    if (!pos(threshold) || !(chroma_norm(u) >= threshold) ||
        !(chroma_norm(v) >= threshold))
        return Avail<double>::no(Unavailable::no_reliable_pairs);
    double a = std::atan2(u.ct * v.cp - u.cp * v.ct, dot2(u, v));
    if (a == -pi) a = pi;
    return Avail<double>::ok(a);
}

CriticEvidence evaluate_critic(const CriticConfig& config,
                               std::span<const Rgb> reference,
                               std::span<const Rgb> candidate,
                               std::span<const double> skin_weights) {
    const std::size_t n = reference.size();
    const std::size_t np = config.profiles.size();
    CriticEvidence out;
    out.mode = config.mode;
    out.population = n;

    const bool aligned = n > 0 && candidate.size() == n;
    bool skin_ok = aligned && skin_weights.size() == n;
    if (skin_ok)
        for (double s : skin_weights)
            if (!nonneg(s) || s > 1.0) {
                skin_ok = false;
                break;
            }

    bool desc_ok = aligned;
    if (desc_ok)
        for (std::size_t i = 0; i < n && desc_ok; ++i)
            for (const Rgb* x : {&reference[i], &candidate[i]})
                if (!std::isfinite(x->r) || !std::isfinite(x->g) ||
                    !std::isfinite(x->b) || x->r < 0.0 || x->g < 0.0 ||
                    x->b < 0.0) {
                    desc_ok = false;
                    break;
                }

    bool hcal_ok = true;
    for (const auto& row : config.hcal)
        for (double x : row) hcal_ok = hcal_ok && std::isfinite(x);

    bool profiles_ok = np > 0;
    for (const auto& p : config.profiles)
        profiles_ok = profiles_ok && pos(p.luminance) &&
                      pos(p.spatial_frequency) && pos(p.area) &&
                      nonneg(p.temporal_frequency) && nonneg(p.eccentricity) &&
                      nonneg(p.meridian) && p.meridian < 360.0;

    std::vector<Vec3> rl, dl;
    Vec3 bg{}, mean_ref_rgb{}, mean_cand_rgb{};
    bool bg_ok = false;
    if (desc_ok && hcal_ok) {
        rl.resize(n);
        dl.resize(n);
        Vec3 mean_ref{}, mean_cand{}, mean_lms{};
        for (std::size_t i = 0; i < n; ++i) {
            const Vec3 r{reference[i].r, reference[i].g, reference[i].b};
            const Vec3 c{candidate[i].r, candidate[i].g, candidate[i].b};
            rl[i] = matvec(config.hcal, r);
            dl[i] = matvec(config.hcal, sub(c, r));
            mean_ref = add(mean_ref, r);
            mean_cand = add(mean_cand, c);
            mean_lms = add(mean_lms, rl[i]);
        }
        const double inv_n = 1.0 / static_cast<double>(n);
        mean_ref_rgb = scale(mean_ref, inv_n);
        mean_cand_rgb = scale(mean_cand, inv_n);
        bg = scale(mean_lms, inv_n);
        bg_ok = finite3(bg) && bg[0] > 0.0 && bg[1] > 0.0 && bg[2] > 0.0;
    }

    const bool masking_ok =
        nonneg(config.band_masking.lambda) && nonneg(config.band_masking.mu) &&
        nonneg(config.coarse_masking.lambda) && nonneg(config.coarse_masking.mu);
    const bool roundoff_ok = nonneg(config.roundoff_u) && nonneg(config.roundoff_eta);
    const bool eps_ok = pos(config.log_regularizer);
    const bool tau_ok = pos(config.reliability_threshold);

    Unavailable det = Unavailable::none;
    if (!desc_ok)
        det = Unavailable::invalid_descriptor;
    else if (!hcal_ok)
        det = Unavailable::missing_config;
    else if (!profiles_ok)
        det = Unavailable::unsupported_profile;
    else if (!bg_ok)
        det = Unavailable::invalid_background;
    else if (!pos(config.chroma_scale))
        det = Unavailable::missing_config;
    else if (!masking_ok)
        det = Unavailable::missing_config;
    else if (!pos(config.disc_radius))
        det = Unavailable::invalid_radius;

    std::vector<Pixel> px;
    if (desc_ok) {
        px.resize(n);
        const double eps = config.log_regularizer;
        for (std::size_t i = 0; i < n; ++i) {
            const Chroma2 u = ictcp_descriptor(reference[i]);
            const Chroma2 v = ictcp_descriptor(candidate[i]);
            Pixel& q = px[i];
            q.cs = chroma_norm(u);
            q.ch = chroma_norm(v);
            q.g = q.ch - q.cs;
            q.gplus = std::max(0.0, q.g);
            q.ell = eps_ok ? std::log(eps + q.ch) - std::log(eps + q.cs) : 0.0;
            q.a = std::hypot(v.ct - u.ct, v.cp - u.cp);
            q.h = hue_chord(u, v);
            const auto ang = reliable_angle(u, v, config.reliability_threshold);
            q.reliable = ang.available();
            q.theta = q.reliable ? *ang.value : 0.0;
        }
    }

    std::vector<double> resp, dmax;
    if (det == Unavailable::none) {
        const double b = bg[0] + bg[1];
        const double cstar = config.chroma_scale;
        const Vec3 coarse_delta = matvec(config.hcal, sub(mean_cand_rgb, mean_ref_rgb));
        const Vec3 coarse_ref = sub(matvec(config.hcal, mean_ref_rgb), bg);
        const double cc_rg = (coarse_delta[0] - 2.3112 * coarse_delta[1]) / b;
        const double cc_yv = (-coarse_delta[0] - coarse_delta[1] + 50.9875 * coarse_delta[2]) / b;
        const double rc_rg = (coarse_ref[0] - 2.3112 * coarse_ref[1]) / b;
        const double rc_yv = (-coarse_ref[0] - coarse_ref[1] + 50.9875 * coarse_ref[2]) / b;
        const double ped_coarse =
            std::pow(chroma_norm(ictcp_descriptor(
                         Rgb{mean_ref_rgb[0], mean_ref_rgb[1], mean_ref_rgb[2]})) /
                         cstar, 2.0);
        resp.resize(np * n);
        dmax.assign(n, 0.0);
        for (std::size_t p = 0; p < np; ++p) {
            const auto& prof = config.profiles[p];
            const double s_rg = castle(rg, prof.spatial_frequency,
                                       prof.temporal_frequency, prof.luminance,
                                       prof.area, prof.eccentricity, prof.meridian);
            const double s_yv = castle(yv, prof.spatial_frequency,
                                       prof.temporal_frequency, prof.luminance,
                                       prof.area, prof.eccentricity, prof.meridian);
            double coarse_max = 0.0;
            for (std::size_t j = 0; j < 64; ++j) {
                const double f = 0.125 * std::pow(128.0, static_cast<double>(j) / 63.0);
                const double sr = castle(rg, f, prof.temporal_frequency,
                                         prof.luminance, disc_area,
                                         prof.eccentricity, prof.meridian);
                const double sy = castle(yv, f, prof.temporal_frequency,
                                         prof.luminance, disc_area,
                                         prof.eccentricity, prof.meridian);
                const double mr = std::sqrt(
                    1.0 + config.coarse_masking.lambda * std::pow(sr * rc_rg, 2.0) +
                    config.coarse_masking.mu * ped_coarse);
                const double my = std::sqrt(
                    1.0 + config.coarse_masking.lambda * std::pow(sy * rc_yv, 2.0) +
                    config.coarse_masking.mu * ped_coarse);
                coarse_max = std::max(coarse_max,
                                      std::hypot(sr * cc_rg / mr, sy * cc_yv / my));
            }
            const double d_coarse =
                std::pow(config.disc_radius, 1.0 / disc_beta) * coarse_max;
            for (std::size_t i = 0; i < n; ++i) {
                const double c_rg = (dl[i][0] - 2.3112 * dl[i][1]) / b;
                const double c_yv = (-dl[i][0] - dl[i][1] + 50.9875 * dl[i][2]) / b;
                const Vec3 r = sub(rl[i], bg);
                const double r_rg = (r[0] - 2.3112 * r[1]) / b;
                const double r_yv = (-r[0] - r[1] + 50.9875 * r[2]) / b;
                const double ped = std::pow(px[i].cs / cstar, 2.0);
                const double m_rg = std::sqrt(
                    1.0 + config.band_masking.lambda * std::pow(s_rg * r_rg, 2.0) +
                    config.band_masking.mu * ped);
                const double m_yv = std::sqrt(
                    1.0 + config.band_masking.lambda * std::pow(s_yv * r_yv, 2.0) +
                    config.band_masking.mu * ped);
                const double e = std::hypot(s_rg * c_rg / m_rg, s_yv * c_yv / m_yv);
                const double d = std::max(e, d_coarse);
                resp[p * n + i] = d;
                dmax[i] = std::max(dmax[i], d);
            }
        }
    }

    const std::vector<double> global_w(n, 1.0);
    const std::vector<double> skin_w(skin_weights.begin(), skin_weights.end());

    auto assemble = [&](RegionEvidence& ev, const std::vector<double>& w,
                        double minimum, bool weights_ok) {
        if (!aligned || !weights_ok) {
            ev = blocked_region(Unavailable::invalid_region, np);
            return;
        }
        double total = 0.0;
        for (double x : w) total += x;
        const auto coverage = Avail<double>::ok(total / static_cast<double>(n));
        if (!nonneg(minimum)) {
            ev = blocked_region(Unavailable::missing_config, np);
            ev.coverage = coverage;
            return;
        }
        if (!(total > 0.0) || total < minimum) {
            ev = blocked_region(Unavailable::insufficient_coverage, np);
            ev.coverage = coverage;
            return;
        }
        ev = blocked_region(det, np);
        ev.coverage = coverage;
        auto pool = [&](const auto& f) {
            double s = 0.0;
            for (std::size_t i = 0; i < n; ++i) s += w[i] * f(i);
            return s / total;
        };
        auto make_tail = [&](const auto& score, double cutoff, const auto& wt,
                             double wtotal) {
            const auto a = Avail<double>::no(Unavailable::missing_config);
            if (!nonneg(cutoff)) return Tail{a, a};
            double sf = 0.0, se = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double x = score(i);
                sf += wt(i) * (x > cutoff ? 1.0 : 0.0);
                se += wt(i) * std::max(0.0, x - cutoff);
            }
            return Tail{Avail<double>::ok(sf / wtotal), Avail<double>::ok(se / wtotal)};
        };
        if (desc_ok) {
            ev.radial.signed_mean = Avail<double>::ok(pool([&](std::size_t i) { return px[i].g; }));
            ev.radial.positive_mean = Avail<double>::ok(pool([&](std::size_t i) { return px[i].gplus; }));
            ev.hue.chord_mean = Avail<double>::ok(pool([&](std::size_t i) { return px[i].h; }));
            ev.hue.absolute_difference_mean = Avail<double>::ok(pool([&](std::size_t i) { return px[i].a; }));
            ev.radial.regularized_log_mean =
                eps_ok ? Avail<double>::ok(pool([&](std::size_t i) { return px[i].ell; }))
                       : Avail<double>::no(Unavailable::invalid_regularizer);
            ev.hue.chord_tail = make_tail([&](std::size_t i) { return px[i].h; },
                                          config.tail_chord,
                                          [&](std::size_t i) { return w[i]; }, total);
            ev.hue.absolute_difference_tail = make_tail(
                [&](std::size_t i) { return px[i].a; }, config.tail_absolute,
                [&](std::size_t i) { return w[i]; }, total);
            auto fraction = [&](const auto& event) {
                return Avail<double>::ok(pool([&](std::size_t i) { return event(i) ? 1.0 : 0.0; }));
            };
            auto& pop = ev.hue.populations;
            pop.both_neutral = fraction([&](std::size_t i) { return px[i].cs == 0.0 && px[i].ch == 0.0; });
            pop.new_chroma = fraction([&](std::size_t i) { return px[i].cs == 0.0 && px[i].ch > 0.0; });
            pop.lost_chroma = fraction([&](std::size_t i) { return px[i].cs > 0.0 && px[i].ch == 0.0; });
            pop.persistent_chroma = fraction([&](std::size_t i) { return px[i].cs > 0.0 && px[i].ch > 0.0; });
            const auto no_tau = Avail<double>::no(Unavailable::no_reliable_pairs);
            pop.reference_near_neutral =
                tau_ok ? fraction([&](std::size_t i) { return px[i].cs < config.reliability_threshold; }) : no_tau;
            pop.candidate_near_neutral =
                tau_ok ? fraction([&](std::size_t i) { return px[i].ch < config.reliability_threshold; }) : no_tau;
            pop.angle_reliable = tau_ok ? fraction([&](std::size_t i) { return px[i].reliable; }) : no_tau;
            pop.angle_excluded = tau_ok ? fraction([&](std::size_t i) { return !px[i].reliable; }) : no_tau;
            double w_angle = 0.0;
            for (std::size_t i = 0; i < n; ++i)
                if (px[i].reliable) w_angle += w[i];
            Unavailable ang = Unavailable::none;
            if (!nonneg(config.angle_coverage_min))
                ang = Unavailable::missing_config;
            else if (!tau_ok || !(w_angle > 0.0))
                ang = Unavailable::no_reliable_pairs;
            else if (w_angle < config.angle_coverage_min)
                ang = Unavailable::insufficient_coverage;
            if (ang == Unavailable::none) {
                double s = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                    if (px[i].reliable) s += w[i] * std::abs(px[i].theta);
                ev.hue.reliable_abs_angle_mean = Avail<double>::ok(s / w_angle);
                ev.hue.reliable_angle_tail = make_tail(
                    [&](std::size_t i) { return std::abs(px[i].theta); },
                    config.tail_angle,
                    [&](std::size_t i) { return px[i].reliable ? w[i] : 0.0; },
                    w_angle);
            } else {
                const auto a = Avail<double>::no(ang);
                ev.hue.reliable_abs_angle_mean = a;
                ev.hue.reliable_angle_tail = {a, a};
            }
        }
        if (det == Unavailable::none) {
            auto visibility = [&](double d) { return d <= 1.0 ? 0.0 : 1.0 - 1.0 / d; };
            ev.visibility.masked_response_mean =
                Avail<double>::ok(pool([&](std::size_t i) { return dmax[i]; }));
            double peak = 0.0;
            for (std::size_t i = 0; i < n; ++i)
                if (w[i] > 0.0) peak = std::max(peak, dmax[i]);
            ev.visibility.masked_response_peak = Avail<double>::ok(peak);
            ev.visibility.exceedance_fraction = Avail<double>::ok(
                pool([&](std::size_t i) { return dmax[i] > 1.0 ? 1.0 : 0.0; }));
            ev.visibility.margin =
                roundoff_ok
                    ? Avail<double>::ok(config.roundoff_u * peak + config.roundoff_eta)
                    : Avail<double>::no(Unavailable::missing_config);
            bool all_sub = roundoff_ok, all_super = roundoff_ok;
            for (std::size_t p = 0; p < np; ++p) {
                double pp = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                    if (w[i] > 0.0) pp = std::max(pp, resp[p * n + i]);
                ev.visibility.profile_response_peaks[p] = Avail<double>::ok(pp);
                if (roundoff_ok) {
                    const double eps = config.roundoff_u * pp + config.roundoff_eta;
                    all_sub = all_sub && pp < 1.0 - eps;
                    all_super = all_super && pp > 1.0 + eps;
                }
            }
            ev.visibility.profile_set_status =
                all_sub ? ProfileSetStatus::all_subthreshold
                        : all_super ? ProfileSetStatus::all_suprathreshold
                                    : ProfileSetStatus::uncertain;
            ev.radial.visible_positive_mean = Avail<double>::ok(
                pool([&](std::size_t i) { return visibility(dmax[i]) * px[i].gplus; }));
            ev.hue.visible_chord_mean = Avail<double>::ok(
                pool([&](std::size_t i) { return visibility(dmax[i]) * px[i].h; }));
        }
    };

    assemble(out.global, global_w, config.global_coverage_min, true);
    assemble(out.skin, skin_w, config.skin_coverage_min, skin_ok);
    return out;
}

VisibilityScore visibility_score(const RegionEvidence& region) {
    return {region.visibility.masked_response_peak, region.visibility.exceedance_fraction,
            region.visibility.profile_set_status};
}

}
