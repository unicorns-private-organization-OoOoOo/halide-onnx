#include "shot_white.h"

#include <algorithm>
#include <cmath>

namespace state_aware {

namespace {

constexpr double kEmaAlpha = 0.15;
constexpr double kWhiteLogSlew = 0.005;
constexpr double kM16iY[3] = {0.3875265432361372, 0.6214474419314753, -0.00897398516761252};

double LogUnitY(const double logLms[3], const double delta[3], double t) {
    double y = 0.0;
    for (int i = 0; i < 3; ++i) y += std::exp(logLms[i] + t * delta[i]) * kM16iY[i];
    return std::log(y);
}

double SlewStep(const double logLms[3], const double delta[3], double t, double logY0) {
    const double shift = LogUnitY(logLms, delta, t) - logY0;
    double worst = 0.0;
    for (int i = 0; i < 3; ++i) worst = std::max(worst, std::abs(t * delta[i] - shift));
    return worst;
}

}

void ShotWhite::update(const double lms[3], double c, double yWhite, bool cut, bool flash) {
    const bool fallback = !(yWhite > 0.0);
    const bool hold = (fallback || flash) && valid && !cut;
    const double y = fallback ? 1.0 : std::max(yWhite, 1e-3);
    if (!valid || cut) {
        for (int i = 0; i < 3; ++i) logLms[i] = std::log(lms[i]);
        confidence = c;
        logY = std::log(y);
        valid = true;
    } else if (!hold) {
        const double a = kEmaAlpha * std::max(c, 0.05) / std::max({c, confidence, 0.05});
        double delta[3];
        for (int i = 0; i < 3; ++i) delta[i] = a * (std::log(lms[i]) - logLms[i]);
        const double zero[3] = {0.0, 0.0, 0.0};
        const double logY0 = LogUnitY(logLms, zero, 0.0);
        double t = 1.0;
        if (SlewStep(logLms, delta, t, logY0) > kWhiteLogSlew) {
            double lo = 0.0, hi = 1.0;
            for (int k = 0; k < 24; ++k) {
                const double mid = (lo + hi) * 0.5;
                if (SlewStep(logLms, delta, mid, logY0) <= kWhiteLogSlew) lo = mid;
                else hi = mid;
            }
            t = lo;
        }
        for (int i = 0; i < 3; ++i) logLms[i] += t * delta[i];
        confidence = (1.0 - kEmaAlpha) * confidence + kEmaAlpha * c;
        logY = (1.0 - a) * logY + a * std::log(y);
    }
}

void ShotWhite::write(Halide::Runtime::Buffer<float, 1> &white) const {
    double lms[3];
    double y = 0.0;
    for (int i = 0; i < 3; ++i) {
        lms[i] = std::exp(logLms[i]);
        y += lms[i] * kM16iY[i];
    }
    for (int i = 0; i < 3; ++i) white(i) = static_cast<float>(lms[i] / y);
    white(3) = static_cast<float>(confidence);
    white(4) = static_cast<float>(std::exp(logY));
}

}
