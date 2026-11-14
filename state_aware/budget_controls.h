#pragma once

#include <cmath>
#include <string>

namespace state_aware {

inline bool ParseBudgetScalar(const std::string &text, float &out) {
    if (text.empty()) return false;
    try {
        size_t used = 0;
        const double v = std::stod(text, &used);
        if (used != text.size() || !std::isfinite(v)) return false;
        if (v > 3.402823466e+38 || v < -3.402823466e+38) return false;
        out = static_cast<float>(v);
        return std::isfinite(out);
    } catch (...) {
        return false;
    }
}

inline bool ValidateBudgetFactor(float budget_factor, std::string &err) {
    if (!std::isfinite(budget_factor) || budget_factor < 1.0f) {
        err = "--budget-factor must be finite and >= 1";
        return false;
    }
    const float scaled = budget_factor * 203.0f;
    if (!std::isfinite(scaled)) {
        err = "--budget-factor*203 must be finite in float32";
        return false;
    }
    return true;
}

inline bool ValidateAmpMax(float amp_max, std::string &err) {
    if (!std::isfinite(amp_max) || amp_max < 203.0f) {
        err = "--amp-max must be finite and >= 203";
        return false;
    }
    const float swing = 5.0f * (amp_max - 203.0f);
    if (!std::isfinite(swing)) {
        err = "--amp-max 5*(amp_max-203) must be finite in float32";
        return false;
    }
    return true;
}
inline bool ValidateDisplayPeak(float peak_nits, std::string &err) {
    if (!std::isfinite(peak_nits) || peak_nits <= 203.0f || peak_nits > 10000.0f) {
        err = "--display-peak must be finite, > 203, and <= 10000";
        return false;
    }
    return true;
}

}  // namespace state_aware
