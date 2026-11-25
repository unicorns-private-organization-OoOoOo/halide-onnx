#pragma once

#include "HalideBuffer.h"

namespace state_aware {

constexpr double kCutThreshold = 0.45;

struct ShotWhite {
    bool valid = false;
    double logLms[3] = {0, 0, 0};
    double confidence = 0;
    double logY = 0;

    void update(const double lms[3], double c, double yWhite, bool cut, bool flash = false);
    void write(Halide::Runtime::Buffer<float, 1> &white) const;
};

}
