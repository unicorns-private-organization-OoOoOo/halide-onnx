#ifndef FPL_INTERNAL_MONOCEROS_FORMATION_SMOOTH_CHROMA_H
#define FPL_INTERNAL_MONOCEROS_FORMATION_SMOOTH_CHROMA_H

#include <Halide.h>

using namespace Halide;

namespace fpl::internal::monoceros::formation {
    inline Expr eighthPower(const Expr &value) {
        const Expr square = value * value;
        const Expr fourth = square * square;
        return fourth * fourth;
    }

    inline Expr luminanceBt2020(const Expr &red, const Expr &green, const Expr &blue) {
        return 0.2627002120112671f * red + 0.6779980715188708f * green + 0.0593017164698620f * blue;
    }

    // Frame-mean constraint: A*m5 <= beta*W*m1, where m1=mean(Y) and
    // m5=mean(Y^5), including black pixels in both means. The configured
    // endpoint supplies only the upper bound A_req=N-W. Beta is a creative
    // average-brightness allowance, not an estimate of missing scene light.
    inline Expr frameMeanAmplitude(const Expr &meanY, const Expr &meanY5, const Expr &referenceWhiteNits,
                                   const Expr &requestedAmplitude, const Expr &averageLuminanceBudget) {
        const Expr availableMeanNits =
                (min(averageLuminanceBudget, requestedAmplitude / referenceWhiteNits) * referenceWhiteNits) * meanY;
        const Expr binds = meanY5 > 0.0f && availableMeanNits < requestedAmplitude * meanY5;
        return select(meanY <= 0.0f || averageLuminanceBudget <= 0.0f, 0.0f, binds,
                      availableMeanNits / select(binds, meanY5, 1.0f), requestedAmplitude);
    }

    // Finite nominal display-linear BT.2020/D65 input [0,1]. Output is
    // relative to referenceWhiteNits for the existing PQ stage. FP32 only.
    inline Tuple smoothChromaV1WithAmplitude(const Expr &red, const Expr &green, const Expr &blue,
                                             const Expr &referenceWhiteNits, const Expr &amplitudeNits,
                                             const Expr &peakNits, const Expr &request) {
        constexpr float wr = 0.2627002120112671f;
        constexpr float wg = 0.6779980715188708f;
        constexpr float wb = 0.0593017164698620f;
        const Expr magnitude = max(red, max(green, blue));
        const Expr safeMagnitude = select(magnitude > 0.0f, magnitude, 1.0f);
        const Expr nr = red / safeMagnitude;
        const Expr ng = green / safeMagnitude;
        const Expr nb = blue / safeMagnitude;
        const Expr normalizedY = wr * nr + wg * ng + wb * nb;
        const Expr safeY = select(normalizedY > 0.0f, normalizedY, 1.0f);
        const Expr neutral = red == green && green == blue;
        const Expr zr = select(neutral, 0.0f, nr / safeY - 1.0f);
        const Expr zg = select(neutral, 0.0f, ng / safeY - 1.0f);
        const Expr zb = select(neutral, 0.0f, nb / safeY - 1.0f);
        const Expr luminance = luminanceBt2020(red, green, blue);
        const Expr squaredY = luminance * luminance;
        const Expr target = min(peakNits, luminance * (referenceWhiteNits + amplitudeNits * squaredY * squaredY));
        const Expr u = target / peakNits;
        const Expr j = (peakNits - target) / peakNits;
        const Expr ar = request * (j * max(-zr, 0.0f) + u * max(zr, 0.0f));
        const Expr ag = request * (j * max(-zg, 0.0f) + u * max(zg, 0.0f));
        const Expr ab = request * (j * max(-zb, 0.0f) + u * max(zb, 0.0f));
        const Expr magnitudeNorm = max(j, max(ar, max(ag, ab)));
        const Expr safeNorm = select(magnitudeNorm > 0.0f, magnitudeNorm, 1.0f);
        const Expr js = j / safeNorm;
        const Expr sum =
                eighthPower(js) + eighthPower(ar / safeNorm) + eighthPower(ag / safeNorm) + eighthPower(ab / safeNorm);
        const Expr denominator = sqrt(sqrt(sqrt(select(sum > 0.0f, sum, 1.0f))));
        const Expr chroma = request * js / denominator;
        const Expr outR = clamp(target * (1.0f + chroma * zr), 0.0f, peakNits) / referenceWhiteNits;
        const Expr outG = clamp(target * (1.0f + chroma * zg), 0.0f, peakNits) / referenceWhiteNits;
        const Expr outB = clamp(target * (1.0f + chroma * zb), 0.0f, peakNits) / referenceWhiteNits;
        return {select(magnitude > 0.0f, outR, 0.0f), select(magnitude > 0.0f, outG, 0.0f),
                select(magnitude > 0.0f, outB, 0.0f)};
    }

    inline Tuple smoothChromaV1(const Expr &red, const Expr &green, const Expr &blue, const Expr &referenceWhiteNits,
                                const Expr &neutralWhiteNits, const Expr &peakNits, const Expr &request) {
        return smoothChromaV1WithAmplitude(red, green, blue, referenceWhiteNits, neutralWhiteNits - referenceWhiteNits,
                                           peakNits, request);
    }
} // namespace fpl::internal::monoceros::formation

#endif
