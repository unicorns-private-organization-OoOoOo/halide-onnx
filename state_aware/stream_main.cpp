#include <fcntl.h>
#include <io.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "HalideBuffer.h"
#include "HalideRuntimeCuda.h"
#include "sa_budget.h"
#include "sa_cutdetect.h"
#include "sa_deband.h"
#include "sa_detail_jd4.h"
#include "sa_detail_pre.h"
#include "sa_encode_pq.h"
#include "sa_formation.h"
#include "sa_formation_v4.h"
#include "sa_formation_v4_noptw.h"
#include "sa_linearize.h"
#include "sa_project.h"
#include "sa_ptw_premap.h"
#include "sa_scene_white.h"

using Image = Halide::Runtime::Buffer<float, 3>;
using Planes = Halide::Runtime::Buffer<uint16_t, 3>;
using Vec = Halide::Runtime::Buffer<float, 1>;

namespace {

constexpr double kEmaAlpha = 0.15;
constexpr double kWhiteLogSlew = 0.005;
constexpr double kCutThreshold = 0.45;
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

struct ShotWhite {
    bool valid = false;
    double logLms[3] = {0, 0, 0};
    double confidence = 0;
    double logY = 0;

    void update(const double lms[3], double c, double yWhite, bool cut);
    void write(Vec &white) const;
};

void ShotWhite::update(const double lms[3], double c, double yWhite, bool cut) {
    const bool fallback = !(yWhite > 0.0);
    const bool hold = fallback && valid && !cut;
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

void ShotWhite::write(Vec &white) const {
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

}  // namespace

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: state_aware_stream WIDTH HEIGHT ORDER [GAIN] [DEBAND_FLOOR] [E_MULT] [LOOK] [AMP_MAX] [V4_FIXES] [WHITE] [WHITE_LOG] [DUMP DUMP_EVERY]\n"
                             "ORDER: stages D, E, J, F, V separated by '>', e.g. F or D>J>F; V is the v4 formation\n"
                             "E_MULT: excess-gain multiplier in [0,1.5], scales (gain-1); 1 = unchanged\n"
                             "LOOK/AMP_MAX: formation look and amplitude ceiling; defaults 1.25/700\n"
                             "V4_FIXES: comma list of ptw,taper,sky (default all) or none\n"
                             "WHITE: shot (ShotWhite EMA, reset on sa_cutdetect cuts; default) or frame (current-frame white)\n"
                             "WHITE_LOG: optional text file, one line per frame: frame cut raw[lms c Y] used[lms c Y]\n"
                             "DUMP DUMP_EVERY: optional float32 file; every DUMP_EVERY-th frame appends planar x0 then the V input\n");
        return 2;
    }
    const int W = std::stoi(argv[1]), H = std::stoi(argv[2]);
    const std::string order = argv[3];
    const float gain = argc > 4 ? std::stof(argv[4]) : 1.6f;
    const float floor = argc > 5 ? std::stof(argv[5]) : 4.0f;
    const float emult = argc > 6 ? std::stof(argv[6]) : 1.0f;
    if (!std::isfinite(emult) || emult < 0.0f || emult > 1.5f) {
        std::fprintf(stderr, "E_MULT must be finite and in [0,1.5]\n");
        return 2;
    }
    const float egain = 1.0f + (gain - 1.0f) * emult;
    const float look = argc > 7 ? std::stof(argv[7]) : 1.25f;
    const float amp_max = argc > 8 ? std::stof(argv[8]) : 700.0f;
    const std::string fixes = argc > 9 ? argv[9] : "ptw,taper,sky";
    const std::string policy = argc > 10 ? argv[10] : "shot";
    if (policy != "shot" && policy != "frame") {
        std::fprintf(stderr, "WHITE must be shot or frame\n");
        return 2;
    }
    const bool ptw = fixes.find("ptw") != std::string::npos;
    const bool taper = fixes.find("taper") != std::string::npos;
    const bool sky = fixes.find("sky") != std::string::npos;
    const bool shotWhite = policy == "shot";
    FILE *whiteLog = argc > 11 ? std::fopen(argv[11], "w") : nullptr;
    if (argc > 11 && !whiteLog) {
        std::fprintf(stderr, "cannot open %s\n", argv[11]);
        return 2;
    }
    FILE *dump = argc > 12 ? std::fopen(argv[12], "wb") : nullptr;
    const long dumpEvery = argc > 13 ? std::stol(argv[13]) : 1;
    if ((argc > 12 && !dump) || dumpEvery <= 0) {
        std::fprintf(stderr, "cannot open dump %s\n", argc > 12 ? argv[12] : "");
        return 2;
    }
    std::vector<std::string> stages;
    for (size_t start = 0; start <= order.size();) {
        size_t end = order.find('>', start);
        if (end == std::string::npos) end = order.size();
        stages.push_back(order.substr(start, end - start));
        start = end + 1;
    }
    const bool v4 = std::find(stages.begin(), stages.end(), "V") != stages.end();
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
    halide_device_interface_t *cuda = const_cast<halide_device_interface_t *>(halide_cuda_device_interface());
    Planes in(W, H, 3), out(W, H, 3);
    Image x0(W, H, 3), ping(W, H, 3), pong(W, H, 3), result(W, H, 3), premap(W, H, 5), previous(W, H, 3);
    Halide::Runtime::Buffer<float, 1> budget(1);
    Vec white(16), cut(66), previousHist(64);
    for (auto *b : {&x0, &ping, &pong, &result}) b->device_malloc(cuda);
    budget.device_malloc(cuda);
    out.device_malloc(cuda);
    if (v4) {
        premap.device_malloc(cuda);
        previous.device_malloc(cuda);
        white.device_malloc(cuda);
        cut.device_malloc(cuda);
        previousHist.fill(0.0f);
    }
    ShotWhite shot;
    const size_t bytes = size_t(W) * H * 3 * sizeof(uint16_t);
    long frames = 0;
    while (std::fread(in.data(), 1, bytes, stdin) == bytes) {
        in.set_host_dirty();
        int status = sa_linearize(in, x0);
        status = status ? status : sa_budget(x0, budget);
        Image *current = &x0;
        bool formed = false;
        bool cutHere = frames == 0;
        if (v4 && shotWhite && !status) {
            status = sa_cutdetect(x0, frames == 0 ? x0 : previous, previousHist, cut);
            if (!status) {
                cut.copy_to_host();
                cutHere = cutHere || std::max(cut(0), cut(1)) > kCutThreshold;
                for (int k = 0; k < 64; ++k) previousHist(k) = cut(k + 2);
                previousHist.set_host_dirty();
                status = halide_buffer_copy(nullptr, x0.raw_buffer(), cuda, previous.raw_buffer());
            }
        }
        for (const auto &s : stages) {
            Image *next = current == &ping ? &pong : &ping;
            if (s == "D") status = status ? status : sa_deband(*current, 1.0f, floor, *next);
            else if (s == "E") status = status ? status : sa_detail_pre(*current, gain, Halide::Runtime::Buffer<float, 2>(1, 1), *next);
            else if (s == "J") status = status ? status : sa_detail_jd4(*current, x0, egain, 3.5f, *next);
            else if (s == "F") {
                status = status ? status : sa_formation(*current, budget, look, amp_max, *next);
                formed = true;
            } else if (s == "V") {
                if (dump && frames % dumpEvery == 0 && !status) {
                    x0.copy_to_host();
                    current->copy_to_host();
                    const size_t count = size_t(W) * H * 3;
                    if (std::fwrite(x0.data(), sizeof(float), count, dump) != count ||
                        std::fwrite(current->data(), sizeof(float), count, dump) != count)
                        return 1;
                }
                if (ptw) {
                    status = status ? status : sa_scene_white(*current, white);
                    if (!status && (shotWhite || whiteLog)) {
                        white.copy_to_host();
                        const double raw[3] = {white(0), white(1), white(2)};
                        const double rawC = white(3), rawY = white(4);
                        if (shotWhite) {
                            shot.update(raw, rawC, rawY, cutHere);
                            shot.write(white);
                            white.set_host_dirty();
                        }
                        if (whiteLog)
                            std::fprintf(whiteLog, "%ld %d %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g\n", frames,
                                         cutHere ? 1 : 0, raw[0], raw[1], raw[2], rawC, rawY, white(0), white(1),
                                         white(2), white(3), white(4));
                    }
                    status = status ? status : sa_ptw_premap(*current, budget, white, look, amp_max, premap);
                    status = status ? status : sa_formation_v4(premap, budget, look, amp_max, taper, sky, *next);
                } else {
                    status = status ? status : sa_formation_v4_noptw(*current, budget, look, amp_max, taper, sky, *next);
                }
                formed = true;
            } else {
                std::fprintf(stderr, "unknown stage %s\n", s.c_str());
                return 2;
            }
            current = next;
        }
        if (!formed) {
            std::fprintf(stderr, "order must contain F or V\n");
            return 2;
        }
        status = status ? status : sa_project(*current, budget, result);
        status = status ? status : sa_encode_pq(result, out);
        if (status) {
            std::fprintf(stderr, "halide error %d at frame %ld\n", status, frames);
            return 1;
        }
        out.copy_to_host();
        if (std::fwrite(out.data(), 1, bytes, stdout) != bytes) return 1;
        if (++frames % 240 == 0) std::fprintf(stderr, "%ld frames\n", frames);
    }
    std::fflush(stdout);
    if (whiteLog) std::fclose(whiteLog);
    if (dump) std::fclose(dump);
    std::fprintf(stderr, "done: %ld frames\n", frames);
    return 0;
}
