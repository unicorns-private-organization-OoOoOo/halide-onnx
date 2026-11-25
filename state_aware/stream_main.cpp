#include <fcntl.h>
#include <io.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "HalideBuffer.h"
#include "HalideRuntimeCuda.h"
#include "budget_controls.h"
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
#include "sa_scene_white_frame.h"
#include "shot_white.h"

using Image = Halide::Runtime::Buffer<float, 3>;
using Planes = Halide::Runtime::Buffer<uint16_t, 3>;
using Vec = Halide::Runtime::Buffer<float, 1>;

using state_aware::kCutThreshold;
using state_aware::ShotWhite;

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: state_aware_stream WIDTH HEIGHT [ORDER] [GAIN] [DEBAND_FLOOR] [E_MULT] [LOOK] [AMP_MAX] [V4_FIXES] [WHITE] [WHITE_LOG] [DUMP DUMP_EVERY] [--budget-factor VALUE] [--display-peak VALUE]\n"
                             "ORDER: stages D, E, J, F, V separated by '>'; default D>J>V (v4 formation); D>J>F selects v3\n"
                             "E_MULT: excess-gain multiplier in [0,1.5], scales (gain-1); 1 = unchanged\n"
                             "LOOK/AMP_MAX: formation look and amplitude ceiling; defaults 1.25/1500\n"
                             "V4_FIXES: comma list of ptw,taper,sky (default all) or none\n"
                             "WHITE: shot (ShotWhite EMA, reset on sa_cutdetect cuts; default) or frame (current-frame white)\n"
                             "WHITE_LOG: optional text file, one line per frame: frame cut raw[lms c Y] used[lms c Y]\n"
                             "DUMP DUMP_EVERY: optional float32 file; every DUMP_EVERY-th frame appends planar x0 then the V input\n"
                             "--budget-factor: finite >= 1 with float32 factor*203 finite; default 1.6; may follow any existing positional prefix\n"
                             "--display-peak: finite > 203 and <= 10000; default 1000\n"
                             "--ptw-strength: finite in [0,1]; omitted preserves legacy LOOK law\n"
                             "--skin-look: skin chroma attenuation in [0,1]; default 0 (off); scales the formation skin gate\n"
                             "--face-mask: raw file (int32 w, int32 h, then w*h float32) restricting skin-look to face regions; default all-ones\n"
                             "AMP_MAX: finite >= 203 with float32 5*(amp_max-203) finite\n");
        return 2;
    }
    const int tail = 3;
    auto isFlag = [](const char *s) { return s && s[0] == '-' && s[1] == '-'; };
    int posEnd = tail;
    while (posEnd < argc && !isFlag(argv[posEnd])) ++posEnd;
    if (posEnd - tail > 11) {
        std::fprintf(stderr, "too many positional arguments\n");
        return 2;
    }
    auto posAt = [&](int k) -> const char * { return (tail + k < posEnd) ? argv[tail + k] : nullptr; };
    const int W = std::stoi(argv[1]), H = std::stoi(argv[2]);
    const char *orderArg = posAt(0);
    const std::string order = orderArg ? orderArg : "D>J>V";
    const float gain = posAt(1) ? std::stof(posAt(1)) : 1.6f;
    const float floor = posAt(2) ? std::stof(posAt(2)) : 4.0f;
    const float emult = posAt(3) ? std::stof(posAt(3)) : 1.0f;
    if (!std::isfinite(emult) || emult < 0.0f || emult > 1.5f) {
        std::fprintf(stderr, "E_MULT must be finite and in [0,1.5]\n");
        return 2;
    }
    const float egain = 1.0f + (gain - 1.0f) * emult;
    const float look = posAt(4) ? std::stof(posAt(4)) : 1.25f;
    float amp_max = 1500.0f;
    if (posAt(5) && !state_aware::ParseBudgetScalar(posAt(5), amp_max)) {
        std::fprintf(stderr, "AMP_MAX must be a finite number\n");
        return 2;
    }
    float budget_factor = 1.6f;
    float display_peak = 1000.0f;
    float skin_look = 0.0f;
    std::optional<float> ptw_strength_override;
    std::string faceMaskPath;
    const char *fixesArg = posAt(6), *policyArg = posAt(7);
    const char *whiteLogArg = posAt(8), *dumpArg = posAt(9), *dumpEveryArg = posAt(10);
    for (int i = posEnd; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--budget-factor" || k == "--display-peak" || k == "--skin-look") {
            if (++i >= argc) {
                std::fprintf(stderr, "missing value for %s\n", k.c_str());
                return 2;
            }
            float parsed = 0.0f;
            if (!state_aware::ParseBudgetScalar(argv[i], parsed)) {
                std::fprintf(stderr, "%s must be a finite number\n", k.c_str());
                return 2;
            }
            if (k == "--budget-factor") budget_factor = parsed;
            else if (k == "--display-peak") display_peak = parsed;
            else skin_look = parsed;
        } else if (k == "--ptw-strength") {
            if (++i >= argc || !state_aware::ParsePtwStrength(argv[i], ptw_strength_override)) {
                std::fprintf(stderr, "--ptw-strength must be finite and in [0,1]\n");
                return 2;
            }
        } else if (k == "--face-mask") {
            if (++i >= argc) {
                std::fprintf(stderr, "missing value for %s\n", k.c_str());
                return 2;
            }
            faceMaskPath = argv[i];
        } else {
            std::fprintf(stderr, "unknown option %s\n", k.c_str());
            return 2;
        }
    }
    std::string reject;
    if (!state_aware::ValidateBudgetFactor(budget_factor, reject) ||
        !state_aware::ValidateAmpMax(amp_max, reject) ||
        !state_aware::ValidateDisplayPeak(display_peak, reject)) {
        std::fprintf(stderr, "%s\n", reject.c_str());
        return 2;
    }
    const std::string fixes = fixesArg ? fixesArg : "ptw,taper,sky";
    const std::string policy = policyArg ? policyArg : "shot";
    if (policy != "shot" && policy != "frame") {
        std::fprintf(stderr, "WHITE must be shot or frame\n");
        return 2;
    }
    const bool ptw = fixes.find("ptw") != std::string::npos;
    const bool taper = fixes.find("taper") != std::string::npos;
    const bool sky = fixes.find("sky") != std::string::npos;
    const bool shotWhite = policy == "shot";
    const float ptw_strength = state_aware::PtwStrength(look, ptw_strength_override);
    FILE *whiteLog = whiteLogArg ? std::fopen(whiteLogArg, "w") : nullptr;
    if (whiteLogArg && !whiteLog) {
        std::fprintf(stderr, "cannot open %s\n", whiteLogArg);
        return 2;
    }
    FILE *dump = dumpArg ? std::fopen(dumpArg, "wb") : nullptr;
    const long dumpEvery = dumpEveryArg ? std::stol(dumpEveryArg) : 1;
    if ((dumpArg && !dump) || dumpEvery <= 0) {
        std::fprintf(stderr, "cannot open dump %s\n", dumpArg ? dumpArg : "");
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
    Image x0(W, H, 3), ping(W, H, 3), pong(W, H, 3), result(W, H, 3), premap(W, H, 5);
    const int gridW = (W + 15) / 16, gridH = (H + 15) / 16;
    Halide::Runtime::Buffer<float, 2> prevGridA(gridW, gridH), prevGridB(gridW, gridH);
    Halide::Runtime::Buffer<float, 1> budget(1);
    Halide::Runtime::Buffer<float, 2> faceMask(1, 1);
    faceMask(0, 0) = 1.0f;
    if (!faceMaskPath.empty()) {
        FILE *fmf = std::fopen(faceMaskPath.c_str(), "rb");
        if (!fmf) {
            std::fprintf(stderr, "cannot open face mask %s\n", faceMaskPath.c_str());
            return 2;
        }
        int32_t dims[2];
        if (std::fread(dims, sizeof(int32_t), 2, fmf) != 2 || dims[0] <= 0 || dims[1] <= 0) {
            std::fprintf(stderr, "bad face mask header\n");
            return 2;
        }
        faceMask = Halide::Runtime::Buffer<float, 2>(dims[0], dims[1]);
        const size_t n = size_t(dims[0]) * dims[1];
        if (std::fread(faceMask.data(), sizeof(float), n, fmf) != n) {
            std::fprintf(stderr, "bad face mask data\n");
            return 2;
        }
        std::fclose(fmf);
    }
    faceMask.set_host_dirty();
    faceMask.device_malloc(cuda);
    Vec white(16), cut(66), previousHist(64), histNext(64), heldState(7), heldNext(7);
    Vec formation_diagnostics(6);
    for (auto *b : {&x0, &ping, &pong, &result}) b->device_malloc(cuda);
    budget.device_malloc(cuda);
    out.device_malloc(cuda);
    if (v4) {
        premap.device_malloc(cuda);
        prevGridA.device_malloc(cuda);
        prevGridB.device_malloc(cuda);
        for (auto* grid : {&prevGridA, &prevGridB}) {
            grid->fill(0.0f);
            grid->set_host_dirty();
            grid->copy_to_device(cuda);
        }
        white.device_malloc(cuda);
        cut.device_malloc(cuda);
        cut.fill(0.0f);
        cut.set_host_dirty();
        histNext.device_malloc(cuda);
        previousHist.fill(0.0f);
        heldState.fill(0.0f);
        heldState.set_host_dirty();
        heldState.copy_to_device(cuda);
        heldNext.device_malloc(cuda);
    }
    ShotWhite shot;
    const size_t bytes = size_t(W) * H * 3 * sizeof(uint16_t);
    long frames = 0;
    while (std::fread(in.data(), 1, bytes, stdin) == bytes) {
        in.set_host_dirty();
        int status = sa_linearize(in, x0);
        status = status ? status : sa_budget(x0, budget_factor, budget);
        Image *current = &x0;
        bool formed = false;
        bool cutHere = frames == 0;
        if (v4 && shotWhite && !status) {
            Halide::Runtime::Buffer<float, 1> &histIn = (frames & 1) ? histNext : previousHist;
            Halide::Runtime::Buffer<float, 1> &histOut = (frames & 1) ? previousHist : histNext;
            Halide::Runtime::Buffer<float, 2> &gridIn = (frames & 1) ? prevGridB : prevGridA;
            Halide::Runtime::Buffer<float, 2> &gridOut = (frames & 1) ? prevGridA : prevGridB;
            status = sa_cutdetect(x0, gridIn, histIn, cut, histOut, gridOut);
            if (!status) {
                cut.copy_to_host();
                cutHere = cutHere || std::max(cut(0), cut(1)) > kCutThreshold;
            }
        }
        for (const auto &s : stages) {
            Image *next = current == &ping ? &pong : &ping;
            if (s == "D") status = status ? status : sa_deband(*current, 1.0f, floor, *next);
            else if (s == "E") status = status ? status : sa_detail_pre(*current, gain, Halide::Runtime::Buffer<float, 2>(1, 1), display_peak, *next);
            else if (s == "J") status = status ? status : sa_detail_jd4(*current, x0, egain, 3.5f, budget_factor, amp_max, display_peak, *next);
            else if (s == "F") {
                status = status ? status : sa_formation(*current, budget, look, amp_max, display_peak, *next);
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
                    if (shotWhite) {
                        Halide::Runtime::Buffer<float, 1> &heldIn = (frames & 1) ? heldNext : heldState;
                        Halide::Runtime::Buffer<float, 1> &heldOut = (frames & 1) ? heldState : heldNext;
                        status = status ? status : sa_scene_white_frame(*current, cut, heldIn, false, white, heldOut);
                    } else {
                        status = status ? status : sa_scene_white_frame(*current, cut, heldState, false, white, heldNext);
                        std::swap(heldState, heldNext);
                    }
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
                    status = status ? status : sa_ptw_premap(*current, budget, white, ptw_strength, amp_max, display_peak, premap);
                    status = status ? status : sa_formation_v4(premap, budget, look, amp_max, display_peak, taper, sky, skin_look, faceMask, *next, formation_diagnostics);
                } else {
                    status = status ? status : sa_formation_v4_noptw(*current, budget, look, amp_max, display_peak, taper, sky, skin_look, faceMask, *next, formation_diagnostics);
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
        status = status ? status : sa_project(*current, budget, display_peak, result);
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
