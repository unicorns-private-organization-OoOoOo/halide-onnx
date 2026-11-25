#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "HalideBuffer.h"
#include "HalideRuntimeCuda.h"
#include "budget_controls.h"
#include "sa_budget.h"
#include "sa_formation.h"
#include "sa_formation_v4.h"
#include "sa_formation_v4_noptw.h"
#include "sa_ptw_premap.h"
#include "sa_scene_white.h"
#include "sa_scene_white_frame.h"

namespace {

using Image = Halide::Runtime::Buffer<float, 3>;
using Vec = Halide::Runtime::Buffer<float, 1>;

bool Load(const std::string &path, Image &image) {
    const int W = image.width(), H = image.height(), C = image.channels();
    std::vector<float> host(size_t(W) * H * C);
    std::ifstream in(path, std::ios::binary);
    in.read(reinterpret_cast<char *>(host.data()), static_cast<std::streamsize>(host.size() * sizeof(float)));
    if (!in) return false;
    for (int c = 0; c < C; ++c)
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) image(x, y, c) = host[(size_t(c) * H + y) * W + x];
    image.set_host_dirty();
    return true;
}

bool Save(const std::string &path, Image &image) {
    image.copy_to_host();
    const int W = image.width(), H = image.height(), C = image.channels();
    std::vector<float> host(size_t(W) * H * C);
    for (int c = 0; c < C; ++c)
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) host[(size_t(c) * H + y) * W + x] = image(x, y, c);
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(host.data()), static_cast<std::streamsize>(host.size() * sizeof(float)));
    return static_cast<bool>(out);
}

bool SaveVec(const std::string &path, Vec &v) {
    v.copy_to_host();
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(v.data()), static_cast<std::streamsize>(v.width() * sizeof(float)));
    return static_cast<bool>(out);
}

template <typename F>
double Timed(F &&fn, Halide::Runtime::Buffer<> probe) {
    const auto t0 = std::chrono::steady_clock::now();
    const int err = fn();
    probe.device_sync();
    const auto t1 = std::chrono::steady_clock::now();
    if (err) {
        std::fprintf(stderr, "halide error %d\n", err);
        std::exit(1);
    }
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 7) {
        std::fprintf(stderr, "usage: v4_probe W H INPUT.f32 OUTDIR LOOK FIXES [ITERATIONS] [--budget-factor VALUE] [--amp-max VALUE] [--display-peak VALUE]\n"
                             "INPUT/outputs: planar float32 CHW; FIXES: comma list of ptw,taper,sky or none\n"
                             "--budget-factor: finite >= 1 with float32 factor*203 finite; default 1.6\n"
                             "--amp-max: finite >= 203 with float32 5*(amp_max-203) finite; default 1500\n"
                             "--ptw-strength: finite in [0,1]; omitted preserves legacy LOOK law\n"
                             "--display-peak: finite > 203 and <= 10000; default 1000\n");
        return 2;
    }
    auto isFlag = [](const char *s) { return s && s[0] == '-' && s[1] == '-'; };
    int tailEnd = 7;
    while (tailEnd < argc && !isFlag(argv[tailEnd])) ++tailEnd;
    if (tailEnd - 7 > 1) {
        std::fprintf(stderr, "at most one positional ITERATIONS before flags\n");
        return 2;
    }
    const int W = std::stoi(argv[1]), H = std::stoi(argv[2]);
    const std::string outdir = argv[4];
    const float look = std::stof(argv[5]);
    const std::string fixes = argv[6];
    const int iterations = tailEnd > 7 ? std::stoi(argv[7]) : 1;
    float budget_factor = 1.6f, amp_max = 1500.0f, display_peak = 1000.0f;
    std::optional<float> ptw_strength;
    for (int i = tailEnd; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--ptw-strength") {
            if (++i >= argc || !state_aware::ParsePtwStrength(argv[i], ptw_strength)) {
                std::fprintf(stderr, "--ptw-strength must be finite and in [0,1]\n");
                return 2;
            }
            continue;
        }
        if (k == "--budget-factor" || k == "--amp-max" || k == "--display-peak") {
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
            else if (k == "--amp-max") amp_max = parsed;
            else display_peak = parsed;
        } else {
            std::fprintf(stderr, "unknown option %s\n", k.c_str());
            return 2;
        }
    }
    {
        std::string reject;
        if (!state_aware::ValidateBudgetFactor(budget_factor, reject) ||
            !state_aware::ValidateAmpMax(amp_max, reject) ||
            !state_aware::ValidateDisplayPeak(display_peak, reject)) {
            std::fprintf(stderr, "%s\n", reject.c_str());
            return 2;
        }
    }
    const bool ptw = fixes.find("ptw") != std::string::npos;
    const bool taper = fixes.find("taper") != std::string::npos;
    const bool sky = fixes.find("sky") != std::string::npos;
    const float strength = state_aware::PtwStrength(look, ptw_strength);
    halide_device_interface_t *cuda = const_cast<halide_device_interface_t *>(halide_cuda_device_interface());
    Image x0(W, H, 3), premap(W, H, 5), v3(W, H, 3), v4(W, H, 3);
    Halide::Runtime::Buffer<float, 2> faceMask(1, 1);
    faceMask(0, 0) = 1.0f;
    Vec budget(1), white(16), cut(66), heldState(7), heldNext(7);
    Vec formation_diagnostics(6);
    if (!Load(argv[3], x0)) {
        std::fprintf(stderr, "cannot read input\n");
        return 1;
    }
    x0.copy_to_device(cuda);
    premap.device_malloc(cuda);
    v3.device_malloc(cuda);
    v4.device_malloc(cuda);
    budget.device_malloc(cuda);
    white.device_malloc(cuda);
    cut.device_malloc(cuda);
    cut.fill(0.0f);
    cut.set_host_dirty();
    heldState.device_malloc(cuda);
    heldNext.device_malloc(cuda);
    heldState.fill(0.0f);
    heldState.set_host_dirty();
    heldState.copy_to_device(cuda);
    double tBudget = 0, tWhite = 0, tPremap = 0, tV4 = 0, tV3 = 0;
    int counted = 0;
    for (int it = 0; it < iterations; ++it) {
        const double b = Timed([&] { return sa_budget(x0, budget_factor, budget); }, budget);
        Halide::Runtime::Buffer<float, 1> &heldIn = (it & 1) ? heldNext : heldState;
        Halide::Runtime::Buffer<float, 1> &heldOut = (it & 1) ? heldState : heldNext;
        const double w = Timed([&] { return sa_scene_white_frame(x0, cut, heldIn, false, white, heldOut); }, white);
        double p = 0, f4 = 0;
        if (ptw) {
            p = Timed([&] { return sa_ptw_premap(x0, budget, white, strength, amp_max, display_peak, premap); }, premap);
            f4 = Timed([&] { return sa_formation_v4(premap, budget, look, amp_max, display_peak, taper, sky, 0.0f, faceMask, v4, formation_diagnostics); }, v4);
        } else {
            f4 = Timed([&] { return sa_formation_v4_noptw(x0, budget, look, amp_max, display_peak, taper, sky, 0.0f, faceMask, v4, formation_diagnostics); }, v4);
        }
        const double f3 = Timed([&] { return sa_formation(x0, budget, look, amp_max, display_peak, v3); }, v3);
        if (iterations == 1 || it > 0) {
            tBudget += b;
            tWhite += w;
            tPremap += p;
            tV4 += f4;
            tV3 += f3;
            ++counted;
        }
    }
    const bool saved = Save(outdir + "/v3.f32", v3) && Save(outdir + "/v4.f32", v4) &&
                       (!ptw || Save(outdir + "/premap.f32", premap)) && SaveVec(outdir + "/white.f32", white) &&
                       SaveVec(outdir + "/budget.f32", budget);
    if (!saved) {
        std::fprintf(stderr, "cannot write outputs\n");
        return 1;
    }
    std::printf("budget_ms=%.4f scene_white_ms=%.4f premap_ms=%.4f formation_v4_ms=%.4f formation_v3_ms=%.4f iters=%d\n",
                tBudget / counted, tWhite / counted, tPremap / counted, tV4 / counted, tV3 / counted, counted);
    return 0;
}
