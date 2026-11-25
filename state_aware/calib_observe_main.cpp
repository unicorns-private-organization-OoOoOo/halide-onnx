#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "HalideBuffer.h"
#include "HalideRuntimeCuda.h"
#include "budget_controls.h"
#include "sa_budget.h"
#include "sa_chroma_observe.h"
#include "sa_cutdetect.h"
#include "sa_deband.h"
#include "sa_detail_jd4.h"
#include "sa_formation.h"
#include "sa_formation_v4.h"
#include "sa_gamma_reference.h"
#include "sa_linearize.h"
#include "sa_observe.h"
#include "sa_project.h"
#include "sa_ptw_premap.h"
#include "sa_scene_white.h"
#include "sa_scene_white_frame.h"
#include "shot_white.h"

using Image = Halide::Runtime::Buffer<float, 3>;
using Planes = Halide::Runtime::Buffer<uint16_t, 3>;
using Summary = Halide::Runtime::Buffer<float, 1>;

using state_aware::kCutThreshold;
using state_aware::ShotWhite;

namespace {

void writeNumber(FILE *out, const char *key, float value) {
    if (std::isfinite(value)) std::fprintf(out, ",\"%s\":%.9g", key, value);
    else std::fprintf(out, ",\"%s\":null", key);
}

bool readPlanes(FILE *in, Planes &planes, int W, int H, bool &eof, bool &partial) {
    const size_t plane = size_t(W) * H;
    const size_t bytes = plane * sizeof(uint16_t);
    for (int c = 0; c < 3; ++c) {
        const size_t got = std::fread(planes.data() + c * plane, 1, bytes, in);
        if (got == bytes) continue;
        eof = c == 0 && got == 0 && std::feof(in);
        partial = !eof;
        return false;
    }
    return true;
}

bool parseLooks(const std::string &csv, std::vector<float> &looks) {
    looks.clear();
    for (size_t start = 0; start <= csv.size();) {
        size_t end = csv.find(',', start);
        if (end == std::string::npos) end = csv.size();
        const std::string item = csv.substr(start, end - start);
        char *stop = nullptr;
        const float look = std::strtof(item.c_str(), &stop);
        if (item.empty() || *stop != '\0' || !std::isfinite(look) || look <= 0.0f) return false;
        looks.push_back(look);
        start = end + 1;
    }
    return !looks.empty();
}

bool writeImage(FILE *dump, Image &image) {
    if (image.copy_to_host() != 0) return false;
    const size_t count = size_t(image.width()) * image.height() * 3;
    return std::fwrite(image.data(), sizeof(float), count, dump) == count;
}

}

int main(int argc, char **argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: calib_observe WIDTH HEIGHT INPUT.gbr16 OUTPUT.jsonl [ORDER] [--looks CSV] [--sample-every N] [--dump PATH] [--white shot|frame] [--budget-factor VALUE] [--amp-max VALUE] [--display-peak VALUE]\n"
                             "input: raw gbrp16le frames, planes G,B,R each WIDTH*HEIGHT uint16\n"
                             "ORDER: D>J>V (v4, all fixes; default) or D>J>F (v3)\n"
                             "--looks: comma list of positive looks; default 1.1,1.25,1.5\n"
                             "--sample-every: observe every N-th frame starting at 0; default 1\n"
                             "--dump: float32 file; per sampled frame planar x0 [3,H,W] then formed [3,H,W] per look\n"
                             "--white: frame (current-frame white; default) or shot (ShotWhite EMA reset on cuts, D>J>V only)\n"
                             "--budget-factor: finite >= 1 with float32 factor*203 finite; default 1.6\n"
                             "--amp-max: finite >= 203 with float32 5*(amp_max-203) finite; default 1500\n"
                             "--ptw-strength: finite in [0,1]; omitted preserves legacy LOOK law\n"
                             "--display-peak: finite > 203 and <= 10000; default 1000\n");
        return 2;
    }
    int arg = 5;
    std::string order = "D>J>V";
    if (argc > 5 && std::string(argv[5]).rfind("--", 0) != 0) {
        order = argv[5];
        arg = 6;
    }
    if (order != "D>J>V" && order != "D>J>F") {
        std::fprintf(stderr, "ORDER must be D>J>V or D>J>F\n");
        return 2;
    }
    std::vector<float> looks = {1.1f, 1.25f, 1.5f};
    long sampleEvery = 1;
    const char *dumpPath = nullptr;
    std::string policy = "frame";
    float budget_factor = 1.6f, amp_max = 1500.0f, display_peak = 1000.0f;
    std::optional<float> ptw_strength;
    for (; arg < argc; arg += 2) {
        const std::string flag = argv[arg];
        if (arg + 1 >= argc) {
            std::fprintf(stderr, "missing value for %s\n", flag.c_str());
            return 2;
        }
        const std::string value = argv[arg + 1];
        if (flag == "--looks") {
            if (!parseLooks(value, looks)) {
                std::fprintf(stderr, "--looks must be a comma list of finite positive numbers\n");
                return 2;
            }
        } else if (flag == "--sample-every") {
            char *stop = nullptr;
            sampleEvery = std::strtol(value.c_str(), &stop, 10);
            if (value.empty() || *stop != '\0' || sampleEvery <= 0) {
                std::fprintf(stderr, "--sample-every must be a positive integer\n");
                return 2;
            }
        } else if (flag == "--dump") {
            if (value.empty()) {
                std::fprintf(stderr, "--dump requires a path\n");
                return 2;
            }
            dumpPath = argv[arg + 1];
        } else if (flag == "--white") {
            if (value != "shot" && value != "frame") {
                std::fprintf(stderr, "--white must be shot or frame\n");
                return 2;
            }
            policy = value;
        } else if (flag == "--ptw-strength") {
            if (!state_aware::ParsePtwStrength(value, ptw_strength)) {
                std::fprintf(stderr, "--ptw-strength must be finite and in [0,1]\n");
                return 2;
            }
        } else if (flag == "--budget-factor") {
            if (!state_aware::ParseBudgetScalar(value, budget_factor)) {
                std::fprintf(stderr, "--budget-factor must be a finite number\n");
                return 2;
            }
        } else if (flag == "--amp-max") {
            if (!state_aware::ParseBudgetScalar(value, amp_max)) {
                std::fprintf(stderr, "--amp-max must be a finite number\n");
                return 2;
            }
        } else if (flag == "--display-peak") {
            if (!state_aware::ParseBudgetScalar(value, display_peak)) {
                std::fprintf(stderr, "--display-peak must be a finite number\n");
                return 2;
            }
        } else {
            std::fprintf(stderr, "unknown option %s\n", flag.c_str());
            return 2;
        }
    }
    const bool v4 = order == "D>J>V";
    const bool shotWhite = policy == "shot";
    if (shotWhite && !v4) {
        std::fprintf(stderr, "--white shot requires ORDER D>J>V\n");
        return 2;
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
    char *stop = nullptr;
    const long wide = std::strtol(argv[1], &stop, 10);
    const bool wideOk = *argv[1] && *stop == '\0';
    const long high = std::strtol(argv[2], &stop, 10);
    if (!wideOk || !*argv[2] || *stop != '\0' || wide <= 0 || high <= 0 || wide > 65536 || high > 65536) {
        std::fprintf(stderr, "invalid size\n");
        return 2;
    }
    const int W = int(wide), H = int(high);
    FILE *in = std::fopen(argv[3], "rb");
    if (!in) {
        std::fprintf(stderr, "cannot open %s\n", argv[3]);
        return 1;
    }
    FILE *out = std::fopen(argv[4], "wb");
    if (!out) {
        std::fprintf(stderr, "cannot open %s\n", argv[4]);
        std::fclose(in);
        return 1;
    }
    FILE *dump = nullptr;
    if (dumpPath) {
        dump = std::fopen(dumpPath, "wb");
        if (!dump) {
            std::fprintf(stderr, "cannot open dump %s\n", dumpPath);
            std::fclose(in);
            std::fclose(out);
            return 1;
        }
    }
    halide_device_interface_t *cuda = const_cast<halide_device_interface_t *>(halide_cuda_device_interface());
    Planes planes(W, H, 3);
    Image x0 = dump ? Image(W, H, 3) : Image(nullptr, W, H, 3);
    Image formed = dump ? Image(W, H, 3) : Image(nullptr, W, H, 3);
    Image debanded(nullptr, W, H, 3), detailed(nullptr, W, H, 3);
    Image shaped(nullptr, W, H, 3), gamma(nullptr, W, H, 3);
    Summary budget(nullptr, 1), observed(8), chroma(6), white(16), cut(66), heldState(7), heldNext(7);
    Summary formation_diagnostics(6);
    Summary previousHist(64), histNext(64);
    Image premap(nullptr, W, H, 5);
    Halide::Runtime::Buffer<float, 2> faceMask(1, 1);
    faceMask(0, 0) = 1.0f;
    const int gridW = (W + 15) / 16, gridH = (H + 15) / 16;
    Halide::Runtime::Buffer<float, 2> prevGridA(gridW, gridH), prevGridB(gridW, gridH);
    int status = planes.device_malloc(cuda);
    for (auto *b : {&x0, &debanded, &detailed, &shaped, &formed, &gamma}) status = status ? status : b->device_malloc(cuda);
    for (auto *b : {&budget, &observed, &chroma}) status = status ? status : b->device_malloc(cuda);
    if (v4) {
        status = status ? status : premap.device_malloc(cuda);
        status = status ? status : white.device_malloc(cuda);
        cut.fill(0.0f);
        cut.set_host_dirty();
        status = status ? status : cut.copy_to_device(cuda);
        heldState.fill(0.0f);
        heldState.set_host_dirty();
        status = status ? status : heldState.copy_to_device(cuda);
        status = status ? status : heldNext.device_malloc(cuda);
    }
    if (shotWhite) {
        for (auto *g : {&prevGridA, &prevGridB}) {
            g->fill(0.0f);
            g->set_host_dirty();
            status = status ? status : g->copy_to_device(cuda);
        }
        for (auto *h : {&previousHist, &histNext}) {
            h->fill(0.0f);
            h->set_host_dirty();
            status = status ? status : h->copy_to_device(cuda);
        }
    }
    ShotWhite shot;
    long frame = 0;
    int result = 0;
    bool eof = false, partial = false;
    while (!status && readPlanes(in, planes, W, H, eof, partial)) {
        planes.set_host_dirty();
        const bool sampled = frame % sampleEvery == 0;
        status = sa_linearize(planes, x0);
        status = status ? status : sa_deband(x0, 1.0f, 4.0f, debanded);
        status = status ? status : sa_detail_jd4(debanded, x0, 1.6f, 3.5f, budget_factor, amp_max, display_peak, detailed);
        bool cutHere = frame == 0;
        if (shotWhite && !status) {
            Summary &histIn = (frame & 1) ? histNext : previousHist;
            Summary &histOut = (frame & 1) ? previousHist : histNext;
            Halide::Runtime::Buffer<float, 2> &gridIn = (frame & 1) ? prevGridB : prevGridA;
            Halide::Runtime::Buffer<float, 2> &gridOut = (frame & 1) ? prevGridA : prevGridB;
            status = sa_cutdetect(x0, gridIn, histIn, cut, histOut, gridOut);
            status = status ? status : cut.copy_to_host();
            if (!status) cutHere = cutHere || std::max(cut(0), cut(1)) > kCutThreshold;
        }
        if (v4) {
            Summary &heldIn = (frame & 1) ? heldNext : heldState;
            Summary &heldOut = (frame & 1) ? heldState : heldNext;
            status = status ? status : sa_scene_white_frame(detailed, cut, heldIn, false, white, heldOut);
            if (shotWhite && !status) {
                status = white.copy_to_host();
                if (!status) {
                    const double raw[3] = {white(0), white(1), white(2)};
                    shot.update(raw, white(3), white(4), cutHere);
                    shot.write(white);
                    white.set_host_dirty();
                }
            }
        }
        if (status) break;
        if (!sampled) {
            ++frame;
            continue;
        }
        status = sa_gamma_reference(planes, gamma);
        status = status ? status : sa_budget(x0, budget_factor, budget);
        if (!status && dump && !writeImage(dump, x0)) {
            std::fprintf(stderr, "dump write failed at frame %ld\n", frame);
            result = 1;
            break;
        }
        for (float look : looks) {
            if (v4) {
                status = status ? status : sa_ptw_premap(detailed, budget, white, state_aware::PtwStrength(look, ptw_strength), amp_max, display_peak, premap);
                status = status ? status : sa_formation_v4(premap, budget, look, amp_max, display_peak, true, true, 0.0f, faceMask, shaped, formation_diagnostics);
            } else {
                status = status ? status : sa_formation(detailed, budget, look, amp_max, display_peak, shaped);
            }
            status = status ? status : sa_project(shaped, budget, display_peak, formed);
            if (!status && dump && !writeImage(dump, formed)) {
                std::fprintf(stderr, "dump write failed at frame %ld look %.9g\n", frame, look);
                result = 1;
                break;
            }
            status = status ? status : sa_observe(formed, gamma, observed);
            status = status ? status : sa_chroma_observe(formed, x0, chroma);
            status = status ? status : observed.copy_to_host();
            status = status ? status : chroma.copy_to_host();
            if (status) break;
            std::fprintf(out, "{\"frame\":%ld,\"look\":%.9g,\"budget_factor\":%.9g,\"amp_max\":%.9g,\"display_peak\":%.9g", frame, look, budget_factor, amp_max, display_peak);
            writeNumber(out, "edge_gain", observed(0));
            writeNumber(out, "dark_edge_fraction", observed(1));
            writeNumber(out, "outside_709", observed(2));
            writeNumber(out, "outside_p3", observed(3));
            writeNumber(out, "apl_ratio", observed(4));
            writeNumber(out, "above_600", observed(5));
            writeNumber(out, "peak_luma_sampled", observed(6));
            writeNumber(out, "source_chroma_mean", chroma(0));
            writeNumber(out, "output_chroma_mean", chroma(1));
            writeNumber(out, "chroma_ratio", chroma(2));
            writeNumber(out, "source_chromatic_fraction", chroma(3));
            writeNumber(out, "neutralized_fraction", chroma(4));
            writeNumber(out, "output_chroma_rms", chroma(5));
            if (std::fputs("}\n", out) < 0) {
                std::fprintf(stderr, "write failed at frame %ld\n", frame);
                result = 1;
                break;
            }
        }
        if (result) break;
        ++frame;
    }
    if (status) {
        std::fprintf(stderr, "halide error %d at frame %ld\n", status, frame);
        result = 1;
    } else if (!result && (partial || std::ferror(in))) {
        std::fprintf(stderr, "partial or unreadable frame %ld\n", frame);
        result = 1;
    }
    std::fclose(in);
    if (std::fclose(out) != 0 && !result) {
        std::fprintf(stderr, "closing %s failed\n", argv[4]);
        result = 1;
    }
    if (dump && std::fclose(dump) != 0 && !result) {
        std::fprintf(stderr, "closing dump %s failed\n", dumpPath);
        result = 1;
    }
    if (!result) std::fprintf(stderr, "done: %ld frames\n", frame);
    return result;
}
