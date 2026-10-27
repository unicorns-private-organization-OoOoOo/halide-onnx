#include <cmath>
#include <cstdio>
#include <string>

#include "HalideBuffer.h"
#include "HalideRuntimeCuda.h"
#include "sa_budget.h"
#include "sa_chroma_observe.h"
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

using Image = Halide::Runtime::Buffer<float, 3>;
using Planes = Halide::Runtime::Buffer<uint16_t, 3>;
using Summary = Halide::Runtime::Buffer<float, 1>;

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

}

int main(int argc, char **argv) {
    if (argc != 5 && argc != 6) {
        std::fprintf(stderr, "usage: calib_observe WIDTH HEIGHT INPUT.gbr16 OUTPUT.jsonl [ORDER]\n"
                             "input: raw gbrp16le frames, planes G,B,R each WIDTH*HEIGHT uint16\n"
                             "ORDER: D>J>V (v4, current-frame white, all fixes; default) or D>J>F (v3)\n");
        return 2;
    }
    const std::string order = argc == 6 ? argv[5] : "D>J>V";
    if (order != "D>J>V" && order != "D>J>F") {
        std::fprintf(stderr, "ORDER must be D>J>V or D>J>F\n");
        return 2;
    }
    const bool v4 = order == "D>J>V";
    const int W = std::stoi(argv[1]), H = std::stoi(argv[2]);
    if (W <= 0 || H <= 0) {
        std::fprintf(stderr, "invalid size\n");
        return 2;
    }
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
    const float looks[3] = {1.1f, 1.25f, 1.5f};
    halide_device_interface_t *cuda = const_cast<halide_device_interface_t *>(halide_cuda_device_interface());
    Planes planes(W, H, 3);
    Image x0(nullptr, W, H, 3), debanded(nullptr, W, H, 3), detailed(nullptr, W, H, 3);
    Image shaped(nullptr, W, H, 3), formed(nullptr, W, H, 3), gamma(nullptr, W, H, 3);
    Summary budget(nullptr, 1), observed(8), chroma(6), white(16), cut(66), heldState(7), heldNext(7);
    Image premap(nullptr, W, H, 5);
    int status = planes.device_malloc(cuda);
    for (auto *b : {&x0, &debanded, &detailed, &shaped, &formed, &gamma}) status = status ? status : b->device_malloc(cuda);
    for (auto *b : {&budget, &observed, &chroma}) status = status ? status : b->device_malloc(cuda);
    if (v4) {
        status = status ? status : premap.device_malloc(cuda);
        status = status ? status : white.device_malloc(cuda);
        status = status ? status : cut.device_malloc(cuda);
        heldState.fill(0.0f);
        heldState.set_host_dirty();
        status = status ? status : heldState.copy_to_device(cuda);
        status = status ? status : heldNext.device_malloc(cuda);
    }
    long frame = 0;
    int result = 0;
    bool eof = false, partial = false;
    while (!status && readPlanes(in, planes, W, H, eof, partial)) {
        planes.set_host_dirty();
        status = sa_linearize(planes, x0);
        status = status ? status : sa_gamma_reference(planes, gamma);
        status = status ? status : sa_budget(x0, budget);
        status = status ? status : sa_deband(x0, 1.0f, 4.0f, debanded);
        status = status ? status : sa_detail_jd4(debanded, x0, 1.6f, 3.5f, detailed);
        if (v4) {
            Halide::Runtime::Buffer<float, 1> &heldIn = (frame & 1) ? heldNext : heldState;
            Halide::Runtime::Buffer<float, 1> &heldOut = (frame & 1) ? heldState : heldNext;
            status = status ? status : sa_scene_white_frame(detailed, cut, heldIn, white, heldOut);
        }
        for (float look : looks) {
            if (v4) {
                status = status ? status : sa_ptw_premap(detailed, budget, white, look, 700.0f, premap);
                status = status ? status : sa_formation_v4(premap, budget, look, 700.0f, true, true, shaped);
            } else {
                status = status ? status : sa_formation(detailed, budget, look, 700.0f, shaped);
            }
            status = status ? status : sa_project(shaped, budget, formed);
            status = status ? status : sa_observe(formed, gamma, observed);
            status = status ? status : sa_chroma_observe(formed, x0, chroma);
            status = status ? status : observed.copy_to_host();
            status = status ? status : chroma.copy_to_host();
            if (status) break;
            std::fprintf(out, "{\"frame\":%ld,\"look\":%.9g", frame, look);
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
    if (!result) std::fprintf(stderr, "done: %ld frames\n", frame);
    return result;
}
