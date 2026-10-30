#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "HalideBuffer.h"
#include "HalideRuntimeCuda.h"
#include "sa_chroma_observe.h"
#include "sa_gamma_reference.h"
#include "sa_linearize.h"
#include "sa_observe.h"

using Image = Halide::Runtime::Buffer<float, 3>;
using Planes = Halide::Runtime::Buffer<uint16_t, 3>;
using Summary = Halide::Runtime::Buffer<float, 1>;

namespace {

enum class ReadResult { Frame, End, Partial };

ReadResult readFrame(FILE *in, void *data, size_t bytes) {
    const size_t got = std::fread(data, 1, bytes, in);
    if (got == bytes) return ReadResult::Frame;
    if (got == 0 && std::feof(in) && !std::ferror(in)) return ReadResult::End;
    return ReadResult::Partial;
}

void writeNumber(FILE *out, const char *key, float value) {
    if (std::isfinite(value)) std::fprintf(out, ",\"%s\":%.9g", key, value);
    else std::fprintf(out, ",\"%s\":null", key);
}

bool parseSize(const char *text, int &value) {
    char *stop = nullptr;
    const long parsed = std::strtol(text, &stop, 10);
    if (!*text || *stop != '\0' || parsed <= 0 || parsed > 65536) return false;
    value = int(parsed);
    return true;
}

int runSequence(char **argv) {
    int W = 0, H = 0;
    if (!parseSize(argv[2], W) || !parseSize(argv[3], H)) {
        std::fprintf(stderr, "invalid size\n");
        return 2;
    }
    FILE *hdr = std::fopen(argv[4], "rb");
    if (!hdr) {
        std::fprintf(stderr, "cannot open %s\n", argv[4]);
        return 1;
    }
    FILE *sdr = std::fopen(argv[5], "rb");
    if (!sdr) {
        std::fprintf(stderr, "cannot open %s\n", argv[5]);
        std::fclose(hdr);
        return 1;
    }
    FILE *out = std::fopen(argv[6], "wb");
    if (!out) {
        std::fprintf(stderr, "cannot open %s\n", argv[6]);
        std::fclose(hdr);
        std::fclose(sdr);
        return 1;
    }
    halide_device_interface_t *cuda = const_cast<halide_device_interface_t *>(halide_cuda_device_interface());
    Image formed(W, H, 3);
    Planes planes(W, H, 3);
    Image x0(nullptr, W, H, 3), gamma(nullptr, W, H, 3);
    Summary observed(8), chroma(6);
    int status = formed.device_malloc(cuda);
    status = status ? status : planes.device_malloc(cuda);
    for (auto *b : {&x0, &gamma}) status = status ? status : b->device_malloc(cuda);
    for (auto *b : {&observed, &chroma}) status = status ? status : b->device_malloc(cuda);
    const size_t samples = size_t(W) * H * 3;
    long frame = 0;
    int result = 0;
    while (!status) {
        const ReadResult hdrRead = readFrame(hdr, formed.data(), samples * sizeof(float));
        const ReadResult sdrRead = readFrame(sdr, planes.data(), samples * sizeof(uint16_t));
        if (hdrRead == ReadResult::End && sdrRead == ReadResult::End) break;
        if (hdrRead != ReadResult::Frame || sdrRead != ReadResult::Frame) {
            std::fprintf(stderr, "partial, unreadable, or unequal frame %ld (hdr %s, sdr %s)\n", frame,
                         hdrRead == ReadResult::Frame ? "frame" : hdrRead == ReadResult::End ? "end" : "partial",
                         sdrRead == ReadResult::Frame ? "frame" : sdrRead == ReadResult::End ? "end" : "partial");
            result = 1;
            break;
        }
        formed.set_host_dirty();
        planes.set_host_dirty();
        status = sa_linearize(planes, x0);
        status = status ? status : sa_gamma_reference(planes, gamma);
        status = status ? status : sa_observe(formed, gamma, observed);
        status = status ? status : sa_chroma_observe(formed, x0, chroma);
        status = status ? status : observed.copy_to_host();
        status = status ? status : chroma.copy_to_host();
        if (status) break;
        std::fprintf(out, "{\"frame\":%ld", frame);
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
        if (std::fputs("}\n", out) < 0 || std::ferror(out)) {
            std::fprintf(stderr, "write failed at frame %ld\n", frame);
            result = 1;
            break;
        }
        ++frame;
    }
    if (status) {
        std::fprintf(stderr, "halide error %d at frame %ld\n", status, frame);
        result = 1;
    }
    std::fclose(hdr);
    std::fclose(sdr);
    if (std::fclose(out) != 0 && !result) {
        std::fprintf(stderr, "closing %s failed\n", argv[6]);
        result = 1;
    }
    if (!result && frame == 0) {
        std::fprintf(stderr, "no frames\n");
        result = 1;
    }
    if (!result) std::fprintf(stderr, "done: %ld frames\n", frame);
    return result;
}

}

int main(int argc, char **argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--sequence") == 0) {
        if (argc != 7) {
            std::fprintf(stderr, "usage: observe_probe --sequence W H HDR.f32 SDR.gbr16 OUTPUT.jsonl\n"
                                 "HDR: planar RGB float32 BT2020 nits [3,H,W] per frame\n"
                                 "SDR: planar GBR uint16 [3,H,W] per frame, same frame count\n");
            return 2;
        }
        return runSequence(argv);
    }
    if (argc < 6) {
        std::fprintf(stderr, "usage: observe_probe W H formed.raw sdr.raw iters\n"
                             "       observe_probe --sequence W H HDR.f32 SDR.gbr16 OUTPUT.jsonl\n");
        return 2;
    }
    const int W = std::stoi(argv[1]), H = std::stoi(argv[2]);
    const int iters = std::stoi(argv[5]);
    halide_device_interface_t *cuda = const_cast<halide_device_interface_t *>(halide_cuda_device_interface());
    Image formed(W, H, 3), sdr(W, H, 3);
    Halide::Runtime::Buffer<float, 1> summary(8);
    formed.device_malloc(cuda);
    sdr.device_malloc(cuda);
    summary.device_malloc(cuda);
    auto load = [&](const char *path, Image &img) {
        FILE *f = std::fopen(path, "rb");
        if (!f) return false;
        size_t n = size_t(W) * H * 3;
        std::vector<float> tmp(n);
        bool ok = std::fread(tmp.data(), 4, n, f) == n;
        std::fclose(f);
        if (!ok) return false;
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < 3; ++c) img(x, y, c) = tmp[(size_t(y) * W + x) * 3 + c];
        img.set_host_dirty();
        return true;
    };
    if (!load(argv[3], formed) || !load(argv[4], sdr)) return 1;
    for (int k = 0; k < 3; ++k)
        if (int s = sa_observe(formed, sdr, summary)) return s;
    auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < iters; ++k)
        if (int s = sa_observe(formed, sdr, summary)) return s;
    auto t1 = std::chrono::steady_clock::now();
    summary.copy_to_host();
    for (int k = 0; k < 8; ++k) std::printf("%.6g%c", summary(k), k == 7 ? '\n' : ' ');
    std::printf("ms=%.4f\n", std::chrono::duration<double, std::milli>(t1 - t0).count() / iters);
    return 0;
}
