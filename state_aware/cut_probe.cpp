#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "HalideBuffer.h"
#include "HalideRuntimeCuda.h"
#include "sa_cutdetect.h"

using Image = Halide::Runtime::Buffer<float, 3>;
using Vec = Halide::Runtime::Buffer<float, 1>;

int main(int argc, char **argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: cut_probe W H frames.raw out.txt [iters]\n");
        return 2;
    }
    const int W = std::stoi(argv[1]), H = std::stoi(argv[2]);
    const int iters = argc > 5 ? std::stoi(argv[5]) : 1;
    halide_device_interface_t *cuda = const_cast<halide_device_interface_t *>(halide_cuda_device_interface());
    Image frame(W, H, 3);
    const int gridW = (W + 15) / 16, gridH = (H + 15) / 16;
    Halide::Runtime::Buffer<float, 2> gridA(gridW, gridH), gridB(gridW, gridH);
    Vec phist(64), phistNext(64), out(66);
    frame.device_malloc(cuda);
    gridA.device_malloc(cuda);
    gridB.device_malloc(cuda);
    phist.device_malloc(cuda);
    phistNext.device_malloc(cuda);
    out.device_malloc(cuda);
    FILE *f = std::fopen(argv[3], "rb");
    if (!f) return 1;
    FILE *o = std::fopen(argv[4], "w");
    if (!o) return 1;
    const size_t n = size_t(W) * H * 3;
    std::vector<float> tmp(n);
    auto load = [&](Image &img) {
        if (std::fread(tmp.data(), 4, n, f) != n) return false;
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < 3; ++c) img(x, y, c) = tmp[(size_t(y) * W + x) * 3 + c];
        img.set_host_dirty();
        return true;
    };
    for (int k = 0; k < 64; ++k) phist(k) = 0.0f;
    phist.set_host_dirty();
    double total = 0.0;
    int frames = 0;
    while (load(frame)) {
        auto t0 = std::chrono::steady_clock::now();
        Halide::Runtime::Buffer<float, 2> &gridIn = (frames & 1) ? gridB : gridA;
        Halide::Runtime::Buffer<float, 2> &gridOut = (frames & 1) ? gridA : gridB;
        for (int k = 0; k < iters; ++k)
            if (int s = sa_cutdetect(frame, gridIn, phist, out, phistNext, gridOut)) return s;
        out.copy_to_host();
        auto t1 = std::chrono::steady_clock::now();
        total += std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        std::fprintf(o, "%d %.6f %.6f\n", frames, out(0), out(1));
        for (int k = 0; k < 64; ++k) phist(k) = out(k + 2);
        phist.set_host_dirty();
        ++frames;
    }
    std::printf("frames=%d ms=%.4f\n", frames, total / frames);
    return 0;
}
