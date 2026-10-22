#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "HalideBuffer.h"
#include "HalideRuntimeCuda.h"
#include "sa_observe.h"

using Image = Halide::Runtime::Buffer<float, 3>;

int main(int argc, char **argv) {
    if (argc < 6) {
        std::fprintf(stderr, "usage: observe_probe W H formed.raw sdr.raw iters\n");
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
