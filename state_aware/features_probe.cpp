#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "HalideBuffer.h"
#include "HalideRuntimeCuda.h"
#include "sa_features.h"

using Image = Halide::Runtime::Buffer<float, 3>;
using Grid = Halide::Runtime::Buffer<float, 3>;

int main(int argc, char **argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: features_probe W H frame.raw out.raw [iters]\n");
        return 2;
    }
    const int W = std::stoi(argv[1]), H = std::stoi(argv[2]);
    const int iters = argc > 5 ? std::stoi(argv[5]) : 1;
    halide_device_interface_t *cuda = const_cast<halide_device_interface_t *>(halide_cuda_device_interface());
    Image frame(W, H, 3);
    Grid grid(120, 68, 16);
    frame.device_malloc(cuda);
    grid.device_malloc(cuda);
    FILE *f = std::fopen(argv[3], "rb");
    if (!f) return 1;
    size_t n = size_t(W) * H * 3;
    std::vector<float> tmp(n);
    bool ok = std::fread(tmp.data(), 4, n, f) == n;
    std::fclose(f);
    if (!ok) return 1;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int c = 0; c < 3; ++c) frame(x, y, c) = tmp[(size_t(y) * W + x) * 3 + c];
    frame.set_host_dirty();
    auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < iters; ++k)
        if (int s = sa_features(frame, frame, grid)) return s;
    auto t1 = std::chrono::steady_clock::now();
    grid.copy_to_host();
    FILE *o = std::fopen(argv[4], "wb");
    if (!o) return 1;
    for (int gc = 0; gc < 16; ++gc)
        for (int gy = 0; gy < 68; ++gy)
            for (int gx = 0; gx < 120; ++gx) {
                float v = grid(gx, gy, gc);
                if (std::fwrite(&v, 4, 1, o) != 1) return 1;
            }
    std::fclose(o);
    std::printf("ms=%.4f\n", std::chrono::duration<double, std::milli>(t1 - t0).count() / iters);
    return 0;
}
