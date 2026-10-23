#include <fcntl.h>
#include <io.h>

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "HalideBuffer.h"
#include "HalideRuntimeCuda.h"
#include "sa_budget.h"
#include "sa_deband.h"
#include "sa_detail_jd4.h"
#include "sa_detail_pre.h"
#include "sa_encode_pq.h"
#include "sa_formation.h"
#include "sa_linearize.h"
#include "sa_project.h"

using Image = Halide::Runtime::Buffer<float, 3>;
using Planes = Halide::Runtime::Buffer<uint16_t, 3>;

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: state_aware_stream WIDTH HEIGHT ORDER [GAIN] [DEBAND_FLOOR] [E_MULT] [LOOK] [AMP_MAX]\n"
                             "stdin: gbrp16le full-range BT.709 R'G'B' frames; stdout: gbrp16le PQ BT.2020 (10-bit << 6)\n"
                             "ORDER: stages D, E, J, F separated by '>', e.g. F or D>J>F\n"
                             "E_MULT: excess-gain multiplier in [0,1.5], scales (gain-1); 1 = unchanged\n"
                             "LOOK/AMP_MAX: formation look and amplitude ceiling; defaults 1.25/700\n");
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
    std::vector<std::string> stages;
    for (size_t start = 0; start <= order.size();) {
        size_t end = order.find('>', start);
        if (end == std::string::npos) end = order.size();
        stages.push_back(order.substr(start, end - start));
        start = end + 1;
    }
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
    halide_device_interface_t *cuda = const_cast<halide_device_interface_t *>(halide_cuda_device_interface());
    Planes in(W, H, 3), out(W, H, 3);
    Image x0(W, H, 3), ping(W, H, 3), pong(W, H, 3), result(W, H, 3);
    Halide::Runtime::Buffer<float, 1> budget(1);
    for (auto *b : {&x0, &ping, &pong, &result}) b->device_malloc(cuda);
    budget.device_malloc(cuda);
    out.device_malloc(cuda);
    const size_t bytes = size_t(W) * H * 3 * sizeof(uint16_t);
    long frames = 0;
    while (std::fread(in.data(), 1, bytes, stdin) == bytes) {
        in.set_host_dirty();
        int status = sa_linearize(in, x0);
        status = status ? status : sa_budget(x0, budget);
        Image *current = &x0;
        bool formed = false;
        for (const auto &s : stages) {
            Image *next = current == &ping ? &pong : &ping;
            if (s == "D") status = status ? status : sa_deband(*current, 1.0f, floor, *next);
            else if (s == "E") status = status ? status : sa_detail_pre(*current, gain, Halide::Runtime::Buffer<float, 2>(1, 1), *next);
            else if (s == "J") status = status ? status : sa_detail_jd4(*current, x0, egain, 3.5f, *next);
            else if (s == "F") {
                status = status ? status : sa_formation(*current, budget, look, amp_max, *next);
                formed = true;
            } else {
                std::fprintf(stderr, "unknown stage %s\n", s.c_str());
                return 2;
            }
            current = next;
        }
        if (!formed) {
            std::fprintf(stderr, "order must contain F\n");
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
    std::fprintf(stderr, "done: %ld frames\n", frames);
    return 0;
}
