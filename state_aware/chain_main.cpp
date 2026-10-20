#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "HalideBuffer.h"
#include "HalideRuntimeCuda.h"
#include "sa_budget.h"
#include "sa_deband.h"
#include "sa_deband_grain.h"
#include "sa_detail_post.h"
#include "sa_detail_pre.h"
#include "sa_formation.h"
#include "sa_project.h"

namespace {

struct Args {
    std::string input;
    int width = 0;
    int height = 0;
    std::string order = "F";
    float gain = 1.6f;
    std::string output;
    std::string budget_from;
    int iterations = 1;
};

bool Need(int &i, int argc, char **argv, std::string &v) {
    if (++i >= argc) return false;
    v = argv[i];
    return true;
}

bool Parse(int argc, char **argv, Args &a) {
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        std::string v;
        if (k == "--input") {
            if (!Need(i, argc, argv, a.input)) return false;
        } else if (k == "--width") {
            if (!Need(i, argc, argv, v)) return false;
            a.width = std::stoi(v);
        } else if (k == "--height") {
            if (!Need(i, argc, argv, v)) return false;
            a.height = std::stoi(v);
        } else if (k == "--order") {
            if (!Need(i, argc, argv, a.order)) return false;
        } else if (k == "--gain") {
            if (!Need(i, argc, argv, v)) return false;
            a.gain = std::stof(v);
        } else if (k == "--budget-from") {
            if (!Need(i, argc, argv, a.budget_from)) return false;
        } else if (k == "--output") {
            if (!Need(i, argc, argv, a.output)) return false;
        } else if (k == "--iterations") {
            if (!Need(i, argc, argv, v)) return false;
            a.iterations = std::stoi(v);
        } else {
            return false;
        }
    }
    return !a.input.empty() && a.width > 0 && a.height > 0 && a.iterations > 0;
}

template <typename F>
double Timed(F &&fn, Halide::Runtime::Buffer<float, 3> &probe) {
    auto t0 = std::chrono::steady_clock::now();
    int err = fn();
    probe.device_sync();
    auto t1 = std::chrono::steady_clock::now();
    if (err) {
        std::cerr << "halide error " << err << "\n";
        std::exit(1);
    }
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

}  // namespace

int main(int argc, char **argv) {
    Args a;
    if (!Parse(argc, argv, a)) {
        std::cerr << "usage: state_aware_chain --input PATH --width W --height H "
                     "--order F|E>F|F>E [--gain G] [--output PATH] [--iterations N]\n";
        return 2;
    }
    const int W = a.width, H = a.height;
    const halide_device_interface_t *cuda = halide_cuda_device_interface();
    auto load = [&](const std::string &path, Halide::Runtime::Buffer<float, 3> &buffer) {
        std::vector<float> host(3ull * H * W);
        std::ifstream in(path, std::ios::binary);
        in.read(reinterpret_cast<char *>(host.data()), static_cast<std::streamsize>(host.size() * 4));
        if (!in) return false;
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W; ++x) buffer(x, y, c) = host[(c * H + y) * W + x];
        buffer.set_host_dirty();
        buffer.copy_to_device(cuda);
        return true;
    };
    Halide::Runtime::Buffer<float, 3> x0(W, H, 3), original(W, H, 3), out(W, H, 3);
    Halide::Runtime::Buffer<float, 1> budget(1);
    if (!load(a.input, x0) || (!a.budget_from.empty() && !load(a.budget_from, original))) {
        std::cerr << "cannot read input\n";
        return 1;
    }
    Halide::Runtime::Buffer<float, 3> &budgetSource = a.budget_from.empty() ? x0 : original;
    out.device_malloc(const_cast<halide_device_interface_t *>(cuda));
    budget.device_malloc(const_cast<halide_device_interface_t *>(cuda));

    std::vector<std::string> stages;
    for (size_t start = 0; start <= a.order.size();) {
        size_t end = a.order.find('>', start);
        if (end == std::string::npos) end = a.order.size();
        stages.push_back(a.order.substr(start, end - start));
        start = end + 1;
    }
    bool hasF = false;
    for (const auto &s : stages) {
        if (s != "D" && s != "Dg" && s != "E" && s != "F") {
            std::fprintf(stderr, "unknown stage %s\n", s.c_str());
            return 2;
        }
        if (s == "F") hasF = true;
        if ((s == "D" || s == "Dg") && hasF) {
            std::fprintf(stderr, "deband after formation is not implemented\n");
            return 2;
        }
    }
    if (!hasF) {
        std::fprintf(stderr, "order must contain F\n");
        return 2;
    }
    Halide::Runtime::Buffer<float, 3> ping(W, H, 3), pong(W, H, 3);
    ping.device_malloc(const_cast<halide_device_interface_t *>(cuda));
    pong.device_malloc(const_cast<halide_device_interface_t *>(cuda));
    double tB = 0, tD = 0, tE = 0, tF = 0, tP = 0;
    int counted = 0;
    for (int it = 0; it < a.iterations; ++it) {
        bool time = a.iterations == 1 || it > 0;
        double b = 0, d = 0, e = 0, f = 0, p = 0;
        b = Timed([&] { return sa_budget(budgetSource, budget); }, budgetSource);
        Halide::Runtime::Buffer<float, 3> *current = &x0;
        bool formed = false;
        for (const auto &s : stages) {
            Halide::Runtime::Buffer<float, 3> *next = current == &ping ? &pong : &ping;
            if (s == "D") {
                d += Timed([&] { return sa_deband(*current, 1.0f, *next); }, *next);
            } else if (s == "Dg") {
                d += Timed([&] { return sa_deband_grain(*current, 1.0f, *next); }, *next);
            } else if (s == "E") {
                e += formed ? Timed([&] { return sa_detail_post(*current, a.gain, *next); }, *next)
                            : Timed([&] { return sa_detail_pre(*current, a.gain, *next); }, *next);
            } else {
                f += Timed([&] { return sa_formation(*current, budget, *next); }, *next);
                formed = true;
            }
            current = next;
        }
        p = Timed([&] { return sa_project(*current, budget, out); }, out);
        if (time) {
            tB += b;
            tD += d;
            tE += e;
            tF += f;
            tP += p;
            ++counted;
        }
    }
    out.copy_to_host();
    if (!a.output.empty()) {
        std::vector<float> flat(3ull * H * W);
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W; ++x) flat[(c * H + y) * W + x] = out(x, y, c);
        std::ofstream o(a.output, std::ios::binary);
        o.write(reinterpret_cast<const char *>(flat.data()), static_cast<std::streamsize>(flat.size() * 4));
    }
    auto mean = [&](double v) { return counted ? v / counted : 0.0; };
    std::printf("total_ms=%.3f budget_ms=%.3f deband_ms=%.3f detail_ms=%.3f formation_ms=%.3f project_ms=%.3f iters=%d\n",
                mean(tB + tD + tE + tF + tP), mean(tB), mean(tD), mean(tE), mean(tF), mean(tP), counted);
    return 0;
}
