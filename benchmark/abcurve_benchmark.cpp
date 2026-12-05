#include "halide_onnx/session.h"

#include "abcurve_brake_cpu.model.h"
#include "abcurve_brake_cuda.model.h"
#include "abcurve_choice_split_cpu.model.h"
#include "abcurve_choice_split_cuda.model.h"
#include "abcurve_hazard_cpu.model.h"
#include "abcurve_hazard_cuda.model.h"
#include "abcurve_motor_cpu.model.h"
#include "abcurve_motor_cuda.model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

#include <Windows.h>

namespace {

using halide_onnx::Backend;
using halide_onnx::CompiledModel;
using halide_onnx::OwnedTensor;
using halide_onnx::RunTimings;
using halide_onnx::Session;
using halide_onnx::TensorSpec;
using halide_onnx::TensorView;

std::filesystem::path executable_directory() {
    wchar_t buffer[MAX_PATH]{};
    const DWORD length = GetModuleFileNameW(nullptr, buffer, MAX_PATH);
    if (length == 0 || length >= MAX_PATH) {
        return std::filesystem::current_path();
    }
    return std::filesystem::path(buffer).parent_path();
}

std::size_t element_count(const TensorSpec& spec) {
    std::size_t count = 1;
    for (const auto dim : spec.shape) {
        count *= static_cast<std::size_t>(dim);
    }
    return count;
}

std::vector<float> make_input(std::size_t count, float scale = 0.1f, float offset = 0.05f) {
    std::vector<float> data(count);
    for (std::size_t i = 0; i < count; ++i) {
        data[i] = offset + scale * std::sin(static_cast<float>(i) * 0.37f);
    }
    return data;
}

double percentile(std::vector<double> values, double q) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const double idx = q * static_cast<double>(values.size() - 1);
    const auto lo = static_cast<std::size_t>(idx);
    const auto hi = std::min(lo + 1, values.size() - 1);
    const double frac = idx - static_cast<double>(lo);
    return values[lo] * (1.0 - frac) + values[hi] * frac;
}

struct BenchStats {
    double mean_us = 0;
    double p50_us = 0;
    double p95_us = 0;
    double min_us = 0;
    double upload_us = 0;
    double compute_us = 0;
    double download_us = 0;
    std::vector<std::vector<float>> last_outputs;
};

BenchStats benchmark_model(const CompiledModel& model, const std::filesystem::path& exe_dir,
                           int warmup, int iterations) {
    Session session(model, exe_dir / model.weights_filename);
    std::vector<std::vector<float>> input_buffers;
    std::vector<TensorView> views;
    input_buffers.reserve(model.inputs.size());
    views.reserve(model.inputs.size());
    for (std::size_t i = 0; i < model.inputs.size(); ++i) {
        input_buffers.push_back(make_input(element_count(model.inputs[i]), 0.1f, 0.05f * static_cast<float>(i + 1)));
        views.push_back(TensorView{model.inputs[i], input_buffers.back()});
    }

    for (int i = 0; i < warmup; ++i) {
        auto out = session.run(views, nullptr);
        for (const auto& t : out) {
            for (std::size_t k = 0; k < t.element_count; ++k) {
                if (!std::isfinite(t.storage[k])) {
                    throw std::runtime_error(std::string(model.name) + ": non-finite output during warmup");
                }
            }
        }
    }

    std::vector<double> wall_us;
    wall_us.reserve(iterations);
    double sum_upload = 0.0;
    double sum_compute = 0.0;
    double sum_download = 0.0;
    std::vector<OwnedTensor> final_out;

    for (int i = 0; i < iterations; ++i) {
        RunTimings timings{};
        const auto t0 = std::chrono::steady_clock::now();
        final_out = session.run(views, &timings);
        const auto t1 = std::chrono::steady_clock::now();
        wall_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        sum_upload += timings.upload_ms * 1000.0;
        sum_compute += timings.compute_ms * 1000.0;
        sum_download += timings.download_ms * 1000.0;
    }

    BenchStats stats;
    stats.mean_us = std::accumulate(wall_us.begin(), wall_us.end(), 0.0) / static_cast<double>(iterations);
    stats.p50_us = percentile(wall_us, 0.50);
    stats.p95_us = percentile(wall_us, 0.95);
    stats.min_us = *std::min_element(wall_us.begin(), wall_us.end());
    stats.upload_us = sum_upload / static_cast<double>(iterations);
    stats.compute_us = sum_compute / static_cast<double>(iterations);
    stats.download_us = sum_download / static_cast<double>(iterations);
    stats.last_outputs.reserve(final_out.size());
    for (const auto& t : final_out) {
        stats.last_outputs.emplace_back(t.storage.get(), t.storage.get() + t.element_count);
    }
    session.close();
    return stats;
}

void compare_cpu_cuda(std::string_view name,
                      const std::vector<std::vector<float>>& cpu_out,
                      const std::vector<std::vector<float>>& cuda_out) {
    if (cpu_out.size() != cuda_out.size()) {
        throw std::runtime_error(std::string(name) + ": output count mismatch between CPU and CUDA");
    }
    double max_abs = 0.0;
    for (std::size_t o = 0; o < cpu_out.size(); ++o) {
        if (cpu_out[o].size() != cuda_out[o].size()) {
            throw std::runtime_error(std::string(name) + ": output size mismatch between CPU and CUDA");
        }
        for (std::size_t i = 0; i < cpu_out[o].size(); ++i) {
            const double diff = std::abs(static_cast<double>(cpu_out[o][i]) - static_cast<double>(cuda_out[o][i]));
            max_abs = std::max(max_abs, diff);
        }
    }
    std::printf("  %-14s CPU vs CUDA max_abs_diff = %.3e\n", std::string(name).c_str(), max_abs);
    if (max_abs > 1e-3) {
        throw std::runtime_error(std::string(name) + ": CPU vs CUDA mismatch exceeds 1e-3");
    }
}

void print_outputs(std::string_view name, const std::vector<std::vector<float>>& outs) {
    for (std::size_t o = 0; o < outs.size(); ++o) {
        double sum = 0.0;
        for (float v : outs[o]) sum += v;
        std::printf("  %-14s out[%zu] size=%zu first5=[", std::string(name).c_str(), o, outs[o].size());
        for (std::size_t i = 0; i < std::min<std::size_t>(5, outs[o].size()); ++i) {
            std::printf("%s%.6f", i ? ", " : "", outs[o][i]);
        }
        std::printf("] sum=%.6f\n", sum);
    }
    std::fflush(stdout);
}

void print_row(std::string_view name, std::string_view backend, const BenchStats& s) {
    std::printf("  %-14s %-5s | wall mean=%8.2f us  p50=%8.2f us  p95=%8.2f us  min=%8.2f us | up=%7.2f us  comp=%8.2f us  dn=%7.2f us\n",
                std::string(name).c_str(), std::string(backend).c_str(),
                s.mean_us, s.p50_us, s.p95_us, s.min_us,
                s.upload_us, s.compute_us, s.download_us);
    std::fflush(stdout);
}

}  // namespace

int main() {
    try {
        const auto exe_dir = executable_directory();
        struct Entry {
            const char* name;
            const CompiledModel& (*cpu)();
            const CompiledModel& (*cuda)();
            int warmup;
            int iters;
        };
        const Entry entries[] = {
            {"hazard", halide_onnx::models::abcurve_hazard_cpu, halide_onnx::models::abcurve_hazard_cuda, 50, 1000},
            {"brake", halide_onnx::models::abcurve_brake_cpu, halide_onnx::models::abcurve_brake_cuda, 50, 1000},
            {"choice_split", halide_onnx::models::abcurve_choice_split_cpu, halide_onnx::models::abcurve_choice_split_cuda, 50, 1000},
            {"motor", halide_onnx::models::abcurve_motor_cpu, halide_onnx::models::abcurve_motor_cuda, 50, 200},
        };

        std::printf("abcurve benchmark (all times in microseconds [us]):\n");
        for (const auto& e : entries) {
            const auto cpu_stats = benchmark_model(e.cpu(), exe_dir, e.warmup, e.iters);
            print_row(e.name, "cpu", cpu_stats);
            const auto cuda_stats = benchmark_model(e.cuda(), exe_dir, e.warmup, e.iters);
            print_row(e.name, "cuda", cuda_stats);
            compare_cpu_cuda(e.name, cpu_stats.last_outputs, cuda_stats.last_outputs);
            print_outputs(e.name, cpu_stats.last_outputs);
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "abcurve_benchmark failed: %s\n", error.what());
        return 1;
    }
}
