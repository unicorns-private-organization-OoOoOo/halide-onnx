#pragma once

#include <cstdint>
#include <span>
#include <string_view>

namespace halide_onnx::detail {

inline constexpr std::uint64_t max_job_memory_bytes = 4'000'000'000;
inline constexpr double max_job_timeout_seconds = 900;

struct BoundedRunOptions {
    std::uint64_t memory_bytes = max_job_memory_bytes;
    double timeout_seconds = max_job_timeout_seconds;
    bool benchmark = false;
};

void verify_compiler_job();

std::uint32_t run_bounded(std::span<const std::wstring_view> command,
                          const BoundedRunOptions& options = {});

}
