#include <halide_onnx/detail/windows_job.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>
#ifndef _WIN32
#include <cstdlib>
#include <filesystem>
#define ExitProcess std::exit
#endif

namespace {

#ifndef _WIN32
constexpr const char* usage =
    "Usage: halide_onnx_bounded_run [--memory-bytes N] [--timeout-seconds N] [--benchmark] -- PROGRAM [ARGS...]\n"
    "Limits: at most 4,000,000,000 resident bytes across the process group and 900 seconds;\n"
    "lowered priority, one logical CPU, single-thread environment, whole-group cleanup.\n"
    "There is no CPU rate cap on Linux.\n"
    "--benchmark keeps the memory, deadline and cleanup limits but removes the affinity,\n"
    "priority and single-thread environment; it must be the outermost supervisor.\n";
#else
constexpr const char* usage =
    "Usage: halide_onnx_bounded_run [--memory-bytes N] [--timeout-seconds N] [--benchmark] -- PROGRAM [ARGS...]\n"
    "Limits: at most 4,000,000,000 committed bytes and 900 seconds; CPU hard cap 10%,\n"
    "below-normal priority, one logical CPU, no breakaway, whole-tree cleanup.\n"
    "--benchmark keeps the memory, deadline and cleanup limits but removes the CPU cap,\n"
    "affinity, priority and single-thread environment; it must be the outermost Job.\n";
#endif

std::uint64_t parse_memory(std::wstring_view value) {
    constexpr std::uint64_t maximum = halide_onnx::detail::max_job_memory_bytes;
    if (value.empty()) {
        throw std::invalid_argument("--memory-bytes requires an unsigned decimal integer");
    }
    std::uint64_t result = 0;
    for (const wchar_t digit : value) {
        if (digit < L'0' || digit > L'9' ||
            result > (maximum - static_cast<unsigned>(digit - L'0')) / 10) {
            throw std::invalid_argument(
                "--memory-bytes must be an unsigned decimal integer no larger than 4,000,000,000");
        }
        result = result * 10 + static_cast<unsigned>(digit - L'0');
    }
    return result;
}

double parse_timeout(std::wstring_view value) {
    std::string number;
    number.reserve(value.size());
    for (const wchar_t character : value) {
        if (static_cast<unsigned>(character) > 127) {
            throw std::invalid_argument("--timeout-seconds requires a finite number in (0, 900]");
        }
        number.push_back(static_cast<char>(character));
    }
    double result = 0;
    const auto parsed = std::from_chars(number.data(), number.data() + number.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != number.data() + number.size() ||
        !std::isfinite(result) || result <= 0 || result > halide_onnx::detail::max_job_timeout_seconds) {
        throw std::invalid_argument("--timeout-seconds requires a finite number in (0, 900]");
    }
    return result;
}

}

int wmain(int argc, wchar_t** argv) {
    if (argc == 2 && std::wstring_view(argv[1]) == L"--help") {
        std::fputs(usage, stdout);
        return 0;
    }
    try {
        halide_onnx::detail::BoundedRunOptions options;
        bool memory_seen = false;
        bool timeout_seen = false;
        int position = 1;
        while (position < argc && std::wstring_view(argv[position]) != L"--") {
            const std::wstring_view option(argv[position++]);
            if (option == L"--memory-bytes") {
                if (memory_seen || position == argc) {
                    throw std::invalid_argument("--memory-bytes requires exactly one value");
                }
                memory_seen = true;
                options.memory_bytes = parse_memory(argv[position++]);
            } else if (option == L"--timeout-seconds") {
                if (timeout_seen || position == argc) {
                    throw std::invalid_argument("--timeout-seconds requires exactly one value");
                }
                timeout_seen = true;
                options.timeout_seconds = parse_timeout(argv[position++]);
            } else if (option == L"--benchmark" && !options.benchmark) {
                options.benchmark = true;
            } else {
                throw std::invalid_argument("Unknown supervisor option; put the command after --");
            }
        }
        if (position == argc || ++position == argc) {
            throw std::invalid_argument("A command after -- is required");
        }
        std::vector<std::wstring_view> command;
        command.reserve(static_cast<std::size_t>(argc - position));
        for (; position < argc; ++position) {
            command.emplace_back(argv[position]);
        }
        const std::uint32_t status = halide_onnx::detail::run_bounded(command, options);
        ExitProcess(status);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "halide_onnx_bounded_run: %s\n%s", error.what(), usage);
        return 125;
    }
}

#ifndef _WIN32
int main(int argc, char** argv) {
    std::vector<std::wstring> arguments;
    for (int i = 0; i < argc; ++i) {
        arguments.push_back(std::filesystem::path(argv[i]).wstring());
    }
    std::vector<wchar_t*> pointers;
    for (auto& argument : arguments) {
        pointers.push_back(argument.data());
    }
    return wmain(argc, pointers.data());
}
#endif
