#include <halide_onnx/detail/windows_job.h>

#include <sched.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <stdexcept>
#include <sstream>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace halide_onnx::detail {
namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

[[noreturn]] void posix_error(const char* operation) {
    throw std::system_error(errno, std::generic_category(), operation);
}

std::uint64_t group_memory(pid_t group) {
    std::uint64_t total = 0;
    const auto page = static_cast<std::uint64_t>(sysconf(_SC_PAGESIZE));
    std::error_code error;
    for (const auto& entry : std::filesystem::directory_iterator("/proc", error)) {
        std::ifstream file(entry.path() / "stat");
        std::string line;
        if (!std::getline(file, line) || line.rfind(')') == std::string::npos) {
            continue;
        }
        std::istringstream fields(line.substr(line.rfind(')') + 2));
        std::string state;
        long parent = 0;
        long process_group = 0;
        fields >> state >> parent >> process_group;
        if (process_group != group) {
            continue;
        }
        std::ifstream statm(entry.path() / "statm");
        std::uint64_t size = 0;
        std::uint64_t resident = 0;
        if (statm >> size >> resident) {
            total += resident * page;
        }
    }
    return total;
}

}

void verify_compiler_job() {
    const char* name = std::getenv("HALIDE_ONNX_JOB_NAME");
    require(name && *name, "HALIDE_ONNX_JOB_NAME is required for compiler workers");
}

std::uint32_t run_bounded(std::span<const std::wstring_view> command,
                          const BoundedRunOptions& options) {
    require(!command.empty() && !command.front().empty(), "A nonempty program is required");
    require(options.memory_bytes > 0 && options.memory_bytes <= max_job_memory_bytes,
            "Memory limit must be positive and no larger than 4,000,000,000 bytes");
    require(std::isfinite(options.timeout_seconds) && options.timeout_seconds > 0 &&
                options.timeout_seconds <= max_job_timeout_seconds,
            "Timeout must be finite, positive and no larger than 900 seconds");
    const bool nested = std::getenv("HALIDE_ONNX_JOB_NAME") != nullptr;
    require(!(nested && options.benchmark), "Benchmark supervision must be the outermost Job");
    std::vector<std::string> arguments;
    for (const auto argument : command) {
        arguments.push_back(std::filesystem::path(std::wstring(argument)).string());
    }
    std::vector<char*> argv;
    for (auto& argument : arguments) {
        argv.push_back(argument.data());
    }
    argv.push_back(nullptr);
    const auto started = std::chrono::steady_clock::now();
    const pid_t child = fork();
    if (child < 0) {
        posix_error("fork");
    }
    if (child == 0) {
        if (!nested) {
            setpgid(0, 0);
        }
        const rlimit memory{options.memory_bytes, options.memory_bytes};
        setrlimit(RLIMIT_DATA, &memory);
        if (!nested) {
            setenv("HALIDE_ONNX_JOB_NAME", ("halide-onnx-" + std::to_string(getpid())).c_str(), 1);
        }
        if (!options.benchmark) {
            for (const char* name : {"HL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"}) {
                setenv(name, "1", 1);
            }
            if (!nested) {
                cpu_set_t set;
                CPU_ZERO(&set);
                if (sched_getaffinity(0, sizeof(set), &set) == 0) {
                    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
                        if (CPU_ISSET(cpu, &set)) {
                            CPU_ZERO(&set);
                            CPU_SET(cpu, &set);
                            sched_setaffinity(0, sizeof(set), &set);
                            break;
                        }
                    }
                }
                setpriority(PRIO_PROCESS, 0, 10);
            }
        }
        setenv("HL_DEBUG_AUTOSCHEDULE", "0", 1);
        execvp(argv[0], argv.data());
        _exit(127);
    }
    if (!nested) {
        setpgid(child, child);
    }
    const pid_t group = nested ? getpgrp() : child;
    const pid_t target = nested ? child : -child;
    const auto deadline = started + std::chrono::duration<double>(options.timeout_seconds);
    int status = 0;
    for (;;) {
        const pid_t done = waitpid(child, &status, WNOHANG);
        if (done == child) {
            break;
        }
        if (done < 0 && errno != EINTR) {
            kill(target, SIGKILL);
            posix_error("waitpid");
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            kill(target, SIGKILL);
            waitpid(child, &status, 0);
            return 124;
        }
        if (group_memory(group) > options.memory_bytes) {
            kill(target, SIGKILL);
            waitpid(child, &status, 0);
            return 125;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    if (!nested) {
        kill(-child, SIGKILL);
    }
    if (WIFEXITED(status)) {
        return static_cast<std::uint32_t>(WEXITSTATUS(status));
    }
    return 128 + static_cast<std::uint32_t>(WTERMSIG(status));
}

}
