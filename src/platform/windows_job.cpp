#include <halide_onnx/detail/windows_job.h>

#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cwchar>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace halide_onnx::detail {
namespace {

constexpr wchar_t job_environment[] = L"HALIDE_ONNX_JOB_NAME";
constexpr DWORD required_limits = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE |
                                  JOB_OBJECT_LIMIT_PRIORITY_CLASS |
                                  JOB_OBJECT_LIMIT_AFFINITY |
                                  JOB_OBJECT_LIMIT_JOB_MEMORY;
constexpr DWORD cpu_control = JOB_OBJECT_CPU_RATE_CONTROL_ENABLE |
                              JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP;
constexpr DWORD max_cpu_rate = 1000;
constexpr DWORD cleanup_timeout_ms = 5000;

[[noreturn]] void windows_error(const char* operation, DWORD error = GetLastError()) {
    throw std::system_error(static_cast<int>(error), std::system_category(), operation);
}

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

class Handle {
public:
    explicit Handle(HANDLE value = nullptr) noexcept : value_(value) {}
    ~Handle() noexcept { reset(); }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    Handle(Handle&& other) noexcept : value_(std::exchange(other.value_, nullptr)) {}
    Handle& operator=(Handle&& other) noexcept {
        if (this != &other) {
            reset();
            value_ = std::exchange(other.value_, nullptr);
        }
        return *this;
    }
    HANDLE get() const noexcept { return value_; }
    explicit operator bool() const noexcept { return value_ && value_ != INVALID_HANDLE_VALUE; }
    void reset() noexcept {
        if (*this) {
            CloseHandle(value_);
        }
        value_ = nullptr;
    }
    void close() {
        if (*this && !CloseHandle(value_)) {
            windows_error("CloseHandle");
        }
        value_ = nullptr;
    }

private:
    HANDLE value_;
};

template<typename T>
T query_job(HANDLE job, JOBOBJECTINFOCLASS information, const char* operation) {
    T value{};
    DWORD returned = 0;
    if (!QueryInformationJobObject(job, information, &value, sizeof(value), &returned)) {
        windows_error(operation);
    }
    require(returned == sizeof(value), "Job query returned an unexpected structure size");
    return value;
}

SIZE_T page_size() {
    SYSTEM_INFO system{};
    GetSystemInfo(&system);
    require(system.dwPageSize != 0, "Windows reported a zero page size");
    return system.dwPageSize;
}

enum class JobMode { Capped, Nested, Benchmark };

constexpr std::wstring_view benchmark_prefix = L"Local\\halide-onnx-bench-";

struct JobLimits {
    SIZE_T memory;
    DWORD_PTR affinity;
    DWORD cpu_rate;
    JobMode mode;
};

DWORD limit_flags(JobMode mode) {
    return mode == JobMode::Benchmark ? JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_JOB_MEMORY
                                      : required_limits;
}

JobLimits query_limits(HANDLE job, JobMode mode) {
    const auto limits = query_job<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>(
        job, JobObjectExtendedLimitInformation, "QueryInformationJobObject(extended)");
    const auto& basic = limits.BasicLimitInformation;
    require((basic.LimitFlags & limit_flags(mode)) == limit_flags(mode) &&
                !(basic.LimitFlags & (JOB_OBJECT_LIMIT_BREAKAWAY_OK |
                                      JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK)),
            "Required non-breakaway Job limits are not active");
    const SIZE_T page = page_size();
    require(limits.JobMemoryLimit >= page && limits.JobMemoryLimit <= max_job_memory_bytes &&
                limits.JobMemoryLimit % page == 0,
            "Job memory limit must be page-aligned and no larger than 4,000,000,000 bytes");
    const auto cpu = query_job<JOBOBJECT_CPU_RATE_CONTROL_INFORMATION>(
        job, JobObjectCpuRateControlInformation, "QueryInformationJobObject(cpu-rate)");
    if (mode == JobMode::Benchmark) {
        require(cpu.ControlFlags == 0, "Benchmark Job must not cap CPU");
        return {limits.JobMemoryLimit, 0, 0, mode};
    }
    require(basic.PriorityClass == BELOW_NORMAL_PRIORITY_CLASS,
            "Job priority must be below normal");
    require(basic.Affinity != 0 && (basic.Affinity & (basic.Affinity - 1)) == 0,
            "Job affinity must select exactly one logical CPU");
    if (mode == JobMode::Capped) {
        require(cpu.ControlFlags == cpu_control && cpu.CpuRate > 0 && cpu.CpuRate <= max_cpu_rate,
                "Job CPU hard cap must be enabled and no larger than 1000");
    } else {
        require(cpu.ControlFlags == 0, "Nested Job must not multiply the ancestor CPU quota");
    }
    return {limits.JobMemoryLimit, basic.Affinity, mode == JobMode::Capped ? cpu.CpuRate : 0, mode};
}

void verify_membership(HANDLE process, HANDLE job) {
    BOOL member = FALSE;
    if (!IsProcessInJob(process, job, &member)) {
        windows_error("IsProcessInJob");
    }
    require(member != FALSE, "Process is not a member of the bounded Job");
}

std::optional<std::wstring> inherited_identity() {
    SetLastError(ERROR_SUCCESS);
    const DWORD size = GetEnvironmentVariableW(job_environment, nullptr, 0);
    if (size == 0) {
        const DWORD error = GetLastError();
        if (error == ERROR_ENVVAR_NOT_FOUND) {
            return std::nullopt;
        }
        if (error != ERROR_SUCCESS) {
            windows_error("GetEnvironmentVariableW(HALIDE_ONNX_JOB_NAME)", error);
        }
        throw std::runtime_error("HALIDE_ONNX_JOB_NAME is empty");
    }
    std::wstring name(size, L'\0');
    const DWORD length = GetEnvironmentVariableW(job_environment, name.data(), size);
    if (length == 0) {
        windows_error("GetEnvironmentVariableW(HALIDE_ONNX_JOB_NAME)");
    }
    require(length < size, "HALIDE_ONNX_JOB_NAME changed while being read");
    name.resize(length);
    return name;
}

struct Ancestor {
    std::wstring name;
    JobLimits limits;
};

Ancestor verify_ancestor(std::wstring name) {
    Handle job(OpenJobObjectW(JOB_OBJECT_QUERY, FALSE, name.c_str()));
    if (!job) {
        windows_error("OpenJobObjectW(HALIDE_ONNX_JOB_NAME)");
    }
    verify_membership(GetCurrentProcess(), job.get());
    const JobLimits limits = query_limits(
        job.get(), name.starts_with(benchmark_prefix) ? JobMode::Benchmark : JobMode::Capped);
    job.close();
    return {std::move(name), limits};
}

DWORD_PTR available_affinity() {
    DWORD_PTR process = 0;
    DWORD_PTR system = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &process, &system)) {
        windows_error("GetProcessAffinityMask");
    }
    require(process != 0, "The supervisor has no available logical CPU");
    return process;
}

std::wstring unique_job_name(bool benchmark) {
    static std::atomic<std::uint64_t> sequence{0};
    return std::wstring(benchmark ? benchmark_prefix : L"Local\\halide-onnx-") +
           std::to_wstring(GetCurrentProcessId()) + L"-" + std::to_wstring(GetTickCount64()) + L"-" +
           std::to_wstring(sequence.fetch_add(1, std::memory_order_relaxed));
}

Handle create_job(const wchar_t* name, const JobLimits& expected) {
    SetLastError(ERROR_SUCCESS);
    Handle job(CreateJobObjectW(nullptr, name));
    const DWORD error = GetLastError();
    if (!job) {
        windows_error("CreateJobObjectW", error);
    }
    require(!name || error != ERROR_ALREADY_EXISTS, "Bounded Job name already exists");
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = limit_flags(expected.mode);
    if (expected.mode != JobMode::Benchmark) {
        limits.BasicLimitInformation.PriorityClass = BELOW_NORMAL_PRIORITY_CLASS;
        limits.BasicLimitInformation.Affinity = expected.affinity;
    }
    limits.JobMemoryLimit = expected.memory;
    if (!SetInformationJobObject(job.get(), JobObjectExtendedLimitInformation,
                                 &limits, sizeof(limits))) {
        windows_error("SetInformationJobObject(extended)");
    }
    if (expected.cpu_rate != 0) {
        JOBOBJECT_CPU_RATE_CONTROL_INFORMATION cpu{};
        cpu.ControlFlags = cpu_control;
        cpu.CpuRate = expected.cpu_rate;
        if (!SetInformationJobObject(job.get(), JobObjectCpuRateControlInformation,
                                     &cpu, sizeof(cpu))) {
            windows_error("SetInformationJobObject(cpu-rate)");
        }
    }
    const JobLimits actual = query_limits(job.get(), expected.mode);
    require(actual.memory == expected.memory && actual.affinity == expected.affinity &&
                actual.cpu_rate == expected.cpu_rate,
            "Configured Job limits did not survive query verification");
    return job;
}

int compare_environment(std::wstring_view left, std::wstring_view right) {
    require(left.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
                right.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
            "Environment entry exceeds the Windows string limit");
    const int order = CompareStringOrdinal(left.data(), static_cast<int>(left.size()),
                                          right.data(), static_cast<int>(right.size()), TRUE);
    if (order == 0) {
        windows_error("CompareStringOrdinal");
    }
    return order;
}

struct EnvironmentDeleter {
    void operator()(wchar_t* value) const noexcept { FreeEnvironmentStringsW(value); }
};

std::wstring child_environment(std::wstring_view job_name, bool benchmark) {
    std::unique_ptr<wchar_t, EnvironmentDeleter> inherited(GetEnvironmentStringsW());
    if (!inherited) {
        windows_error("GetEnvironmentStringsW");
    }
    std::wstring identity = L"HALIDE_ONNX_JOB_NAME=";
    identity.append(job_name);
    const std::array<std::wstring_view, 6> all{
        L"HL_NUM_THREADS=1", L"OMP_NUM_THREADS=1", L"OPENBLAS_NUM_THREADS=1",
        L"MKL_NUM_THREADS=1", L"HL_DEBUG_AUTOSCHEDULE=0", identity};
    const auto overrides = std::span<const std::wstring_view>(all).subspan(benchmark ? 4 : 0);
    std::size_t count = overrides.size();
    for (const wchar_t* entry = inherited.get(); *entry; entry += std::wcslen(entry) + 1) {
        ++count;
    }
    std::vector<std::wstring_view> entries;
    entries.reserve(count);
    for (const wchar_t* entry = inherited.get(); *entry;) {
        const std::wstring_view value(entry);
        const auto name = value.substr(0, value.find(L'='));
        const bool replaced = std::any_of(overrides.begin(), overrides.end(), [&](auto setting) {
            const auto setting_name = setting.substr(0, setting.find(L'='));
            return name.size() == setting_name.size() &&
                   compare_environment(name, setting_name) == CSTR_EQUAL;
        });
        if (!replaced) {
            entries.push_back(value);
        }
        entry += value.size() + 1;
    }
    entries.insert(entries.end(), overrides.begin(), overrides.end());
    std::sort(entries.begin(), entries.end(), [](auto left, auto right) {
        return compare_environment(left, right) == CSTR_LESS_THAN;
    });
    std::size_t size = 1;
    for (const auto entry : entries) {
        require(entry.size() < std::numeric_limits<std::size_t>::max() - size,
                "Child environment size overflow");
        size += entry.size() + 1;
    }
    std::wstring result;
    result.reserve(size);
    for (const auto entry : entries) {
        result.append(entry);
        result.push_back(L'\0');
    }
    result.push_back(L'\0');
    return result;
}

std::wstring command_line(std::span<const std::wstring_view> command) {
    require(!command.empty() && !command.front().empty(), "A nonempty program is required");
    require(command.front().find(L'"') == std::wstring_view::npos,
            "The program path must not contain quote characters");
    std::size_t size = 0;
    for (const auto argument : command) {
        require(argument.find(L'\0') == std::wstring_view::npos, "Arguments must not contain NUL");
        require(argument.size() <= 32766 && size <= 32766 - argument.size(),
                "Command line exceeds the Windows length limit");
        size += argument.size() + 1;
    }
    std::wstring result;
    result.reserve(size);
    for (const auto argument : command) {
        if (!result.empty()) {
            result.push_back(L' ');
        }
        const bool quote = argument.empty() ||
                           argument.find_first_of(L" \t\n\v\"") != std::wstring_view::npos;
        if (quote) {
            result.push_back(L'"');
        }
        std::size_t slashes = 0;
        for (const wchar_t character : argument) {
            if (character == L'\\') {
                ++slashes;
            } else {
                result.append(character == L'"' ? 2 * slashes + 1 : slashes, L'\\');
                result.push_back(character);
                slashes = 0;
            }
        }
        result.append(quote ? 2 * slashes : slashes, L'\\');
        if (quote) {
            result.push_back(L'"');
        }
        require(result.size() <= 32766, "Quoted command line exceeds the Windows length limit");
    }
    return result;
}

Handle standard_handle(DWORD identifier) {
    HANDLE source = GetStdHandle(identifier);
    if (source == INVALID_HANDLE_VALUE) {
        windows_error("GetStdHandle");
    }
    if (!source) {
        SECURITY_ATTRIBUTES security{sizeof(security), nullptr, TRUE};
        Handle null(CreateFileW(L"NUL", identifier == STD_INPUT_HANDLE ? GENERIC_READ : GENERIC_WRITE,
                                FILE_SHARE_READ | FILE_SHARE_WRITE, &security, OPEN_EXISTING,
                                FILE_ATTRIBUTE_NORMAL, nullptr));
        if (!null) {
            windows_error("CreateFileW(NUL)");
        }
        return null;
    }
    HANDLE duplicate = nullptr;
    if (!DuplicateHandle(GetCurrentProcess(), source, GetCurrentProcess(), &duplicate,
                         0, TRUE, DUPLICATE_SAME_ACCESS)) {
        windows_error("DuplicateHandle(standard stream)");
    }
    return Handle(duplicate);
}

class AttributeList {
public:
    AttributeList() {
        SIZE_T size = 0;
        SetLastError(ERROR_SUCCESS);
        if (InitializeProcThreadAttributeList(nullptr, 2, 0, &size) ||
            GetLastError() != ERROR_INSUFFICIENT_BUFFER || size == 0) {
            windows_error("InitializeProcThreadAttributeList(size)");
        }
        storage_ = std::make_unique_for_overwrite<std::byte[]>(size);
        auto* list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage_.get());
        if (!InitializeProcThreadAttributeList(list, 2, 0, &size)) {
            windows_error("InitializeProcThreadAttributeList");
        }
        list_ = list;
    }
    ~AttributeList() noexcept {
        if (list_) {
            DeleteProcThreadAttributeList(list_);
        }
    }
    AttributeList(const AttributeList&) = delete;
    AttributeList& operator=(const AttributeList&) = delete;
    LPPROC_THREAD_ATTRIBUTE_LIST get() const noexcept { return list_; }
    void set(DWORD_PTR key, void* value, SIZE_T size) {
        if (!UpdateProcThreadAttribute(list_, 0, key, value, size, nullptr, nullptr)) {
            windows_error("UpdateProcThreadAttribute");
        }
    }

private:
    std::unique_ptr<std::byte[]> storage_;
    LPPROC_THREAD_ATTRIBUTE_LIST list_ = nullptr;
};

DWORD remaining_time(ULONGLONG start, DWORD duration) {
    const ULONGLONG elapsed = GetTickCount64() - start;
    return elapsed >= duration ? 0 : duration - static_cast<DWORD>(elapsed);
}

void terminate_and_wait(HANDLE job, HANDLE process, DWORD exit_code) {
    const ULONGLONG start = GetTickCount64();
    if (!TerminateJobObject(job, exit_code)) {
        windows_error("TerminateJobObject");
    }
    const DWORD wait = WaitForSingleObject(process, remaining_time(start, cleanup_timeout_ms));
    if (wait == WAIT_FAILED) {
        windows_error("WaitForSingleObject(cleanup)");
    }
    require(wait == WAIT_OBJECT_0, "Timed out waiting for bounded process termination");
    for (;;) {
        const auto accounting = query_job<JOBOBJECT_BASIC_ACCOUNTING_INFORMATION>(
            job, JobObjectBasicAccountingInformation, "QueryInformationJobObject(cleanup)");
        if (accounting.ActiveProcesses == 0) {
            return;
        }
        const DWORD remaining = remaining_time(start, cleanup_timeout_ms);
        require(remaining != 0, "Timed out waiting for bounded process tree termination");
        Sleep(std::min<DWORD>(remaining, 10));
    }
}

}

void verify_compiler_job() {
    auto identity = inherited_identity();
    require(identity.has_value(), "HALIDE_ONNX_JOB_NAME is required for compiler workers");
    verify_ancestor(std::move(*identity));
}

std::uint32_t run_bounded(std::span<const std::wstring_view> command,
                          const BoundedRunOptions& options) {
    const SIZE_T page = page_size();
    require(options.memory_bytes >= page && options.memory_bytes <= max_job_memory_bytes,
            "Memory limit must be at least one page and no larger than 4,000,000,000 bytes");
    require(std::isfinite(options.timeout_seconds) && options.timeout_seconds > 0 &&
                options.timeout_seconds <= max_job_timeout_seconds,
            "Timeout must be finite, positive and no larger than 900 seconds");
    const DWORD timeout_ms = static_cast<DWORD>(std::ceil(options.timeout_seconds * 1000));
    std::wstring arguments = command_line(command);
    std::optional<Ancestor> ancestor;
    if (auto identity = inherited_identity()) {
        ancestor = verify_ancestor(std::move(*identity));
        require(!options.benchmark, "Benchmark supervision must be the outermost Job");
        require(ancestor->limits.mode != JobMode::Benchmark,
                "Benchmark Jobs cannot host nested supervisors");
    }
    const SIZE_T memory = static_cast<SIZE_T>(options.memory_bytes - options.memory_bytes % page);
    JobLimits limits{memory, 0, 0, JobMode::Benchmark};
    if (ancestor) {
        limits = {std::min(memory, ancestor->limits.memory), ancestor->limits.affinity, 0, JobMode::Nested};
        require((available_affinity() & limits.affinity) == limits.affinity,
                "Ancestor Job CPU is unavailable to the supervisor");
    } else if (!options.benchmark) {
        limits = {memory, std::bit_floor(available_affinity()), max_cpu_rate, JobMode::Capped};
    }
    const std::wstring identity = ancestor ? ancestor->name : unique_job_name(options.benchmark);
    Handle job = create_job(ancestor ? nullptr : identity.c_str(), limits);
    std::wstring environment = child_environment(identity, options.benchmark);
    PROCESS_INFORMATION child{};
    ULONGLONG started = 0;
    {
        const std::array<Handle, 3> streams{
            standard_handle(STD_INPUT_HANDLE), standard_handle(STD_OUTPUT_HANDLE),
            standard_handle(STD_ERROR_HANDLE)};
        std::array<HANDLE, 3> inherited{streams[0].get(), streams[1].get(), streams[2].get()};
        HANDLE assigned_job = job.get();
        AttributeList attributes;
        attributes.set(PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited.data(), sizeof(inherited));
        attributes.set(PROC_THREAD_ATTRIBUTE_JOB_LIST, &assigned_job, sizeof(assigned_job));
        STARTUPINFOEXW startup{};
        startup.StartupInfo.cb = sizeof(startup);
        startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        startup.StartupInfo.hStdInput = inherited[0];
        startup.StartupInfo.hStdOutput = inherited[1];
        startup.StartupInfo.hStdError = inherited[2];
        startup.lpAttributeList = attributes.get();
        started = GetTickCount64();
        if (!CreateProcessW(nullptr, arguments.data(), nullptr, nullptr, TRUE,
                            CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT |
                                (options.benchmark ? NORMAL_PRIORITY_CLASS : BELOW_NORMAL_PRIORITY_CLASS),
                            environment.data(), nullptr, &startup.StartupInfo, &child)) {
            windows_error("CreateProcessW(suspended bounded command)");
        }
    }
    Handle process(child.hProcess);
    Handle thread(child.hThread);
    try {
        verify_membership(process.get(), job.get());
        const JobLimits actual = query_limits(job.get(), limits.mode);
        require(actual.memory == limits.memory && actual.affinity == limits.affinity &&
                    actual.cpu_rate == limits.cpu_rate,
                "Assigned Job limits did not survive query verification");
        const DWORD suspended = ResumeThread(thread.get());
        if (suspended == static_cast<DWORD>(-1)) {
            windows_error("ResumeThread");
        }
        require(suspended == 1, "Child primary thread had an unexpected suspend count");
        thread.close();
        const DWORD wait = WaitForSingleObject(process.get(), remaining_time(started, timeout_ms));
        if (wait == WAIT_FAILED) {
            windows_error("WaitForSingleObject(bounded command)");
        }
        require(wait == WAIT_OBJECT_0 || wait == WAIT_TIMEOUT,
                "Unexpected wait result for bounded command");
        DWORD result = 124;
        if (wait == WAIT_OBJECT_0 && !GetExitCodeProcess(process.get(), &result)) {
            windows_error("GetExitCodeProcess");
        }
        terminate_and_wait(job.get(), process.get(), result);
        job.close();
        process.close();
        return result;
    } catch (...) {
        TerminateJobObject(job.get(), 125);
        TerminateProcess(process.get(), 125);
        job.reset();
        WaitForSingleObject(process.get(), cleanup_timeout_ms);
        throw;
    }
}

}
