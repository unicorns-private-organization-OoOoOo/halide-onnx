#include "test_support.h"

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
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <span>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using halide_onnx::tests::require;
using halide_onnx::tests::TempDirectory;
using halide_onnx::tests::TestSuite;

constexpr wchar_t job_variable[] = L"HALIDE_ONNX_JOB_NAME";
constexpr DWORD required_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_PRIORITY_CLASS |
                                 JOB_OBJECT_LIMIT_AFFINITY | JOB_OBJECT_LIMIT_JOB_MEMORY;
constexpr DWORD breakaway_flags = JOB_OBJECT_LIMIT_BREAKAWAY_OK | JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK;
constexpr DWORD cpu_hard_cap = JOB_OBJECT_CPU_RATE_CONTROL_ENABLE | JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP;
constexpr std::uint64_t mib = 1ull << 20;
constexpr std::uint64_t max_memory = 4'000'000'000;
constexpr DWORD bounded_wait_ms = 120000;
constexpr DWORD allocation_refused = 3;
constexpr DWORD worker_failure = 99;

[[noreturn]] void windows_error(const char* operation, DWORD error = GetLastError()) {
    throw std::system_error(static_cast<int>(error), std::system_category(), operation);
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

private:
    HANDLE value_;
};

struct EnvironmentDeleter {
    void operator()(wchar_t* value) const noexcept { FreeEnvironmentStringsW(value); }
};

struct JobInfo {
    DWORD flags;
    std::uint64_t memory;
    DWORD priority;
    std::uint64_t affinity;
    DWORD cpu_flags;
    DWORD cpu_rate;
};

struct Protective {
    std::wstring name;
    JobInfo info;
};

struct Context {
    fs::path supervisor;
    fs::path compiler;
    fs::path self;
    Protective protective;
};

using Report = std::map<std::string, std::uint64_t>;

std::string narrow(std::wstring_view text) {
    if (text.empty()) {
        return {};
    }
    const int length = WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()),
                                           nullptr, 0, nullptr, nullptr);
    std::string result(static_cast<std::size_t>(std::max(length, 0)), '\0');
    WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), result.data(), length,
                        nullptr, nullptr);
    return result;
}

std::optional<std::wstring> environment_variable(const wchar_t* name) {
    SetLastError(ERROR_SUCCESS);
    const DWORD size = GetEnvironmentVariableW(name, nullptr, 0);
    if (size == 0) {
        const DWORD error = GetLastError();
        if (error == ERROR_ENVVAR_NOT_FOUND) {
            return std::nullopt;
        }
        if (error != ERROR_SUCCESS) {
            windows_error("GetEnvironmentVariableW", error);
        }
        return std::wstring();
    }
    std::wstring value(size, L'\0');
    const DWORD length = GetEnvironmentVariableW(name, value.data(), size);
    if (length == 0 || length >= size) {
        windows_error("GetEnvironmentVariableW");
    }
    value.resize(length);
    return value;
}

fs::path module_path() {
    std::wstring buffer(MAX_PATH, L'\0');
    for (;;) {
        const DWORD length = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (length == 0) {
            windows_error("GetModuleFileNameW");
        }
        if (length < buffer.size()) {
            buffer.resize(length);
            return buffer;
        }
        buffer.resize(buffer.size() * 2);
    }
}

std::uint64_t page_size() {
    SYSTEM_INFO system{};
    GetSystemInfo(&system);
    return system.dwPageSize;
}

std::wstring unique_name(std::wstring_view tag) {
    static std::atomic<std::uint64_t> sequence{0};
    return L"Local\\halide-onnx-test-" + std::wstring(tag) + L"-" + std::to_wstring(GetCurrentProcessId()) +
           L"-" + std::to_wstring(GetTickCount64()) + L"-" + std::to_wstring(sequence.fetch_add(1));
}

JobInfo query_job(HANDLE job) {
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    if (!QueryInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof(limits), nullptr)) {
        windows_error("QueryInformationJobObject(extended)");
    }
    JOBOBJECT_CPU_RATE_CONTROL_INFORMATION cpu{};
    if (!QueryInformationJobObject(job, JobObjectCpuRateControlInformation, &cpu, sizeof(cpu), nullptr)) {
        windows_error("QueryInformationJobObject(cpu-rate)");
    }
    const auto& basic = limits.BasicLimitInformation;
    return {basic.LimitFlags, limits.JobMemoryLimit, basic.PriorityClass, basic.Affinity, cpu.ControlFlags,
            (cpu.ControlFlags & JOB_OBJECT_CPU_RATE_CONTROL_ENABLE) ? cpu.CpuRate : 0};
}

Handle open_job(const std::wstring& name) {
    Handle job(OpenJobObjectW(JOB_OBJECT_QUERY, FALSE, name.c_str()));
    if (!job) {
        windows_error("OpenJobObjectW");
    }
    return job;
}

bool member(HANDLE process, HANDLE job) {
    BOOL result = FALSE;
    if (!IsProcessInJob(process, job, &result)) {
        windows_error("IsProcessInJob");
    }
    return result != FALSE;
}

bool in_protective(HANDLE process, const std::wstring& protective) {
    const Handle job = open_job(protective);
    return member(process, job.get());
}

bool single_cpu(std::uint64_t affinity) {
    return std::has_single_bit(affinity);
}

std::wstring quote(std::wstring_view argument) {
    if (!argument.empty() && argument.find_first_of(L" \t\n\v\"") == std::wstring_view::npos) {
        return std::wstring(argument);
    }
    std::wstring result = L"\"";
    std::size_t slashes = 0;
    for (const wchar_t character : argument) {
        if (character == L'\\') {
            ++slashes;
            continue;
        }
        result.append(character == L'"' ? slashes * 2 + 1 : slashes, L'\\');
        result.push_back(character);
        slashes = 0;
    }
    result.append(slashes * 2, L'\\');
    result.push_back(L'"');
    return result;
}

std::wstring command_line(const std::vector<std::wstring>& command) {
    std::wstring result;
    for (const auto& argument : command) {
        if (!result.empty()) {
            result.push_back(L' ');
        }
        result += quote(argument);
    }
    return result;
}

std::wstring_view entry_name(std::wstring_view entry) {
    return entry.substr(0, entry.find(L'=', 1));
}

bool same_name(std::wstring_view left, std::wstring_view right) {
    return CompareStringOrdinal(left.data(), static_cast<int>(left.size()), right.data(),
                                static_cast<int>(right.size()), TRUE) == CSTR_EQUAL;
}

std::wstring environment_block(std::optional<std::wstring_view> identity) {
    std::unique_ptr<wchar_t, EnvironmentDeleter> inherited(GetEnvironmentStringsW());
    if (!inherited) {
        windows_error("GetEnvironmentStringsW");
    }
    std::vector<std::wstring> entries;
    for (const wchar_t* entry = inherited.get(); *entry; entry += std::wcslen(entry) + 1) {
        if (!same_name(entry_name(entry), job_variable)) {
            entries.emplace_back(entry);
        }
    }
    if (identity) {
        entries.push_back(std::wstring(job_variable) + L"=" + std::wstring(*identity));
    }
    std::sort(entries.begin(), entries.end(), [](const std::wstring& left, const std::wstring& right) {
        const auto a = entry_name(left);
        const auto b = entry_name(right);
        return CompareStringOrdinal(a.data(), static_cast<int>(a.size()), b.data(), static_cast<int>(b.size()),
                                    TRUE) == CSTR_LESS_THAN;
    });
    std::wstring block;
    for (const auto& entry : entries) {
        block += entry;
        block.push_back(L'\0');
    }
    block.push_back(L'\0');
    return block;
}

Handle inheritable_null() {
    SECURITY_ATTRIBUTES security{sizeof(security), nullptr, TRUE};
    Handle null(CreateFileW(L"NUL", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &security,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr));
    if (!null) {
        windows_error("CreateFileW(NUL)");
    }
    return null;
}

struct Pipe {
    Handle read;
    Handle write;
};

Pipe make_pipe() {
    SECURITY_ATTRIBUTES security{sizeof(security), nullptr, TRUE};
    HANDLE read = nullptr;
    HANDLE write = nullptr;
    if (!CreatePipe(&read, &write, &security, 1 << 20)) {
        windows_error("CreatePipe");
    }
    Pipe pipe{Handle(read), Handle(write)};
    if (!SetHandleInformation(pipe.read.get(), HANDLE_FLAG_INHERIT, 0)) {
        windows_error("SetHandleInformation");
    }
    return pipe;
}

std::string drain(HANDLE pipe) {
    std::string result;
    for (;;) {
        DWORD available = 0;
        if (!PeekNamedPipe(pipe, nullptr, 0, nullptr, &available, nullptr) || available == 0) {
            return result;
        }
        const std::size_t offset = result.size();
        result.resize(offset + available);
        DWORD read = 0;
        if (!ReadFile(pipe, result.data() + offset, available, &read, nullptr)) {
            result.resize(offset);
            return result;
        }
        result.resize(offset + read);
    }
}

class AttributeList {
public:
    explicit AttributeList(std::span<HANDLE> handles) {
        SIZE_T size = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
        storage_ = std::make_unique_for_overwrite<std::byte[]>(size);
        auto* list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage_.get());
        if (!InitializeProcThreadAttributeList(list, 1, 0, &size)) {
            windows_error("InitializeProcThreadAttributeList");
        }
        list_ = list;
        if (!UpdateProcThreadAttribute(list_, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handles.data(),
                                       handles.size_bytes(), nullptr, nullptr)) {
            windows_error("UpdateProcThreadAttribute");
        }
    }
    ~AttributeList() noexcept {
        if (list_) {
            DeleteProcThreadAttributeList(list_);
        }
    }
    AttributeList(const AttributeList&) = delete;
    AttributeList& operator=(const AttributeList&) = delete;
    LPPROC_THREAD_ATTRIBUTE_LIST get() const noexcept { return list_; }

private:
    std::unique_ptr<std::byte[]> storage_;
    LPPROC_THREAD_ATTRIBUTE_LIST list_ = nullptr;
};

struct Result {
    DWORD status;
    std::string output;
    std::string error;
};

DWORD wait_exit(HANDLE process, std::string_view what) {
    const DWORD wait = WaitForSingleObject(process, bounded_wait_ms);
    if (wait == WAIT_FAILED) {
        windows_error("WaitForSingleObject");
    }
    require(wait == WAIT_OBJECT_0, std::string(what) + " did not exit within the bounded wait");
    DWORD status = 0;
    if (!GetExitCodeProcess(process, &status)) {
        windows_error("GetExitCodeProcess");
    }
    return status;
}

bool alive(HANDLE process) {
    const DWORD wait = WaitForSingleObject(process, 0);
    if (wait == WAIT_FAILED) {
        windows_error("WaitForSingleObject");
    }
    return wait == WAIT_TIMEOUT;
}

class ProcessGroup {
public:
    explicit ProcessGroup(const std::wstring& protective) : protective_(protective), job_(CreateJobObjectW(nullptr, nullptr)) {
        if (!job_) {
            windows_error("CreateJobObjectW(test group)");
        }
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (!SetInformationJobObject(job_.get(), JobObjectExtendedLimitInformation, &limits, sizeof(limits))) {
            windows_error("SetInformationJobObject(test group)");
        }
    }
    ~ProcessGroup() noexcept { TerminateJobObject(job_.get(), 1); }
    ProcessGroup(const ProcessGroup&) = delete;
    ProcessGroup& operator=(const ProcessGroup&) = delete;

    HANDLE job() const noexcept { return job_.get(); }

    Handle start(const std::vector<std::wstring>& command, const std::optional<std::wstring>& environment,
                 HANDLE output = nullptr, HANDLE error = nullptr) {
        const Handle null = inheritable_null();
        std::array<HANDLE, 3> streams{null.get(), output ? output : null.get(), error ? error : null.get()};
        std::vector<HANDLE> unique(streams.begin(), streams.end());
        std::sort(unique.begin(), unique.end());
        unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
        AttributeList attributes(unique);
        STARTUPINFOEXW startup{};
        startup.StartupInfo.cb = sizeof(startup);
        startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        startup.StartupInfo.hStdInput = streams[0];
        startup.StartupInfo.hStdOutput = streams[1];
        startup.StartupInfo.hStdError = streams[2];
        startup.lpAttributeList = attributes.get();
        std::wstring arguments = command_line(command);
        std::wstring block = environment.value_or(std::wstring());
        PROCESS_INFORMATION created{};
        if (!CreateProcessW(nullptr, arguments.data(), nullptr, nullptr, TRUE,
                            CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT |
                                CREATE_NO_WINDOW,
                            environment ? block.data() : nullptr, nullptr, &startup.StartupInfo, &created)) {
            windows_error("CreateProcessW(test child)");
        }
        Handle process(created.hProcess);
        const Handle thread(created.hThread);
        try {
            if (!AssignProcessToJobObject(job_.get(), process.get())) {
                windows_error("AssignProcessToJobObject(test group)");
            }
            require(member(process.get(), job_.get()), "child is not owned by the test group job");
            require(in_protective(process.get(), protective_), "child is outside the protective Job");
            require(ResumeThread(thread.get()) == 1, "child resume failed");
        } catch (...) {
            TerminateProcess(process.get(), 1);
            WaitForSingleObject(process.get(), bounded_wait_ms);
            throw;
        }
        return process;
    }

    Result run(const std::vector<std::wstring>& command, const std::optional<std::wstring>& environment) {
        Pipe output = make_pipe();
        Pipe error = make_pipe();
        const Handle process = start(command, environment, output.write.get(), error.write.get());
        output.write.reset();
        error.write.reset();
        Result result{wait_exit(process.get(), narrow(command_line(command))), {}, {}};
        result.output = drain(output.read.get());
        result.error = drain(error.read.get());
        return result;
    }

    void owned(HANDLE process) const {
        require(member(process, job_.get()), "process is not owned by this test's job");
    }

private:
    const std::wstring& protective_;
    Handle job_;
};

class Event {
public:
    Event() : name_(unique_name(L"ready")) {
        SetLastError(ERROR_SUCCESS);
        handle_ = Handle(CreateEventW(nullptr, TRUE, FALSE, name_.c_str()));
        const DWORD error = GetLastError();
        if (!handle_ || error == ERROR_ALREADY_EXISTS) {
            windows_error("CreateEventW", handle_ ? ERROR_ALREADY_EXISTS : error);
        }
    }
    const std::wstring& name() const noexcept { return name_; }
    HANDLE get() const noexcept { return handle_.get(); }

private:
    std::wstring name_;
    Handle handle_;
};

void await_ready(const Event& event, std::initializer_list<HANDLE> watched, std::string_view what) {
    std::vector<HANDLE> handles{event.get()};
    handles.insert(handles.end(), watched.begin(), watched.end());
    const DWORD wait = WaitForMultipleObjects(static_cast<DWORD>(handles.size()), handles.data(), FALSE,
                                              bounded_wait_ms);
    if (wait == WAIT_FAILED) {
        windows_error("WaitForMultipleObjects");
    }
    require(wait == WAIT_OBJECT_0, std::string(what) + " did not become ready before its owner exited or the wait bound");
}

Report read_report(const fs::path& path) {
    std::ifstream file(path);
    require(file.good(), "missing worker report " + narrow(path.native()));
    Report report;
    std::string key;
    std::uint64_t value = 0;
    while (file >> key >> value) {
        report[key] = value;
    }
    require(!report.empty(), "empty worker report " + narrow(path.native()));
    return report;
}

std::uint64_t value(const Report& report, const std::string& key) {
    const auto found = report.find(key);
    require(found != report.end(), "worker report lacks " + key);
    return found->second;
}

Handle adopt(const Report& report, const std::string& prefix, const ProcessGroup& group) {
    Handle process(reinterpret_cast<HANDLE>(static_cast<std::uintptr_t>(value(report, prefix + "_handle"))));
    require(static_cast<bool>(process) && GetProcessId(process.get()) == value(report, prefix + "_pid"),
            "published handle does not identify the reported " + prefix + " process");
    group.owned(process.get());
    return process;
}

std::string failure(const Result& result) {
    return "status " + std::to_string(result.status) + ", stderr: " + result.error;
}

void write_report(const fs::path& path, const Report& report) {
    std::ofstream file(path, std::ios::trunc);
    for (const auto& [key, number] : report) {
        file << key << ' ' << number << '\n';
    }
    file.close();
    if (!file) {
        throw std::runtime_error("cannot write worker report");
    }
}

Handle spawn_plain(const std::vector<std::wstring>& command) {
    std::wstring arguments = command_line(command);
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION created{};
    if (!CreateProcessW(nullptr, arguments.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &startup,
                        &created)) {
        windows_error("CreateProcessW(worker child)");
    }
    CloseHandle(created.hThread);
    return Handle(created.hProcess);
}

DWORD run_plain(const std::vector<std::wstring>& command) {
    const Handle process = spawn_plain(command);
    if (WaitForSingleObject(process.get(), bounded_wait_ms) != WAIT_OBJECT_0) {
        TerminateProcess(process.get(), 1);
        WaitForSingleObject(process.get(), bounded_wait_ms);
        throw std::runtime_error("worker child did not exit within the bounded wait");
    }
    DWORD status = 0;
    if (!GetExitCodeProcess(process.get(), &status)) {
        windows_error("GetExitCodeProcess");
    }
    return status;
}

[[noreturn]] void sleep_until_killed() {
    for (;;) {
        Sleep(INFINITE);
    }
}

std::uint64_t publish(HANDLE test, HANDLE source, DWORD access) {
    HANDLE duplicate = nullptr;
    if (!DuplicateHandle(GetCurrentProcess(), source, test, &duplicate, access, FALSE, 0)) {
        windows_error("DuplicateHandle(publish)");
    }
    return reinterpret_cast<std::uintptr_t>(duplicate);
}

void signal(const wchar_t* name) {
    const Handle event(OpenEventW(EVENT_MODIFY_STATE, FALSE, name));
    if (!event) {
        windows_error("OpenEventW");
    }
    if (!SetEvent(event.get())) {
        windows_error("SetEvent");
    }
}

DWORD parse_number(const wchar_t* text) {
    wchar_t* end = nullptr;
    const unsigned long number = std::wcstoul(text, &end, 10);
    if (!*text || *end) {
        throw std::invalid_argument("worker expected a decimal number");
    }
    return static_cast<DWORD>(number);
}

Handle open_test_process(const wchar_t* pid) {
    Handle test(OpenProcess(PROCESS_DUP_HANDLE, FALSE, parse_number(pid)));
    if (!test) {
        windows_error("OpenProcess(test)");
    }
    return test;
}

constexpr DWORD observe_access = SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION;

int worker_tree(wchar_t** argv) {
    const Handle child = spawn_plain({module_path().native(), L"--worker-sleep"});
    try {
        const Handle test = open_test_process(argv[2]);
        Report report;
        report["self_handle"] = publish(test.get(), GetCurrentProcess(), observe_access);
        report["self_pid"] = GetCurrentProcessId();
        report["child_handle"] = publish(test.get(), child.get(), observe_access);
        report["child_pid"] = GetProcessId(child.get());
        write_report(argv[4], report);
        signal(argv[3]);
    } catch (...) {
        TerminateProcess(child.get(), 1);
        throw;
    }
    sleep_until_killed();
}

int worker_nest(wchar_t** argv) {
    const Handle inner = spawn_plain({argv[5], L"--", module_path().native(), L"--worker-tree", argv[2],
                                      argv[6], argv[7]});
    try {
        const Handle test = open_test_process(argv[2]);
        Report report;
        report["self_handle"] = publish(test.get(), GetCurrentProcess(), observe_access);
        report["self_pid"] = GetCurrentProcessId();
        report["child_handle"] = publish(test.get(), inner.get(), observe_access | PROCESS_TERMINATE);
        report["child_pid"] = GetProcessId(inner.get());
        write_report(argv[4], report);
        signal(argv[3]);
    } catch (...) {
        TerminateProcess(inner.get(), 1);
        throw;
    }
    sleep_until_killed();
}

int worker_query(wchar_t** argv) {
    const auto name = environment_variable(job_variable);
    if (!name) {
        throw std::runtime_error("worker has no inherited Job identity");
    }
    Handle job = open_job(*name);
    Report report;
    report["in_named"] = member(GetCurrentProcess(), job.get()) ? 1 : 0;
    const JobInfo named = query_job(job.get());
    job.reset();
    const JobInfo inner = query_job(nullptr);
    const std::array<std::pair<std::string, JobInfo>, 2> jobs{std::pair{std::string("named"), named},
                                                              std::pair{std::string("inner"), inner}};
    for (const auto& [prefix, info] : jobs) {
        report[prefix + "_flags"] = info.flags;
        report[prefix + "_memory"] = info.memory;
        report[prefix + "_priority"] = info.priority;
        report[prefix + "_affinity"] = info.affinity;
        report[prefix + "_cpu_flags"] = info.cpu_flags;
        report[prefix + "_cpu_rate"] = info.cpu_rate;
    }
    report["process_priority"] = GetPriorityClass(GetCurrentProcess());
    bool threads = environment_variable(L"HL_DEBUG_AUTOSCHEDULE") == std::optional<std::wstring>(L"0");
    for (const wchar_t* variable : {L"HL_NUM_THREADS", L"OMP_NUM_THREADS", L"OPENBLAS_NUM_THREADS", L"MKL_NUM_THREADS"}) {
        threads = threads && environment_variable(variable) == std::optional<std::wstring>(L"1");
    }
    report["thread_environment"] = threads ? 1 : 0;
    write_report(argv[2], report);
    return 0;
}

int worker_memory() {
    void* block = VirtualAlloc(nullptr, 64 * mib, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!block) {
        std::fprintf(stderr, "worker could not commit its own 64 MiB block\n");
        return 10;
    }
    const std::wstring self = module_path().native();
    const DWORD collective = run_plain({self, L"--worker-alloc"});
    VirtualFree(block, 0, MEM_RELEASE);
    if (collective != allocation_refused) {
        std::fprintf(stderr, "child 64 MiB allocation beside the worker block returned %lu\n", collective);
        return 11;
    }
    const DWORD alone = run_plain({self, L"--worker-alloc"});
    if (alone != 0) {
        std::fprintf(stderr, "child 64 MiB allocation after release returned %lu\n", alone);
        return 12;
    }
    return 0;
}

int worker_args(int argc, wchar_t** argv) {
    std::vector<std::wstring> values{module_path().native()};
    for (int index = 4; index < argc; ++index) {
        values.emplace_back(argv[index]);
    }
    std::vector<std::byte> bytes;
    for (const auto& text : values) {
        const auto count = static_cast<std::uint32_t>(text.size());
        const auto* prefix = reinterpret_cast<const std::byte*>(&count);
        bytes.insert(bytes.end(), prefix, prefix + sizeof(count));
        const auto* data = reinterpret_cast<const std::byte*>(text.data());
        bytes.insert(bytes.end(), data, data + text.size() * sizeof(wchar_t));
    }
    halide_onnx::tests::write_binary(argv[2], bytes);
    return static_cast<int>(parse_number(argv[3]));
}

int worker(int argc, wchar_t** argv) {
    try {
        const std::wstring_view mode(argv[1]);
        if (mode == L"--worker-sleep" && argc == 2) {
            sleep_until_killed();
        }
        if (mode == L"--worker-alloc" && argc == 2) {
            return VirtualAlloc(nullptr, 64 * mib, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) ? 0 : allocation_refused;
        }
        if (mode == L"--worker-memory" && argc == 2) {
            return worker_memory();
        }
        if (mode == L"--worker-query" && argc == 3) {
            return worker_query(argv);
        }
        if (mode == L"--worker-args" && argc >= 4) {
            return worker_args(argc, argv);
        }
        if (mode == L"--worker-tree" && argc == 5) {
            return worker_tree(argv);
        }
        if (mode == L"--worker-nest" && argc == 8) {
            return worker_nest(argv);
        }
        std::fprintf(stderr, "unknown worker mode\n");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "worker failure: %s\n", error.what());
    }
    return static_cast<int>(worker_failure);
}

Protective verify_protective() {
    const auto name = environment_variable(job_variable);
    require(name && !name->empty(), "test must run under halide_onnx_bounded_run: HALIDE_ONNX_JOB_NAME is missing");
    Handle job = open_job(*name);
    require(member(GetCurrentProcess(), job.get()), "test process is not inside its protective Job");
    const JobInfo info = query_job(job.get());
    job.reset();
    require((info.flags & required_flags) == required_flags && !(info.flags & breakaway_flags),
            "protective Job lacks kill/priority/affinity/memory limits or allows breakaway");
    require(info.memory > 0 && info.memory <= max_memory, "protective Job memory limit is out of range");
    require(info.priority == BELOW_NORMAL_PRIORITY_CLASS, "protective Job priority is not below normal");
    require(single_cpu(info.affinity), "protective Job does not select one logical CPU");
    require(info.cpu_flags == cpu_hard_cap && info.cpu_rate > 0 && info.cpu_rate <= 1000,
            "protective Job lacks the hard CPU cap");
    return {*name, info};
}

std::wstring number(std::uint64_t value) {
    return std::to_wstring(value);
}

std::uint64_t rounded(std::uint64_t bytes) {
    return bytes - bytes % page_size();
}

void require_limits(const Report& report, const std::string& prefix) {
    const auto flags = value(report, prefix + "_flags");
    require((flags & required_flags) == required_flags && !(flags & breakaway_flags),
            prefix + " Job lacks required flags or allows breakaway");
    require(value(report, prefix + "_priority") == BELOW_NORMAL_PRIORITY_CLASS, prefix + " Job priority is not below normal");
    require(single_cpu(value(report, prefix + "_affinity")), prefix + " Job affinity is not one CPU");
}

Report query(const Context& context, const std::vector<std::wstring>& prefix, std::optional<std::wstring> environment) {
    TempDirectory temp("bounded_query");
    const fs::path report = temp.file("query report.txt");
    std::vector<std::wstring> command = prefix;
    command.insert(command.end(), {context.self.native(), L"--worker-query", report.native()});
    ProcessGroup group(context.protective.name);
    const Result result = group.run(command, environment);
    require(result.status == 0, "query worker failed: " + failure(result));
    return read_report(report);
}

void test_root_limits(const Context& context) {
    const std::uint64_t requested = 100 * mib + 123;
    const Report report = query(context, {context.supervisor.native(), L"--memory-bytes", number(requested), L"--"},
                                environment_block(std::nullopt));
    require(value(report, "in_named") == 1, "worker is not in the named root Job");
    require_limits(report, "named");
    require(value(report, "named_memory") == rounded(requested), "root Job memory was not rounded down to page size");
    require(value(report, "named_affinity") == context.protective.info.affinity, "root Job affinity is not the available CPU");
    require(value(report, "named_cpu_flags") == cpu_hard_cap && value(report, "named_cpu_rate") == 1000,
            "root Job CPU hard cap is not ENABLE|HARD_CAP at rate 1000");
    require(value(report, "inner_memory") == rounded(requested) && value(report, "inner_cpu_flags") == cpu_hard_cap,
            "worker's immediate Job is not the named root Job");
    require(value(report, "process_priority") == BELOW_NORMAL_PRIORITY_CLASS, "worker priority is not below normal");
    require(value(report, "thread_environment") == 1, "thread-count environment overrides are missing");
}

void test_nested_under_protective(const Context& context) {
    const std::uint64_t requested = 96 * mib + 123;
    const Report report = query(context, {context.supervisor.native(), L"--memory-bytes", number(requested), L"--"},
                                std::nullopt);
    const JobInfo& ancestor = context.protective.info;
    require(value(report, "in_named") == 1, "worker is not in the inherited ancestor Job");
    require(value(report, "named_cpu_flags") == cpu_hard_cap && value(report, "named_cpu_rate") == ancestor.cpu_rate &&
                value(report, "named_memory") == ancestor.memory,
            "ancestor Job limits changed");
    require_limits(report, "inner");
    require(value(report, "inner_cpu_flags") == 0 && value(report, "inner_cpu_rate") == 0,
            "private Job multiplies the ancestor CPU quota");
    require(value(report, "inner_memory") == std::min(rounded(requested), ancestor.memory),
            "private Job memory is not the smaller requested/ancestor limit");
    require(value(report, "inner_affinity") == ancestor.affinity, "private Job affinity differs from the ancestor");
    require(value(report, "thread_environment") == 1, "thread-count environment overrides are missing");
}

void test_nested_supervisors(const Context& context) {
    const std::array<std::pair<std::uint64_t, std::uint64_t>, 2> cases{
        std::pair{200 * mib, 96 * mib + 5}, std::pair{96 * mib, max_memory}};
    for (const auto& [outer, inner] : cases) {
        const Report report = query(context,
                                    {context.supervisor.native(), L"--memory-bytes", number(outer), L"--",
                                     context.supervisor.native(), L"--memory-bytes", number(inner), L"--"},
                                    environment_block(std::nullopt));
        require(value(report, "named_cpu_flags") == cpu_hard_cap && value(report, "named_cpu_rate") == 1000 &&
                    value(report, "named_memory") == rounded(outer),
                "outer root Job limits changed");
        require_limits(report, "inner");
        require(value(report, "inner_cpu_flags") == 0 && value(report, "inner_cpu_rate") == 0,
                "nested supervisor multiplied the ancestor CPU quota");
        require(value(report, "inner_memory") == std::min(rounded(outer), rounded(inner)),
                "nested Job memory is not the smaller limit");
        require(value(report, "inner_affinity") == value(report, "named_affinity"), "nested Job affinity differs");
    }
}

void test_memory(const Context& context) {
    ProcessGroup group(context.protective.name);
    const Result result = group.run({context.supervisor.native(), L"--memory-bytes", number(128 * mib), L"--",
                                     context.self.native(), L"--worker-memory"},
                                    std::nullopt);
    require(result.status == 0, "128 MiB collective memory check failed: " + failure(result));
}

void test_timeout(const Context& context) {
    ProcessGroup group(context.protective.name);
    const Result result = group.run({context.supervisor.native(), L"--timeout-seconds", L"1", L"--",
                                     context.self.native(), L"--worker-sleep"},
                                    std::nullopt);
    require(result.status == 124, "timeout did not return 124: " + failure(result));
}

void test_benchmark_mode(const Context& context) {
    const std::uint64_t requested = 100 * mib + 123;
    const Report report = query(
        context, {context.supervisor.native(), L"--benchmark", L"--memory-bytes", number(requested), L"--"},
        environment_block(std::nullopt));
    require(value(report, "in_named") == 1, "worker is not in the named benchmark Job");
    require(value(report, "named_memory") == rounded(requested), "benchmark Job memory was not enforced");
    require(value(report, "named_cpu_flags") == 0 && value(report, "named_cpu_rate") == 0,
            "benchmark Job applied a CPU cap");
    require((value(report, "named_flags") & (JOB_OBJECT_LIMIT_AFFINITY | JOB_OBJECT_LIMIT_PRIORITY_CLASS)) == 0,
            "benchmark Job restricted affinity or priority");

    TempDirectory temp("bounded_benchmark");
    const fs::path marker = temp.file("marker.bin");
    ProcessGroup group(context.protective.name);
    const Result nested = group.run({context.supervisor.native(), L"--benchmark", L"--", context.self.native(),
                                     L"--worker-args", marker.native(), L"0"},
                                    std::nullopt);
    require(nested.status == 125 && !fs::exists(marker), "benchmark mode inside a bounded Job was not refused");
    const Result hosted = group.run({context.supervisor.native(), L"--benchmark", L"--", context.supervisor.native(),
                                     L"--", context.self.native(), L"--worker-args", marker.native(), L"0"},
                                    environment_block(std::nullopt));
    require(hosted.status == 125 && !fs::exists(marker), "a benchmark Job hosted a nested supervisor");
}

void test_arguments(const Context& context) {
    TempDirectory temp("bounded_args");
    const fs::path program_directory = temp.file("program dir with spaces");
    const fs::path report_directory = temp.file("report dir with spaces");
    fs::create_directories(program_directory);
    fs::create_directories(report_directory);
    const fs::path program = program_directory / L"bounded worker.exe";
    fs::copy_file(context.self, program);
    const fs::path report = report_directory / L"argument report.bin";
    const std::vector<std::wstring> arguments{
        L"", L"plain", L"two words", L"tab\there", L"quote\"inside", L"trailing backslash\\",
        L"back\\\\\"slash", L"C:\\dir with spaces\\", L"\\\\server\\share\\a b", L"\u00e9t\u00e9 \u4e2d"};
    std::vector<std::wstring> command{context.supervisor.native(), L"--", program.native(), L"--worker-args",
                                      report.native(), L"70000"};
    command.insert(command.end(), arguments.begin(), arguments.end());
    ProcessGroup group(context.protective.name);
    const Result result = group.run(command, std::nullopt);
    require(result.status == 70000, "child exit status was not preserved: " + failure(result));
    const auto bytes = halide_onnx::tests::read_binary(report);
    std::vector<std::wstring> received;
    for (std::size_t offset = 0; offset < bytes.size();) {
        std::uint32_t count = 0;
        require(bytes.size() - offset >= sizeof(count), "truncated argument report");
        std::memcpy(&count, bytes.data() + offset, sizeof(count));
        offset += sizeof(count);
        require(bytes.size() - offset >= count * sizeof(wchar_t), "truncated argument report");
        std::wstring text(count, L'\0');
        std::memcpy(text.data(), bytes.data() + offset, count * sizeof(wchar_t));
        offset += count * sizeof(wchar_t);
        received.push_back(std::move(text));
    }
    require(!received.empty() && fs::equivalent(received.front(), program),
            "the program path with spaces was not the executed image");
    require(std::equal(received.begin() + 1, received.end(), arguments.begin(), arguments.end()),
            "arguments were not forwarded exactly");
}

void test_supervisor_identity(const Context& context) {
    TempDirectory temp("bounded_identity");
    const fs::path marker = temp.file("marker.bin");
    const std::vector<std::wstring> command{context.supervisor.native(), L"--", context.self.native(),
                                            L"--worker-args", marker.native(), L"0"};
    ProcessGroup group(context.protective.name);
    const std::wstring nonmember_name = unique_name(L"nonmember");
    const Handle nonmember(CreateJobObjectW(nullptr, nonmember_name.c_str()));
    if (!nonmember) {
        windows_error("CreateJobObjectW(nonmember)");
    }
    for (const auto& environment : {environment_block(unique_name(L"missing")), environment_block(nonmember_name)}) {
        const Result result = group.run(command, environment);
        require(result.status == 125 && result.error.find("halide_onnx_bounded_run") != std::string::npos,
                "invalid inherited identity was not refused: " + failure(result));
        require(!fs::exists(marker), "command ran despite an invalid inherited identity");
    }
    std::vector<std::wstring> oversize{context.supervisor.native(), L"--memory-bytes", L"4000000001"};
    oversize.insert(oversize.end(), command.begin() + 1, command.end());
    const Result rejected = group.run(oversize, std::nullopt);
    require(rejected.status == 125 && !fs::exists(marker), "oversized memory request was not refused");
    const Result accepted = group.run(command, std::nullopt);
    require(accepted.status == 0 && fs::exists(marker), "valid identity control failed: " + failure(accepted));
}

void test_compiler_identity(const Context& context) {
    TempDirectory temp("bounded_aot");
    const fs::path output = temp.file("aot output");
    const std::vector<std::wstring> command{context.compiler.native(), L"--emit-runtime", L"--cuda-capability",
                                            L"75", L"--output-dir", output.native()};
    ProcessGroup group(context.protective.name);
    const std::wstring nonmember_name = unique_name(L"aot-nonmember");
    const Handle nonmember(CreateJobObjectW(nullptr, nonmember_name.c_str()));
    if (!nonmember) {
        windows_error("CreateJobObjectW(nonmember)");
    }
    const std::array<std::pair<std::wstring, std::string>, 3> cases{
        std::pair{environment_block(std::nullopt), std::string("HALIDE_ONNX_JOB_NAME is required")},
        std::pair{environment_block(unique_name(L"aot-missing")), std::string("OpenJobObjectW")},
        std::pair{environment_block(nonmember_name), std::string("not a member")}};
    for (const auto& [environment, diagnostic] : cases) {
        const Result result = group.run(command, environment);
        require(result.status == 1 && result.error.find(diagnostic) != std::string::npos,
                "compiler accepted a missing/invalid Job identity: " + failure(result));
        require(!fs::exists(output), "compiler produced output without a verified Job");
    }
    const Result help = group.run({context.compiler.native(), L"--help"}, std::nullopt);
    require(help.status == 0 && help.output.find("Usage:") != std::string::npos,
            "compiler --help positive control failed: " + failure(help));
    const Result verified = group.run({context.compiler.native(), L"--unknown-option"}, std::nullopt);
    require(verified.status == 2 && verified.error.find("HALIDE_ONNX_JOB_NAME") == std::string::npos &&
                verified.error.find("Job") == std::string::npos,
            "compiler did not accept the valid protective identity: " + failure(verified));
    require(!fs::exists(output), "compiler produced unexpected output");
}

void test_supervisor_death(const Context& context) {
    TempDirectory temp("bounded_death");
    const fs::path report = temp.file("tree report.txt");
    const Event ready;
    ProcessGroup group(context.protective.name);
    const Handle supervisor = group.start({context.supervisor.native(), L"--", context.self.native(), L"--worker-tree",
                                           number(GetCurrentProcessId()), ready.name(), report.native()},
                                          environment_block(std::nullopt));
    await_ready(ready, {supervisor.get()}, "supervised process tree");
    const Report tree = read_report(report);
    const Handle worker = adopt(tree, "self", group);
    const Handle child = adopt(tree, "child", group);
    require(alive(worker.get()) && alive(child.get()), "ready tree exited early");
    group.owned(supervisor.get());
    if (!TerminateProcess(supervisor.get(), 77)) {
        windows_error("TerminateProcess(owned supervisor)");
    }
    wait_exit(supervisor.get(), "killed supervisor");
    wait_exit(worker.get(), "supervised worker after supervisor death");
    wait_exit(child.get(), "supervised grandchild after supervisor death");
}

void test_nested_supervisor_death(const Context& context) {
    TempDirectory temp("bounded_nested_death");
    const fs::path outer_report = temp.file("nest report.txt");
    const fs::path inner_report = temp.file("tree report.txt");
    const Event outer_ready;
    const Event inner_ready;
    ProcessGroup group(context.protective.name);
    const Handle outer = group.start({context.supervisor.native(), L"--", context.self.native(), L"--worker-nest",
                                      number(GetCurrentProcessId()), outer_ready.name(), outer_report.native(),
                                      context.supervisor.native(), inner_ready.name(), inner_report.native()},
                                     environment_block(std::nullopt));
    await_ready(outer_ready, {outer.get()}, "nesting worker");
    const Report nest = read_report(outer_report);
    const Handle ancestor_worker = adopt(nest, "self", group);
    const Handle inner = adopt(nest, "child", group);
    await_ready(inner_ready, {outer.get(), inner.get()}, "nested supervised tree");
    const Report tree = read_report(inner_report);
    const Handle worker = adopt(tree, "self", group);
    const Handle child = adopt(tree, "child", group);
    if (!TerminateProcess(inner.get(), 77)) {
        windows_error("TerminateProcess(owned nested supervisor)");
    }
    wait_exit(inner.get(), "killed nested supervisor");
    wait_exit(worker.get(), "private-Job worker after nested supervisor death");
    wait_exit(child.get(), "private-Job grandchild after nested supervisor death");
    require(alive(ancestor_worker.get()) && alive(outer.get()),
            "ancestor Job members did not survive the nested supervisor death");
    group.owned(outer.get());
    if (!TerminateProcess(outer.get(), 77)) {
        windows_error("TerminateProcess(owned outer supervisor)");
    }
    wait_exit(outer.get(), "killed outer supervisor");
    wait_exit(ancestor_worker.get(), "ancestor worker after outer supervisor death");
}

template<typename Function>
void run_case(TestSuite& suite, std::string_view name, const Context& context, Function function) {
    try {
        function(context);
        suite.pass();
    } catch (const std::exception& error) {
        suite.fail(name, error.what());
    }
}

}

int wmain(int argc, wchar_t** argv) {
    if (argc >= 2 && std::wstring_view(argv[1]).starts_with(L"--worker-")) {
        return worker(argc, argv);
    }
    Context context;
    try {
        require(argc == 5 && std::wstring_view(argv[1]) == L"--supervisor" && std::wstring_view(argv[3]) == L"--compiler",
                "usage: halide_onnx_test_bounded_run --supervisor ABS --compiler ABS");
        context.supervisor = argv[2];
        context.compiler = argv[4];
        require(context.supervisor.is_absolute() && fs::is_regular_file(context.supervisor) &&
                    context.compiler.is_absolute() && fs::is_regular_file(context.compiler),
                "--supervisor and --compiler must be absolute existing executables");
        context.self = module_path();
        context.protective = verify_protective();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    TestSuite suite;
    run_case(suite, "root_job_limits", context, test_root_limits);
    run_case(suite, "nested_under_protective", context, test_nested_under_protective);
    run_case(suite, "nested_supervisors", context, test_nested_supervisors);
    run_case(suite, "collective_memory", context, test_memory);
    run_case(suite, "timeout_124", context, test_timeout);
    run_case(suite, "benchmark_mode", context, test_benchmark_mode);
    run_case(suite, "arguments_and_status", context, test_arguments);
    run_case(suite, "supervisor_identity", context, test_supervisor_identity);
    run_case(suite, "compiler_identity", context, test_compiler_identity);
    run_case(suite, "supervisor_death", context, test_supervisor_death);
    run_case(suite, "nested_supervisor_death", context, test_nested_supervisor_death);
    return suite.finish();
}
