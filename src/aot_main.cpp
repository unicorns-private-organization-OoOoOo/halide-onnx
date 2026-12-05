#include <halide_onnx/compiler/aot.h>

#include <Halide.h>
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

#include <cstdio>
#include <algorithm>
#include <fstream>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {

constexpr const char* usage =
    "Usage:\n"
    "  halide_onnx_aot --model PATH --name NAME --backend cpu|cuda --output-dir DIR\n"
    "                  [--autoscheduler-plugin PATH --cuda-capability CAP] [--profile] [--encrypt]\n"
    "  halide_onnx_aot --emit-runtime --cuda-capability CAP --output-dir DIR\n"
    "CUDA model generation requires --autoscheduler-plugin and --cuda-capability;\n"
    "CPU model generation rejects them. --profile adds Halide's sampling profiler and\n"
    "writes NAME_BACKEND.funcs.tsv mapping Halide Func names to ONNX nodes. --encrypt\n"
    "writes the weights as NAME_BACKEND.hxm under the embedded master key.\n";

#ifndef _WIN32
std::string utf8(std::string_view text) {
    return std::string(text);
}
#endif

std::string utf8(std::wstring_view text) {
    if (text.empty()) {
        return {};
    }
#ifndef _WIN32
    return std::filesystem::path(std::wstring(text)).string();
#else
    const int length = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, text.data(),
                                           static_cast<int>(text.size()), nullptr, 0, nullptr, nullptr);
    if (length <= 0) {
        throw std::invalid_argument("Argument is not valid Unicode");
    }
    std::string result(static_cast<std::size_t>(length), '\0');
    WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, text.data(), static_cast<int>(text.size()),
                        result.data(), length, nullptr, nullptr);
    return result;
#endif
}

int parse_capability(std::wstring_view value) {
    if (value.empty() || value.size() > 3) {
        throw std::invalid_argument("--cuda-capability requires a decimal integer such as 75");
    }
    int result = 0;
    for (const wchar_t digit : value) {
        if (digit < L'0' || digit > L'9') {
            throw std::invalid_argument("--cuda-capability requires a decimal integer such as 75");
        }
        result = result * 10 + (digit - L'0');
    }
    return result;
}

std::filesystem::path resolve(std::wstring_view value, const char* option) {
    if (value.empty()) {
        throw std::invalid_argument(std::string(option) + " requires a nonempty path");
    }
    return std::filesystem::absolute(std::filesystem::path(value)).lexically_normal();
}

std::filesystem::path existing_file(std::wstring_view value, const char* option) {
    std::filesystem::path path = resolve(value, option);
    if (!std::filesystem::is_regular_file(path)) {
        throw std::invalid_argument(std::string(option) + " is not an existing file: " +
                                    utf8(path.native()));
    }
    return path;
}

std::filesystem::path output_directory(std::wstring_view value) {
    std::filesystem::path path = resolve(value, "--output-dir");
    std::filesystem::create_directories(path);
    if (!std::filesystem::is_directory(path)) {
        throw std::invalid_argument("--output-dir is not a directory: " + utf8(path.native()));
    }
    return path;
}

void invalidate_stamp(const std::filesystem::path& directory) {
    std::error_code error;
    std::filesystem::remove(directory / ".complete", error);
    if (error) {
        throw std::runtime_error("Cannot remove stale success stamp in " + utf8(directory.native()) +
                                 ": " + error.message());
    }
}

std::string label_text(std::string text) {
    std::ranges::replace_if(text, [](char c) { return c == '\t' || c == '\n' || c == '\r'; }, ' ');
    return text;
}

void write_func_labels(halide_onnx::compiler::BuiltPipeline& built, const std::filesystem::path& path) {
    auto& builder = *built.builder;
    const auto& graph = builder.graph();
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    auto write = [&](const std::string& func, std::size_t index) {
        file << func << '\t' << index << '\t' << graph.nodes[index].op_type << '\t'
             << label_text(graph.nodes[index].name) << '\n';
    };
    halide_onnx::compiler::NameMap<std::size_t> producers;
    for (const auto index : graph.live_nodes) {
        for (const auto& output : graph.nodes[index].outputs) {
            // Outputs folded to compile-time constants (Shape, INT64 Gather/Concat, ...) have no Halide Func.
            if (!output.empty() && halide_onnx::compiler::find_initializer(graph, output) == nullptr) {
                producers.emplace(output, index);
                write(builder.func(output).name(), index);
            }
        }
    }
    for (std::size_t i = 0; i < builder.helpers().size(); ++i) {
        if (const auto found = producers.find(builder.helper_owners()[i]); found != producers.end()) {
            write(builder.helpers()[i].name(), found->second);
        }
    }
    if (!file.flush()) {
        throw std::runtime_error("Cannot write Func labels: " + utf8(path.native()));
    }
}

struct Arguments {
    bool emit_runtime = false;
    bool profile = false;
    bool encrypt = false;
    std::optional<std::wstring_view> model;
    std::optional<std::wstring_view> name;
    std::optional<std::wstring_view> backend;
    std::optional<std::wstring_view> output_dir;
    std::optional<std::wstring_view> plugin;
    std::optional<std::wstring_view> capability;
};

Arguments parse(int argc, wchar_t** argv) {
    Arguments arguments;
    const std::pair<std::wstring_view, std::optional<std::wstring_view> Arguments::*> options[] = {
        {L"--model", &Arguments::model},
        {L"--name", &Arguments::name},
        {L"--backend", &Arguments::backend},
        {L"--output-dir", &Arguments::output_dir},
        {L"--autoscheduler-plugin", &Arguments::plugin},
        {L"--cuda-capability", &Arguments::capability},
    };
    for (int position = 1; position < argc; ++position) {
        const std::wstring_view option(argv[position]);
        if (option == L"--emit-runtime" || option == L"--profile" || option == L"--encrypt") {
            bool& flag = option == L"--profile" ? arguments.profile
                       : option == L"--encrypt" ? arguments.encrypt
                                                : arguments.emit_runtime;
            if (flag) {
                throw std::invalid_argument(utf8(option) + " given more than once");
            }
            flag = true;
            continue;
        }
        bool known = false;
        for (const auto& [flag, member] : options) {
            if (option != flag) {
                continue;
            }
            if ((arguments.*member).has_value() || position + 1 == argc) {
                throw std::invalid_argument(utf8(flag) + " requires exactly one value");
            }
            arguments.*member = std::wstring_view(argv[++position]);
            known = true;
            break;
        }
        if (!known) {
            throw std::invalid_argument("Unknown option: " + utf8(option));
        }
    }
    return arguments;
}

void run_runtime(const Arguments& arguments) {
    if (arguments.model || arguments.name || arguments.backend || arguments.plugin || arguments.profile ||
        arguments.encrypt) {
        throw std::invalid_argument(
            "--emit-runtime accepts only --cuda-capability and --output-dir");
    }
    if (!arguments.capability || !arguments.output_dir) {
        throw std::invalid_argument("--emit-runtime requires --cuda-capability and --output-dir");
    }
    const int capability = parse_capability(*arguments.capability);
    const std::filesystem::path directory = output_directory(*arguments.output_dir);
    invalidate_stamp(directory);
    halide_onnx::compiler::emit_runtime(capability, directory);
}

void run_model(const Arguments& arguments) {
    if (!arguments.model || !arguments.name || !arguments.backend || !arguments.output_dir) {
        throw std::invalid_argument("Model generation requires --model, --name, --backend and --output-dir");
    }
    halide_onnx::compiler::BuildOptions build;
    if (*arguments.backend == L"cpu") {
        build.backend = halide_onnx::Backend::Cpu;
        if (arguments.plugin || arguments.capability) {
            throw std::invalid_argument(
                "--autoscheduler-plugin and --cuda-capability are not accepted for --backend cpu");
        }
    } else if (*arguments.backend == L"cuda") {
        build.backend = halide_onnx::Backend::Cuda;
        if (!arguments.plugin || !arguments.capability) {
            throw std::invalid_argument(
                "--backend cuda requires --autoscheduler-plugin and --cuda-capability");
        }
        build.cuda_capability = parse_capability(*arguments.capability);
        build.autoscheduler_plugin = existing_file(*arguments.plugin, "--autoscheduler-plugin");
    } else {
        throw std::invalid_argument("--backend must be cpu or cuda");
    }
    const std::string name = utf8(*arguments.name);
    halide_onnx::compiler::validate_model_name(name);
    const std::filesystem::path model = existing_file(*arguments.model, "--model");
    const std::filesystem::path directory = output_directory(*arguments.output_dir);
    invalidate_stamp(directory);
    halide_onnx::compiler::BuiltPipeline built =
        halide_onnx::compiler::assemble(halide_onnx::compiler::load_model(model), build);
    if (arguments.profile) {
        built.target = built.target.with_feature(Halide::Target::Profile);
        write_func_labels(built, directory / (name + "_" + utf8(*arguments.backend) + ".funcs.tsv"));
    }
    halide_onnx::compiler::export_model(built, name, directory, arguments.encrypt);
}

}

int wmain(int argc, wchar_t** argv) {
    if (argc == 2 && std::wstring_view(argv[1]) == L"--help") {
        std::fputs(usage, stdout);
        return 0;
    }
    Arguments arguments;
    try {
        halide_onnx::detail::verify_compiler_job();
        arguments = parse(argc, argv);
        if (arguments.emit_runtime) {
            run_runtime(arguments);
        } else {
            run_model(arguments);
        }
        return 0;
    } catch (const std::invalid_argument& error) {
        std::fprintf(stderr, "halide_onnx_aot: %s\n%s", error.what(), usage);
        return 2;
    } catch (const Halide::Error& error) {
        std::fprintf(stderr, "halide_onnx_aot: Halide error: %s\n", error.what());
        return 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "halide_onnx_aot: %s\n", error.what());
        return 1;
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
