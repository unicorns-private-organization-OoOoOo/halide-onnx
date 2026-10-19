#include "halide_onnx/image.h"
#include "halide_onnx/session.h"
#include "halide_onnx/yunet.h"

#include "yunet_cpu.model.h"
#include "yunet_cuda.model.h"

#include <windows.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cwchar>
#include <exception>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace halide_onnx;

constexpr std::size_t max_executable_path = 32768;

struct Options {
    fs::path image = HALIDE_ONNX_DEFAULT_IMAGE;
    std::optional<fs::path> output;
    Backend backend = Backend::Cpu;
    double confidence = DetectorOptions{}.confidence;
    bool help = false;
};

class UsageError : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

std::string utf8(const fs::path& path) {
    const std::u8string text = path.u8string();
    return {text.begin(), text.end()};
}

constexpr std::string_view usage_text =
    "Usage: halide_onnx_demo [--image PATH] [--output PATH] [--backend cpu|cuda]\n"
    "                        [--score-threshold VALUE] [--help]\n"
    "\n"
    "Detects faces with the ahead-of-time compiled YuNet model and writes the\n"
    "original-size image with each detected face boxed in red.\n"
    "\n"
    "  --image PATH             Input image (first decoded frame).\n"
    "                           Default: the configured sample image\n"
    "  --output PATH            Output image, .png or .jpg/.jpeg; must differ from\n"
    "                           the input. An existing file at this path is replaced.\n"
    "                           Default: <executable-dir>/outputs/<input-stem>_boxed_<backend>.png\n"
    "  --backend cpu|cuda       Compiled backend to run; no fallback. Default: cpu\n"
    "  --score-threshold VALUE  Detection confidence in [0,1]. Default: 0.6\n"
    "  --help                   Show this help.\n";

double parse_confidence(const std::wstring& text) {
    wchar_t* end = nullptr;
    errno = 0;
    const double value = std::wcstod(text.c_str(), &end);
    if (text.empty() || end != text.c_str() + text.size() || errno == ERANGE || !std::isfinite(value) ||
        value < 0.0 || value > 1.0) {
        throw UsageError("--score-threshold must be a finite number in [0,1]");
    }
    return value;
}

Options parse_options(int argc, wchar_t** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::wstring_view arg = argv[i];
        if (arg == L"--help") {
            options.help = true;
            continue;
        }
        if (arg != L"--image" && arg != L"--output" && arg != L"--backend" && arg != L"--score-threshold") {
            throw UsageError("unknown option: " + utf8(fs::path(arg)));
        }
        if (i + 1 >= argc) {
            throw UsageError("missing value for " + utf8(fs::path(arg)));
        }
        const std::wstring value = argv[++i];
        if (value.empty() && (arg == L"--image" || arg == L"--output")) {
            throw UsageError("empty value for " + utf8(fs::path(arg)));
        }
        if (arg == L"--image") {
            options.image = value;
        } else if (arg == L"--output") {
            options.output = fs::path(value);
        } else if (arg == L"--backend") {
            if (value == L"cpu") {
                options.backend = Backend::Cpu;
            } else if (value == L"cuda") {
                options.backend = Backend::Cuda;
            } else {
                throw UsageError("--backend must be cpu or cuda");
            }
        } else {
            options.confidence = parse_confidence(value);
        }
    }
    return options;
}

fs::path executable_directory() {
    std::wstring buffer(MAX_PATH, L'\0');
    for (;;) {
        const DWORD length = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (length == 0) {
            throw std::system_error(static_cast<int>(GetLastError()), std::system_category(),
                                    "GetModuleFileNameW failed");
        }
        if (length < buffer.size()) {
            buffer.resize(length);
            return fs::path(buffer).parent_path();
        }
        if (buffer.size() >= max_executable_path) {
            throw std::runtime_error("executable path exceeds the Windows path limit");
        }
        buffer.resize(std::min(buffer.size() * 2, max_executable_path));
    }
}

std::string_view backend_name(Backend backend) {
    return backend == Backend::Cuda ? "cuda" : "cpu";
}

const CompiledModel& select_model(Backend backend) {
    return backend == Backend::Cuda ? models::yunet_cuda() : models::yunet_cpu();
}

void reject_input_alias(const fs::path& input, const fs::path& output) {
    std::error_code error;
    const fs::file_status status = fs::status(output, error);
    if (status.type() == fs::file_type::not_found) {
        return;
    }
    if (error) {
        throw fs::filesystem_error("cannot inspect output path", output, error);
    }
    const bool same = fs::equivalent(input, output, error);
    if (error) {
        throw fs::filesystem_error("cannot compare output path with input", input, output, error);
    }
    if (same) {
        throw std::runtime_error("output path refers to the input image: " + utf8(output));
    }
}

int run(const Options& options) {
    const fs::path exe_dir = executable_directory();
    const fs::path image_path = fs::absolute(options.image);
    const fs::path output_path = fs::absolute(options.output.value_or(
        exe_dir / "outputs" /
        (image_path.stem().u8string() + u8"_boxed_" +
         std::u8string(backend_name(options.backend).begin(), backend_name(options.backend).end()) + u8".png")));
    reject_input_alias(image_path, output_path);

    const CompiledModel& model = select_model(options.backend);
    if (model.inputs.size() != 1) {
        throw std::runtime_error("YuNet descriptor must declare exactly one input");
    }

    BgrImage original = read_image(image_path);
    const OwnedTensor input = preprocess_yunet(original.view(), model.inputs[0]);
    const TensorView input_view = input.view();

    Session session(model, exe_dir / fs::path(model.weights_filename));
    const std::vector<OwnedTensor> outputs = session.run({&input_view, 1});

    std::vector<TensorView> output_views;
    output_views.reserve(outputs.size());
    for (const OwnedTensor& output : outputs) {
        output_views.push_back(output.view());
    }
    DetectorOptions detector;
    detector.confidence = options.confidence;
    const std::vector<Detection> detections =
        decode_yunet(output_views, original.width(), original.height(), detector);

    draw_boxes(original, detections);
    reject_input_alias(image_path, output_path);
    write_image(output_path, original);
    session.close();

    std::cout << "backend: " << backend_name(options.backend) << '\n'
              << "detections: " << detections.size() << '\n'
              << "output: " << utf8(output_path) << '\n';
    return EXIT_SUCCESS;
}

void print_error(const char* prefix, const char* message) noexcept {
    std::fputs(prefix, stderr);
    std::fputs(message, stderr);
    std::fputc('\n', stderr);
}

}

int wmain(int argc, wchar_t** argv) {
    try {
        const Options options = parse_options(argc, argv);
        if (options.help) {
            std::cout << usage_text << "\nConfigured sample image: " << utf8(fs::path(HALIDE_ONNX_DEFAULT_IMAGE))
                      << '\n';
            return EXIT_SUCCESS;
        }
        return run(options);
    } catch (const UsageError& error) {
        print_error("halide_onnx_demo: ", error.what());
        std::fputc('\n', stderr);
        std::fwrite(usage_text.data(), 1, usage_text.size(), stderr);
        return 2;
    } catch (const std::exception& error) {
        print_error("halide_onnx_demo failed: ", error.what());
        return EXIT_FAILURE;
    } catch (...) {
        print_error("halide_onnx_demo failed: ", "unknown error");
        return EXIT_FAILURE;
    }
}
