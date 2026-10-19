#include "halide_onnx/detail/sha256.h"
#include "halide_onnx/session.h"
#include "reference_data.h"
#include "test_support.h"
#include "branching_cuda.model.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using halide_onnx::CompiledModel;
using halide_onnx::Session;
using halide_onnx::TensorSpec;
using halide_onnx::TensorView;
using halide_onnx::tests::require;
namespace fs = std::filesystem;
namespace ref = halide_onnx::tests::reference;

std::size_t element_count(std::span<const std::int32_t> shape) {
    std::size_t count = 1;
    for (const auto extent : shape) count *= static_cast<std::size_t>(extent);
    return count;
}

std::vector<float> load_tensor(const fs::path& root, const ref::Case& source, const ref::TensorFile& file) {
    const fs::path path = root / std::string(source.directory) / std::string(file.filename);
    require(halide_onnx::detail::sha256_file(path) == file.sha256, "fixture SHA-256 mismatch: " + path.string());
    return halide_onnx::tests::read_raw_f32(path, element_count(file.shape));
}

void check_case(Session& session, const CompiledModel& model, const fs::path& fixtures, const ref::Case& source) {
    std::vector<std::vector<float>> inputs;
    for (const auto& file : source.inputs) inputs.push_back(load_tensor(fixtures, source, file));
    std::vector<TensorView> views;
    for (std::size_t i = source.inputs.size(); i-- > 0;) {
        const auto found = std::ranges::find(model.inputs, source.inputs[i].name, &TensorSpec::name);
        require(found != model.inputs.end() && std::ranges::equal(found->shape, source.inputs[i].shape),
                "descriptor input matches reference: " + std::string(source.inputs[i].name));
        views.push_back({*found, inputs[i]});
    }
    const auto outputs = session.run(views);
    require(outputs.size() == source.outputs.size(), "output count");
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        const auto& file = source.outputs[i];
        const std::string label = std::string(source.name) + " output " + std::string(file.name);
        const auto expected = load_tensor(fixtures, source, file);
        require(outputs[i].spec.name == file.name, label + ": name");
        require(std::ranges::equal(outputs[i].spec.shape, file.shape), label + ": shape");
        require(outputs[i].element_count == expected.size(), label + ": element count");
        for (std::size_t j = 0; j < expected.size(); ++j) {
            const double actual = outputs[i].storage[j];
            require(std::isfinite(actual) && std::abs(actual - expected[j]) <= 1e-5 + 1e-4 * std::abs(expected[j]),
                    label + ": element " + std::to_string(j));
        }
    }
}

}

int main(int argc, char** argv) {
    try {
        constexpr std::string_view usage =
            "usage: halide_onnx_test_cuda_target --fixtures ABS --weights PATH --expected-capability N";
        require(argc == 7, usage);
        fs::path fixtures;
        fs::path weights;
        int expected_capability = 0;
        for (int i = 1; i < argc; i += 2) {
            const std::string_view key = argv[i];
            if (key == "--fixtures") fixtures = argv[i + 1];
            else if (key == "--weights") weights = argv[i + 1];
            else if (key == "--expected-capability") expected_capability = std::stoi(argv[i + 1]);
            else require(false, usage);
        }
        require(fixtures.is_absolute() && !weights.empty() && expected_capability > 0, usage);
        const auto& model = halide_onnx::models::branching_cuda();
        require(model.backend == halide_onnx::Backend::Cuda, "CUDA descriptor");
        require(model.cuda_capability == expected_capability,
                "descriptor capability " + std::to_string(model.cuda_capability) + " expected " +
                    std::to_string(expected_capability));
        require(model.target.find("cuda_capability_" + std::to_string(expected_capability)) != std::string_view::npos,
                "target string names expected capability");
        require(model.model_sha256 == ref::branching_model_sha256, "model SHA-256");
        Session session(model, weights);
        for (const auto& source : ref::branching_cases) check_case(session, model, fixtures, source);
        session.close();
        std::printf("cuda_target capability %d passed\n", expected_capability);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "test_cuda_target failed: %s\n", error.what());
        return 1;
    }
}
