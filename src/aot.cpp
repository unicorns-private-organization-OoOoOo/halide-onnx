#include "halide_onnx/compiler/aot.h"

#include "halide_onnx/detail/hxm.h"
#include "halide_onnx/detail/sha256.h"
#include "halide_onnx/detail/windows_job.h"

#include <bit>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace halide_onnx::compiler {
namespace {

namespace fs = std::filesystem;

[[noreturn]] void fail(std::string_view message) {
    throw std::runtime_error("aot export: " + std::string(message));
}

enum class Role { Input, Weight, Output };

struct ArgumentIdentity {
    Role role;
    std::size_t index;
    int rank;
};

struct Staging {
    fs::path directory;
    Staging(const fs::path& parent, std::string_view stem) {
        std::random_device random;
        for (int attempt = 0; attempt < 16; ++attempt) {
            auto candidate = parent / ("." + std::string(stem) + ".partial." + std::to_string(random()) +
                                       std::to_string(random()));
            std::error_code error;
            if (fs::create_directory(candidate, error)) {
                directory = std::move(candidate);
                return;
            }
            if (error) {
                fail("cannot create staging directory " + candidate.string() + ": " + error.message());
            }
        }
        fail("cannot create a unique staging directory in " + parent.string());
    }
    Staging(const Staging&) = delete;
    Staging& operator=(const Staging&) = delete;
    ~Staging() {
        std::error_code error;
        fs::remove_all(directory, error);
    }
};

void write_segments(const fs::path& path, std::span<const std::span<const std::byte>> segments) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    if (!stream) {
        fail("cannot open " + path.string() + " for writing");
    }
    for (const auto segment : segments) {
        if (!segment.empty()) {
            stream.write(reinterpret_cast<const char*>(segment.data()), static_cast<std::streamsize>(segment.size()));
        }
    }
    stream.close();
    if (!stream) {
        fail("cannot write " + path.string());
    }
}

void write_file(const fs::path& path, std::span<const std::byte> bytes) {
    write_segments(path, std::span(&bytes, 1));
}

void write_text(const fs::path& path, std::string_view text) {
    write_file(path, std::as_bytes(std::span(text.data(), text.size())));
}

void require_file(const fs::path& path) {
    std::error_code error;
    if (!fs::is_regular_file(path, error)) {
        fail("expected generated artifact is missing: " + path.string());
    }
}

void remove_stamp(const fs::path& stamp) {
    std::error_code error;
    fs::remove(stamp, error);
    if (error) {
        fail("cannot remove stale stamp " + stamp.string() + ": " + error.message());
    }
}

void prepare_output(const fs::path& directory, const fs::path& stamp) {
    if (directory.empty()) {
        fail("output directory is empty");
    }
    fs::create_directories(directory);
    if (!fs::is_directory(directory)) {
        fail("output path is not a directory: " + directory.string());
    }
    remove_stamp(stamp);
}

void publish(const Staging& staging, const fs::path& directory, std::span<const std::string> files,
             const fs::path& stamp) {
    for (const auto& file : files) {
        require_file(staging.directory / file);
    }
    for (const auto& file : files) {
        std::error_code error;
        fs::rename(staging.directory / file, directory / file, error);
        if (error) {
            fail("cannot publish " + (directory / file).string() + ": " + error.message());
        }
    }
    write_text(stamp, "complete\n");
}

std::string literal(std::string_view bytes) {
    std::string result = "std::string_view(\"";
    for (const unsigned char character : bytes) {
        if (character >= 0x20 && character < 0x7f && character != '"' && character != '\\' && character != '?') {
            result.push_back(static_cast<char>(character));
        } else {
            char escaped[5];
            std::snprintf(escaped, sizeof escaped, "\\%03o", character);
            result += escaped;
        }
    }
    return result + "\", " + std::to_string(bytes.size()) + ")";
}

std::string digest_literal(const detail::Sha256& digest) {
    std::string result = "{";
    for (std::size_t index = 0; index < digest.size(); ++index) {
        char hex[8];
        std::snprintf(hex, sizeof hex, "%s0x%02x", index == 0 ? "" : ", ", digest[index]);
        result += hex;
    }
    return result + "}";
}

std::string shape_array(std::string_view identifier, const Shape& shape) {
    if (shape.empty()) {
        return {};
    }
    std::string result = "constexpr std::int32_t " + std::string(identifier) + "[] = {";
    for (std::size_t axis = 0; axis < shape.size(); ++axis) {
        result += (axis == 0 ? "" : ", ") + std::to_string(shape[axis]);
    }
    return result + "};\n";
}

std::string shape_span(std::string_view identifier, const Shape& shape) {
    return shape.empty() ? "std::span<const std::int32_t>{}" : "std::span<const std::int32_t>(" + std::string(identifier) + ")";
}

std::string table_span(std::string_view type, std::string_view identifier, std::size_t count) {
    return count == 0 ? "std::span<const " + std::string(type) + ">{}"
                      : "std::span<const " + std::string(type) + ">(" + std::string(identifier) + ")";
}

std::string backend_suffix(halide_onnx::Backend backend) {
    return backend == halide_onnx::Backend::Cuda ? "cuda" : "cpu";
}

static_assert(std::endian::native == std::endian::little);
static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);

struct SerializedWeights {
    std::vector<std::span<const std::byte>> segments;
    std::vector<std::size_t> offsets;
    std::vector<std::size_t> counts;
    std::size_t total = 0;
};

SerializedWeights serialize(std::span<const WeightBinding* const> weights) {
    SerializedWeights result;
    std::size_t total = 0;
    for (const auto* weight : weights) {
        const auto& backing = weight->backing;
        if (!backing.defined() || backing.data() == nullptr) {
            fail(weight->original_name + ": weight backing storage is unavailable");
        }
        std::size_t expected = 1;
        for (const auto extent : weight->shape) {
            if (extent <= 0 || expected > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(extent)) {
                fail(weight->original_name + ": weight extent is invalid");
            }
            expected *= static_cast<std::size_t>(extent);
        }
        if (backing.dimensions() != static_cast<int>(weight->shape.size()) ||
            static_cast<std::size_t>(backing.number_of_elements()) != expected) {
            fail(weight->original_name + ": weight backing does not match its physical shape");
        }
        std::int64_t stride = 1;
        for (int axis = 0; axis < backing.dimensions(); ++axis) {
            if (backing.dim(axis).stride() != stride ||
                backing.dim(axis).extent() != weight->shape[weight->shape.size() - 1 - static_cast<std::size_t>(axis)]) {
                fail(weight->original_name + ": weight backing is not dense in its physical layout");
            }
            stride *= backing.dim(axis).extent();
        }
        if (expected > (std::numeric_limits<std::size_t>::max() - total) / sizeof(float)) {
            fail(weight->original_name + ": weight blob size overflows");
        }
        result.offsets.push_back(total);
        result.counts.push_back(expected);
        result.segments.push_back(std::as_bytes(std::span<const float>(backing.data(), expected)));
        total += expected * sizeof(float);
    }
    result.total = total;
    return result;
}

const Halide::Internal::LoweredFunc& entry_function(const Halide::Module& module, const std::string& name) {
    const Halide::Internal::LoweredFunc* found = nullptr;
    for (const auto& function : module.functions()) {
        if (function.name == name) {
            if (found != nullptr) {
                fail("module contains duplicate entry " + name);
            }
            found = &function;
        }
    }
    if (found == nullptr) {
        fail("module does not contain entry " + name);
    }
    return *found;
}

}

void validate_model_name(std::string_view name) {
    const auto letter = [](char character) {
        return (character >= 'A' && character <= 'Z') || (character >= 'a' && character <= 'z');
    };
    if (name.empty() || !letter(name.front())) {
        fail("model name must start with an ASCII letter: " + std::string(name));
    }
    for (const char character : name) {
        if (!letter(character) && !(character >= '0' && character <= '9') && character != '_') {
            fail("model name must match [A-Za-z][A-Za-z0-9_]*: " + std::string(name));
        }
    }
    if (name.find("__") != std::string_view::npos) {
        fail("model name must not contain a double underscore: " + std::string(name));
    }
}

void export_model(BuiltPipeline& built, std::string_view name, const std::filesystem::path& output_directory,
                  bool encrypt) {
    detail::verify_compiler_job();
    validate_model_name(name);
    if (!built.builder) {
        fail("pipeline has no builder");
    }
    const auto& builder = *built.builder;
    const auto& graph = builder.graph();
    if (!graph.model_sha256) {
        fail("graph has no validated model SHA-256 snapshot");
    }
    const auto backend = builder.backend();
    const auto suffix = backend_suffix(backend);
    const auto stem = std::string(name) + "_" + suffix;
    const auto entry = "halide_onnx_" + stem;
    const auto stamp = output_directory / ".complete";
    prepare_output(output_directory, stamp);

    auto target = built.target.with_feature(Halide::Target::NoRuntime);
    const bool cuda = backend == halide_onnx::Backend::Cuda;
    if (cuda != target.has_feature(Halide::Target::CUDA)) {
        fail("scheduled target " + built.target.to_string() + " does not match backend " + suffix);
    }

    std::vector<const InputBinding*> inputs;
    for (const auto& input_name : graph.inputs) {
        const InputBinding* found = nullptr;
        for (const auto& binding : builder.input_bindings()) {
            if (binding.original_name == input_name) {
                found = &binding;
            }
        }
        if (found == nullptr) {
            fail(input_name + ": graph input has no recorded parameter");
        }
        inputs.push_back(found);
    }
    if (inputs.size() != builder.input_bindings().size()) {
        fail("recorded input parameters do not match graph inputs");
    }

    std::unordered_set<std::string> referenced;
    for (const auto& argument : built.pipeline.infer_arguments()) {
        referenced.insert(argument.name);
    }
    std::vector<const WeightBinding*> weights;
    for (const auto& binding : builder.weight_bindings()) {
        if (referenced.contains(binding.actual_name)) {
            weights.push_back(&binding);
        }
    }

    std::vector<Halide::Argument> arguments;
    std::unordered_map<std::string, ArgumentIdentity> identities;
    const auto record = [&](const std::string& actual, Role role, std::size_t index, std::size_t rank) {
        if (actual.empty() || !identities.emplace(actual, ArgumentIdentity{role, index, static_cast<int>(rank)}).second) {
            fail("parameter identity is empty or duplicated: " + actual);
        }
    };
    for (std::size_t index = 0; index < inputs.size(); ++index) {
        if (inputs[index]->parameter.name() != inputs[index]->actual_name) {
            fail(inputs[index]->original_name + ": recorded input identity is stale");
        }
        record(inputs[index]->actual_name, Role::Input, index, inputs[index]->shape.size());
        arguments.emplace_back(inputs[index]->parameter);
    }
    for (std::size_t index = 0; index < weights.size(); ++index) {
        if (weights[index]->parameter.name() != weights[index]->actual_name) {
            fail(weights[index]->original_name + ": recorded weight identity is stale");
        }
        record(weights[index]->actual_name, Role::Weight, index, weights[index]->shape.size());
        arguments.emplace_back(weights[index]->parameter);
    }
    for (std::size_t index = 0; index < built.outputs.size(); ++index) {
        record(built.outputs[index].parameter_name, Role::Output, index, built.outputs[index].shape.size());
    }

    auto module = built.pipeline.compile_to_module(arguments, entry, target, Halide::LinkageType::ExternalPlusMetadata);
    const auto& function = entry_function(module, entry);
    std::vector<std::string> call_arguments;
    std::vector<bool> seen_inputs(inputs.size()), seen_weights(weights.size()), seen_outputs(built.outputs.size());
    for (const auto& argument : function.args) {
        const auto found = identities.find(argument.name);
        if (found == identities.end()) {
            fail("lowered argument " + argument.name + " is not a recorded input, weight, or output");
        }
        const auto& identity = found->second;
        const auto expected_kind = identity.role == Role::Output ? Halide::Argument::OutputBuffer : Halide::Argument::InputBuffer;
        if (argument.kind != expected_kind || argument.type != Halide::Float(32) || argument.dimensions != identity.rank) {
            fail("lowered argument " + argument.name + " has an incompatible kind, type, or rank");
        }
        auto& seen = identity.role == Role::Input ? seen_inputs : identity.role == Role::Weight ? seen_weights : seen_outputs;
        if (seen[identity.index]) {
            fail("lowered argument " + argument.name + " appears more than once");
        }
        seen[identity.index] = true;
        const auto* table = identity.role == Role::Input ? "inputs" : identity.role == Role::Weight ? "weights" : "outputs";
        call_arguments.push_back(std::string(table) + "[" + std::to_string(identity.index) + "]");
    }
    for (const auto* seen : {&seen_inputs, &seen_weights, &seen_outputs}) {
        for (const bool mapped : *seen) {
            if (!mapped) {
                fail("entry " + entry + " omits a recorded parameter");
            }
        }
    }

    const auto& module_target = module.target();
    const int capability = cuda ? module_target.get_cuda_capability_lower_bound() : 0;
    if (cuda && capability <= 0) {
        fail("exported CUDA target has no capability: " + module_target.to_string());
    }

    const auto serialized = serialize(weights);
    const auto weights_digest = detail::sha256_segments(serialized.segments);

    const auto library_file = stem + ".lib";
    const auto header_file = stem + ".h";
    const auto weights_file = stem + (encrypt ? ".hxm" : ".weights.bin");
    const auto model_header_file = stem + ".model.h";
    const auto model_source_file = stem + ".model.cpp";
    std::vector<std::string> files{library_file, header_file, weights_file, model_header_file, model_source_file};

    Staging staging(output_directory, stem);
    module.compile({{Halide::OutputFileType::static_library, (staging.directory / library_file).string()},
                    {Halide::OutputFileType::c_header, (staging.directory / header_file).string()}});

    if (cuda) {
        const auto ptx = module.get_cuda_ptx_assembly_buffer();
        if (!ptx.defined() || ptx.size_in_bytes() == 0) {
            fail("CUDA export produced no PTX device code");
        }
        std::span<const std::byte> code(reinterpret_cast<const std::byte*>(ptx.data()), ptx.size_in_bytes());
        while (!code.empty() && code.back() == std::byte{0}) {
            code = code.first(code.size() - 1);
        }
        if (code.empty()) {
            fail("CUDA export produced empty PTX device code");
        }
        files.push_back(stem + ".ptx");
        write_file(staging.directory / files.back(), code);
        files.push_back(stem + ".schedule");
        write_text(staging.directory / files.back(), built.schedule_text);
    }

    if (encrypt) {
        const auto sealed = detail::hxm_seal(serialized.segments, *graph.model_sha256, 0, embedded_keys());
        write_file(staging.directory / weights_file, sealed);
    } else {
        write_segments(staging.directory / weights_file, serialized.segments);
    }

    std::ostringstream header;
    header << "#pragma once\n\n#include \"halide_onnx/compiled_model.h\"\n\nnamespace halide_onnx::models {\n\n"
           << "const CompiledModel& " << stem << "() noexcept;\n\n}\n";
    write_text(staging.directory / model_header_file, header.str());

    std::ostringstream source;
    source << "#include \"" << model_header_file << "\"\n#include \"" << header_file << "\"\n\n"
           << "#include <cstdint>\n#include <span>\n#include <string_view>\n\n"
           << "namespace halide_onnx::models {\nnamespace {\n\n";
    for (std::size_t index = 0; index < inputs.size(); ++index) {
        source << shape_array("input_shape_" + std::to_string(index), inputs[index]->shape);
    }
    for (std::size_t index = 0; index < built.outputs.size(); ++index) {
        source << shape_array("output_shape_" + std::to_string(index), built.outputs[index].shape);
    }
    for (std::size_t index = 0; index < weights.size(); ++index) {
        source << shape_array("weight_shape_" + std::to_string(index), weights[index]->shape);
    }
    if (!inputs.empty()) {
        source << "constexpr TensorSpec input_specs[] = {\n";
        for (std::size_t index = 0; index < inputs.size(); ++index) {
            source << "    {" << literal(inputs[index]->original_name) << ", "
                   << shape_span("input_shape_" + std::to_string(index), inputs[index]->shape) << "},\n";
        }
        source << "};\n";
    }
    if (!built.outputs.empty()) {
        source << "constexpr TensorSpec output_specs[] = {\n";
        for (std::size_t index = 0; index < built.outputs.size(); ++index) {
            source << "    {" << literal(built.outputs[index].original_name) << ", "
                   << shape_span("output_shape_" + std::to_string(index), built.outputs[index].shape) << "},\n";
        }
        source << "};\n";
    }
    if (!weights.empty()) {
        source << "constexpr WeightSpec weight_specs[] = {\n";
        for (std::size_t index = 0; index < weights.size(); ++index) {
            source << "    {" << literal(weights[index]->original_name) << ", "
                   << shape_span("weight_shape_" + std::to_string(index), weights[index]->shape) << ", "
                   << serialized.offsets[index] << "u, " << serialized.counts[index] << "u},\n";
        }
        source << "};\n";
    }
    source << "\nint invoke([[maybe_unused]] halide_buffer_t* const* inputs, [[maybe_unused]] halide_buffer_t* const* weights,\n"
           << "           [[maybe_unused]] halide_buffer_t* const* outputs) {\n    return " << entry << "(";
    for (std::size_t index = 0; index < call_arguments.size(); ++index) {
        source << (index == 0 ? "" : ", ") << call_arguments[index];
    }
    source << ");\n}\n\nconstexpr CompiledModel model{\n"
           << "    " << literal(name) << ",\n"
           << "    Backend::" << (cuda ? "Cuda" : "Cpu") << ",\n"
           << "    " << capability << ",\n"
           << "    " << literal(module_target.to_string()) << ",\n"
           << "    " << table_span("TensorSpec", "input_specs", inputs.size()) << ",\n"
           << "    " << table_span("TensorSpec", "output_specs", built.outputs.size()) << ",\n"
           << "    " << table_span("WeightSpec", "weight_specs", weights.size()) << ",\n"
           << "    " << serialized.total << "u,\n"
           << "    " << digest_literal(*graph.model_sha256) << ",\n"
           << "    " << digest_literal(weights_digest) << ",\n"
           << "    " << literal(weights_file) << ",\n"
           << "    &invoke,\n};\n\n}\n\n"
           << "const CompiledModel& " << stem << "() noexcept {\n    return model;\n}\n\n}\n";
    write_text(staging.directory / model_source_file, source.str());

    publish(staging, output_directory, files, stamp);
}

void emit_runtime(int cuda_capability, const std::filesystem::path& output_directory) {
    detail::verify_compiler_job();
    const auto target = make_cuda_target(cuda_capability);
    if (target.has_feature(Halide::Target::NoRuntime)) {
        fail("runtime target must not disable the runtime");
    }
    const auto stamp = output_directory / ".complete";
    prepare_output(output_directory, stamp);
    const std::string library_file = "halide_onnx_aot_runtime.lib";
    Staging staging(output_directory, "halide_onnx_aot_runtime");
    const auto produced = Halide::compile_standalone_runtime(
        {{Halide::OutputFileType::static_library, (staging.directory / library_file).string()}}, target);
    if (!produced.contains(Halide::OutputFileType::static_library)) {
        fail("standalone runtime static library was not produced");
    }
    const std::string files[] = {library_file};
    publish(staging, output_directory, files, stamp);
}

}
