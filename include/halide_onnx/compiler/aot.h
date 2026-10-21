#pragma once

#include "halide_onnx/compiler/emit_ir.h"

#include <filesystem>
#include <string_view>

namespace halide_onnx::compiler {
void validate_model_name(std::string_view name);


void export_model(BuiltPipeline& built, std::string_view name, const std::filesystem::path& output_directory,
                  bool encrypt);
void emit_runtime(int cuda_capability, const std::filesystem::path& output_directory);

}
