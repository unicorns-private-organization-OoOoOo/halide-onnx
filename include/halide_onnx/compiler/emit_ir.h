#pragma once

#include "halide_onnx/compiler/builder.h"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace halide_onnx::compiler {

struct BuildOptions {
    halide_onnx::Backend backend;
    int cuda_capability = 0;
    std::filesystem::path autoscheduler_plugin;
};

struct OutputBinding {
    std::string original_name;
    std::string func_name;
    std::string parameter_name;
    Shape shape;
    Halide::OutputImageParam parameter;
};

struct BuiltPipeline {
    std::unique_ptr<Builder> builder;
    Halide::Pipeline pipeline;
    Halide::Target target;
    std::vector<OutputBinding> outputs;
    std::string schedule_text;
};

Halide::Target cpu_target();
Halide::Target make_cuda_target(int capability);
void schedule_pointwise(Builder& builder, const Node& node, Halide::Func& output);
void schedule_rank4(Builder& builder, const Node& node, Halide::Func& output, bool parallel_rows,
                    int vector_width);
void attach_estimates(Builder& builder, std::span<const Halide::Func> outputs);
void reject_cuda_ranks(const Builder& builder);
std::string apply_anderson(Halide::Pipeline& pipeline, const Halide::Target& target,
                           const std::filesystem::path& plugin);
BuiltPipeline assemble(Graph graph, const BuildOptions& options);

}
