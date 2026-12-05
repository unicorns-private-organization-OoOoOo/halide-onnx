#pragma once

#include "halide_onnx/compiler/builder.h"

#include <array>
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

// Longest reduction the CUDA path spells out as a pure expression (see unrolled_dot).
constexpr int max_unrolled_dot = 256;

// A k-long dot product written as four interleaved partial sums instead of an RDom reduction: on the GPU the Func
// stays pure (no separate initialization/update kernels, so the autoscheduler can fuse it with its consumer),
// every operand load is issued up front, and the sums accumulate in registers instead of a serial loop.
template <class Term>
Halide::Expr unrolled_dot(int extent, Term&& term) {
    std::array<Halide::Expr, 4> parts;
    for (int k = 0; k < extent; ++k) {
        auto& part = parts[static_cast<std::size_t>(k) % parts.size()];
        const Halide::Expr value = term(k);
        part = part.defined() ? part + value : value;
    }
    Halide::Expr total;
    for (const auto& part : parts) {
        if (part.defined()) {
            total = total.defined() ? total + part : part;
        }
    }
    return total.defined() ? total : Halide::Expr(0.0f);
}

void reject_cuda_ranks(const Builder& builder);
std::string apply_anderson(Halide::Pipeline& pipeline, const Halide::Target& target,
                           const std::filesystem::path& plugin);
BuiltPipeline assemble(Graph graph, const BuildOptions& options);

}
