#pragma once

#include "halide_onnx/compiler/builder.h"
#include "halide_onnx/compiler/ir.h"

#include <string_view>
#include <vector>

namespace halide_onnx::compiler {

struct Operator {
    std::string_view op_type;
    void (*infer)(Graph&, Node&);
    Halide::Func (*emit)(Builder&, const Node&);
};

std::span<const Operator> operator_registry() noexcept;
const Operator* find_operator(std::string_view op_type) noexcept;

void infer_relu(Graph& graph, Node& node);
void infer_sigmoid(Graph& graph, Node& node);
void infer_add(Graph& graph, Node& node);
void infer_conv(Graph& graph, Node& node);
void infer_maxpool(Graph& graph, Node& node);
void infer_reshape(Graph& graph, Node& node);
void infer_resize(Graph& graph, Node& node);
void infer_transpose(Graph& graph, Node& node);
void infer_constant(Graph& graph, Node& node);
void infer_gemm(Graph& graph, Node& node);
void infer_mul(Graph& graph, Node& node);
void infer_exp(Graph& graph, Node& node);
void infer_clip(Graph& graph, Node& node);
void infer_gather(Graph& graph, Node& node);
void infer_slice(Graph& graph, Node& node);
void infer_matmul(Graph& graph, Node& node);
void infer_unsqueeze(Graph& graph, Node& node);
void infer_shape(Graph& graph, Node& node);
void infer_concat(Graph& graph, Node& node);
void infer_expand(Graph& graph, Node& node);
void infer_gru(Graph& graph, Node& node);

Halide::Func emit_relu(Builder& builder, const Node& node);
Halide::Func emit_sigmoid(Builder& builder, const Node& node);
Halide::Func emit_add(Builder& builder, const Node& node);
Halide::Func emit_conv(Builder& builder, const Node& node);
Halide::Func emit_maxpool(Builder& builder, const Node& node);
Halide::Func emit_reshape(Builder& builder, const Node& node);
Halide::Func emit_resize(Builder& builder, const Node& node);
Halide::Func emit_transpose(Builder& builder, const Node& node);
Halide::Func emit_constant(Builder& builder, const Node& node);
Halide::Func emit_gemm(Builder& builder, const Node& node);
Halide::Func emit_mul(Builder& builder, const Node& node);
Halide::Func emit_exp(Builder& builder, const Node& node);
Halide::Func emit_clip(Builder& builder, const Node& node);
Halide::Func emit_gather(Builder& builder, const Node& node);
Halide::Func emit_slice(Builder& builder, const Node& node);
Halide::Func emit_matmul(Builder& builder, const Node& node);
Halide::Func emit_unsqueeze(Builder& builder, const Node& node);
Halide::Func emit_shape(Builder& builder, const Node& node);
Halide::Func emit_concat(Builder& builder, const Node& node);
Halide::Func emit_expand(Builder& builder, const Node& node);
Halide::Func emit_gru(Builder& builder, const Node& node);

struct BuiltPipeline;

struct PristineSchedule {
    const ReductionRecord* record = nullptr;
    int channel_block = 0;
    Halide::Internal::FuncSchedule output;
    Halide::Internal::FuncSchedule helper;
    Halide::Internal::StageSchedule output_stage;
    Halide::Internal::StageSchedule helper_stage;
    Halide::Internal::StageSchedule helper_update;
};

struct PristineGruSchedule {
    const GruRecord* record = nullptr;
    Halide::Internal::FuncSchedule state;
    Halide::Internal::StageSchedule state_stage;
    Halide::Internal::StageSchedule state_update;
    Halide::Internal::FuncSchedule r_t;
    Halide::Internal::StageSchedule r_t_stage;
};

void refine_gpu_depthwise_schedule(BuiltPipeline& built);
std::vector<PristineSchedule> capture_gpu_convolutions(BuiltPipeline& built);
void refine_gpu_convolutions(BuiltPipeline& built, const std::vector<PristineSchedule>& captured);
std::vector<PristineGruSchedule> capture_gpu_gru(BuiltPipeline& built);
void refine_gpu_gru(BuiltPipeline& built, const std::vector<PristineGruSchedule>& captured);
void refine_gpu_storage(BuiltPipeline& built);
void refine_gpu_weight_layout(BuiltPipeline& built);
}
