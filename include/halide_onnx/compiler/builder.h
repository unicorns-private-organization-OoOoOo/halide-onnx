#pragma once

#include "halide_onnx/compiled_model.h"
#include "halide_onnx/compiler/ir.h"

#include "Halide.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace halide_onnx::compiler {

// PackedOutput8: rank-4 conv weights [O, C, kh, kw] stored as [O/8, C, kh, kw, 8].
// Transposed2D: [N, K] or [1, N, K] stored as [K, N].
// PackedRows8: rank-3 [1, G, K] (GRU W/R) stored as [G/8, K, 8].
enum class WeightLayout { Raw, PackedOutput8, Transposed2D, PackedRows8 };

enum class ReductionKind { Convolution, MaxPool };

struct ReductionEligibility {
    bool depthwise_spatial = false;
};

struct InputBinding {
    std::string original_name;
    std::string actual_name;
    Shape shape;
    Halide::ImageParam parameter;
};

struct WeightBinding {
    std::string original_name;
    std::string actual_name;
    Shape shape;
    std::size_t initializer_index = 0;
    WeightLayout layout = WeightLayout::Raw;
    Halide::Buffer<float> backing;
    Halide::ImageParam parameter;
};

struct ReductionRecord {
    std::size_t node_index = 0;
    std::string output_name;
    std::string output_func_name;
    std::string helper_func_name;
    std::vector<std::string> rvar_names;
    std::vector<Halide::RVar> rvars;
    Halide::Func output;
    Halide::Func helper;
    Halide::RDom domain;
    ReductionKind kind = ReductionKind::Convolution;
    ReductionEligibility eligibility;
};

struct GruRecord {
    Halide::Func state;
    Halide::Var j;
    Halide::Var b;
    Halide::Var t;
    Halide::RVar rj;
    Halide::RVar rt;
    Halide::Func r_t;
    Halide::Func xw;
    Halide::Func w_t;
    Halide::Func ring;
    Halide::Var g;
    Halide::Var k;
    Halide::Var gh;
    Halide::Var l;
    int lanes = 0;
    int steps = 0;
    // r_t / w_t read compile-time transposed weights directly (no transpose kernels needed).
    bool pretransposed = false;
    // The GRU input X (the xw stage reads it once per gate row and step).
    Halide::Func x;
};

class Builder {
public:
    Builder(Graph graph, halide_onnx::Backend backend);
    Builder(const Builder&) = delete;
    Builder& operator=(const Builder&) = delete;
    Builder(Builder&&) = delete;
    Builder& operator=(Builder&&) = delete;

    const Graph& graph() const;
    halide_onnx::Backend backend() const;
    const Shape& shape(std::string_view name) const;
    Halide::Func func(std::string_view name);
    Halide::Func make_func(std::string_view name);
    void set_func(std::string_view name, Halide::Func function);
    std::vector<Halide::Var> vars(std::string_view name);
    Halide::ImageParam initializer_param(std::string_view name, WeightLayout layout);
    Halide::Func make_helper(std::string_view owner, std::string_view role);
    void record_reduction(const Node& node, const Halide::Func& output, const Halide::Func& helper,
                          const Halide::RDom& domain, ReductionKind kind,
                          ReductionEligibility eligibility = {});
    std::size_t consumers(std::string_view name) const;
    bool is_output(std::string_view name) const;
    bool inline_ok(std::string_view name) const;
    std::vector<InputBinding>& input_bindings();
    const std::vector<InputBinding>& input_bindings() const;
    std::vector<WeightBinding>& weight_bindings();
    const std::vector<WeightBinding>& weight_bindings() const;
    const std::vector<ReductionRecord>& reductions() const;
    void record_gru(GruRecord record);
    const std::vector<GruRecord>& grus() const;
    // CUDA Gemm/MatMul outputs written as unrolled dot products (see unrolled_dot); refine_gpu_dots schedules them.
    void record_dot(const Halide::Func& output);
    const std::vector<Halide::Func>& dots() const;
    const std::vector<Halide::Func>& helpers() const;
    const std::vector<std::string>& helper_owners() const;
private:
    Graph graph_;
    halide_onnx::Backend backend_;
    NameMap<std::size_t> consumers_;
    NameMap<Halide::Func> funcs_;
    NameMap<std::vector<Halide::Var>> vars_;
    NameMap<std::size_t> tensor_ids_;
    std::size_t next_tensor_id_ = 0;
    std::vector<InputBinding> inputs_;
    std::vector<WeightBinding> weights_;
    std::vector<Halide::Func> helpers_;
    std::vector<std::string> helper_owners_;
    std::vector<ReductionRecord> reductions_;
    std::vector<GruRecord> grus_;
    std::vector<Halide::Func> dots_;
    std::unordered_set<std::string, NameHash, std::equal_to<>> outputs_;
    std::size_t tensor_id(std::string_view name);
    Halide::Func constant_func(std::string_view name);
};

std::vector<Halide::Expr> reverse_axes(std::span<const Halide::Expr> onnx_order);
std::vector<Halide::Var> reverse_axes(std::span<const Halide::Var> onnx_order);
Halide::Expr call(const Halide::Func& func, std::span<const Halide::Expr> onnx_order);
void define(Halide::Func& func, std::span<const Halide::Var> onnx_order, const Halide::Expr& value);

}
