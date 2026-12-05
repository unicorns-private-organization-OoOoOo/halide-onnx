#include "halide_onnx/compiler/emitters.h"
#include "inference.h"
#include "halide_onnx/compiler/builder.h"
#include "halide_onnx/compiler/emit_ir.h"
#include <Halide.h>

#include <algorithm>
#include <array>
#include <utility>
#include <vector>

namespace halide_onnx::compiler {

void infer_gemm(Graph& graph, Node& node) {
    inference::arity(node, 2, 3, 1);
    inference::attributes(node, {"alpha", "beta", "transA", "transB"});
    const auto trans_a = inference::integer(node, "transA", 0);
    const auto trans_b = inference::integer(node, "transB", 0);
    if ((trans_a != 0 && trans_a != 1) || (trans_b != 0 && trans_b != 1)) {
        node_error(node, "attributes 'transA' and 'transB' must be 0 or 1");
    }
    (void)inference::floating(node, "alpha", 1.0f);
    (void)inference::floating(node, "beta", 1.0f);

    const auto& a_shape = inference::data(graph, node, 0).shape;
    const auto& b_shape = inference::data(graph, node, 1).shape;
    if (a_shape.size() != 2 || b_shape.size() != 2) {
        node_error(node, "Gemm inputs A and B must be rank-2 tensors");
    }
    const auto m = trans_a ? a_shape[1] : a_shape[0];
    const auto k_a = trans_a ? a_shape[0] : a_shape[1];
    const auto k_b = trans_b ? b_shape[1] : b_shape[0];
    const auto n = trans_b ? b_shape[0] : b_shape[1];
    if (k_a != k_b) {
        node_error(node, "Gemm inner dimensions do not match");
    }
    Shape output{m, n};
    if (node.inputs.size() == 3 && !node.inputs[2].empty()) {
        const auto& c_shape = inference::data(graph, node, 2).shape;
        if (c_shape.size() > 2) {
            node_error(node, "Gemm bias C must have rank 0..2");
        }
        const std::size_t leading = 2 - c_shape.size();
        for (std::size_t axis = 0; axis < c_shape.size(); ++axis) {
            if (c_shape[axis] != 1 && c_shape[axis] != output[leading + axis]) {
                node_error(node, "Gemm bias C is not unidirectional-broadcastable to [M, N]");
            }
        }
    }
    set_output_shape(graph, node, 0, std::move(output));
}

Halide::Func emit_gemm(Builder& builder, const Node& node) {
    const auto& output_name = node.outputs[0];
    auto output = builder.make_func(output_name);
    const auto variables = builder.vars(output_name);
    const auto trans_a = inference::integer(const_cast<Node&>(node), "transA", 0) != 0;
    const auto trans_b = inference::integer(const_cast<Node&>(node), "transB", 0) != 0;
    const float alpha = inference::floating(const_cast<Node&>(node), "alpha", 1.0f);
    const float beta = inference::floating(const_cast<Node&>(node), "beta", 1.0f);

    const auto& a_shape = builder.shape(node.inputs[0]);
    const int k_extent = trans_a ? a_shape[0] : a_shape[1];
    const auto a_func = builder.func(node.inputs[0]);
    const auto b_func = builder.func(node.inputs[1]);
    const auto product = [&](const Halide::Expr& k) {
        const std::array<Halide::Expr, 2> a_coords =
            trans_a ? std::array<Halide::Expr, 2>{k, variables[0]} : std::array<Halide::Expr, 2>{variables[0], k};
        const std::array<Halide::Expr, 2> b_coords =
            trans_b ? std::array<Halide::Expr, 2>{variables[1], k} : std::array<Halide::Expr, 2>{k, variables[1]};
        return call(a_func, a_coords) * call(b_func, b_coords);
    };

    Halide::RDom r(0, k_extent, "gemm_k");
    Halide::Func helper;
    Halide::Expr acc;
    if (builder.backend() == halide_onnx::Backend::Cuda && k_extent <= max_unrolled_dot) {
        acc = unrolled_dot(k_extent, [&](int k) { return product(k); });
    } else {
        helper = builder.make_helper(output_name, "gemm");
        acc = Halide::sum(r, product(r), helper);
    }
    if (alpha != 1.0f) {
        acc = alpha * acc;
    }
    if (node.inputs.size() == 3 && !node.inputs[2].empty() && beta != 0.0f) {
        const auto& c_name = node.inputs[2];
        const auto& c_shape = builder.shape(c_name);
        std::vector<Halide::Expr> c_coords;
        c_coords.reserve(c_shape.size());
        const std::size_t leading = 2 - c_shape.size();
        for (std::size_t axis = 0; axis < c_shape.size(); ++axis) {
            c_coords.push_back(c_shape[axis] == 1 ? Halide::Expr(0) : Halide::Expr(variables[leading + axis]));
        }
        Halide::Expr c_val = call(builder.func(c_name), c_coords);
        if (beta != 1.0f) {
            c_val = beta * c_val;
        }
        acc = acc + c_val;
    }
    define(output, variables, acc);
    if (builder.backend() == halide_onnx::Backend::Cpu) {
        helper.compute_root();
        const auto columns = builder.shape(output_name).back();
        if (trans_b && k_extent % 8 == 0 && k_extent >= 16) {
            // B rows are contiguous along k: accumulate 8-wide partial sums along k (rfactor) and reduce the lanes
            // at the end, instead of a scalar k-long dependency chain per output.
            Halide::RVar k_outer("gemm_ko"), k_inner("gemm_ki");
            Halide::Var lane("gemm_lane");
            Halide::Func partial = helper.update().split(r.x, k_outer, k_inner, 8).rfactor(k_inner, lane);
            partial.compute_root().vectorize(lane);
            partial.update().reorder(lane, k_outer).vectorize(lane);
        } else if (!trans_b && columns >= 8) {
            // B rows are contiguous along the output columns: one 8-wide FMA per k step.
            helper.vectorize(variables[1], 8, Halide::TailStrategy::GuardWithIf);
            helper.update().vectorize(variables[1], 8, Halide::TailStrategy::GuardWithIf);
        }
    }
    schedule_pointwise(builder, node, output);
    builder.set_func(output_name, output);
    return output;
}

}
