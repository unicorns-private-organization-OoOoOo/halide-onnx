#include "halide_onnx/compiler/emitters.h"
#include "inference.h"
#include "halide_onnx/compiler/builder.h"
#include "halide_onnx/compiler/emit_ir.h"
#include "ort_math.h"
#include <Halide.h>

#include <algorithm>
#include <utility>
#include <vector>

namespace halide_onnx::compiler {

void infer_matmul(Graph& graph, Node& node) {
    inference::arity(node, 2, 2, 1);
    inference::attributes(node, {});
    const auto& left = inference::data(graph, node, 0).shape;
    const auto& right = inference::data(graph, node, 1).shape;
    if (left.size() < 2 || right.size() < 2) {
        node_error(node, "MatMul inputs must have rank >= 2");
    }
    const auto k_left = left[left.size() - 1];
    const auto k_right = right[right.size() - 2];
    if (k_left != k_right) {
        node_error(node, "MatMul inner dimensions do not match");
    }
    const std::size_t left_batch = left.size() - 2;
    const std::size_t right_batch = right.size() - 2;
    const std::size_t batch_rank = std::max(left_batch, right_batch);
    Shape output;
    output.reserve(batch_rank + 2);
    for (std::size_t axis = 0; axis < batch_rank; ++axis) {
        const auto ld = axis < batch_rank - left_batch ? 1 : left[axis - (batch_rank - left_batch)];
        const auto rd = axis < batch_rank - right_batch ? 1 : right[axis - (batch_rank - right_batch)];
        if (ld != rd && ld != 1 && rd != 1) {
            node_error(node, "MatMul batch dimensions cannot broadcast at axis " + std::to_string(axis));
        }
        output.push_back(std::max(ld, rd));
    }
    output.push_back(left[left.size() - 2]);
    output.push_back(right[right.size() - 1]);
    set_output_shape(graph, node, 0, std::move(output));
}

Halide::Func emit_matmul(Builder& builder, const Node& node) {
    const auto& output_name = node.outputs[0];
    auto output = builder.make_func(output_name);
    const auto variables = builder.vars(output_name);
    const auto out_rank = variables.size();
    const auto& left_shape = builder.shape(node.inputs[0]);
    const auto& right_shape = builder.shape(node.inputs[1]);
    const int k_extent = left_shape[left_shape.size() - 1];

    const std::size_t batch_rank = out_rank - 2;

    const auto batch_coords = [&](const Shape& op_shape) {
        const std::size_t op_batch = op_shape.size() - 2;
        const std::size_t leading = batch_rank - op_batch;
        std::vector<Halide::Expr> coords;
        coords.reserve(op_shape.size());
        for (std::size_t axis = 0; axis < op_batch; ++axis) {
            coords.push_back(op_shape[axis] == 1 ? Halide::Expr(0) : Halide::Expr(variables[leading + axis]));
        }
        return coords;
    };

    const auto product = [&](const Halide::Expr& k) {
        auto left_coords = batch_coords(left_shape);
        left_coords.push_back(variables[out_rank - 2]);
        left_coords.push_back(k);
        auto right_coords = batch_coords(right_shape);
        right_coords.push_back(k);
        right_coords.push_back(variables[out_rank - 1]);
        return call(builder.func(node.inputs[0]), left_coords) * call(builder.func(node.inputs[1]), right_coords);
    };

    if (builder.backend() == halide_onnx::Backend::Cuda && k_extent <= max_unrolled_dot) {
        define(output, variables, unrolled_dot(k_extent, [&](int k) { return product(k); }));
        // A handful of terms is cheap enough to fuse into consumers; leave those to the autoscheduler.
        if (k_extent >= 16) {
            builder.record_dot(output);
        }
    } else if (builder.backend() == halide_onnx::Backend::Cuda) {
        const Halide::RDom r(0, k_extent, "matmul_k");
        define(output, variables, Halide::sum(r, product(r), builder.make_helper(output_name, "matmul")));
    } else {
        // ONNX Runtime's arithmetic (prepacked-B MLAS SGEMM, FMA3 kernel): each block of ort::gemm_k_block k terms
        // sums from zero with one fused multiply-add per k, ascending, and is added onto the blocks before it.
        const int columns = right_shape.back();
        const int rows = left_shape[left_shape.size() - 2];
        Halide::Expr total;
        for (int k0 = 0; k0 < k_extent; k0 += ort::gemm_k_block) {
            auto helper = builder.make_helper(output_name, "matmul");
            const Halide::RDom r(k0, std::min(ort::gemm_k_block, k_extent - k0), "matmul_k");
            const Halide::Expr block = Halide::sum(r, product(r), helper);
            total = total.defined() ? ort::add(total, block) : block;
            helper.compute_root();
            if (columns >= 8) {
                // Columns are contiguous in B: up to eight independent 8-wide accumulators per row, each kept in a
                // register across the k loop (instead of a scalar k-long chain per output).
                int block_columns = 32;
                for (const int candidate : {64, 56, 48, 40, 32, 24, 16, 8}) {
                    if (candidate <= columns && columns % candidate == 0) {
                        block_columns = candidate;
                        break;
                    }
                }
                block_columns = std::min(block_columns, columns / 8 * 8);
                const Halide::Var column = variables[out_rank - 1];
                Halide::Var column_outer("mm_co"), column_inner("mm_ci"), lane_group("mm_cg"), lane("mm_cl");
                // The helper's dimensions follow the order its free vars appear in the product (row first); store
                // the vectorized column innermost.
                std::vector<Halide::Var> storage{column};
                for (const auto& arg : helper.args()) {
                    if (arg.name() != column.name()) {
                        storage.push_back(arg);
                    }
                }
                helper.reorder_storage(storage).vectorize(column, 8, Halide::TailStrategy::GuardWithIf);
                // Rows (and batches) stay outside the k loop, so the accumulators live in registers across it.
                std::vector<Halide::VarOrRVar> order{lane, lane_group, r.x, column_outer};
                for (const auto& arg : helper.args()) {
                    if (arg.name() != column.name()) {
                        order.emplace_back(arg);
                    }
                }
                helper.update()
                    .split(column, column_outer, column_inner, block_columns, Halide::TailStrategy::GuardWithIf)
                    .split(column_inner, lane_group, lane, 8)
                    .reorder(order)
                    .vectorize(lane);
                if (block_columns > 8) {
                    helper.update().unroll(lane_group);
                }
            } else if (rows >= 8) {
                // Too few columns to vectorize across: 8 rows at a time (rows are the helper's innermost dimension),
                // each row's accumulator in its own lane.
                const Halide::Var row = variables[out_rank - 2];
                Halide::Var row_outer("mm_ro"), row_inner("mm_ri");
                helper.vectorize(row, 8, Halide::TailStrategy::GuardWithIf);
                helper.update()
                    .split(row, row_outer, row_inner, 8, Halide::TailStrategy::GuardWithIf)
                    .reorder(row_inner, r.x, row_outer)
                    .vectorize(row_inner);
            }
        }
        define(output, variables, total);
    }
    schedule_pointwise(builder, node, output);
    builder.set_func(output_name, output);
    return output;
}

}
