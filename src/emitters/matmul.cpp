#include "halide_onnx/compiler/emitters.h"
#include "inference.h"
#include "halide_onnx/compiler/builder.h"
#include "halide_onnx/compiler/emit_ir.h"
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

    Halide::RDom r(0, k_extent, "matmul_k");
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
    } else {
        auto helper = builder.make_helper(output_name, "matmul");
        define(output, variables, Halide::sum(r, product(r), helper));
        if (builder.backend() == halide_onnx::Backend::Cpu) {
            helper.compute_root();
            const int columns = right_shape.back();
            if (columns >= 8) {
                // Columns are contiguous in B: up to eight independent 8-wide accumulators per row, each kept in a
                // register across the k loop (instead of a scalar k-long chain per output).
                int block = 32;
                for (const int candidate : {64, 56, 48, 40, 32, 24, 16, 8}) {
                    if (candidate <= columns && columns % candidate == 0) {
                        block = candidate;
                        break;
                    }
                }
                block = std::min(block, columns / 8 * 8);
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
                    .split(column, column_outer, column_inner, block, Halide::TailStrategy::GuardWithIf)
                    .split(column_inner, lane_group, lane, 8)
                    .reorder(order)
                    .vectorize(lane);
                if (block > 8) {
                    helper.update().unroll(lane_group);
                }
            } else if (k_extent >= 16 && k_extent % 8 == 0) {
                // Too few columns to vectorize across: accumulate 8-wide partial sums along k (rfactor) and reduce
                // the lanes at the end. The A operand (often an inlined activation) is then evaluated 8 lanes at a
                // time along k instead of one scalar element per step of a k-long chain.
                Halide::RVar k_outer("mm_ko"), k_inner("mm_ki");
                Halide::Var lane("mm_lane");
                Halide::Func partial = helper.update().split(r.x, k_outer, k_inner, 8).rfactor(k_inner, lane);
                std::vector<Halide::Var> storage{lane};
                for (const auto& arg : partial.args()) {
                    if (arg.name() != lane.name()) {
                        storage.push_back(arg);
                    }
                }
                partial.compute_root().reorder_storage(storage).vectorize(lane);
                partial.update().reorder(lane, k_outer).vectorize(lane);
            }
        }
    }
    schedule_pointwise(builder, node, output);
    builder.set_func(output_name, output);
    return output;
}

}
