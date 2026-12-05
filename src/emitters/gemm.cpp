#include "halide_onnx/compiler/emitters.h"
#include "inference.h"
#include "halide_onnx/compiler/builder.h"
#include "halide_onnx/compiler/emit_ir.h"
#include <Halide.h>

#include <algorithm>
#include <array>
#include <utility>
#include <variant>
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
    const bool unrolled = builder.backend() == halide_onnx::Backend::Cuda && k_extent <= max_unrolled_dot;
    const auto* b_weights = find_initializer(builder.graph(), node.inputs[1]);
    // One GPU thread per output column: a [k, n] copy of [n, k] weights makes each k step's loads across a warp
    // contiguous instead of one cache line per thread.
    const bool b_transposed = unrolled && trans_b && b_weights != nullptr && b_weights->shape.size() == 2 &&
                              std::holds_alternative<std::vector<float>>(b_weights->values);
    const auto a_func = builder.func(node.inputs[0]);
    const Halide::Func b_func = b_transposed
        ? Halide::Func(builder.initializer_param(node.inputs[1], WeightLayout::Transposed2D))
        : builder.func(node.inputs[1]);
    const bool b_rows_along_k = trans_b && !b_transposed;
    const auto product = [&](const Halide::Expr& k) {
        const std::array<Halide::Expr, 2> a_coords =
            trans_a ? std::array<Halide::Expr, 2>{k, variables[0]} : std::array<Halide::Expr, 2>{variables[0], k};
        const std::array<Halide::Expr, 2> b_coords =
            b_rows_along_k ? std::array<Halide::Expr, 2>{variables[1], k} : std::array<Halide::Expr, 2>{k, variables[1]};
        return call(a_func, a_coords) * call(b_func, b_coords);
    };

    // CPU transB: the reduction runs over the multiple-of-8 prefix (vectorized along k below); the few leftover k
    // terms are added explicitly.
    const bool cpu_rfactor = builder.backend() == halide_onnx::Backend::Cpu && trans_b && k_extent >= 16;
    const int k_reduced = cpu_rfactor ? k_extent / 8 * 8 : k_extent;
    Halide::RDom r(0, k_reduced, "gemm_k");
    Halide::Func helper;
    Halide::Expr acc;
    if (unrolled) {
        acc = unrolled_dot(k_extent, [&](int k) { return product(k); });
    } else {
        helper = builder.make_helper(output_name, "gemm");
        acc = Halide::sum(r, product(r), helper);
        for (int k = k_reduced; k < k_extent; ++k) {
            acc += product(k);
        }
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
    if (!helper.defined()) {
        builder.record_dot(output);
    }
    if (builder.backend() == halide_onnx::Backend::Cpu) {
        helper.compute_root();
        const auto columns = builder.shape(output_name).back();
        if (cpu_rfactor) {
            // B rows are contiguous along k: accumulate 8-wide partial sums along k (rfactor) and reduce the lanes
            // at the end, instead of a scalar k-long dependency chain per output.
            Halide::RVar k_outer("gemm_ko"), k_inner("gemm_ki");
            Halide::Var lane("gemm_lane");
            Halide::Func partial = helper.update().split(r.x, k_outer, k_inner, 8).rfactor(k_inner, lane);
            // rfactor appends the lane dimension outermost; store it innermost so the vector stores and the final
            // lane reduction are contiguous.
            std::vector<Halide::Var> storage{lane};
            for (const auto& arg : partial.args()) {
                if (arg.name() != lane.name()) {
                    storage.push_back(arg);
                }
            }
            partial.compute_root().reorder_storage(storage).vectorize(lane);
            partial.update().reorder(lane, k_outer).vectorize(lane);
            // A row is re-read for every output column; materialize it once (it may be an inlined concat/select).
            Halide::Func(a_func).in(partial).compute_root();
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

namespace {

// compute_root, all pure dims fused into one, one GPU thread per element.
void schedule_flat_root(Halide::Func func, const std::string& prefix) {
    constexpr int block_threads = 64;
    const auto args = func.args();
    Halide::Var fused = args[0];
    for (std::size_t index = 1; index < args.size(); ++index) {
        const Halide::Var next(fused.name() + "_" + args[index].name());
        func.fuse(fused, args[index], next);
        fused = next;
    }
    Halide::Var outer(prefix + "_outer"), inner(prefix + "_inner");
    func.compute_root()
        .split(fused, outer, inner, block_threads, Halide::TailStrategy::GuardWithIf)
        .gpu_blocks(outer)
        .gpu_threads(inner);
}

// Whether a (possibly unlocked) compute level is inline. Only the var name can be read before locking.
bool inlined(const Halide::Internal::Function& func) {
    const auto& name = func.schedule().compute_level().var_name();
    return !func.has_update_definition() &&
           (name == Halide::LoopLevel::inlined().var_name() || name == Halide::LoopLevel().var_name());
}

// Whether evaluating func inline costs transcendental calls (directly or through funcs inlined into it).
bool calls_transcendentals(const Halide::Internal::Function& func) {
    class Finder : public Halide::Internal::IRVisitor {
    public:
        bool found = false;
    private:
        using Halide::Internal::IRVisitor::visit;
        void visit(const Halide::Internal::Call* op) override {
            if (op->call_type == Halide::Internal::Call::PureExtern ||
                op->call_type == Halide::Internal::Call::Extern) {
                found = true;
            } else if (op->call_type == Halide::Internal::Call::Halide && op->func.defined()) {
                const Halide::Internal::Function callee(op->func);
                if (inlined(callee) && calls_transcendentals(callee)) {
                    found = true;
                }
            }
            if (!found) {
                IRVisitor::visit(op);
            }
        }
    };
    Finder finder;
    for (const auto& value : func.values()) {
        value.accept(&finder);
    }
    return finder.found;
}

}

std::vector<PristineFuncSchedule> capture_gpu_dots(BuiltPipeline& built) {
    std::vector<PristineFuncSchedule> captured;
    if (!built.target.has_gpu_feature() || !built.builder) {
        return captured;
    }
    std::map<Halide::Internal::FunctionPtr, Halide::Internal::FunctionPtr> copied;
    for (const auto& dot : built.builder->dots()) {
        captured.push_back(capture_func_schedule(dot, copied));
    }
    return captured;
}

void refine_gpu_dots(BuiltPipeline& built, const std::vector<PristineFuncSchedule>& captured) {
    if (captured.empty() || !built.target.has_gpu_feature()) {
        return;
    }
    // The autoscheduler tends to give these tiny-output, long-reduction funcs 16-thread blocks or inline them into
    // consumers (recomputing the whole dot per consumer element). One kernel each, one thread per output.
    restore_func_schedules(built, captured);
    for (const auto& owned : captured) {
        schedule_flat_root(Halide::Func(owned.function), "dot");
    }
    // An inlined operand with transcendentals (e.g. the previous layer's SiLU) would be re-evaluated by every output
    // thread for every k on a handful of threads; evaluate it once per element in its own kernel instead.
    for (const auto& owned : captured) {
        for (const auto& [name, callee] : Halide::Internal::find_direct_calls(owned.function)) {
            if (inlined(callee) && calls_transcendentals(callee)) {
                schedule_flat_root(Halide::Func(callee), "dotin");
            }
        }
    }
}

}
