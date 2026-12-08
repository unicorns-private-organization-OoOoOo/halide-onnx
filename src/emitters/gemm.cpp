#include "halide_onnx/compiler/emitters.h"
#include "inference.h"
#include "halide_onnx/compiler/builder.h"
#include "halide_onnx/compiler/emit_ir.h"
#include "ort_math.h"
#include <Halide.h>

#include <algorithm>
#include <array>
#include <unordered_map>
#include <unordered_set>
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
    // contiguous instead of one cache line per thread. On the CPU the same layout lets each k step be a vector FMA
    // over 8 output columns (several independent accumulators) instead of a k-long dot product per output.
    const bool cpu = builder.backend() == halide_onnx::Backend::Cpu;
    const bool b_transposed = (unrolled || cpu) && trans_b && b_weights != nullptr && b_weights->shape.size() == 2 &&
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

    Halide::Expr bias;
    if (node.inputs.size() == 3 && !node.inputs[2].empty() && beta != 0.0f) {
        const auto& c_name = node.inputs[2];
        const auto& c_shape = builder.shape(c_name);
        std::vector<Halide::Expr> c_coords;
        c_coords.reserve(c_shape.size());
        const std::size_t leading = 2 - c_shape.size();
        for (std::size_t axis = 0; axis < c_shape.size(); ++axis) {
            c_coords.push_back(c_shape[axis] == 1 ? Halide::Expr(0) : Halide::Expr(variables[leading + axis]));
        }
        bias = call(builder.func(c_name), c_coords);
        if (beta != 1.0f) {
            bias = cpu ? ort::mul(bias, beta) : beta * bias;
        }
    }

    if (!cpu) {
        Halide::Expr acc;
        if (unrolled) {
            acc = unrolled_dot(k_extent, [&](int k) { return product(k); });
        } else {
            const Halide::RDom r(0, k_extent, "gemm_k");
            acc = Halide::sum(r, product(r), builder.make_helper(output_name, "gemm"));
        }
        if (alpha != 1.0f) {
            acc = alpha * acc;
        }
        if (bias.defined()) {
            acc = acc + bias;
        }
        define(output, variables, acc);
        if (unrolled) {
            builder.record_dot(output);
        }
        schedule_pointwise(builder, node, output);
        builder.set_func(output_name, output);
        return output;
    }

    // ONNX Runtime's arithmetic (prepacked-B MLAS SGEMM, FMA3 kernel): each block of ort::gemm_k_block k terms sums
    // from zero with one fused multiply-add per k, ascending, then lands on the output, which starts from beta * C:
    // out = fma(block, alpha, out), or block * alpha for the first block without C.
    const auto columns = builder.shape(output_name).back();
    const auto rows = builder.shape(output_name).front();
    Halide::Expr acc = bias;
    for (int k0 = 0; k0 < k_extent; k0 += ort::gemm_k_block) {
        auto helper = builder.make_helper(output_name, "gemm");
        const Halide::RDom r(k0, std::min(ort::gemm_k_block, k_extent - k0), "gemm_k");
        const Halide::Expr block = Halide::sum(r, product(r), helper);
        if (!acc.defined()) {
            acc = alpha != 1.0f ? ort::mul(block, alpha) : block;
        } else {
            acc = alpha != 1.0f ? ort::fused(block, alpha, acc) : ort::add(acc, block);
        }
        helper.compute_root();
        if (columns >= 8) {
            // Blocks of 8-wide accumulators over the output columns, each kept in a register across the k loop, one
            // FMA per k step for 8 outputs (B rows along k make the B loads gathers).
            int block_columns = 32;
            for (const int candidate : {64, 56, 48, 40, 32, 24, 16, 8}) {
                if (candidate <= columns && columns % candidate == 0) {
                    block_columns = candidate;
                    break;
                }
            }
            block_columns = std::min(block_columns, columns / 8 * 8);
            const Halide::Var column = variables[1];
            Halide::Var column_outer("gemm_co"), column_inner("gemm_ci"), lane_group("gemm_cg"), lane("gemm_cl");
            std::vector<Halide::Var> storage{column};
            for (const auto& arg : helper.args()) {
                if (arg.name() != column.name()) {
                    storage.push_back(arg);
                }
            }
            helper.reorder_storage(storage).vectorize(column, 8, Halide::TailStrategy::GuardWithIf);
            helper.update()
                .split(column, column_outer, column_inner, block_columns, Halide::TailStrategy::GuardWithIf)
                .split(column_inner, lane_group, lane, 8)
                .reorder(lane, lane_group, r.x, column_outer, variables[0])
                .vectorize(lane);
            if (block_columns > 8) {
                helper.update().unroll(lane_group);
            }
            // A row is re-read for every column block; materialize it once (it may be an inlined concat/select).
            Halide::Func(a_func).in(helper).compute_root();
        } else if (rows >= 8) {
            // Too few columns to vectorize across: 8 rows at a time, each row's accumulator in its own lane.
            const Halide::Var row = variables[0];
            Halide::Var row_outer("gemm_ro"), row_inner("gemm_ri");
            helper.vectorize(row, 8, Halide::TailStrategy::GuardWithIf);
            helper.update()
                .split(row, row_outer, row_inner, 8, Halide::TailStrategy::GuardWithIf)
                .reorder(row_inner, r.x, row_outer)
                .vectorize(row_inner);
        }
    }
    define(output, variables, acc);
    schedule_pointwise(builder, node, output);
    builder.set_func(output_name, output);
    return output;
}

namespace {

// compute_root, all pure dims fused into one, one GPU thread per element.
Halide::Var fuse_all(Halide::Func func) {
    const auto args = func.args();
    Halide::Var fused = args[0];
    for (std::size_t index = 1; index < args.size(); ++index) {
        const Halide::Var next(fused.name() + "_" + args[index].name());
        func.fuse(fused, args[index], next);
        fused = next;
    }
    return fused;
}

constexpr int block_threads = 64;

void schedule_flat_root(Halide::Func func, const std::string& prefix) {
    const Halide::Var fused = fuse_all(func);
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

// Non-inline funcs `func` reads, looking through inline callees except those named in `stop`.
void collect_reads(const Halide::Internal::Function& func, const std::unordered_set<std::string>& stop,
                   std::unordered_set<std::string>& seen, std::unordered_set<std::string>& reads) {
    for (const auto& [name, callee] : Halide::Internal::find_direct_calls(func)) {
        if (inlined(callee) && !stop.contains(name)) {
            if (seen.insert(name).second) {
                collect_reads(callee, stop, seen, reads);
            }
        } else {
            reads.insert(name);
        }
    }
}

// Whether evaluating func inline costs transcendental calls (directly or through funcs inlined into it). Funcs named
// in `stop` are not looked into.
bool calls_transcendentals(const Halide::Internal::Function& func, const std::unordered_set<std::string>& stop) {
    class Finder : public Halide::Internal::IRVisitor {
    public:
        explicit Finder(const std::unordered_set<std::string>& stop) : stop_(stop) {}
        bool found = false;
    private:
        using Halide::Internal::IRVisitor::visit;
        void visit(const Halide::Internal::Call* op) override {
            if (op->call_type == Halide::Internal::Call::PureExtern ||
                op->call_type == Halide::Internal::Call::Extern) {
                found = true;
            } else if (op->call_type == Halide::Internal::Call::Halide && op->func.defined() &&
                       !stop_.contains(op->name)) {
                const Halide::Internal::Function callee(op->func);
                if (inlined(callee) && calls_transcendentals(callee, stop_)) {
                    found = true;
                }
            }
            if (!found) {
                IRVisitor::visit(op);
            }
        }
        const std::unordered_set<std::string>& stop_;
    };
    Finder finder(stop);
    for (const auto& value : func.values()) {
        value.accept(&finder);
    }
    return finder.found;
}

std::unordered_set<std::string> dot_names(const Builder& builder) {
    std::unordered_set<std::string> names;
    for (const auto& dot : builder.dots()) {
        names.insert(dot.name());
    }
    return names;
}

// Funcs evaluated inline, element for element, as part of `root`: reached from it only through calls whose
// arguments are the caller's own pure vars (no broadcast or reindexing). A 0 index stands in for a size-1 dim, which
// shows as a caller var no expression uses. Dots met on the way are listed in `dots` (with whether every call
// reaching them was such an identity call) but not entered.
void elementwise_closure(const Halide::Internal::Function& root, const std::unordered_set<std::string>& dot_set,
                         const std::unordered_set<std::string>& outputs, std::unordered_set<std::string>& closure,
                         std::unordered_map<std::string, bool>& dots) {
    class Calls : public Halide::Internal::IRVisitor {
    public:
        std::vector<const Halide::Internal::Call*> calls;
        std::unordered_set<std::string> used;
    private:
        using Halide::Internal::IRVisitor::visit;
        void visit(const Halide::Internal::Call* op) override {
            if (op->call_type == Halide::Internal::Call::Halide && op->func.defined()) {
                calls.push_back(op);
            }
            IRVisitor::visit(op);
        }
        void visit(const Halide::Internal::Variable* op) override {
            used.insert(op->name);
        }
    };
    const auto identity = [](const Halide::Internal::Call* call, const std::vector<std::string>& args,
                             const std::unordered_set<std::string>& used) {
        if (call->args.size() != args.size()) {
            return false;
        }
        for (std::size_t index = 0; index < args.size(); ++index) {
            const auto* variable = call->args[index].as<Halide::Internal::Variable>();
            const bool same = variable != nullptr && variable->name == args[index];
            if (!same && !(Halide::Internal::is_const_zero(call->args[index]) && !used.contains(args[index]))) {
                return false;
            }
        }
        return true;
    };
    std::vector<Halide::Internal::Function> pending{root};
    closure.insert(root.name());
    while (!pending.empty()) {
        const auto func = pending.back();
        pending.pop_back();
        const auto args = func.args();
        Calls calls;
        for (const auto& value : func.values()) {
            value.accept(&calls);
        }
        for (const auto* call : calls.calls) {
            const Halide::Internal::Function callee(call->func);
            const bool elementwise = identity(call, args, calls.used);
            if (dot_set.contains(callee.name())) {
                const auto [entry, inserted] = dots.emplace(callee.name(), elementwise);
                entry->second = entry->second && elementwise;
            } else if (elementwise && inlined(callee) && !outputs.contains(callee.name()) &&
                       closure.insert(callee.name()).second) {
                pending.push_back(callee);
            }
        }
    }
}

// Element count of every emitted node output, by Func name.
std::unordered_map<std::string, std::int64_t> func_sizes(Builder& builder) {
    std::unordered_map<std::string, std::int64_t> sizes;
    for (const auto index : builder.graph().live_nodes) {
        for (const auto& output : builder.graph().nodes[index].outputs) {
            if (output.empty() || find_initializer(builder.graph(), output) != nullptr) {
                continue;
            }
            std::int64_t count = 1;
            for (const auto extent : builder.shape(output)) {
                count *= extent;
            }
            sizes.emplace(builder.func(output).name(), count);
        }
    }
    return sizes;
}

}

std::vector<PristineFuncSchedule> capture_gpu_dots(BuiltPipeline& built) {
    std::vector<PristineFuncSchedule> captured;
    if (!built.target.has_gpu_feature() || !built.builder) {
        return captured;
    }
    const auto dots = dot_names(*built.builder);
    std::unordered_set<std::string> taken = dots;
    std::unordered_set<std::string> outputs;
    for (const auto& output : built.pipeline.outputs()) {
        outputs.insert(output.name());
    }
    std::map<Halide::Internal::FunctionPtr, Halide::Internal::FunctionPtr> copied;
    for (const auto& dot : built.builder->dots()) {
        captured.push_back(capture_func_schedule(dot, copied));
    }
    // Operands with transcendentals (e.g. the previous layer's SiLU) are scheduled together with the dots, along with
    // everything they evaluate element for element (the refine may fuse the previous dot into them).
    for (const auto& dot : built.builder->dots()) {
        for (const auto& [name, callee] : Halide::Internal::find_direct_calls(dot.function())) {
            if (dots.contains(name) || callee.has_update_definition() || !calls_transcendentals(callee, dots)) {
                continue;
            }
            std::unordered_set<std::string> closure;
            std::unordered_map<std::string, bool> reached;
            elementwise_closure(callee, dots, outputs, closure, reached);
            for (const auto& [member, function] : Halide::Internal::find_transitive_calls(callee)) {
                if (closure.contains(member) && taken.insert(member).second) {
                    captured.push_back(capture_func_schedule(Halide::Func(function), copied));
                }
            }
            if (taken.insert(name).second) {
                captured.push_back(capture_func_schedule(Halide::Func(callee), copied));
            }
        }
    }
    // The remaining operands keep the autoscheduler's schedule unless the refine stages them into the dot's kernel.
    for (const auto& dot : built.builder->dots()) {
        for (const auto& [name, callee] : Halide::Internal::find_direct_calls(dot.function())) {
            if (!dots.contains(name) && !outputs.contains(name) && !callee.has_update_definition() &&
                taken.insert(name).second) {
                captured.push_back(capture_func_schedule(Halide::Func(callee), copied));
            }
        }
    }
    // Small outputs computed from dots get the flat schedule as well, so that dots only they read can be staged
    // into their kernel.
    constexpr std::int64_t max_output_host = 4096;
    const auto sizes = func_sizes(*built.builder);
    for (const auto& output : built.pipeline.outputs()) {
        const auto size = sizes.find(output.name());
        if (taken.contains(output.name()) || output.function().has_update_definition() || size == sizes.end() ||
            size->second > max_output_host) {
            continue;
        }
        const auto calls = Halide::Internal::find_transitive_calls(output.function());
        if (std::ranges::none_of(calls, [&](const auto& entry) { return dots.contains(entry.first); })) {
            continue;
        }
        taken.insert(output.name());
        captured.push_back(capture_func_schedule(output, copied));
    }
    return captured;
}

namespace {

constexpr std::int64_t max_stage_threads = 256;

// Each of these tiny layers costs a kernel launch, which dominates its work. A small root whose only reader is
// another root is evaluated inside each block of that reader (in shared memory, one element per thread, behind a
// barrier) instead of in a kernel of its own. Every block of the host kernel recomputes it, so only producers cheap
// to repeat qualify. Returns the host kernel of each root and plain producer (itself when it keeps its own kernel or
// schedule). None of them is scheduled yet; only roots can host.
std::unordered_map<std::string, std::string> staging_hosts(BuiltPipeline& built,
                                                           const std::unordered_map<std::string, std::string>& roots,
                                                           const std::unordered_set<std::string>& plain,
                                                           const std::unordered_set<std::string>& outputs,
                                                           const std::unordered_map<std::string, std::int64_t>& sizes) {
    constexpr std::int64_t max_recomputed = 4096; // staged elements summed over the host kernel's blocks
    std::unordered_set<std::string> stop = outputs;
    stop.insert(plain.begin(), plain.end());
    for (const auto& [name, prefix] : roots) {
        stop.insert(name);
    }
    std::unordered_map<std::string, std::vector<std::string>> readers;
    const auto add_reader = [&](const std::string& name, const Halide::Internal::Function& function) {
        if (inlined(function) && !stop.contains(name)) {
            return;
        }
        std::unordered_set<std::string> seen, reads;
        collect_reads(function, stop, seen, reads);
        for (const auto& read : reads) {
            readers[read].push_back(name);
        }
    };
    std::map<std::string, Halide::Internal::Function> funcs;
    for (const auto& output : built.pipeline.outputs()) {
        funcs.merge(Halide::Internal::find_transitive_calls(output.function()));
        funcs.emplace(output.name(), output.function());
    }
    for (const auto& [name, function] : funcs) {
        add_reader(name, function);
    }
    std::unordered_map<std::string, std::string> hosts;
    const auto host_of = [&](const auto& self, const std::string& name) -> std::string {
        if (const auto found = hosts.find(name); found != hosts.end()) {
            return found->second;
        }
        std::string host = name;
        const auto reader = readers.find(name);
        const auto size = sizes.find(name);
        if (!outputs.contains(name) && reader != readers.end() && reader->second.size() == 1 &&
            roots.contains(reader->second.front()) && size != sizes.end() && size->second <= max_stage_threads) {
            std::string candidate = self(self, reader->second.front());
            const auto host_size = sizes.find(candidate);
            if (host_size != sizes.end() &&
                size->second * ((host_size->second + block_threads - 1) / block_threads) <= max_recomputed) {
                host = std::move(candidate);
            }
        }
        hosts.emplace(name, host);
        return host;
    };
    for (const auto& [name, prefix] : roots) {
        host_of(host_of, name);
    }
    for (const auto& name : plain) {
        host_of(host_of, name);
    }
    return hosts;
}

// The autoscheduler gives index-only copies of a root (Unsqueeze/Reshape outputs: one call, nothing else) kernels
// of their own. Inline them: their readers then read the root directly, which can then be staged into them.
void inline_root_copies(BuiltPipeline& built, const std::unordered_map<std::string, std::string>& roots,
                        const std::unordered_set<std::string>& outputs) {
    std::map<std::string, Halide::Internal::Function> funcs;
    for (const auto& output : built.pipeline.outputs()) {
        funcs.merge(Halide::Internal::find_transitive_calls(output.function()));
    }
    std::unordered_set<std::string> hosting; // funcs something else is computed or stored inside
    for (const auto& [name, function] : funcs) {
        hosting.insert(function.schedule().compute_level().func_name());
        hosting.insert(function.schedule().store_level().func_name());
    }
    for (auto& [name, function] : funcs) {
        if (outputs.contains(name) || roots.contains(name) || hosting.contains(name) || inlined(function) ||
            function.values().size() != 1) {
            continue;
        }
        const auto* call = function.values()[0].as<Halide::Internal::Call>();
        if (call == nullptr || call->call_type != Halide::Internal::Call::Halide || !roots.contains(call->name)) {
            continue;
        }
        for (auto& dim : function.definition().schedule().dims()) {
            dim.for_type = Halide::Internal::ForType::Serial;
        }
        function.schedule().store_level() = Halide::LoopLevel::inlined();
        function.schedule().compute_level() = Halide::LoopLevel::inlined();
    }
}

}

void refine_gpu_dots(BuiltPipeline& built, const std::vector<PristineFuncSchedule>& captured) {
    if (captured.empty() || !built.target.has_gpu_feature()) {
        return;
    }
    // The autoscheduler tends to give these tiny-output, long-reduction funcs 16-thread blocks or inline them into
    // consumers (recomputing the whole dot per consumer element). One kernel each, one thread per output.
    const auto dots = dot_names(*built.builder);
    std::unordered_set<std::string> operands;
    for (const auto& dot : built.builder->dots()) {
        for (const auto& [name, callee] : Halide::Internal::find_direct_calls(dot.function())) {
            operands.insert(name);
        }
    }
    // Plain (transcendental-free) operands keep the autoscheduler's schedule unless they are staged below.
    std::map<Halide::Internal::FunctionPtr, Halide::Internal::FunctionPtr> copied;
    std::unordered_map<std::string, PristineFuncSchedule> plain;
    for (const auto& owned : captured) {
        const auto& name = owned.function.name();
        if (operands.contains(name) && !dots.contains(name) && !calls_transcendentals(owned.function, dots)) {
            plain.emplace(name, capture_func_schedule(Halide::Func(owned.function), copied));
        }
    }
    restore_func_schedules(built, captured);
    std::unordered_set<std::string> outputs;
    std::unordered_map<std::string, std::unordered_set<std::string>> consumers;
    for (const auto& output : built.pipeline.outputs()) {
        outputs.insert(output.name());
        for (const auto& [name, function] : Halide::Internal::find_transitive_calls(output.function())) {
            for (const auto& [callee, unused] : Halide::Internal::find_direct_calls(function)) {
                consumers[callee].insert(name);
            }
        }
    }
    // An inlined operand with transcendentals would be re-evaluated by every output thread for every k on a handful
    // of threads; evaluate it once per element in its own kernel instead. When that operand is the only,
    // element-for-element consumer of the previous dot (dot -> SiLU -> dot), the previous dot is evaluated inside
    // the operand's kernel rather than in a kernel of its own.
    std::unordered_set<std::string> fused;
    std::unordered_map<std::string, std::string> roots; // name -> loop var prefix
    for (const auto& owned : captured) {
        if (dots.contains(owned.function.name()) || !operands.contains(owned.function.name()) ||
            plain.contains(owned.function.name())) {
            continue;
        }
        std::unordered_set<std::string> closure;
        std::unordered_map<std::string, bool> reached;
        elementwise_closure(owned.function, dots, outputs, closure, reached);
        for (const auto& [dot, identity] : reached) {
            const auto& users = consumers[dot];
            if (identity && !outputs.contains(dot) &&
                std::ranges::all_of(users, [&](const std::string& user) { return closure.contains(user); })) {
                fused.insert(dot);
            }
        }
        roots.emplace(owned.function.name(), "dotin");
    }
    for (const auto& owned : captured) {
        if (dots.contains(owned.function.name()) && !fused.contains(owned.function.name())) {
            roots.emplace(owned.function.name(), "dot");
        }
    }
    for (const auto& owned : captured) {
        if (outputs.contains(owned.function.name()) && !dots.contains(owned.function.name()) &&
            !plain.contains(owned.function.name())) {
            roots.emplace(owned.function.name(), "out");
        }
    }
    inline_root_copies(built, roots, outputs);
    const auto sizes = func_sizes(*built.builder);
    std::unordered_set<std::string> plain_names;
    for (const auto& [name, schedule] : plain) {
        plain_names.insert(name);
    }
    const auto hosts = staging_hosts(built, roots, plain_names, outputs, sizes);
    std::unordered_map<std::string, Halide::Internal::Function> functions;
    for (const auto& owned : captured) {
        functions.emplace(owned.function.name(), owned.function);
    }
    for (const auto& [name, schedule] : plain) {
        // Placed inside one of the rescheduled funcs' loops: those loops are gone, so it stays inline (pristine).
        const bool placed_inside = functions.contains(schedule.schedule.compute_level().func_name()) ||
                                   functions.contains(schedule.schedule.store_level().func_name());
        if (hosts.at(name) == name && !placed_inside) {
            auto function = functions.at(name);
            function.schedule() = schedule.schedule;
            function.definition().schedule() = schedule.stages[0];
        }
    }
    const auto stage = [&](Halide::Func func, const std::string& name) {
        const auto& host = hosts.at(name);
        const Halide::Var fused_var = fuse_all(func);
        const int threads = static_cast<int>((sizes.at(name) + 31) / 32 * 32);
        Halide::Var outer("stage_outer"), inner("stage_inner");
        func.split(fused_var, outer, inner, threads, Halide::TailStrategy::GuardWithIf)
            .compute_at(Halide::Func(functions.at(host)), Halide::Var(roots.at(host) + "_outer"))
            .store_in(Halide::MemoryType::GPUShared)
            .gpu_threads(inner);
    };
    for (const auto& [name, prefix] : roots) {
        Halide::Func func(functions.at(name));
        const auto& host = hosts.at(name);
        if (host == name) {
            schedule_flat_root(func, prefix);
            continue;
        }
        stage(func, name);
    }
    for (const auto& [name, schedule] : plain) {
        if (hosts.at(name) != name) {
            stage(Halide::Func(functions.at(name)), name);
        }
    }
}

}
