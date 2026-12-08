#include "halide_onnx/compiler/emitters.h"
#include "inference.h"
#include "halide_onnx/compiler/builder.h"
#include "halide_onnx/compiler/emit_ir.h"
#include "ort_math.h"
#include <Halide.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace halide_onnx::compiler {
namespace {

namespace hi = Halide::Internal;

// Names bound inside the loop body; a load indexed by any of them cannot move outside the loop.
class LocalNames : public hi::IRVisitor {
public:
    std::vector<std::string> names;

protected:
    using hi::IRVisitor::visit;

    void visit(const hi::Let* op) override {
        names.push_back(op->name);
        hi::IRVisitor::visit(op);
    }
    void visit(const hi::LetStmt* op) override {
        names.push_back(op->name);
        hi::IRVisitor::visit(op);
    }
    void visit(const hi::For* op) override {
        names.push_back(op->name);
        hi::IRVisitor::visit(op);
    }
};

// Lifts loads whose index does not depend on the loop (or anything bound inside it) out of the loop. `written` is
// the one buffer the loop stores to; its loads are never lifted.
class HoistLoads : public hi::IRMutator {
public:
    HoistLoads(std::string loop, std::string written) : loop_(std::move(loop)), written_(std::move(written)) {}
    std::vector<std::pair<std::string, Halide::Expr>> lifted;
    hi::Scope<> locals;

protected:
    using hi::IRMutator::visit;

    Halide::Expr visit(const hi::Load* op) override {
        if (op->name == written_ || hi::expr_uses_vars(op->index, locals) || !hi::is_const_one(op->predicate)) {
            return hi::IRMutator::visit(op);
        }
        const Halide::Expr load(op);
        for (const auto& [name, value] : lifted) {
            if (hi::equal(value, load)) {
                return hi::Variable::make(op->type, name);
            }
        }
        const std::string name = loop_ + ".w" + std::to_string(lifted.size());
        lifted.emplace_back(name, load);
        return hi::Variable::make(op->type, name);
    }

private:
    std::string loop_;
    std::string written_;
};

// Rewrites the single-kernel GRU phase loop (one thread per lane, `lanes` threads, serial loop over phases r):
//  * Halide does not place a barrier after a thread loop nested in a serial block-level loop when the data flows
//    through global memory, so each phase gets an explicit barrier at its end.
//  * Loads that do not depend on the phase (the R row, the recurrent bias) are lifted out of the loop: the barrier
//    stops LLVM from hoisting them, and each thread then keeps its R row in registers for the whole sequence.
//  * Phase-to-phase traffic goes through a two-slot ring in shared memory instead of an L2 round trip: every state
//    store is mirrored into ring cell ((r + q) % 2) * lanes + lane, and every state load whose index is
//    r * lanes + q * lanes + lane (q in {0, 1}) reads that cell instead. Global stores are kept for the outputs.
//    Two slots suffice for this algorithm: a phase reads slot q=1 written by the previous phase, and the only q=0
//    read is a lane's own previous hidden value, read by its owning thread before that thread overwrites the cell.
//    The ring storage is a shared Func the schedule realizes at block level so the launch sizes it.
//  * The input projections (`inputs`) a phase reads are loaded one phase ahead into registers, so their global
//    latency overlaps the previous phase instead of sitting at the head of the gate chain.
class GruStepRewrite : public hi::IRMutator {
public:
    GruStepRewrite(std::string loop_name, std::string state, std::string ring, int lanes, std::string inputs)
        : loop_name_(std::move(loop_name)), state_(std::move(state)), ring_(std::move(ring)), lanes_(lanes),
          inputs_(std::move(inputs)) {}

protected:
    using hi::IRMutator::visit;

    hi::Stmt visit(const hi::Allocate* op) override {
        const bool ring = op->memory_type == Halide::MemoryType::GPUShared &&
                          (op->name == ring_ || op->name.rfind(ring_ + ".", 0) == 0);
        if (!ring) {
            return hi::IRMutator::visit(op);
        }
        const std::string saved = ring_alloc_;
        ring_alloc_ = op->name;
        hi::Stmt result = hi::IRMutator::visit(op);
        ring_alloc_ = saved;
        return result;
    }

    hi::Stmt visit(const hi::LetStmt* op) override {
        outer_lets_.emplace_back(op->name, op->value);
        hi::Stmt result = hi::IRMutator::visit(op);
        outer_lets_.pop_back();
        return result;
    }

    hi::Stmt visit(const hi::For* op) override {
        const bool thread_loop = op->for_type == hi::ForType::GPUThread;
        const std::string saved_thread = thread_var_;
        if (thread_loop) {
            thread_var_ = op->name;
            const auto* extent = op->extent.as<hi::IntImm>();
            thread_extent_ = extent != nullptr ? static_cast<int>(extent->value) : -1;
        }
        hi::Stmt mutated = hi::IRMutator::visit(op);
        thread_var_ = saved_thread;
        if (op->name != loop_name_ && op->name != loop_name_ + ".rebased") {
            return mutated;
        }
        const auto* loop = mutated.as<hi::For>();
        HoistLoads hoist(loop->name, state_);
        LocalNames locals;
        loop->body.accept(&locals);
        hoist.locals.push(loop->name);
        for (const auto& name : locals.names) {
            hoist.locals.push(name);
        }
        hi::Stmt body = hoist.mutate(loop->body);
        const bool use_ring = !ring_alloc_.empty() && thread_extent_ == lanes_ && !thread_var_.empty();
        if (use_ring) {
            RingAccesses ring(*this, loop->name);
            body = ring.mutate(body);
        }
        std::vector<hi::Stmt> tail{barrier()};
        PrefetchLoads prefetch(inputs_, loop->name + ".input_slots");
        const hi::Stmt prefetched = prefetch.mutate(body);
        const bool use_prefetch = !prefetch.failed && !prefetch.indices.empty();
        std::vector<std::pair<std::string, Halide::Expr>> next_loads;
        if (use_prefetch) {
            body = prefetched;
            const Halide::Expr r = hi::Variable::make(Halide::Int(32), loop->name);
            for (std::size_t slot = 0; slot < prefetch.indices.size(); ++slot) {
                const std::string name = loop->name + ".input_next" + std::to_string(slot);
                next_loads.emplace_back(name, load(inputs_, hi::substitute(loop->name, r + 1, prefetch.indices[slot])));
                tail.push_back(hi::Store::make(prefetch.slots, hi::Variable::make(Halide::Float(32), name),
                                               static_cast<int>(slot), Halide::Parameter(), hi::const_true(),
                                               hi::ModulusRemainder()));
            }
        }
        hi::Stmt step = hi::Block::make(body, hi::Block::make(tail));
        for (auto it = next_loads.rbegin(); it != next_loads.rend(); ++it) {
            step = hi::LetStmt::make(it->first, it->second, step);
        }
        hi::Stmt result = hi::For::make(loop->name, loop->min, loop->extent, loop->for_type, loop->partition_policy,
                                         loop->device_api, step);
        if (use_prefetch) {
            std::vector<hi::Stmt> first;
            for (std::size_t slot = 0; slot < prefetch.indices.size(); ++slot) {
                first.push_back(hi::Store::make(prefetch.slots,
                                                load(inputs_, hi::substitute(loop->name, loop->min, prefetch.indices[slot])),
                                                static_cast<int>(slot), Halide::Parameter(), hi::const_true(),
                                                hi::ModulusRemainder()));
            }
            first.push_back(result);
            result = hi::Allocate::make(prefetch.slots, Halide::Float(32), Halide::MemoryType::Register,
                                        {static_cast<int>(prefetch.indices.size())}, hi::const_true(),
                                        hi::Block::make(first));
        }
        if (use_ring) {
            // The first phases read slots written by the separate initialization kernel: copy them in.
            const Halide::Expr lane = hi::Variable::make(Halide::Int(32), thread_var_);
            std::vector<hi::Stmt> init;
            for (int q = 0; q < 2; ++q) {
                const Halide::Expr cell = lane + q * lanes_;
                init.push_back(hi::Store::make(ring_alloc_, load(state_, cell), cell, Halide::Parameter(),
                                               hi::const_true(), hi::ModulusRemainder()));
            }
            init.push_back(barrier());
            init.push_back(result);
            result = hi::Block::make(init);
        }
        for (auto it = hoist.lifted.rbegin(); it != hoist.lifted.rend(); ++it) {
            result = hi::LetStmt::make(it->first, it->second, result);
        }
        return result;
    }

private:
    static hi::Stmt barrier() {
        return hi::Evaluate::make(hi::Call::make(
            Halide::Int(32), hi::Call::gpu_thread_barrier,
            {hi::IntImm::make(Halide::Int(32), hi::CodeGen_GPU_Dev::MemoryFenceType::Device | hi::CodeGen_GPU_Dev::MemoryFenceType::Shared)},
            hi::Call::Intrinsic));
    }

    static Halide::Expr load(const std::string& name, const Halide::Expr& index) {
        return hi::Load::make(Halide::Float(32), name, index, Halide::Buffer<>(), Halide::Parameter(), hi::const_true(),
                              hi::ModulusRemainder());
    }

    // Redirects loads of `buffer` in the phase loop body to a register array (`slots`) filled one phase ahead.
    // indices holds each distinct load index with the body's own lets expanded, so it can be re-evaluated for
    // another phase outside the body.
    class PrefetchLoads : public hi::IRMutator {
    public:
        PrefetchLoads(std::string buffer, std::string slot_name)
            : slots(std::move(slot_name)), buffer_(std::move(buffer)) {}
        std::string slots;
        std::vector<Halide::Expr> indices;
        bool failed = false;

    protected:
        using hi::IRMutator::visit;

        Halide::Expr visit(const hi::Let* op) override {
            const Halide::Expr value = mutate(op->value);
            lets_.emplace_back(op->name, op->value);
            const Halide::Expr body = mutate(op->body);
            lets_.pop_back();
            return hi::Let::make(op->name, value, body);
        }

        hi::Stmt visit(const hi::LetStmt* op) override {
            const Halide::Expr value = mutate(op->value);
            lets_.emplace_back(op->name, op->value);
            const hi::Stmt body = mutate(op->body);
            lets_.pop_back();
            return hi::LetStmt::make(op->name, value, body);
        }

        hi::Stmt visit(const hi::For* op) override {
            // A load inside a nested loop would depend on that loop's variable.
            if (hi::stmt_uses_var(op->body, op->name)) {
                lets_.emplace_back(op->name, Halide::Expr());
                hi::Stmt result = hi::IRMutator::visit(op);
                lets_.pop_back();
                return result;
            }
            return hi::IRMutator::visit(op);
        }

        Halide::Expr visit(const hi::Load* op) override {
            if (op->name != buffer_ || !hi::is_const_one(op->predicate) || op->type != Halide::Float(32)) {
                return hi::IRMutator::visit(op);
            }
            Halide::Expr full = op->index;
            for (auto it = lets_.rbegin(); it != lets_.rend(); ++it) {
                if (!hi::expr_uses_var(full, it->first)) {
                    continue;
                }
                if (!it->second.defined()) {
                    failed = true;
                    return hi::IRMutator::visit(op);
                }
                full = hi::substitute(it->first, it->second, full);
            }
            full = hi::simplify(full);
            std::size_t slot = 0;
            while (slot < indices.size() && !hi::equal(indices[slot], full)) {
                ++slot;
            }
            if (slot == indices.size()) {
                indices.push_back(full);
            }
            return load(slots, static_cast<int>(slot));
        }

    private:
        std::string buffer_;
        std::vector<std::pair<std::string, Halide::Expr>> lets_;
    };

    // Redirects state loads/stores of the phase loop body to the shared ring (see class comment).
    class RingAccesses : public hi::IRMutator {
    public:
        RingAccesses(const GruStepRewrite& owner, std::string loop) : owner_(owner), loop_(std::move(loop)) {}

    protected:
        using hi::IRMutator::visit;

        Halide::Expr visit(const hi::Let* op) override {
            const Halide::Expr value = mutate(op->value);
            inner_lets_.emplace_back(op->name, op->value);
            const Halide::Expr body = mutate(op->body);
            inner_lets_.pop_back();
            return hi::Let::make(op->name, value, body);
        }

        hi::Stmt visit(const hi::LetStmt* op) override {
            const Halide::Expr value = mutate(op->value);
            inner_lets_.emplace_back(op->name, op->value);
            const hi::Stmt body = mutate(op->body);
            inner_lets_.pop_back();
            return hi::LetStmt::make(op->name, value, body);
        }

        Halide::Expr visit(const hi::Load* op) override {
            Halide::Expr cell;
            if (op->name == owner_.state_ && hi::is_const_one(op->predicate) && locate(op->index, {0, 1}, cell)) {
                return load(owner_.ring_alloc_, cell);
            }
            return hi::IRMutator::visit(op);
        }

        hi::Stmt visit(const hi::Store* op) override {
            Halide::Expr cell;
            if (op->name != owner_.state_ || !hi::is_const_one(op->predicate) || !locate(op->index, {1, 2}, cell)) {
                return hi::IRMutator::visit(op);
            }
            const Halide::Expr value = mutate(op->value);
            const std::string name = loop_ + ".ring_value" + std::to_string(stores_++);
            const Halide::Expr var = hi::Variable::make(value.type(), name);
            const hi::Stmt both = hi::Block::make(
                hi::Store::make(op->name, var, op->index, op->param, op->predicate, op->alignment),
                hi::Store::make(owner_.ring_alloc_, var, cell, Halide::Parameter(), hi::const_true(),
                                hi::ModulusRemainder()));
            return hi::LetStmt::make(name, value, both);
        }

    private:
        // index == r * lanes + q * lanes + lane with lane in [0, lanes) for one allowed q -> ring cell.
        bool locate(const Halide::Expr& index, std::pair<int, int> allowed_q, Halide::Expr& cell) const {
            Halide::Expr full = index;
            for (int pass = 0; pass < 8 && hi::expr_uses_vars(full, let_scope()); ++pass) {
                for (auto it = inner_lets_.rbegin(); it != inner_lets_.rend(); ++it) {
                    full = hi::substitute(it->first, it->second, full);
                }
                for (auto it = owner_.outer_lets_.rbegin(); it != owner_.outer_lets_.rend(); ++it) {
                    full = hi::substitute(it->first, it->second, full);
                }
            }
            const Halide::Expr r = hi::Variable::make(Halide::Int(32), loop_);
            const Halide::Expr at0 = hi::simplify(hi::substitute(loop_, 0, full));
            const Halide::Expr stride = hi::simplify(hi::substitute(loop_, 1, full) - at0);
            const auto* stride_imm = stride.as<hi::IntImm>();
            if (stride_imm == nullptr || stride_imm->value != owner_.lanes_ ||
                !hi::is_const_zero(hi::simplify(full - (r * owner_.lanes_ + at0)))) {
                return false;
            }
            hi::Scope<hi::Interval> bounds;
            bounds.push(owner_.thread_var_, hi::Interval(0, owner_.lanes_ - 1));
            const hi::Interval range = hi::bounds_of_expr_in_scope(at0, bounds);
            const auto* lo = range.has_lower_bound() ? hi::simplify(range.min).as<hi::IntImm>() : nullptr;
            const auto* hi_ = range.has_upper_bound() ? hi::simplify(range.max).as<hi::IntImm>() : nullptr;
            if (lo == nullptr || hi_ == nullptr) {
                return false;
            }
            const auto q = static_cast<int>(lo->value >= 0 ? lo->value / owner_.lanes_ : -1);
            if ((q != allowed_q.first && q != allowed_q.second) || lo->value < 0 ||
                hi_->value >= static_cast<std::int64_t>(q + 1) * owner_.lanes_) {
                return false;
            }
            cell = ((r + q) % 2) * owner_.lanes_ + hi::simplify(at0 - q * owner_.lanes_);
            return true;
        }

        hi::Scope<> let_scope() const {
            hi::Scope<> scope;
            for (const auto& [name, value] : inner_lets_) {
                scope.push(name);
            }
            for (const auto& [name, value] : owner_.outer_lets_) {
                scope.push(name);
            }
            return scope;
        }

        const GruStepRewrite& owner_;
        std::string loop_;
        std::vector<std::pair<std::string, Halide::Expr>> inner_lets_;
        int stores_ = 0;
    };

    std::string loop_name_;
    std::string state_;
    std::string ring_;
    int lanes_;
    std::string inputs_;
    std::string ring_alloc_;
    std::string thread_var_;
    int thread_extent_ = -1;
    std::vector<std::pair<std::string, Halide::Expr>> outer_lets_;
};

// Lifts loads that do not depend on the named loop (or anything bound inside it) out of that loop, so a thread
// looping over several outputs keeps the shared operands in registers instead of re-reading them. `written` is the
// buffer the loop produces.
class HoistInvariantLoads : public hi::IRMutator {
public:
    HoistInvariantLoads(std::string loop_name, std::string written)
        : loop_name_(std::move(loop_name)), written_(std::move(written)) {}

protected:
    using hi::IRMutator::visit;

    hi::Stmt visit(const hi::For* op) override {
        hi::Stmt mutated = hi::IRMutator::visit(op);
        if (op->name != loop_name_ && op->name != loop_name_ + ".rebased") {
            return mutated;
        }
        const auto* loop = mutated.as<hi::For>();
        HoistLoads hoist(loop->name, written_);
        LocalNames locals;
        loop->body.accept(&locals);
        hoist.locals.push(loop->name);
        for (const auto& name : locals.names) {
            hoist.locals.push(name);
        }
        hi::Stmt result = hi::For::make(loop->name, loop->min, loop->extent, loop->for_type, loop->partition_policy,
                                         loop->device_api, hoist.mutate(loop->body));
        for (auto it = hoist.lifted.rbegin(); it != hoist.lifted.rend(); ++it) {
            result = hi::LetStmt::make(it->first, it->second, result);
        }
        return result;
    }

private:
    std::string loop_name_;
    std::string written_;
};

// Rows per register block of a CPU GEMV over 8-wide AVX vectors: FMA latency is 4 cycles on two ports, so at least
// eight independent accumulators keep both busy; twelve (96 rows) still leave registers for the broadcast operand.
int cpu_accumulator_block(int rows) {
    for (const int block : {96, 64, 48, 32, 16}) {
        if (rows % block == 0) {
            return block;
        }
    }
    return 8;
}

// Constant weights reach the pipeline dense in their physical layout (the session binds them that way, and so does
// the compiler's own backing). Stating the extents and strides lets LLVM address rows with constant displacements
// instead of carrying runtime strides through the inner loops.
Halide::ImageParam dense_initializer(Builder& builder, const std::string& name, WeightLayout layout) {
    Halide::ImageParam param = builder.initializer_param(name, layout);
    for (const auto& binding : builder.weight_bindings()) {
        if (binding.parameter.name() != param.name()) {
            continue;
        }
        int stride = 1;
        for (int d = 0; d < param.dimensions(); ++d) {
            const int extent = binding.shape[binding.shape.size() - 1 - static_cast<std::size_t>(d)];
            param.dim(d).set_bounds(0, extent).set_stride(stride);
            stride *= extent;
        }
    }
    return param;
}

// Inlines `x` and, transitively, the producers that feed nothing but it (an input layer computed element for
// element), so the one reader computes them where it stages X instead of separate kernels writing X first.
// Stops at funcs with updates, recorded dots, pipeline outputs and funcs something else is placed inside.
void inline_private_producers(BuiltPipeline& built, const hi::Function& x, const std::string& reader) {
    std::map<std::string, hi::Function> funcs;
    std::unordered_set<std::string> outputs;
    for (const auto& output : built.pipeline.outputs()) {
        funcs.merge(hi::find_transitive_calls(output.function()));
        outputs.insert(output.name());
    }
    std::unordered_map<std::string, std::unordered_set<std::string>> callers;
    std::unordered_set<std::string> hosting;
    for (const auto& [name, function] : funcs) {
        for (const auto& [callee, unused] : hi::find_direct_calls(function)) {
            callers[callee].insert(name);
        }
        hosting.insert(function.schedule().compute_level().func_name());
        hosting.insert(function.schedule().store_level().func_name());
    }
    std::unordered_set<std::string> blocked = outputs;
    for (const auto& dot : built.builder->dots()) {
        blocked.insert(dot.name());
    }
    std::unordered_set<std::string> absorbed{reader};
    std::vector<hi::Function> pending{x};
    while (!pending.empty()) {
        hi::Function function = pending.back();
        pending.pop_back();
        const auto& name = function.name();
        if (absorbed.contains(name) || blocked.contains(name) || hosting.contains(name) ||
            function.has_update_definition() ||
            !std::ranges::all_of(callers[name], [&](const std::string& caller) { return absorbed.contains(caller); })) {
            continue;
        }
        absorbed.insert(name);
        for (auto& dim : function.definition().schedule().dims()) {
            dim.for_type = hi::ForType::Serial;
        }
        function.schedule().store_level() = Halide::LoopLevel::inlined();
        function.schedule().compute_level() = Halide::LoopLevel::inlined();
        for (auto [callee, callee_function] : hi::find_direct_calls(function)) {
            // A wrapper the autoscheduler made for this reader would be placed inside loops that no longer exist.
            callee_function.schedule().wrappers().erase(name);
            pending.push_back(callee_function);
        }
    }
}

}

void infer_gru(Graph& graph, Node& node) {
    inference::arity(node, 3, 6, 2);
    inference::attributes(node, {"hidden_size", "linear_before_reset", "direction", "layout", "activations"});
    const auto hidden_size = inference::integer(node, "hidden_size", -1);
    if (hidden_size <= 0) {
        node_error(node, "GRU requires a positive 'hidden_size' attribute");
    }
    const auto linear_before_reset = inference::integer(node, "linear_before_reset", 0);
    if (linear_before_reset != 1) {
        node_error(node, "GRU currently supports only 'linear_before_reset'=1");
    }
    if (inference::string(node, "direction", "forward") != "forward") {
        node_error(node, "GRU currently supports only 'forward' direction");
    }
    if (inference::integer(node, "layout", 0) != 0) {
        node_error(node, "GRU currently supports only layout=0");
    }
    if (node.inputs.size() >= 5 && !node.inputs[4].empty()) {
        node_error(node, "GRU sequence_lens input is unsupported; omit or leave empty");
    }

    const auto& x_shape = inference::data(graph, node, 0).shape;
    const auto& w_shape = inference::data(graph, node, 1).shape;
    const auto& r_shape = inference::data(graph, node, 2).shape;
    if (x_shape.size() != 3 || w_shape.size() != 3 || r_shape.size() != 3) {
        node_error(node, "GRU X, W, R must be rank-3 tensors");
    }
    const auto seq_len = x_shape[0];
    const auto batch_size = x_shape[1];
    const auto input_size = x_shape[2];
    const auto h = static_cast<std::int32_t>(hidden_size);
    if (w_shape != Shape{1, 3 * h, input_size}) {
        node_error(node, "GRU W shape must be [1, 3*hidden_size, input_size]");
    }
    if (r_shape != Shape{1, 3 * h, h}) {
        node_error(node, "GRU R shape must be [1, 3*hidden_size, hidden_size]");
    }
    if (node.inputs.size() >= 4 && !node.inputs[3].empty()) {
        const auto& b_shape = inference::data(graph, node, 3).shape;
        if (b_shape != Shape{1, 6 * h}) {
            node_error(node, "GRU B shape must be [1, 6*hidden_size]");
        }
    }
    if (node.inputs.size() >= 6 && !node.inputs[5].empty()) {
        const auto& h0_shape = inference::data(graph, node, 5).shape;
        if (h0_shape != Shape{1, batch_size, h}) {
            node_error(node, "GRU initial_h shape must be [1, batch, hidden_size]");
        }
    }

    if (!node.outputs.empty() && !node.outputs[0].empty()) {
        set_output_shape(graph, node, 0, {seq_len, 1, batch_size, h});
    }
    if (node.outputs.size() >= 2 && !node.outputs[1].empty()) {
        set_output_shape(graph, node, 1, {1, batch_size, h});
    }
}

Halide::Func emit_gru(Builder& builder, const Node& node) {
    const auto& x_shape = builder.shape(node.inputs[0]);
    const int seq_len = x_shape[0];
    const int batch_size = x_shape[1];
    const int input_size = x_shape[2];
    const int h = static_cast<int>(inference::integer(const_cast<Node&>(node), "hidden_size", 0));
    const bool has_bias = node.inputs.size() >= 4 && !node.inputs[3].empty();
    const bool has_h0 = node.inputs.size() >= 6 && !node.inputs[5].empty();

    const std::string owner = !node.outputs[0].empty() ? node.outputs[0] : node.outputs[1];
    const auto x_func = builder.func(node.inputs[0]);
    const auto w_func = builder.func(node.inputs[1]);
    const auto r_func = builder.func(node.inputs[2]);
    const bool is_cpu = builder.backend() == halide_onnx::Backend::Cpu;

    const auto is_constant_weight = [&](const std::string& name) {
        const auto* weights = find_initializer(builder.graph(), name);
        return weights != nullptr && weights->shape.size() == 3 && weights->shape[0] == 1 &&
               std::holds_alternative<std::vector<float>>(weights->values);
    };

    const bool pack_cpu_8 = is_cpu && (3 * h) % 8 == 0;
    Halide::Func w_packed;
    Halide::Func r_packed;
    if (pack_cpu_8) {
        const auto packed = [&](const std::string& name, const Halide::Func& raw, std::string_view role) {
            if (is_constant_weight(name)) {
                // Constant weights: interleaved once at compile time instead of on every run.
                return Halide::Func(dense_initializer(builder, name, WeightLayout::PackedRows8));
            }
            Halide::Func runtime = builder.make_helper(owner, role);
            Halide::Var in8("gru_in8"), k8("gru_k8"), out8("gru_out8");
            runtime(in8, k8, out8) = call(raw, std::array<Halide::Expr, 3>{0, out8 * 8 + in8, k8});
            runtime.compute_root().vectorize(in8, 8);
            return runtime;
        };
        w_packed = packed(node.inputs[1], w_func, "gru_wp");
        r_packed = packed(node.inputs[2], r_func, "gru_rp");
    }

    // 1) X * W^T for all time steps, batches, and 3*H gate channels. The GPU folds Wb in; the CPU sums each block of
    //    input channels from zero, as ONNX Runtime does (its biases are added after the recurrent sums).
    Halide::Var gh("gru_gh"), b("gru_b"), t("gru_t");
    Halide::Var gv("gru_g"), kv("gru_k");
    auto xw = builder.make_helper(owner, "gru_xw");
    Halide::Func w_t;
    // Gate-row-major view of a [1, G, K] weight: constant weights are transposed at compile time ([K, G]);
    // otherwise the schedule materializes the transposed copy.
    const bool pretransposed = !is_cpu && is_constant_weight(node.inputs[1]) && is_constant_weight(node.inputs[2]);
    const auto gate_major = [&](const std::string& name, const Halide::Func& raw) {
        if (pretransposed) {
            return call(builder.initializer_param(name, WeightLayout::Transposed2D), std::array<Halide::Expr, 2>{kv, gv});
        }
        return call(raw, std::array<Halide::Expr, 3>{0, gv, kv});
    };
    std::vector<Halide::Func> xw_parts;
    if (!is_cpu) {
        // Gate-row-innermost copy of W so threads over gh read consecutive addresses; the input dot product is spelled
        // out with four partial sums so each output accumulates in registers.
        w_t = builder.make_helper(owner, "gru_wt");
        w_t(gv, kv) = gate_major(node.inputs[1], w_func);
        std::array<Halide::Expr, 4> parts;
        for (int k = 0; k < input_size; ++k) {
            const Halide::Expr term = call(x_func, std::array<Halide::Expr, 3>{t, b, k}) * w_t(gh, k);
            auto& part = parts[k % parts.size()];
            part = part.defined() ? part + term : term;
        }
        Halide::Expr total = has_bias ? call(builder.func(node.inputs[3]), std::array<Halide::Expr, 2>{0, gh})
                                      : Halide::Expr(0.0f);
        for (const auto& part : parts) {
            if (part.defined()) {
                total += part;
            }
        }
        xw(gh, b, t) = total;
    } else {
        for (int k0 = 0; k0 < input_size; k0 += ort::gemm_k_block) {
            auto part = xw_parts.empty() ? xw : builder.make_helper(owner, "gru_xw");
            const Halide::RDom rk(k0, std::min(ort::gemm_k_block, input_size - k0), "gru_rk");
            const std::array<Halide::Expr, 3> x_coords{t, b, rk};
            part(gh, b, t) = 0.0f;
            if (pack_cpu_8) {
                part(gh, b, t) += call(x_func, x_coords) * w_packed(gh % 8, rk, gh / 8);
            } else {
                const std::array<Halide::Expr, 3> w_coords{0, gh, rk};
                part(gh, b, t) += call(x_func, x_coords) * call(w_func, w_coords);
            }
            part.compute_root();
            if (pack_cpu_8) {
                Halide::Var gh_out("gh_out"), gh_in("gh_in");
                part.split(gh, gh_out, gh_in, 8).vectorize(gh_in, 8);
                // Each task owns a block of gate rows for a chunk of time steps, so its W block (rows x input channels)
                // stays in L1 across the chunk. Many small tasks let the calling thread start at once and the pool's
                // threads join as they wake. The zero fill is not worth a parallel loop.
                const int block = (3 * h) % 48 == 0 ? 48 : cpu_accumulator_block(3 * h);
                constexpr int steps_per_task = 10;
                Halide::Var t_out("t_out"), t_in("t_in"), task("gru_task");
                auto update = part.update();
                update.split(gh, gh_out, gh_in, block)
                    .split(t, t_out, t_in, steps_per_task, Halide::TailStrategy::GuardWithIf);
                if (block % 16 == 0) {
                    // Register tile of 16 rows x 5 steps: ten accumulators, and each channel loads two W vectors and
                    // five X values for ten FMAs, so the FMA ports rather than the loads set the pace.
                    Halide::Var gh_mid("gh_mid"), gh_reg("gh_reg"), t_mid("t_mid"), t_reg("t_reg");
                    update.split(gh_in, gh_mid, gh_reg, 16)
                        .split(t_in, t_mid, t_reg, 5)
                        .reorder(gh_reg, t_reg, rk, gh_mid, t_mid, b, gh_out, t_out)
                        .vectorize(gh_reg, 8)
                        .unroll(gh_reg)
                        .unroll(t_reg);
                } else {
                    // A block of 8-wide accumulators stays in registers across the channel loop.
                    update.reorder(gh_in, rk, t_in, b, gh_out, t_out).vectorize(gh_in, 8);
                    if (block > 8) {
                        update.unroll(gh_in);
                    }
                }
                update.fuse(gh_out, t_out, task).parallel(task);
            } else {
                if (3 * h >= 8) {
                    part.vectorize(gh, 8);
                    part.update().vectorize(gh, 8);
                }
                if (seq_len >= 4) {
                    part.parallel(t);
                    part.update().parallel(t);
                }
            }
            xw_parts.push_back(part);
        }
    }

    Halide::Var j("gru_j"), rs("gru_rs");
    const bool emit_y = !node.outputs.empty() && !node.outputs[0].empty();
    const bool emit_yh = node.outputs.size() >= 2 && !node.outputs[1].empty();

    if (!is_cpu) {
        // Two phases per time step over 3*H lanes (lane = gate row): odd slots hold the recurrent dot products
        // R[g] . h + Rb[g] for every gate row, even slots hold the hidden state (lanes < H). Each lane only ever
        // touches its own R row, so the schedule can keep that row in registers for the whole sequence.
        const int lanes_total = 3 * h;
        auto state = builder.make_helper(owner, "gru_state");
        const std::array<Halide::Expr, 3> h0_coords{0, b, Halide::min(j, h - 1)};
        const Halide::Expr h0_expr = has_h0 ? call(builder.func(node.inputs[5]), h0_coords) : Halide::Expr(0.0f);
        state(j, b, t) = Halide::select(t == 0 && j < h, h0_expr, 0.0f);

        // Gate-row-innermost view of R so lanes read consecutive addresses for each k.
        auto r_t = builder.make_helper(owner, "gru_rt");
        r_t(gv, kv) = gate_major(node.inputs[2], r_func);

        Halide::RDom r(0, lanes_total, 1, 2 * seq_len, "gru_r");
        const Halide::RVar rj = r.x;
        const Halide::RVar rt = r.y;
        std::array<Halide::Expr, 4> parts;
        for (int k = 0; k < h; ++k) {
            const Halide::Expr term = state(k, b, rt - 1) * r_t(rj, k);
            auto& part = parts[k % parts.size()];
            part = part.defined() ? part + term : term;
        }
        Halide::Expr dot = has_bias ? call(builder.func(node.inputs[3]), std::array<Halide::Expr, 2>{0, 3 * h + rj})
                                    : Halide::Expr(0.0f);
        for (const auto& part : parts) {
            if (part.defined()) {
                dot += part;
            }
        }
        // CUDA approximate intrinsics (ex2.approx, rcp-based divide; a few ulp): the gate phase is a serial latency
        // chain between two barriers, and libdevice's precise expf/tanhf/division are several times longer.
        const auto gpu_fast = [](const char* name, std::vector<Halide::Expr> args) {
            return Halide::Internal::Call::make(Halide::Float(32), name, args, Halide::Internal::Call::PureExtern);
        };
        const auto gpu_sigmoid = [&](const Halide::Expr& v) {
            return gpu_fast("__nv_fast_fdividef", {1.0f, 1.0f + gpu_fast("__nv_fast_expf", {-v})});
        };
        const auto gpu_tanh = [&](const Halide::Expr& v) {
            return 1.0f - gpu_fast("__nv_fast_fdividef", {2.0f, 1.0f + gpu_fast("__nv_fast_expf", {2.0f * v})});
        };
        // Clamped so the (discarded) gate branch of a dot-phase lane stays inside xw/state bounds.
        const Halide::Expr unit = Halide::min(rj, h - 1);
        const Halide::Expr step = Halide::max(rt / 2 - 1, 0);
        const Halide::Expr z_gate = gpu_sigmoid(xw(unit, b, step) + state(unit, b, rt - 1));
        const Halide::Expr r_gate = gpu_sigmoid(xw(h + unit, b, step) + state(h + unit, b, rt - 1));
        const Halide::Expr n_gate = gpu_tanh(xw(2 * h + unit, b, step) + r_gate * state(2 * h + unit, b, rt - 1));
        // Not clamped: a linear index keeps this read eligible for the shared ring (state then also covers t = -1).
        const Halide::Expr new_h = (1.0f - z_gate) * n_gate + z_gate * state(unit, b, rt - 2);
        // Uniform per phase, so a real branch (not a select) skips the unused half of the work.
        const Halide::Expr is_dot_phase = rt % 2 == 1;
        const Halide::Expr value = Halide::Internal::Call::make(
            Halide::Float(32), Halide::Internal::Call::if_then_else,
            {is_dot_phase, dot, Halide::select(rj < h, new_h, 0.0f)}, Halide::Internal::Call::PureIntrinsic);
        // `ring` only exists to make Halide allocate (and size the launch for) a block-level shared buffer of two
        // phase slots; the lowering pass routes the phase-to-phase traffic through it. The guard is never true.
        auto ring = builder.make_helper(owner, "gru_ring");
        Halide::Var lv("gru_l");
        ring(lv) = 0.0f;
        state(rj, b, rt) = Halide::select(value > 3.0e38f, ring(rj + lanes_total * (rt % 2)), value);

        builder.record_gru(GruRecord{state, j, b, t, rj, rt, r_t, xw, w_t, ring, gv, kv, gh, lv, lanes_total,
                                     2 * seq_len, pretransposed, x_func});

        Halide::Func last_emitted;
        if (emit_y) {
            const auto& y_name = node.outputs[0];
            auto y_func = builder.make_func(y_name);
            const auto y_vars = builder.vars(y_name);
            define(y_func, y_vars, state(y_vars[3], y_vars[2], 2 * (y_vars[0] + 1)));
            builder.set_func(y_name, y_func);
            last_emitted = y_func;
        }
        if (emit_yh) {
            const auto& yh_name = node.outputs[1];
            auto yh_func = builder.make_func(yh_name);
            const auto yh_vars = builder.vars(yh_name);
            define(yh_func, yh_vars, state(yh_vars[2], yh_vars[1], 2 * seq_len));
            builder.set_func(yh_name, yh_func);
            last_emitted = yh_func;
        }
        return last_emitted;
    }

    // 2) Initial hidden state h_prev(j, b)
    auto h_prev = builder.make_helper(owner, "gru_h0");
    const std::array<Halide::Expr, 3> h0_coords{0, b, j};
    h_prev(j, b) = has_h0 ? call(builder.func(node.inputs[5]), h0_coords) : Halide::Expr(0.0f);
    h_prev.compute_root();
    if (h >= 8) {
        h_prev.vectorize(j, 8);
    }

    std::vector<Halide::Func> y_steps;
    if (emit_y) {
        y_steps.reserve(static_cast<std::size_t>(seq_len));
    }

    // Gates in ONNX Runtime's arithmetic (ort_math.h): the update gate through MLAS's logistic, the reset gate as
    // 0.5 (1 + tanh(x / 2)) and the candidate through rnn_helpers' rational tanh. Wb + Rb is pre-added for z and r;
    // the candidate takes Rb onto its recurrent sum and Wb after the reset product.
    const auto bias_at = [&](const Halide::Expr& index) {
        return call(builder.func(node.inputs[3]), std::array<Halide::Expr, 2>{0, index});
    };
    Halide::Expr z_bias, r_bias, n_input_bias, n_recurrent_bias;
    if (has_bias) {
        z_bias = ort::add(bias_at(j), bias_at(3 * h + j));
        r_bias = ort::add(bias_at(h + j), bias_at(4 * h + j));
        n_input_bias = bias_at(2 * h + j);
        n_recurrent_bias = bias_at(5 * h + j);
    }
    const auto biased = [&](const Halide::Expr& value, const Halide::Expr& bias) {
        return has_bias ? ort::rnn_add_bias(value, bias) : ort::rnn_clip_no_bias(value);
    };
    const auto input_sum = [&](const Halide::Expr& row, int step) {
        Halide::Expr total;
        for (const auto& part : xw_parts) {
            const Halide::Expr value = part(row, b, step);
            total = total.defined() ? ort::add(total, value) : value;
        }
        return total;
    };

    // 3) Unrolled per-timestep recurrence: rh_t = h_prev @ R^T (each block of k from zero), h_curr = GRU(...)
    for (int step = 0; step < seq_len; ++step) {
        const std::string tag = "t" + std::to_string(step);
        const int block = pack_cpu_8 ? cpu_accumulator_block(3 * h) : 0;
        // Odd steps walk the row blocks backwards (last first), so they start on the R rows the previous step touched
        // last, which are still in L1; every step re-streams all of R otherwise. k always ascends.
        const bool reversed = pack_cpu_8 && step % 2 == 1 && (3 * h) % block == 0;
        std::vector<Halide::Func> rh_parts;
        for (int k0 = 0; k0 < h; k0 += ort::gemm_k_block) {
            const int extent = std::min(ort::gemm_k_block, h - k0);
            auto rh_t = builder.make_helper(owner, "gru_rh_" + tag);
            Halide::RDom rx(k0, extent, "gru_rx_" + tag);
            rh_t(rs, b) = 0.0f;
            Halide::RDom rrev(0, block > 0 ? block : 1, k0, extent, 0, block > 0 ? 3 * h / block : 1,
                              "gru_rrev_" + tag);
            if (reversed) {
                const int blocks = 3 * h / block;
                const Halide::Expr row = (blocks - 1 - rrev.z) * block + rrev.x;
                rh_t(row, b) += h_prev(rrev.y, b) * r_packed(row % 8, rrev.y, row / 8);
            } else if (pack_cpu_8) {
                rh_t(rs, b) += h_prev(rx, b) * r_packed(rs % 8, rx, rs / 8);
            } else {
                const std::array<Halide::Expr, 3> r_coords{0, rs, rx};
                rh_t(rs, b) += h_prev(rx, b) * call(r_func, r_coords);
            }
            rh_t.compute_root();
            if (reversed) {
                Halide::Var rs_out("rs_out"), rs_in("rs_in");
                rh_t.split(rs, rs_out, rs_in, 8).vectorize(rs_in, 8);
                Halide::RVar ri_out("gru_ri_out"), ri_in("gru_ri_in");
                // Lanes write distinct consecutive rows of the block (Halide does not prove it through the reversal).
                rh_t.update().allow_race_conditions().split(rrev.x, ri_out, ri_in, 8).vectorize(ri_in).unroll(ri_out);
            } else if (pack_cpu_8) {
                Halide::Var rs_out("rs_out"), rs_in("rs_in");
                rh_t.split(rs, rs_out, rs_in, 8).vectorize(rs_in, 8);
                // A block of 8-wide accumulators stays in registers across the whole k loop.
                rh_t.update().split(rs, rs_out, rs_in, block).reorder(rs_in, rx, rs_out).vectorize(rs_in, 8);
                if (block > 8) {
                    rh_t.update().unroll(rs_in);
                }
            } else if (3 * h >= 8) {
                rh_t.vectorize(rs, 8);
                rh_t.update().vectorize(rs, 8);
            }
            rh_parts.push_back(rh_t);
        }
        // ONNX Runtime adds each block's recurrent sum onto the gate's running value (X W^T, or Rb for the candidate).
        const auto recurrent_sum = [&](Halide::Expr total, const Halide::Expr& row) {
            for (const auto& part : rh_parts) {
                total = total.defined() ? ort::add(total, part(row, b)) : part(row, b);
            }
            return total;
        };

        auto h_curr = builder.make_helper(owner, "gru_h_" + tag);
        const Halide::Expr z_gate = ort::logistic(biased(recurrent_sum(input_sum(j, step), j), z_bias));
        const Halide::Expr r_input = ort::rnn_clip(biased(recurrent_sum(input_sum(h + j, step), h + j), r_bias), 20.0f);
        const Halide::Expr r_gate = ort::mul(0.5f, ort::add(1.0f, ort::rnn_tanh(ort::mul(0.5f, r_input))));
        const Halide::Expr n_linear = ort::mul(recurrent_sum(n_recurrent_bias, 2 * h + j), r_gate);
        const Halide::Expr n_input = biased(ort::add(input_sum(2 * h + j, step), n_linear), n_input_bias);
        const Halide::Expr n_gate = ort::rnn_tanh(ort::rnn_clip(n_input, 10.0f));
        h_curr(j, b) = ort::add(ort::mul(ort::sub(1.0f, z_gate), n_gate), ort::mul(z_gate, h_prev(j, b)));
        h_curr.compute_root();
        if (h >= 8) {
            // Each vector of gates is one long dependent chain (logistic, then two rational tanh); 48 lanes hand the
            // core six independent chains to overlap instead of one.
            h_curr.vectorize(j, h >= 48 ? 48 : h >= 32 ? 32 : h >= 16 ? 16 : 8);
        }
        if (emit_y) {
            y_steps.push_back(h_curr);
        }
        h_prev = h_curr;
    }

    Halide::Func last_emitted;
    if (emit_y) {
        const auto& y_name = node.outputs[0];
        auto y_func = builder.make_func(y_name);
        const auto y_vars = builder.vars(y_name);
        Halide::Expr y_expr = y_steps[0](y_vars[3], y_vars[2]);
        for (int step = 1; step < seq_len; ++step) {
            y_expr = Halide::select(y_vars[0] == step, y_steps[static_cast<std::size_t>(step)](y_vars[3], y_vars[2]), y_expr);
        }
        define(y_func, y_vars, y_expr);
        schedule_pointwise(builder, node, y_func);
        builder.set_func(y_name, y_func);
        last_emitted = y_func;
    }
    if (emit_yh) {
        const auto& yh_name = node.outputs[1];
        auto yh_func = builder.make_func(yh_name);
        const auto yh_vars = builder.vars(yh_name);
        define(yh_func, yh_vars, h_prev(yh_vars[2], yh_vars[1]));
        schedule_pointwise(builder, node, yh_func);
        builder.set_func(yh_name, yh_func);
        last_emitted = yh_func;
    }
    (void)batch_size;
    return last_emitted;
}

PristineFuncSchedule capture_func_schedule(const Halide::Func& func,
                                           std::map<Halide::Internal::FunctionPtr, Halide::Internal::FunctionPtr>& copied) {
    auto function = func.function();
    PristineFuncSchedule owned{function, function.schedule().deep_copy(copied), {}};
    owned.stages.push_back(function.definition().schedule().get_copy());
    for (const auto& update : function.updates()) {
        owned.stages.push_back(update.schedule().get_copy());
    }
    return owned;
}

void restore_func_schedules(BuiltPipeline& built, const std::vector<PristineFuncSchedule>& owned_funcs) {
    std::unordered_map<std::string, Halide::Internal::Function> all_funcs;
    for (const auto& out : built.pipeline.outputs()) {
        for (const auto& [name, fn] : Halide::Internal::find_transitive_calls(out.function())) {
            all_funcs.emplace(name, fn);
        }
    }
    std::vector<Halide::Internal::Function> wrapper_funcs;
    for (const auto& [name, fn] : all_funcs) {
        for (const auto& [wname, wfn] : fn.schedule().wrappers()) {
            wrapper_funcs.emplace_back(wfn);
        }
    }
    for (const auto& wfn : wrapper_funcs) {
        all_funcs.emplace(wfn.name(), wfn);
    }
    // Funcs whose loop structure is about to disappear: the owned funcs (schedules reset below) and, transitively,
    // anything inlined here because it was placed inside one of them.
    std::unordered_set<std::string> vanishing;
    for (const auto& owned : owned_funcs) {
        vanishing.insert(owned.function.name());
    }
    auto placed_in_vanishing = [&](const Halide::LoopLevel& level) {
        if (level.var_name() == Halide::LoopLevel::inlined().var_name() ||
            level.var_name() == Halide::LoopLevel::root().var_name() ||
            level.var_name() == Halide::LoopLevel().var_name()) {
            return false;
        }
        return vanishing.count(level.func_name()) != 0;
    };
    for (bool changed = true; changed;) {
        changed = false;
        for (auto& [name, fn] : all_funcs) {
            if (vanishing.count(name) != 0) {
                continue;
            }
            if (!placed_in_vanishing(fn.schedule().compute_level()) &&
                !placed_in_vanishing(fn.schedule().store_level())) {
                continue;
            }
            for (auto& d : fn.definition().schedule().dims()) {
                if (d.for_type == Halide::Internal::ForType::Unrolled ||
                    d.for_type == Halide::Internal::ForType::Vectorized ||
                    d.for_type == Halide::Internal::ForType::GPUBlock ||
                    d.for_type == Halide::Internal::ForType::GPUThread) {
                    d.for_type = Halide::Internal::ForType::Serial;
                }
            }
            if (!fn.has_update_definition()) {
                fn.schedule().store_level() = Halide::LoopLevel::inlined();
                fn.schedule().compute_level() = Halide::LoopLevel::inlined();
                vanishing.insert(name);
                changed = true;
            } else {
                Halide::Func(fn).compute_root();
            }
        }
    }
    for (const auto& owned : owned_funcs) {
        auto function = owned.function;
        function.schedule() = owned.schedule;
        function.definition().schedule() = owned.stages[0];
        for (std::size_t index = 1; index < owned.stages.size(); ++index) {
            function.update(static_cast<int>(index - 1)).schedule() = owned.stages[index];
        }
    }
}

std::vector<PristineGruSchedule> capture_gpu_gru(BuiltPipeline& built) {
    std::vector<PristineGruSchedule> captured;
    if (!built.target.has_gpu_feature() || !built.builder) {
        return captured;
    }
    for (const auto& record : built.builder->grus()) {
        std::map<Halide::Internal::FunctionPtr, Halide::Internal::FunctionPtr> copied;
        PristineGruSchedule pristine{&record, {}};
        for (const auto& func : {record.state, record.r_t, record.xw, record.w_t, record.ring}) {
            pristine.owned.push_back(capture_func_schedule(func, copied));
        }
        captured.push_back(std::move(pristine));
    }
    return captured;
}

void refine_gpu_gru(BuiltPipeline& built, const std::vector<PristineGruSchedule>& captured) {
    if (captured.empty() || !built.target.has_gpu_feature()) {
        return;
    }
    for (const auto& pristine : captured) {
        const auto& rec = *pristine.record;
        Halide::Func state = rec.state;
        restore_func_schedules(built, pristine.owned);

        if (!rec.pretransposed) {
            Halide::Var go("gru_go"), gi("gru_gi");
            for (Halide::Func transposed : {rec.r_t, rec.w_t}) {
                transposed.compute_root()
                    .split(rec.g, go, gi, 32, Halide::TailStrategy::GuardWithIf)
                    .gpu_blocks(go, rec.k)
                    .gpu_threads(gi);
            }
        }
        Halide::Func xw = rec.xw;
        // One thread per gate row over a chunk of time steps: its W row is loaded once (hoisted by the lowering
        // pass) and reused across the chunk, instead of every (row, step) re-reading W through L2.
        constexpr int xw_steps_per_thread = 14;
        Halide::Var gho("gru_gho"), ghi("gru_ghi"), to("gru_to"), ti("gru_ti");
        xw.compute_root()
            .split(rec.gh, gho, ghi, 96, Halide::TailStrategy::GuardWithIf)
            .split(rec.t, to, ti, xw_steps_per_thread, Halide::TailStrategy::GuardWithIf)
            .reorder(ti, rec.b, ghi, gho, to)
            .gpu_blocks(gho, to)
            .gpu_threads(ghi);
        built.pipeline.add_custom_lowering_pass(new HoistInvariantLoads(xw.name() + ".s0." + ti.name(), xw.name()));
        // Each block stages its chunk of X (steps x input channels) in shared memory once; the threads then read
        // every channel as a shared-memory broadcast instead of each issuing its own global load.
        // X is read as x(step, batch, channel) (Halide args: channel first): one thread per channel loads the chunk.
        inline_private_producers(built, rec.x.function(), xw.name());
        Halide::Func x_shared = Halide::Func(rec.x).in(xw);
        // The wrapper comes with explicit bounds; the staged region is the block's whole chunk, so let bounds
        // inference size it.
        x_shared.function().schedule().bounds().clear();
        Halide::Var so("gru_xso"), si("gru_xsi");
        x_shared.compute_at(xw, gho)
            .store_in(Halide::MemoryType::GPUShared)
            .split(x_shared.args()[2], so, si, 4, Halide::TailStrategy::GuardWithIf)
            .gpu_threads(x_shared.args()[0], si);
        state.compute_root();
        Halide::Func ring = rec.ring;
        Halide::Var lo("gru_lo"), li("gru_li");
        constexpr int max_block_threads = 1024;
        if (rec.lanes <= max_block_threads) {
            // The whole recurrence is one kernel: blocks over batch, a serial phase loop, exactly one thread per
            // lane (no tail guard, so every thread reaches the per-phase barrier).
            state.gpu_blocks(rec.b, rec.t).gpu_threads(rec.j);
            state.update(0).allow_race_conditions().reorder(rec.rj, rec.rt, rec.b).gpu_blocks(rec.b).gpu_threads(rec.rj);
            ring.compute_at(state, rec.b)
                .store_in(Halide::MemoryType::GPUShared)
                .split(rec.l, lo, li, rec.lanes)
                .gpu_threads(li);
            built.pipeline.add_custom_lowering_pass(
                new GruStepRewrite(state.name() + ".s1." + rec.rt.name(), state.name(), ring.name(), rec.lanes,
                                   rec.xw.name()));
        } else {
            // Too wide for one block: one kernel per phase, the launch boundary orders the phases.
            constexpr int block_threads = 256;
            Halide::Var j_out("gru_j_out"), j_in("gru_j_in");
            state.split(rec.j, j_out, j_in, block_threads).gpu_blocks(rec.b, rec.t).gpu_threads(j_in);
            Halide::RVar rju_out("gru_rju_out"), rju_in("gru_rju_in");
            state.update(0).allow_race_conditions().reorder(rec.rj, rec.b, rec.rt).split(rec.rj, rju_out, rju_in, block_threads).gpu_blocks(rec.b).gpu_threads(rju_in);
            ring.compute_root().split(rec.l, lo, li, block_threads, Halide::TailStrategy::GuardWithIf).gpu_blocks(lo).gpu_threads(li);
        }
    }
}

}
