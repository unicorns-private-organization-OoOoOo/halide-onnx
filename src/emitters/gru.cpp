#include "halide_onnx/compiler/emitters.h"
#include "inference.h"
#include "halide_onnx/compiler/builder.h"
#include "halide_onnx/compiler/emit_ir.h"
#include <Halide.h>

#include <array>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace halide_onnx::compiler {
namespace {

// Rewrites the single-kernel GRU time loop:
//  * Halide does not place a barrier after a thread loop nested in a serial block-level loop when the data flows
//    through global memory, so each step gets an explicit device-fenced barrier at its end.
//  * Loads of the recurrent weights do not depend on the step, but the barrier stops LLVM from hoisting them, so
//    they are lifted out of the loop here and each thread keeps its R row in registers for the whole sequence.
class GruStepRewrite : public Halide::Internal::IRMutator {
public:
    GruStepRewrite(std::string loop_name, std::string weights) : loop_name_(std::move(loop_name)), weights_(std::move(weights)) {}

protected:
    using Halide::Internal::IRMutator::visit;

    Halide::Internal::Stmt visit(const Halide::Internal::For* op) override {
        Halide::Internal::Stmt mutated = Halide::Internal::IRMutator::visit(op);
        if (op->name != loop_name_ && op->name != loop_name_ + ".rebased") {
            return mutated;
        }
        const auto* loop = mutated.as<Halide::Internal::For>();
        HoistLoads hoist(loop->name, weights_);
        LocalNames locals;
        loop->body.accept(&locals);
        hoist.locals.push(loop->name);
        for (const auto& name : locals.names) {
            hoist.locals.push(name);
        }
        Halide::Internal::Stmt body = hoist.mutate(loop->body);
        const Halide::Expr barrier = Halide::Internal::Call::make(
            Halide::Int(32), Halide::Internal::Call::gpu_thread_barrier,
            {Halide::Internal::IntImm::make(Halide::Int(32), Halide::Internal::CodeGen_GPU_Dev::MemoryFenceType::Device)},
            Halide::Internal::Call::Intrinsic);
        Halide::Internal::Stmt result = Halide::Internal::For::make(
            loop->name, loop->min, loop->extent, loop->for_type, loop->partition_policy, loop->device_api,
            Halide::Internal::Block::make(body, Halide::Internal::Evaluate::make(barrier)));
        for (auto it = hoist.lifted.rbegin(); it != hoist.lifted.rend(); ++it) {
            result = Halide::Internal::LetStmt::make(it->first, it->second, result);
        }
        return result;
    }

private:
    // Names bound inside the loop body; a load indexed by any of them cannot move outside the loop.
    class LocalNames : public Halide::Internal::IRVisitor {
    public:
        std::vector<std::string> names;

    protected:
        using Halide::Internal::IRVisitor::visit;

        void visit(const Halide::Internal::Let* op) override {
            names.push_back(op->name);
            Halide::Internal::IRVisitor::visit(op);
        }
        void visit(const Halide::Internal::LetStmt* op) override {
            names.push_back(op->name);
            Halide::Internal::IRVisitor::visit(op);
        }
        void visit(const Halide::Internal::For* op) override {
            names.push_back(op->name);
            Halide::Internal::IRVisitor::visit(op);
        }
    };

    class HoistLoads : public Halide::Internal::IRMutator {
    public:
        HoistLoads(std::string loop, std::string weights) : loop_(std::move(loop)), weights_(std::move(weights)) {}
        std::vector<std::pair<std::string, Halide::Expr>> lifted;
        Halide::Internal::Scope<> locals;

    protected:
        using Halide::Internal::IRMutator::visit;

        Halide::Expr visit(const Halide::Internal::Load* op) override {
            if (op->name != weights_ || Halide::Internal::expr_uses_vars(op->index, locals) ||
                !Halide::Internal::is_const_one(op->predicate)) {
                return Halide::Internal::IRMutator::visit(op);
            }
            const Halide::Expr load(op);
            for (const auto& [name, value] : lifted) {
                if (Halide::Internal::equal(value, load)) {
                    return Halide::Internal::Variable::make(op->type, name);
                }
            }
            const std::string name = loop_ + ".w" + std::to_string(lifted.size());
            lifted.emplace_back(name, load);
            return Halide::Internal::Variable::make(op->type, name);
        }

    private:
        std::string loop_;
        std::string weights_;
    };

    std::string loop_name_;
    std::string weights_;
};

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

    const bool pack_cpu_8 = is_cpu && (3 * h) % 8 == 0;
    Halide::Func w_packed = builder.make_helper(owner, "gru_wp");
    Halide::Func r_packed = builder.make_helper(owner, "gru_rp");
    if (pack_cpu_8) {
        Halide::Var in8("gru_in8"), k8("gru_k8"), out8("gru_out8");
        w_packed(in8, k8, out8) = call(w_func, std::array<Halide::Expr, 3>{0, out8 * 8 + in8, k8});
        r_packed(in8, k8, out8) = call(r_func, std::array<Halide::Expr, 3>{0, out8 * 8 + in8, k8});
        w_packed.compute_root().vectorize(in8, 8);
        r_packed.compute_root().vectorize(in8, 8);
    }

    // 1) Precompute X * W^T + Wb for all time steps, batches, and 3*H gate channels.
    Halide::Var gh("gru_gh"), b("gru_b"), t("gru_t");
    Halide::Var gv("gru_g"), kv("gru_k");
    auto xw = builder.make_helper(owner, "gru_xw");
    Halide::Func w_t;
    Halide::RDom rk(0, input_size, "gru_rk");
    const std::array<Halide::Expr, 3> x_coords{t, b, rk};
    const Halide::Expr xw_bias = has_bias ? call(builder.func(node.inputs[3]), std::array<Halide::Expr, 2>{0, gh})
                                          : Halide::Expr(0.0f);
    if (!is_cpu) {
        // Gate-row-innermost copy of W so threads over gh read consecutive addresses; the input dot product is spelled
        // out with four partial sums so each output accumulates in registers.
        w_t = builder.make_helper(owner, "gru_wt");
        w_t(gv, kv) = call(w_func, std::array<Halide::Expr, 3>{0, gv, kv});
        std::array<Halide::Expr, 4> parts;
        for (int k = 0; k < input_size; ++k) {
            const Halide::Expr term = call(x_func, std::array<Halide::Expr, 3>{t, b, k}) * w_t(gh, k);
            auto& part = parts[k % parts.size()];
            part = part.defined() ? part + term : term;
        }
        Halide::Expr total = xw_bias;
        for (const auto& part : parts) {
            if (part.defined()) {
                total += part;
            }
        }
        xw(gh, b, t) = total;
    } else {
        xw(gh, b, t) = xw_bias;
        if (pack_cpu_8) {
            xw(gh, b, t) += call(x_func, x_coords) * w_packed(gh % 8, rk, gh / 8);
        } else {
            const std::array<Halide::Expr, 3> w_coords{0, gh, rk};
            xw(gh, b, t) += call(x_func, x_coords) * call(w_func, w_coords);
        }
    }
    if (is_cpu) {
        xw.compute_root();
        if (pack_cpu_8) {
            Halide::Var gh_out("gh_out"), gh_in("gh_in");
            xw.split(gh, gh_out, gh_in, 8).vectorize(gh_in, 8);
            xw.update().split(gh, gh_out, gh_in, 8).vectorize(gh_in, 8);
        } else if (3 * h >= 8) {
            xw.vectorize(gh, 8);
            xw.update().vectorize(gh, 8);
        }
        if (seq_len >= 4) {
            xw.parallel(t);
            xw.update().parallel(t);
        }
    }

    Halide::Var j("gru_j"), rs("gru_rs");
    const auto sigmoid = [](const Halide::Expr& v) { return 1.0f / (1.0f + Halide::exp(-v)); };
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

        // Gate-row-innermost copy of R so lanes read consecutive addresses for each k.
        auto r_t = builder.make_helper(owner, "gru_rt");
        r_t(gv, kv) = call(r_func, std::array<Halide::Expr, 3>{0, gv, kv});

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
        // Clamped so the (discarded) gate branch of a dot-phase lane stays inside xw/state bounds.
        const Halide::Expr unit = Halide::min(rj, h - 1);
        const Halide::Expr step = Halide::max(rt / 2 - 1, 0);
        const Halide::Expr z_gate = sigmoid(xw(unit, b, step) + state(unit, b, rt - 1));
        const Halide::Expr r_gate = sigmoid(xw(h + unit, b, step) + state(h + unit, b, rt - 1));
        const Halide::Expr n_gate = Halide::tanh(xw(2 * h + unit, b, step) + r_gate * state(2 * h + unit, b, rt - 1));
        const Halide::Expr new_h = (1.0f - z_gate) * n_gate + z_gate * state(unit, b, Halide::max(rt - 2, 0));
        // Uniform per phase, so a real branch (not a select) skips the unused half of the work.
        const Halide::Expr is_dot_phase = rt % 2 == 1;
        state(rj, b, rt) = Halide::Internal::Call::make(
            Halide::Float(32), Halide::Internal::Call::if_then_else,
            {is_dot_phase, dot, Halide::select(rj < h, new_h, 0.0f)}, Halide::Internal::Call::PureIntrinsic);

        builder.record_gru(GruRecord{state, j, b, t, rj, rt, r_t, xw, w_t, gv, kv, gh, lanes_total, 2 * seq_len});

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

    // 3) Unrolled per-timestep recurrence: rh_t = h_prev @ R^T + Rb, h_curr = GRU(xw_t, rh_t, h_prev)
    for (int step = 0; step < seq_len; ++step) {
        const std::string tag = "t" + std::to_string(step);
        auto rh_t = builder.make_helper(owner, "gru_rh_" + tag);
        Halide::RDom rx(0, h, "gru_rx_" + tag);
        if (has_bias) {
            const std::array<Halide::Expr, 2> rb_coords{0, 3 * h + rs};
            rh_t(rs, b) = call(builder.func(node.inputs[3]), rb_coords);
        } else {
            rh_t(rs, b) = 0.0f;
        }
        if (pack_cpu_8) {
            rh_t(rs, b) += h_prev(rx, b) * r_packed(rs % 8, rx, rs / 8);
        } else {
            const std::array<Halide::Expr, 3> r_coords{0, rs, rx};
            rh_t(rs, b) += h_prev(rx, b) * call(r_func, r_coords);
        }

        auto h_curr = builder.make_helper(owner, "gru_h_" + tag);
        const Halide::Expr z_gate = sigmoid(xw(j, b, step) + rh_t(j, b));
        const Halide::Expr r_gate = sigmoid(xw(h + j, b, step) + rh_t(h + j, b));
        const Halide::Expr n_gate = Halide::tanh(xw(2 * h + j, b, step) + r_gate * rh_t(2 * h + j, b));
        h_curr(j, b) = (1.0f - z_gate) * n_gate + z_gate * h_prev(j, b);

        rh_t.compute_root();
        if (pack_cpu_8) {
            Halide::Var rs_out("rs_out"), rs_in("rs_in");
            rh_t.split(rs, rs_out, rs_in, 8).vectorize(rs_in, 8);
            // Four 8-wide accumulators per block stay in registers across the whole k loop.
            const int block = (3 * h) % 32 == 0 ? 32 : 8;
            rh_t.update().split(rs, rs_out, rs_in, block).reorder(rs_in, rx, rs_out).vectorize(rs_in, 8);
            if (block > 8) {
                rh_t.update().unroll(rs_in);
            }
        } else if (3 * h >= 8) {
            rh_t.vectorize(rs, 8);
            rh_t.update().vectorize(rs, 8);
        }
        h_curr.compute_root();
        if (h >= 8) {
            h_curr.vectorize(j, 8);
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

std::vector<PristineGruSchedule> capture_gpu_gru(BuiltPipeline& built) {
    std::vector<PristineGruSchedule> captured;
    if (!built.target.has_gpu_feature() || !built.builder) {
        return captured;
    }
    for (const auto& record : built.builder->grus()) {
        std::map<Halide::Internal::FunctionPtr, Halide::Internal::FunctionPtr> copied;
        PristineGruSchedule pristine{&record, {}};
        for (const auto& func : {record.state, record.r_t, record.xw, record.w_t}) {
            auto function = func.function();
            PristineFuncSchedule owned{function, function.schedule().deep_copy(copied), {}};
            owned.stages.push_back(function.definition().schedule().get_copy());
            for (const auto& update : function.updates()) {
                owned.stages.push_back(update.schedule().get_copy());
            }
            pristine.owned.push_back(std::move(owned));
        }
        captured.push_back(std::move(pristine));
    }
    return captured;
}

void refine_gpu_gru(BuiltPipeline& built, const std::vector<PristineGruSchedule>& captured) {
    if (captured.empty() || !built.target.has_gpu_feature()) {
        return;
    }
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
    for (const auto& pristine : captured) {
        const auto& rec = *pristine.record;
        Halide::Func state = rec.state;
        // Funcs whose loop structure is about to disappear: the GRU-owned funcs (schedules reset below) and,
        // transitively, anything inlined here because it was placed inside one of them.
        std::unordered_set<std::string> vanishing;
        for (const auto& owned : pristine.owned) {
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
        for (const auto& owned : pristine.owned) {
            auto function = owned.function;
            function.schedule() = owned.schedule;
            function.definition().schedule() = owned.stages[0];
            for (std::size_t index = 1; index < owned.stages.size(); ++index) {
                function.update(static_cast<int>(index - 1)).schedule() = owned.stages[index];
            }
        }

        Halide::Var go("gru_go"), gi("gru_gi");
        for (Halide::Func transposed : {rec.r_t, rec.w_t}) {
            transposed.compute_root()
                .split(rec.g, go, gi, 32, Halide::TailStrategy::GuardWithIf)
                .gpu_blocks(go, rec.k)
                .gpu_threads(gi);
        }
        Halide::Func xw = rec.xw;
        Halide::Var gho("gru_gho"), ghi("gru_ghi");
        xw.compute_root()
            .split(rec.gh, gho, ghi, 96, Halide::TailStrategy::GuardWithIf)
            .gpu_blocks(gho, rec.t)
            .gpu_threads(ghi);
        state.compute_root();
        constexpr int max_block_threads = 1024;
        if (rec.lanes <= max_block_threads) {
            // The whole recurrence is one kernel: blocks over batch, a serial phase loop, exactly one thread per
            // lane (no tail guard, so every thread reaches the per-phase barrier).
            state.gpu_blocks(rec.b, rec.t).gpu_threads(rec.j);
            state.update(0).allow_race_conditions().reorder(rec.rj, rec.rt, rec.b).gpu_blocks(rec.b).gpu_threads(rec.rj);
            built.pipeline.add_custom_lowering_pass(
                new GruStepRewrite(state.name() + ".s1." + rec.rt.name(), rec.r_t.name()));
        } else {
            // Too wide for one block: one kernel per phase, the launch boundary orders the phases.
            constexpr int block_threads = 256;
            Halide::Var j_out("gru_j_out"), j_in("gru_j_in");
            state.split(rec.j, j_out, j_in, block_threads).gpu_blocks(rec.b, rec.t).gpu_threads(j_in);
            Halide::RVar rju_out("gru_rju_out"), rju_in("gru_rju_in");
            state.update(0).allow_race_conditions().reorder(rec.rj, rec.b, rec.rt).split(rec.rj, rju_out, rju_in, block_threads).gpu_blocks(rec.b).gpu_threads(rju_in);
        }
    }
}

}
