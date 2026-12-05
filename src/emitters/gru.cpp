#include "halide_onnx/compiler/emitters.h"
#include "inference.h"
#include "halide_onnx/compiler/builder.h"
#include "halide_onnx/compiler/emit_ir.h"
#include <Halide.h>

#include <array>
#include <string>
#include <utility>
#include <vector>

namespace halide_onnx::compiler {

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

    // 1) Precompute X * W^T + Wb for all time steps, batches, and 3*H gate channels.
    Halide::Var gh("gru_gh"), b("gru_b"), t("gru_t");
    auto xw = builder.make_helper(owner, "gru_xw");
    Halide::RDom rk(0, input_size, "gru_rk");
    const std::array<Halide::Expr, 3> x_coords{t, b, rk};
    const std::array<Halide::Expr, 3> w_coords{0, gh, rk};
    if (has_bias) {
        const std::array<Halide::Expr, 2> wb_coords{0, gh};
        xw(gh, b, t) = call(builder.func(node.inputs[3]), wb_coords);
    } else {
        xw(gh, b, t) = 0.0f;
    }
    xw(gh, b, t) += call(x_func, x_coords) * call(w_func, w_coords);
    if (is_cpu) {
        xw.compute_root();
        if (3 * h >= 8) {
            xw.vectorize(gh, 8);
            xw.update().vectorize(gh, 8);
        }
        if (seq_len >= 4) {
            xw.parallel(t);
            xw.update().parallel(t);
        }
    }

    // 2) Initial hidden state h_prev(j, b)
    Halide::Var j("gru_j"), rs("gru_rs");
    auto h_prev = builder.make_helper(owner, "gru_h0");
    const std::array<Halide::Expr, 3> h0_coords{0, b, j};
    h_prev(j, b) = has_h0 ? call(builder.func(node.inputs[5]), h0_coords) : Halide::Expr(0.0f);
    if (is_cpu) {
        h_prev.compute_root();
        if (h >= 8) {
            h_prev.vectorize(j, 8);
        }
    }

    const auto sigmoid = [](const Halide::Expr& v) { return 1.0f / (1.0f + Halide::exp(-v)); };
    const bool emit_y = !node.outputs.empty() && !node.outputs[0].empty();
    std::vector<Halide::Func> y_steps;
    if (emit_y) {
        y_steps.reserve(static_cast<std::size_t>(seq_len));
    }

    // 3) Unrolled per-timestep recurrence: rh_t = h_prev @ R^T + Rb, h_curr = GRU(xw_t, rh_t, h_prev)
    for (int step = 0; step < seq_len; ++step) {
        const std::string tag = "t" + std::to_string(step);
        auto rh_t = builder.make_helper(owner, "gru_rh_" + tag);
        Halide::RDom rx(0, h, "gru_rx_" + tag);
        const std::array<Halide::Expr, 3> r_coords{0, rs, rx};
        if (has_bias) {
            const std::array<Halide::Expr, 2> rb_coords{0, 3 * h + rs};
            rh_t(rs, b) = call(builder.func(node.inputs[3]), rb_coords);
        } else {
            rh_t(rs, b) = 0.0f;
        }
        rh_t(rs, b) += h_prev(rx, b) * call(r_func, r_coords);

        auto h_curr = builder.make_helper(owner, "gru_h_" + tag);
        const Halide::Expr z_gate = sigmoid(xw(j, b, step) + rh_t(j, b));
        const Halide::Expr r_gate = sigmoid(xw(h + j, b, step) + rh_t(h + j, b));
        const Halide::Expr n_gate = Halide::tanh(xw(2 * h + j, b, step) + r_gate * rh_t(2 * h + j, b));
        h_curr(j, b) = (1.0f - z_gate) * n_gate + z_gate * h_prev(j, b);

        if (is_cpu) {
            rh_t.compute_root();
            if (3 * h >= 8) {
                rh_t.vectorize(rs, 8);
                rh_t.update().vectorize(rs, 8);
            }
            h_curr.compute_root();
            if (h >= 8) {
                h_curr.vectorize(j, 8);
            }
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
    if (node.outputs.size() >= 2 && !node.outputs[1].empty()) {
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

}
