#include "Halide.h"

using namespace Halide;

namespace {

class SaCutDetect : public Generator<SaCutDetect> {
public:
    Input<Buffer<float, 3>> frame{"frame"};
    Input<Buffer<float, 2>> prev_grid{"prev_grid"};
    Input<Buffer<float, 1>> prev_hist{"prev_hist"};
    Output<Buffer<float, 1>> out{"out"};
    Output<Buffer<float, 1>> new_hist{"new_hist"};
    Output<Buffer<float, 2>> new_grid{"new_grid"};
    void generate() {
        Var x("x"), y("y"), i("i");
        Expr W = frame.dim(0).extent(), H = frame.dim(1).extent();
        Func f = BoundaryConditions::repeat_edge(frame);
        const auto luma = [](const Func &im, const Expr &sx, const Expr &sy) {
            return 0.21264f * im(sx, sy, 0) + 0.715145f * im(sx, sy, 1) + 0.072215f * im(sx, sy, 2);
        };
        lumf_(tx_, ty_) = luma(f, 16 * tx_, 16 * ty_);
        lump_(tx_, ty_) = luma(frame, 16 * tx_, 16 * ty_);
        RDom r(0, (W + 15) / 16, 0, (H + 15) / 16, "cut_r");
        hist_(i) = 0.0f;
        hist_(clamp(cast<int>(lumf_(r.x, r.y)) * 64, 0, 63)) += 1.0f;
        Expr n = max(cast<float>(((W + 15) / 16) * ((H + 15) / 16)), 1.0f);
        RDom b(0, 64, "cut_b");
        diff_() = sum(abs(hist_(b.x) / n - prev_hist(b.x)));
        RDom q(0, (W + 3) / 16, 0, (H + 3) / 16, "cut_q");
        sdf_() = sum(abs(lumf_(clamp(q.x, 0, (W + 15) / 16 - 1), clamp(q.y, 0, (H + 15) / 16 - 1)) -
                         prev_grid(clamp(q.x, 0, (W + 15) / 16 - 1), clamp(q.y, 0, (H + 15) / 16 - 1)))) /
                 max(cast<float>(((W + 3) / 16) * ((H + 3) / 16)), 1.0f);
        out(i) = select(i == 0, diff_(), i == 1, sdf_() * 3.0f, hist_(clamp(i - 2, 0, 63)) / n);
        new_hist(i) = hist_(clamp(i, 0, 63)) / n;
        new_grid(tx_, ty_) = lump_(tx_, ty_);
        new_hist.bound(i, 0, 64);
        new_grid.bound(tx_, 0, (frame.dim(0).extent() + 15) / 16).bound(ty_, 0, (frame.dim(1).extent() + 15) / 16);
        out.bound(i, 0, 66);
        hist_.bound(i, 0, 64);
    }

    void schedule() {
        Var block("block"), lane("lane");
        RVar rxo("rxo"), ryo("ryo"), rxi("rxi"), ryi("ryi");
        lumf_.compute_root()
            .bound(tx_, 0, (frame.dim(0).extent() + 15) / 16)
            .bound(ty_, 0, (frame.dim(1).extent() + 15) / 16)
            .gpu_tile(tx_, ty_, block, lane, 32, 8, TailStrategy::GuardWithIf);
        lump_.compute_root()
            .bound(tx_, 0, (frame.dim(0).extent() + 15) / 16)
            .bound(ty_, 0, (frame.dim(1).extent() + 15) / 16)
            .gpu_tile(tx_, ty_, block, lane, 32, 8, TailStrategy::GuardWithIf);
        hist_.compute_root().gpu_single_thread();
        hist_.update().gpu_single_thread();
        diff_.compute_root().gpu_single_thread();
        sdf_.compute_root().gpu_single_thread();
        out.compute_root().gpu_single_thread();
        new_hist.compute_root().gpu_single_thread();
        new_grid.compute_root().gpu_tile(tx_, ty_, block, lane, 32, 8, TailStrategy::GuardWithIf);
    }

private:
    Func hist_{"cut_hist"}, diff_{"cut_diff"}, sdf_{"cut_sdf"};
    Func lumf_{"cut_lumf"}, lump_{"cut_lump"};
    Var tx_{"cut_tx"}, ty_{"cut_ty"};
};

}  // namespace

HALIDE_REGISTER_GENERATOR(SaCutDetect, sa_cutdetect)
