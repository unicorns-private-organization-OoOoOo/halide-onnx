#include "Halide.h"

using namespace Halide;

namespace {

class SaCutDetect : public Generator<SaCutDetect> {
public:
    Input<Buffer<float, 3>> frame{"frame"};
    Input<Buffer<float, 3>> prev{"prev"};
    Input<Buffer<float, 1>> prev_hist{"prev_hist"};
    Output<Buffer<float, 1>> out{"out"};
    void generate() {
        Var x("x"), y("y"), i("i");
        Expr W = frame.dim(0).extent(), H = frame.dim(1).extent();
        Func f = BoundaryConditions::repeat_edge(frame);
        RDom r(0, (W + 15) / 16, 0, (H + 15) / 16, "cut_r");
        hist_(i) = 0.0f;
        hist_(clamp(cast<int>(0.21264f * f(16 * r.x, 16 * r.y, 0) + 0.715145f * f(16 * r.x, 16 * r.y, 1) +
                                   0.072215f * f(16 * r.x, 16 * r.y, 2)) * 64, 0, 63)) += 1.0f;
        Expr n = max(cast<float>(((W + 15) / 16) * ((H + 15) / 16)), 1.0f);
        RDom b(0, 64, "cut_b");
        diff_() = sum(abs(hist_(b.x) / n - prev_hist(b.x)));
        RDom q(0, (W + 3) / 16, 0, (H + 3) / 16, "cut_q");
        Func pf = BoundaryConditions::repeat_edge(prev);
        sdf_() = sum(abs((0.21264f * f(16 * q.x, 16 * q.y, 0) + 0.715145f * f(16 * q.x, 16 * q.y, 1) +
                          0.072215f * f(16 * q.x, 16 * q.y, 2)) -
                         (0.21264f * pf(16 * q.x, 16 * q.y, 0) + 0.715145f * pf(16 * q.x, 16 * q.y, 1) +
                          0.072215f * pf(16 * q.x, 16 * q.y, 2)))) /
                 max(cast<float>(((W + 3) / 16) * ((H + 3) / 16)), 1.0f);
        out(i) = select(i == 0, diff_(), i == 1, sdf_() * 3.0f, hist_(clamp(i - 2, 0, 63)) / n);
        out.bound(i, 0, 66);
        hist_.bound(i, 0, 64);
    }

    void schedule() {
        hist_.compute_root().gpu_single_thread();
        hist_.update().gpu_single_thread();
        diff_.compute_root().gpu_single_thread();
        sdf_.compute_root().gpu_single_thread();
        out.compute_root().gpu_single_thread();
    }

private:
    Func hist_{"cut_hist"}, diff_{"cut_diff"}, sdf_{"cut_sdf"};
};

}  // namespace

HALIDE_REGISTER_GENERATOR(SaCutDetect, sa_cutdetect)
