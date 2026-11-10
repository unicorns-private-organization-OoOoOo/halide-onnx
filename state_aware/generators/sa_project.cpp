#include <Halide.h>

using namespace Halide;

namespace {
class SaProject : public Generator<SaProject> {
public:
    Input<Buffer<float, 3>> input{"input"};
    Input<Buffer<float, 1>> budget{"budget"};
    Input<float> peak_nits{"peak_nits", 1000.0f};
    Output<Buffer<float, 3>> output{"output"};

    void generate() {
        const Expr width = input.dim(0).extent();
        const Expr height = input.dim(1).extent();
        const Expr pixelCount = Halide::cast<int64_t>(width) * Halide::cast<int64_t>(height);
        planeCount_ = Halide::cast<int32_t>(
            ((Halide::cast<int64_t>(height) + (kRowsPerPartial - 1)) / kRowsPerPartial) * kLaneCount);
        groupPlaneCount_ = partialCount(planeCount_);
        superPlaneCount_ = partialCount(groupPlaneCount_);

        RDom pixels(0, (width + kLaneCount - 1) / kLaneCount, 0, kRowsPerPartial, "project_pixels");
        const Expr stripeX = i_ % kLaneCount + pixels.x * kLaneCount;
        const Expr stripeY = (i_ / kLaneCount) * kRowsPerPartial + pixels.y;
        pixels.where(stripeX < width && stripeY < height);
        const Expr pixelX = input.dim(0).min() + clamp(stripeX, 0, width - 1);
        const Expr pixelY = input.dim(1).min() + clamp(stripeY, 0, height - 1);
        const Expr r = input(pixelX, pixelY, 0);
        const Expr g = input(pixelX, pixelY, 1);
        const Expr b = input(pixelX, pixelY, 2);
        const Expr y = 0.2627002120112671f * r + 0.6779980715188708f * g + 0.0593017164698620f * b;
        const Expr largest = max(r, max(g, b));
        const Expr ceiling = select(largest > 0.0f, peak_nits * y / largest, 0.0f);
        const Expr target = min(y, ceiling);
        planePartials_(i_) = sum(target, "project_plane_target");
        groupPartials_ = stripedReduction(planePartials_, planeCount_, "project_group_targets");
        superPartials_ = stripedReduction(groupPartials_, groupPlaneCount_, "project_super_targets");
        RDom remaining(0, superPlaneCount_, "project_remaining");
        targetSum_() = sum(superPartials_(remaining.x), "project_total_target");
        const Expr count = Halide::cast<float>(pixelCount);
        const Expr meanTarget = targetSum_() / max(count, 1.0f);
        const Expr limit = budget(0);
        const Expr factor = select(meanTarget <= limit, 1.0f, limit / max(meanTarget, 1e-30f));

        const Expr rr = input(x_, y_, 0);
        const Expr gg = input(x_, y_, 1);
        const Expr bb = input(x_, y_, 2);
        const Expr yy = 0.2627002120112671f * rr + 0.6779980715188708f * gg + 0.0593017164698620f * bb;
        const Expr ll = max(rr, max(gg, bb));
        const Expr cc = select(ll > 0.0f, peak_nits * yy / ll, 0.0f);
        const Expr tt = min(yy, cc);
        const Expr scale = select(yy > 0.0f, tt * factor / yy, 0.0f);
        output(x_, y_, c_) = input(x_, y_, c_) * scale;
    }

    void schedule() {
        planePartials_.compute_root().bound(i_, 0, planeCount_);
        groupPartials_.compute_root().bound(i_, 0, groupPlaneCount_);
        superPartials_.compute_root().bound(i_, 0, superPlaneCount_);
        targetSum_.compute_root();
        Var block("block"), lane("lane");
        Var xo("xo"), yo("yo"), xi("xi"), yi("yi");
        planePartials_.gpu_tile(i_, block, lane, kLaneCount, TailStrategy::GuardWithIf);
        groupPartials_.gpu_tile(i_, block, lane, kLaneCount, TailStrategy::GuardWithIf);
        superPartials_.gpu_tile(i_, block, lane, kLaneCount, TailStrategy::GuardWithIf);
        targetSum_.gpu_single_thread();
        output.compute_root().bound(c_, 0, 3).reorder(c_, x_, y_).unroll(c_).gpu_tile(x_, y_, xo, yo, xi, yi, 32, 8,
                                                                      TailStrategy::GuardWithIf);
    }

private:
    static constexpr int kRowsPerPartial = 2;
    static constexpr int kLaneCount = 128;
    static constexpr int kTermsPerLane = 256;
    Var x_{"x"}, y_{"y"}, c_{"c"}, i_{"i"};
    Expr planeCount_, groupPlaneCount_, superPlaneCount_;
    Func planePartials_{"project_plane_partials"};
    Func groupPartials_{"project_group_partials"};
    Func superPartials_{"project_super_partials"};
    Func targetSum_{"project_target_sum"};

    static Expr partialCount(const Expr &count) {
        return Halide::cast<int32_t>(((count + kLaneCount * kTermsPerLane - 1) / (kLaneCount * kTermsPerLane)) *
                                     kLaneCount);
    }

    static Expr stripedIndex(const Expr &lane, const Expr &term) {
        return (lane / kLaneCount) * (kLaneCount * kTermsPerLane) + lane % kLaneCount + term * kLaneCount;
    }

    Func stripedReduction(const Func &source, const Expr &count, const std::string &name) {
        RDom terms(0, kTermsPerLane, name + "_terms");
        const Expr index = stripedIndex(i_, terms.x);
        terms.where(index < count);
        const Expr boundedIndex = clamp(index, 0, max(count - 1, 0));
        Func result(name);
        result(i_) = sum(source(boundedIndex), name + "_sum");
        return result;
    }
};
}

HALIDE_REGISTER_GENERATOR(SaProject, sa_project)
