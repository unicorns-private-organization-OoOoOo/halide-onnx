#include <Halide.h>

using namespace Halide;

namespace {
class SaBudget : public Generator<SaBudget> {
public:
    Input<Buffer<float, 3>> input{"input"};
    Input<float> budget_factor{"budget_factor", 1.1f};
    Output<Buffer<float, 1>> budget{"budget"};

    void generate() {
        const Expr width = input.dim(0).extent();
        const Expr height = input.dim(1).extent();
        const Expr pixelCount = Halide::cast<int64_t>(width) * Halide::cast<int64_t>(height);
        pixelPartialCount_ = Halide::cast<int32_t>(
            ((Halide::cast<int64_t>(height) + (kRowsPerPartial - 1)) / kRowsPerPartial) * kLaneCount);
        groupPartialCount_ = partialCount(pixelPartialCount_);
        superPartialCount_ = partialCount(groupPartialCount_);

        RDom pixels(0, (width + kLaneCount - 1) / kLaneCount, 0, kRowsPerPartial, "budget_pixels");
        const Expr stripeX = i_ % kLaneCount + pixels.x * kLaneCount;
        const Expr stripeY = (i_ / kLaneCount) * kRowsPerPartial + pixels.y;
        pixels.where(stripeX < width && stripeY < height);
        const Expr pixelX = input.dim(0).min() + clamp(stripeX, 0, width - 1);
        const Expr pixelY = input.dim(1).min() + clamp(stripeY, 0, height - 1);
        const Expr luminance = 0.2627002120112671f * input(pixelX, pixelY, 0) +
                               0.6779980715188708f * input(pixelX, pixelY, 1) +
                               0.0593017164698620f * input(pixelX, pixelY, 2);
        pixelPartials_(i_) = sum(luminance, "budget_pixel_sum");
        groupPartials_ = stripedReduction(pixelPartials_, pixelPartialCount_, "budget_group");
        superPartials_ = stripedReduction(groupPartials_, groupPartialCount_, "budget_super");
        RDom remaining(0, superPartialCount_, "budget_remaining");
        frameSum_() = sum(superPartials_(remaining.x), "budget_total");
        const Expr count = Halide::cast<float>(pixelCount);
        budget(x_) = budget_factor * 203.0f * (frameSum_() / max(count, 1.0f));
    }

    void schedule() {
        pixelPartials_.compute_root().bound(i_, 0, pixelPartialCount_);
        groupPartials_.compute_root().bound(i_, 0, groupPartialCount_);
        superPartials_.compute_root().bound(i_, 0, superPartialCount_);
        frameSum_.compute_root();
        budget.bound(x_, 0, 1);
        Var block("block"), lane("lane");
        pixelPartials_.gpu_tile(i_, block, lane, kLaneCount, TailStrategy::GuardWithIf);
        groupPartials_.gpu_tile(i_, block, lane, kLaneCount, TailStrategy::GuardWithIf);
        superPartials_.gpu_tile(i_, block, lane, kLaneCount, TailStrategy::GuardWithIf);
        frameSum_.gpu_single_thread();
        budget.gpu_tile(x_, block, lane, 1, TailStrategy::GuardWithIf);
    }

private:
    static constexpr int kRowsPerPartial = 2;
    static constexpr int kLaneCount = 128;
    static constexpr int kTermsPerLane = 256;
    Var x_{"x"}, i_{"i"};
    Expr pixelPartialCount_, groupPartialCount_, superPartialCount_;
    Func pixelPartials_{"budget_pixel_partials"};
    Func groupPartials_{"budget_group_partials"};
    Func superPartials_{"budget_super_partials"};
    Func frameSum_{"budget_frame_sum"};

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

HALIDE_REGISTER_GENERATOR(SaBudget, sa_budget)
