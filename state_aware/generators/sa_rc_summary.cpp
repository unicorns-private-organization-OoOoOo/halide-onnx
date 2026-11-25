#include <Halide.h>

using namespace Halide;

namespace {
class SaRcSummary : public Generator<SaRcSummary> {
public:
    Input<Buffer<float, 3>> input{"input"};
    Output<Buffer<float, 1>> summary{"summary"};

    void generate() {
        const Expr width = input.dim(0).extent(), height = input.dim(1).extent();
        RDom rows(0,height);
        const Expr r = input(x_,rows.x,0), g = input(x_,rows.x,1), b = input(x_,rows.x,2);
        const Expr y = 0.2627002120112671f*r + 0.6779980715188708f*g + 0.0593017164698620f*b;
        const Expr yd = cast<double>(y), y2 = yd*yd;
        columns_(x_) = Tuple(cast<double>(0),cast<double>(0),0.0f,1e30f,0.0f,0.0f);
        columns_(x_) = Tuple(columns_(x_)[0]+yd,columns_(x_)[1]+y2*y2*yd,
            max(columns_(x_)[2],max(r,max(g,b))),min(columns_(x_)[3],min(r,min(g,b))),
            columns_(x_)[4]+select(is_finite(r)&&is_finite(g)&&is_finite(b),0.0f,1.0f),
            max(columns_(x_)[5],y));
        RDom columns(0,width);
        totals_() = Tuple(sum(columns_(columns.x)[0]),sum(columns_(columns.x)[1]),
            maximum(columns_(columns.x)[2]),minimum(columns_(columns.x)[3]),
            sum(columns_(columns.x)[4]),maximum(columns_(columns.x)[5]));
        const Expr count = cast<float>(width)*cast<float>(height);
        summary(i_) = select(i_ == 0,cast<float>(totals_()[0]/count),i_ == 1,cast<float>(totals_()[1]/count),
            i_ == 2,totals_()[2],i_ == 3,totals_()[3],i_ == 4,totals_()[4],totals_()[5]);
        summary.bound(i_,0,6);
    }

    void schedule() {
        Var block,lane;
        columns_.compute_root().gpu_tile(x_,block,lane,128,TailStrategy::GuardWithIf);
        columns_.update().gpu_tile(x_,block,lane,128,TailStrategy::GuardWithIf);
        totals_.compute_root().gpu_single_thread();
        summary.compute_root().gpu_single_thread();
    }

private:
    Var x_{"x"},i_{"i"};
    Func columns_{"rc_summary_columns"},totals_{"rc_summary_totals"};
};
}

HALIDE_REGISTER_GENERATOR(SaRcSummary, sa_rc_summary)
