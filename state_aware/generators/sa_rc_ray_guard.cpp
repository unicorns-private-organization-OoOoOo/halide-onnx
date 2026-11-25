#include <Halide.h>

using namespace Halide;

namespace {
class SaRcRayGuard : public Generator<SaRcRayGuard> {
public:
    Input<Buffer<float,3>> input{"input"};
    Input<Buffer<float,3>> reconstructed{"reconstructed"};
    Input<float> target_nits{"target_nits"};
    Input<float> chroma_attenuation{"chroma_attenuation", 1.0f};
    Output<Buffer<float,3>> output{"output"};

    void generate() {
        Func edge=BoundaryConditions::repeat_edge(reconstructed);
        const Expr peak=max(edge(x_,y_,0),max(edge(x_,y_,1),edge(x_,y_,2)));
        scale_(x_,y_)=min(1.0f,target_nits/max(peak,1e-20f));
        RDom horizontal(-12,25),vertical(-12,25);
        row_(x_,y_)=minimum(scale_(x_+horizontal,y_));
        field_(x_,y_)=minimum(row_(x_,y_+vertical));
        const Expr kr=0.2627002120112671f, kg=0.6779980715188708f, kb=0.0593017164698620f;
        const Expr y=kr*input(x_,y_,0)+kg*input(x_,y_,1)+kb*input(x_,y_,2);
        const Expr scale=field_(x_,y_);
        const Expr retention=1.0f-(1.0f-chroma_attenuation)*(1.0f-scale);
        output(x_,y_,c_)=scale*(y+(input(x_,y_,c_)-y)*retention);
        output.bound(c_,0,3);
    }

    void schedule() {
        Var bx,by,tx,ty;
        row_.compute_root().gpu_tile(x_,y_,bx,by,tx,ty,32,8,TailStrategy::GuardWithIf);
        field_.compute_root().gpu_tile(x_,y_,bx,by,tx,ty,32,8,TailStrategy::GuardWithIf);
        output.compute_root().reorder(c_,x_,y_).unroll(c_).gpu_tile(x_,y_,bx,by,tx,ty,32,8,TailStrategy::GuardWithIf);
    }

private:
    Var x_{"x"},y_{"y"},c_{"c"};
    Func scale_{"rc_guard_scale"},row_{"rc_guard_row"},field_{"rc_guard_field"};
};
}

HALIDE_REGISTER_GENERATOR(SaRcRayGuard,sa_rc_ray_guard)
