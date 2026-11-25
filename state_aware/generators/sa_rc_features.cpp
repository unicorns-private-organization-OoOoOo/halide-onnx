#include <Halide.h>

using namespace Halide;

namespace {

class SaRcFeatures : public Generator<SaRcFeatures> {
public:
    Input<Buffer<float, 3>> source{"source"};
    Output<Buffer<float, 3>> features{"features"};
    Output<Buffer<float, 1>> moments{"moments"};

    void generate() {
        const Expr width = source.dim(0).extent(), height = source.dim(1).extent();
        Func edge = BoundaryConditions::repeat_edge(source);
        auto luma = [&](Expr x, Expr y) {
            return 0.2627002120112671f * edge(x, y, 0) + 0.6779980715188708f * edge(x, y, 1) +
                   0.0593017164698620f * edge(x, y, 2);
        };
        encoded_(x_, y_) = pow(max(luma(x_, y_), 0.0f), 1.0f / 2.4f);
        const Expr x0 = gx_ * width / 120, x1 = (gx_ + 1) * width / 120;
        const Expr y0 = gy_ * height / 68, y1 = (gy_ + 1) * height / 68;
        const Expr start_x = (x0 + 1) / 2 * 2, start_y = (y0 + 1) / 2 * 2;
        RDom sample(0, width / 240 + 2, 0, height / 136 + 2);
        const Expr sx = start_x + 2 * sample.x, sy = start_y + 2 * sample.y;
        sample.where(sx < x1 && sy < y1);
        const Expr px = clamp(sx, 0, width - 1), py = clamp(sy, 0, height - 1);
        auto at = [&](int dx, int dy) { return encoded_(clamp(px + dx, 0, width - 1), clamp(py + dy, 0, height - 1)); };
        const Expr center = at(0, 0);
        const Expr box = (at(-1,-1) + at(0,-1) + at(1,-1) + at(-1,0) + center + at(1,0) +
                          at(-1,1) + at(0,1) + at(1,1)) / 9.0f;
        const Expr dx = -at(-1,-1) - 2.0f*at(-1,0) - at(-1,1) + at(1,-1) + 2.0f*at(1,0) + at(1,1);
        const Expr dy = -at(-1,-1) - 2.0f*at(0,-1) - at(1,-1) + at(-1,1) + 2.0f*at(0,1) + at(1,1);
        const Expr blur = (at(-1,-1) + 2.0f*at(0,-1) + at(1,-1) + 2.0f*at(-1,0) + 4.0f*center +
                           2.0f*at(1,0) + at(-1,1) + 2.0f*at(0,1) + at(1,1)) / 16.0f;
        const Expr grain = center - blur;
        const Expr vd = cast<double>(center), gd = cast<double>(grain), zero = cast<double>(0);
        const Expr red = edge(px, py, 0), green = edge(px, py, 1), blue = edge(px, py, 2);
        const Expr y = luma(px, py), y2 = y*y;
        const Expr saturation = select(y > 0, max(red, max(green, blue)) / max(y, 1e-30f), 0.0f);
        cells_(gx_, gy_) = Tuple(zero,0.0f,zero,0.0f,0.0f,zero,zero,0.0f,0.0f,
                                 1.0f,0.0f,0.0f,0.0f,0.0f);
        cells_(gx_, gy_) = Tuple(cells_(gx_,gy_)[0]+vd, cells_(gx_,gy_)[1]+y,
            cells_(gx_,gy_)[2]+vd*vd, cells_(gx_,gy_)[3]+abs(center-box),
            cells_(gx_,gy_)[4]+sqrt(dx*dx+dy*dy), cells_(gx_,gy_)[5]+gd,
            cells_(gx_,gy_)[6]+gd*gd, cells_(gx_,gy_)[7]+saturation,
            cells_(gx_,gy_)[8]+y2*y2*y, min(cells_(gx_,gy_)[9],center), max(cells_(gx_,gy_)[10],center),
            cells_(gx_,gy_)[11]+red, cells_(gx_,gy_)[12]+green, cells_(gx_,gy_)[13]+blue);
        const Expr area = cast<float>((x1-start_x+1)/2 * ((y1-start_y+1)/2));
        const Expr mean = cells_(gx_,gy_)[0] / area;
        const Expr grain_mean = cells_(gx_,gy_)[5] / area;
        features(gx_,gy_,c_) = select(c_ == 0,cast<float>(mean), c_ == 1,cells_(gx_,gy_)[1]/area,
            c_ == 2,cast<float>(sqrt(max(cells_(gx_,gy_)[2]/area-mean*mean,zero))),
            c_ == 3,cells_(gx_,gy_)[3]/area, c_ == 4,cells_(gx_,gy_)[4]/(area*5.656854249f),
            c_ == 5,cast<float>(sqrt(max(cells_(gx_,gy_)[6]/area-grain_mean*grain_mean,zero))),
            c_ == 6,cells_(gx_,gy_)[10]-cells_(gx_,gy_)[9],
            c_ == 7,cells_(gx_,gy_)[7]*0.0593017164698620f/area, c_ == 8,cells_(gx_,gy_)[8]/area,
            c_ == 9,cells_(gx_,gy_)[11]/area, c_ == 10,cells_(gx_,gy_)[12]/area,cells_(gx_,gy_)[13]/area);
        RDom rows(0,height);
        const Expr yy = cast<double>(luma(x_, rows.x)), yy2 = yy*yy;
        const Expr r = edge(x_,rows.x,0), g = edge(x_,rows.x,1), b = edge(x_,rows.x,2);
        const Expr valid = is_finite(r) && is_finite(g) && is_finite(b) && min(r,min(g,b)) >= 0 && max(r,max(g,b)) <= 1;
        columns_(x_) = Tuple(cast<double>(0),cast<double>(0),0.0f);
        columns_(x_) = Tuple(columns_(x_)[0]+yy, columns_(x_)[1]+yy2*yy2*yy,
                              columns_(x_)[2]+select(valid,0.0f,1.0f));
        RDom columns(0,width);
        totals_() = Tuple(sum(columns_(columns.x)[0]),sum(columns_(columns.x)[1]),sum(columns_(columns.x)[2]));
        const Expr count = cast<float>(width)*cast<float>(height);
        moments(i_) = select(i_ == 0,cast<float>(totals_()[0]/count),i_ == 1,cast<float>(totals_()[1]/count),totals_()[2]);
        features.bound(gx_,0,120).bound(gy_,0,68).bound(c_,0,12);
        moments.bound(i_,0,3);
    }

    void schedule() {
        Var bx,by,tx,ty;
        encoded_.compute_root().gpu_tile(x_,y_,bx,by,tx,ty,32,8,TailStrategy::GuardWithIf);
        cells_.compute_root().gpu_tile(gx_,gy_,bx,by,tx,ty,8,4);
        cells_.update().gpu_tile(gx_,gy_,bx,by,tx,ty,8,4);
        features.compute_root().gpu_tile(gx_,gy_,bx,by,tx,ty,8,4).gpu_blocks(c_);
        columns_.compute_root().gpu_tile(x_,bx,tx,128,TailStrategy::GuardWithIf);
        columns_.update().gpu_tile(x_,bx,tx,128,TailStrategy::GuardWithIf);
        totals_.compute_root().gpu_single_thread();
        moments.compute_root().gpu_single_thread();
    }

private:
    Var x_{"x"},y_{"y"},gx_{"gx"},gy_{"gy"},c_{"c"},i_{"i"};
    Func encoded_{"rc_encoded"},cells_{"rc_cells"},columns_{"rc_columns"},totals_{"rc_totals"};
};

}

HALIDE_REGISTER_GENERATOR(SaRcFeatures, sa_rc_features)
