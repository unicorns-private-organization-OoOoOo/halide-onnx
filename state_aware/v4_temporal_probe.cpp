#include "HalideBuffer.h"
#include "HalideRuntimeCuda.h"
#include "sa_scene_white.h"
#include "sa_scene_white_frame.h"
#include "sa_cutdetect.h"
#include "sa_project.h"
#include "shot_white.h"
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

using Image = Halide::Runtime::Buffer<float, 3>;
using Vec = Halide::Runtime::Buffer<float, 1>;
using Grid = Halide::Runtime::Buffer<float, 2>;

void checked(int code) { if (code) throw std::runtime_error("Halide status " + std::to_string(code)); }

void values(Vec& v, int count) {
    checked(v.copy_to_host());
    std::cout << '[';
    for (int i = 0; i < count; ++i) std::cout << (i ? "," : "") << v(i);
    std::cout << ']';
}

int main() {
    try {
        std::cout << std::setprecision(10);
        const auto* cuda = halide_cuda_device_interface();
        Image input(64, 64, 3);
        Vec flags(66), raw(16), actual(16), unused(7), a(7), b(7), cpu(5);
        a.fill(0.0f); b.fill(0.0f); flags.fill(0.0f);
        state_aware::ShotWhite held;
        const std::array<std::array<float, 3>, 12> colours{{
            {0.8f,0.8f,0.8f},{0.86f,0.8f,0.74f},{0.86f,0.8f,0.74f},
            {0.0f,0.0f,0.0f},{0.86f,0.8f,0.74f},{0.74f,0.8f,0.86f},{0.0f,0.0f,0.0f},
            {0.8f,0.8f,0.8f},{0.86f,0.8f,0.74f},{0.74f,0.8f,0.86f},
            {0.86f,0.8f,0.74f},{0.86f,0.8f,0.74f}}};
        for (int t = 0; t < int(colours.size()); ++t) {
            input.device_sync(); input.set_device_dirty(false);
            for (int c = 0; c < 3; ++c) for (int y = 0; y < 64; ++y) for (int x = 0; x < 64; ++x)
                input(x,y,c) = colours[t][c];
            input.set_host_dirty(); checked(input.copy_to_device(cuda));
            flags.set_device_dirty(false); flags.fill(0.0f);
            const bool cut = t == 0 || t == 5 || t == 6 || t == 9;
            const bool flash = t == 8 || t == 9;
            flags(0) = cut ? 1.0f : 0.0f; flags.set_host_dirty();
            Vec& previous = t % 2 ? b : a;
            Vec& next = t % 2 ? a : b;
            checked(sa_scene_white_frame(input, flags, previous, false, raw, unused));
            checked(raw.copy_to_host());
            const double lms[3] = {raw(0),raw(1),raw(2)};
            held.update(lms,raw(3),raw(4),cut,flash); held.write(cpu);
            checked(sa_scene_white(input, flags, previous, flash, actual, next));
            std::cout << "{\"test\":\"white\",\"index\":" << t << ",\"cut\":" << (cut ? "true" : "false")
                      << ",\"flash\":" << (flash ? "true" : "false")
                      << ",\"rgb\":[" << colours[t][0] << ',' << colours[t][1] << ',' << colours[t][2] << "]"
                      << ",\"raw\":"; values(raw,5);
            std::cout << ",\"cpu\":"; values(cpu,5);
            std::cout << ",\"device\":"; values(actual,5);
            std::cout << ",\"device_state\":"; values(next,7); std::cout << "}\n";
        }
        Grid grid0(4,4), grid1(4,4);
        Vec hist0(64), hist1(64), detected(66);
        grid0.fill(0.0f); grid1.fill(0.0f); hist0.fill(0.0f); hist1.fill(0.0f);
        const float levels[] = {0.2f,0.3f,0.8f};
        for (int t=0;t<3;++t) {
            input.device_sync(); input.set_device_dirty(false); input.fill(levels[t]); input.set_host_dirty();
            checked(sa_cutdetect(input,t%2?grid1:grid0,t%2?hist1:hist0,detected,t%2?hist0:hist1,t%2?grid0:grid1));
            std::cout << "{\"test\":\"cut\",\"index\":" << t << ",\"gray\":" << levels[t] << ",\"diagnostic\":";
            values(detected,66); std::cout << "}\n";
        }
        Image src(16,16,3), out(16,16,3);
        Vec budget(1);
        for (float peak : {500.0f,1000.0f,2000.0f}) {
            src.device_sync(); src.set_device_dirty(false);
            for (int y=0;y<16;++y) for(int x=0;x<16;++x) for(int c=0;c<3;++c)
                src(x,y,c)=(x+1)*peak*(c+1)/16;
            src.set_host_dirty(); budget.set_device_dirty(false); budget(0)=0.3f*peak; budget.set_host_dirty();
            checked(sa_project(src,budget,peak,out)); checked(out.copy_to_host());
            double mean=0,maxv=0;
            for (int y=0;y<16;++y) for(int x=0;x<16;++x) {
                mean+=(0.2627002120112671*out(x,y,0)+0.6779980715188708*out(x,y,1)+0.0593017164698620*out(x,y,2))/256;
                for(int c=0;c<3;++c) maxv=std::max(maxv,double(out(x,y,c)));
            }
            std::cout << "{\"test\":\"projection\",\"peak\":" << peak << ",\"budget\":" << budget(0)
                      << ",\"mean_luminance\":" << mean << ",\"max_channel\":" << maxv << "}\n";
        }
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
