#include "HalideBuffer.h"
#include "HalideRuntimeCuda.h"
#include "rc_contract.h"
#include "sa_cutdetect.h"
#include "sa_rc_features.h"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

using Image = Halide::Runtime::Buffer<float, 3>;
using Vec = Halide::Runtime::Buffer<float, 1>;
using Grid = Halide::Runtime::Buffer<float, 2>;

void checked(int status) {
    if (status) throw std::runtime_error("native observation failed: " + std::to_string(status));
}

int main(int argc, char** argv) {
    try {
        if (argc != 5) throw std::invalid_argument("usage: rc_features_probe W H SOURCE_CHW.f32 OUTPUT_PREFIX");
        const int width = std::stoi(argv[1]), height = std::stoi(argv[2]);
        if (width < 240 || height < 136 || width > 8192 || height > 8192)
            throw std::invalid_argument("unsupported RC probe dimensions");
        std::ifstream input(argv[3], std::ios::binary | std::ios::ate);
        const auto frame_bytes = std::streamoff(width) * height * 3 * sizeof(float);
        if (!input || input.tellg() <= 0 || input.tellg() % frame_bytes != 0)
            throw std::invalid_argument("invalid source byte count");
        const auto frame_count = input.tellg() / frame_bytes;
        input.seekg(0);
        std::ofstream grids(std::string(argv[4]) + ".features", std::ios::binary);
        std::ofstream stats(std::string(argv[4]) + ".observations");
        if (!grids || !stats) throw std::invalid_argument("cannot open observation outputs");
        stats << std::setprecision(10);
        Image source(width,height,3), features(120,68,12);
        Vec moments(3), histogram(64), histogram_next(64), cut(66);
        Grid previous((width+15)/16,(height+15)/16), next((width+15)/16,(height+15)/16);
        histogram.fill(0.0f);
        previous.fill(0.0f);
        for (std::streamoff frame = 0; frame < frame_count; ++frame) {
            source.set_device_dirty(false);
            if (!input.read(reinterpret_cast<char*>(source.data()),frame_bytes))
                throw std::runtime_error("source read failed");
            for (float value : source)
                state_aware::rc::bounded(value,0,1,"source is not normalized finite linear BT.2020");
            source.set_host_dirty();
            checked(sa_rc_features(source,features,moments));
            checked(sa_cutdetect(source,previous,histogram,cut,histogram_next,next));
            checked(features.copy_to_host());
            checked(moments.copy_to_host());
            checked(cut.copy_to_host());
            state_aware::rc::validate_features({features.data(),features.number_of_elements()},width,height);
            if (moments(2) != 0) throw std::runtime_error("source validity reduction failed");
            grids.write(reinterpret_cast<const char*>(features.data()),features.size_in_bytes());
            stats << moments(0) << ' ' << moments(1) << ' ' << moments(2);
            for (int i = 0; i < 66; ++i) stats << ' ' << cut(i);
            stats << '\n';
            if (!grids || !stats) throw std::runtime_error("observation write failed");
            std::swap(histogram,histogram_next);
            std::swap(previous,next);
        }
        std::cout << "source frames=" << frame_count << " feature schema=sd-rc/1\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 2;
    }
}
