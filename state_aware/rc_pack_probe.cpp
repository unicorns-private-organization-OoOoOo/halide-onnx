#include "HalideBuffer.h"
#include "rc_pq_p010_left.h"

#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc,char** argv) {
    try {
        if (argc != 5) throw std::invalid_argument("usage: rc_pack_probe WIDTH HEIGHT NITS_CHW.f32 OUTPUT.p010");
        const int width=std::stoi(argv[1]),height=std::stoi(argv[2]);
        if (width<2 || height<2 || width>8192 || height>8192 || ((width|height)&1))
            throw std::invalid_argument("invalid pack geometry");
        Halide::Runtime::Buffer<float,3> input(width,height,3);
        Halide::Runtime::Buffer<uint16_t,2> y(width,height),uv(width,height/2);
        Halide::Runtime::Buffer<float,1> previous(2),stats(2);
        previous.fill(0.0f);
        std::ifstream source(argv[3],std::ios::binary|std::ios::ate);
        const auto bytes=std::streamoff(input.size_in_bytes());
        if (!source || source.tellg()!=bytes) throw std::invalid_argument("invalid nits frame size");
        source.seekg(0);
        if (!source.read(reinterpret_cast<char*>(input.data()),bytes)) throw std::runtime_error("nits read failed");
        for (float value:input)
            if (!std::isfinite(value) || value<0 || value>10000) throw std::invalid_argument("invalid linear nits");
        input.set_host_dirty();
        if (rc_pq_p010_left(input,previous,y,uv,stats) || y.copy_to_host() || uv.copy_to_host())
            throw std::runtime_error("native PQ/P010 pack failed");
        std::ofstream output(argv[4],std::ios::binary);
        output.write(reinterpret_cast<const char*>(y.data()),y.size_in_bytes());
        output.write(reinterpret_cast<const char*>(uv.data()),uv.size_in_bytes());
        if (!output) throw std::runtime_error("P010 write failed");
        std::cout << "native RGB-nits to P010 packed " << width << 'x' << height << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 2;
    }
}
