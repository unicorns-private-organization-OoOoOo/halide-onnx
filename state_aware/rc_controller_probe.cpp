#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <vector>

#include "halide_onnx/session.h"
#include "rc_controller_cpu.model.h"

int main(int argc, char **argv) {
    if (argc != 4) {
        std::fputs("Usage: rc_controller_probe WEIGHTS_DIR INPUT_F32 OUTPUT_F32\n", stderr);
        return 2;
    }
    try {
        const auto bytes = std::filesystem::file_size(argv[2]);
        if (bytes == 0 || bytes % (50 * sizeof(float)))
            throw std::runtime_error("input must hold N x 50 float32 rows");
        std::vector<float> x(bytes / sizeof(float));
        std::ifstream in(argv[2], std::ios::binary);
        if (!in.read(reinterpret_cast<char *>(x.data()), static_cast<std::streamsize>(bytes)))
            throw std::runtime_error("input read failed");
        const auto &model = halide_onnx::models::rc_controller_cpu();
        halide_onnx::Session session(model, std::filesystem::path(argv[1]) / model.weights_filename);
        std::vector<float> out(x.size() / 50);
        for (std::size_t i = 0; i < out.size(); ++i) {
            const halide_onnx::TensorView input{model.inputs[0], std::span<const float>(x).subspan(50 * i, 50)};
            const auto result = session.run(std::span(&input, 1));
            if (result.size() != 1 || result[0].element_count != 1)
                throw std::runtime_error("unexpected controller output");
            out[i] = result[0].storage[0];
        }
        session.close();
        std::ofstream file(argv[3], std::ios::binary);
        if (!file.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float))))
            throw std::runtime_error("output write failed");
        std::printf("{\"rows\": %zu, \"model_sha256\": \"", out.size());
        for (const auto byte : model.model_sha256)
            std::printf("%02x", byte);
        std::puts("\"}");
    } catch (const std::exception &error) {
        std::fprintf(stderr, "rc_controller_probe: %s\n", error.what());
        return 1;
    }
}
