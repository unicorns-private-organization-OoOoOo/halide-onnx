#include <algorithm>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <vector>

#include "halide_onnx/session.h"
#include "rc_controller_cpu.model.h"
#include "rc_controller_cuda.model.h"

int main(int argc, char **argv) {
    if (argc != 4) {
        std::fputs("Usage: rc_controller_probe WEIGHTS_DIR INPUT_F32 OUTPUT_F32\n", stderr);
        return 2;
    }
    try {
        const halide_onnx::CompiledModel *models[] = {&halide_onnx::models::rc_controller_cpu(),
                                                      &halide_onnx::models::rc_controller_cuda()};
        if (models[0]->model_sha256 != models[1]->model_sha256)
            throw std::runtime_error("CPU and CUDA controllers come from different models");
        const auto shape = models[0]->inputs[0].shape;
        if (shape.size() != 4 || shape[0] != 1 || shape[2] != 1)
            throw std::runtime_error("controller input must be [1,C,1,T]");
        const std::size_t channels = shape[1], batch = shape[3];
        const auto bytes = std::filesystem::file_size(argv[2]);
        if (bytes == 0 || bytes % (channels * sizeof(float)))
            throw std::runtime_error("input must hold N x C float32 rows");
        std::vector<float> x(bytes / sizeof(float));
        std::ifstream in(argv[2], std::ios::binary);
        if (!in.read(reinterpret_cast<char *>(x.data()), static_cast<std::streamsize>(bytes)))
            throw std::runtime_error("input read failed");
        const std::size_t rows = x.size() / channels;
        std::vector<float> out(2 * rows), chunk(channels * batch);
        for (std::size_t b = 0; b < 2; ++b) {
            const auto &model = *models[b];
            halide_onnx::Session session(model, std::filesystem::path(argv[1]) / model.weights_filename);
            for (std::size_t first = 0; first < rows; first += batch) {
                const std::size_t count = std::min(batch, rows - first);
                std::fill(chunk.begin(), chunk.end(), 0.0f);
                for (std::size_t t = 0; t < count; ++t)
                    for (std::size_t c = 0; c < channels; ++c)
                        chunk[c * batch + t] = x[(first + t) * channels + c];
                const halide_onnx::TensorView input{model.inputs[0], chunk};
                const auto result = session.run(std::span(&input, 1));
                if (result.size() != 1 || result[0].element_count != batch)
                    throw std::runtime_error("unexpected controller output");
                for (std::size_t t = 0; t < count; ++t)
                    out[2 * (first + t) + b] = result[0].storage[t];
            }
            session.close();
        }
        std::ofstream file(argv[3], std::ios::binary);
        if (!file.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float))))
            throw std::runtime_error("output write failed");
        std::printf("{\"rows\": %zu, \"model_sha256\": \"", rows);
        for (const auto byte : models[0]->model_sha256)
            std::printf("%02x", byte);
        std::puts("\"}");
    } catch (const std::exception &error) {
        std::fprintf(stderr, "rc_controller_probe: %s\n", error.what());
        return 1;
    }
}
