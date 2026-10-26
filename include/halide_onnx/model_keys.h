#pragma once

#include <array>
#include <cstdint>

namespace halide_onnx {

using MasterKey = std::array<std::uint8_t, 32>;

class ModelKeys {
public:
    virtual ~ModelKeys() = default;
    virtual MasterKey master(std::uint32_t key_id) const = 0;
};

const ModelKeys& embedded_keys();

}
