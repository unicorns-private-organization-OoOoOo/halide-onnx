#pragma once

#include "halide_onnx/detail/sha256.h"
#include "halide_onnx/model_keys.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace halide_onnx::detail {

inline constexpr std::size_t hxm_header_bytes = 68;
inline constexpr std::size_t hxm_tag_bytes = 32;

bool is_hxm(std::span<const std::byte> file) noexcept;
std::vector<std::byte> hxm_seal(std::span<const std::span<const std::byte>> weights, const Sha256& model,
                                std::uint32_t key_id, const ModelKeys& keys);
void hxm_open(std::span<const std::byte> file, const Sha256& model, const ModelKeys& keys, std::span<std::byte> out);

}
