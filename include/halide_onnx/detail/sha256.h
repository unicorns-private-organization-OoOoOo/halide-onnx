#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>

namespace halide_onnx::detail {

using Sha256 = std::array<std::uint8_t, 32>;

Sha256 sha256(std::span<const std::byte> bytes);
Sha256 sha256_segments(std::span<const std::span<const std::byte>> segments);
Sha256 sha256_file(const std::filesystem::path& path);

}
