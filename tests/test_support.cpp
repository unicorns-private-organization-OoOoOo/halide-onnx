#include "test_support.h"

#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace halide_onnx::tests {

void require(bool condition, std::string_view message, std::source_location location) {
    if (!condition) {
        throw std::runtime_error(std::string(location.file_name()) + ":" +
                                 std::to_string(location.line()) + ": " + std::string(message));
    }
}

std::string expect_error(const std::exception& error, std::string_view expected,
                         std::source_location location) {
    const std::string message = error.what();
    require(!message.empty(), "exception has no diagnostic", location);
    require(expected.empty() || message.find(expected) != std::string::npos,
            "expected diagnostic containing '" + std::string(expected) + "', received: " + message,
            location);
    return message;
}

void TestSuite::pass() noexcept {
    ++cases_;
}

void TestSuite::fail(std::string_view name, std::string_view diagnostic) {
    ++cases_;
    ++failures_;
    std::cerr << "FAIL [" << name << "]: " << diagnostic << '\n';
}

int TestSuite::finish() const {
    std::cout << cases_ - failures_ << '/' << cases_ << " cases passed\n";
    return failures_ == 0 ? 0 : 1;
}

TempDirectory::TempDirectory(std::string_view prefix) {
    static std::atomic<std::uint64_t> next{0};
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto root = std::filesystem::temp_directory_path();
    for (unsigned attempt = 0; attempt < 100; ++attempt) {
        auto candidate = root / (std::string(prefix) + "_" + std::to_string(stamp) + "_" +
                                 std::to_string(next.fetch_add(1)));
        if (std::filesystem::create_directory(candidate)) {
            path_ = std::move(candidate);
            return;
        }
    }
    throw std::runtime_error("cannot create a unique test temporary directory");
}

TempDirectory::~TempDirectory() noexcept {
    std::error_code ignored;
    std::filesystem::remove_all(path_, ignored);
}

const std::filesystem::path& TempDirectory::path() const noexcept {
    return path_;
}

std::filesystem::path TempDirectory::file(std::string_view name) const {
    return path_ / name;
}

void write_binary(const std::filesystem::path& path, std::span<const std::byte> bytes) {
    require(bytes.size() <= static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max()),
            "test file is too large: " + path.string());
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    require(file.is_open(), "cannot open test output: " + path.string());
    if (!bytes.empty()) {
        file.write(reinterpret_cast<const char*>(bytes.data()),
                   static_cast<std::streamsize>(bytes.size()));
    }
    file.close();
    require(!file.fail(), "cannot write test output: " + path.string());
}

std::vector<std::byte> read_binary(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    require(file.is_open(), "cannot open test input: " + path.string());
    const auto end = file.tellg();
    require(end >= 0, "cannot determine test input length: " + path.string());
    const auto length = static_cast<std::uintmax_t>(end);
    require(length <= std::numeric_limits<std::size_t>::max() &&
                length <= static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max()),
            "test input is too large: " + path.string());
    std::vector<std::byte> bytes(static_cast<std::size_t>(length));
    file.seekg(0);
    if (!bytes.empty()) {
        file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    require(static_cast<bool>(file), "cannot read test input: " + path.string());
    return bytes;
}

std::vector<float> read_raw_f32(const std::filesystem::path& path, std::size_t element_count) {
    require(element_count <= std::numeric_limits<std::size_t>::max() / 4,
            "raw FP32 element count overflows: " + path.string());
    const auto bytes = read_binary(path);
    require(bytes.size() == element_count * 4, "wrong raw FP32 byte count: " + path.string());
    std::vector<float> values(element_count);
    for (std::size_t i = 0; i < element_count; ++i) {
        const auto offset = i * 4;
        std::uint32_t bits = 0;
        for (unsigned b = 0; b < 4; ++b) {
            bits |= static_cast<std::uint32_t>(std::to_integer<unsigned char>(bytes[offset + b])) << (b * 8);
        }
        values[i] = std::bit_cast<float>(bits);
    }
    return values;
}

}
