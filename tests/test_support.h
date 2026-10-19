#pragma once

#include <cstddef>
#include <exception>
#include <filesystem>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace halide_onnx::tests {

void require(bool condition, std::string_view message,
             std::source_location location = std::source_location::current());
std::string expect_error(const std::exception& error, std::string_view expected = {},
                         std::source_location location = std::source_location::current());

class TestSuite {
public:
    void pass() noexcept;
    void fail(std::string_view name, std::string_view diagnostic);
    int finish() const;

private:
    std::size_t cases_ = 0;
    std::size_t failures_ = 0;
};

class TempDirectory {
public:
    explicit TempDirectory(std::string_view prefix = "halide_onnx_test");
    ~TempDirectory() noexcept;
    TempDirectory(const TempDirectory&) = delete;
    TempDirectory& operator=(const TempDirectory&) = delete;
    TempDirectory(TempDirectory&&) = delete;
    TempDirectory& operator=(TempDirectory&&) = delete;

    const std::filesystem::path& path() const noexcept;
    std::filesystem::path file(std::string_view name) const;

private:
    std::filesystem::path path_;
};

void write_binary(const std::filesystem::path& path, std::span<const std::byte> bytes);
std::vector<std::byte> read_binary(const std::filesystem::path& path);
std::vector<float> read_raw_f32(const std::filesystem::path& path, std::size_t element_count);

}
