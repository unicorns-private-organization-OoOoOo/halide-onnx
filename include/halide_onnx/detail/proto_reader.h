#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace halide_onnx::detail {

class ProtoError : public std::runtime_error {
public:
    ProtoError(std::size_t offset, std::string_view message);
    std::size_t offset() const noexcept;

private:
    std::size_t offset_;
};

enum class ProtoWire : std::uint8_t {
    Varint = 0,
    Fixed64 = 1,
    Bytes = 2,
    StartGroup = 3,
    EndGroup = 4,
    Fixed32 = 5,
};

struct ProtoField {
    std::uint32_t number;
    ProtoWire wire;
    std::size_t offset;
};

class ProtoReader {
public:
    explicit ProtoReader(std::span<const std::byte> bytes, std::size_t source_offset = 0,
                         unsigned depth = 0);

    bool empty() const noexcept;
    std::size_t offset() const noexcept;
    std::size_t remaining() const noexcept;
    ProtoField next();
    std::uint64_t varint();
    std::int64_t int64();
    std::int32_t int32();
    std::uint32_t fixed32();
    std::uint64_t fixed64();
    float float32();
    std::span<const std::byte> bytes();
    std::string string();
    ProtoReader submessage();
    void require(const ProtoField& field, ProtoWire wire) const;
    void skip(const ProtoField& field);
    [[noreturn]] static void fail_at(std::size_t offset, std::string_view message);

private:
    static constexpr unsigned max_depth = 64;
    std::span<const std::byte> bytes_;
    std::size_t source_offset_;
    std::size_t position_ = 0;
    unsigned depth_;

    std::span<const std::byte> take(std::size_t count);
    void skip(const ProtoField& field, unsigned depth);
};

}
