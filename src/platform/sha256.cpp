#include <halide_onnx/detail/sha256.h>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace halide_onnx::detail {
namespace {

void check(NTSTATUS status, const char* operation) {
    if (!BCRYPT_SUCCESS(status)) {
        char code[16];
        std::snprintf(code, sizeof(code), "0x%08lX", static_cast<unsigned long>(status));
        throw std::runtime_error(std::string("SHA-256 ") + operation + " failed with NTSTATUS " + code);
    }
}

class Hasher {
public:
    Hasher() {
        check(BCryptOpenAlgorithmProvider(&algorithm_, BCRYPT_SHA256_ALGORITHM, nullptr, 0),
              "provider open");
        const NTSTATUS status = BCryptCreateHash(algorithm_, &hash_, nullptr, 0, nullptr, 0, 0);
        if (!BCRYPT_SUCCESS(status)) {
            BCryptCloseAlgorithmProvider(algorithm_, 0);
            check(status, "hash creation");
        }
    }
    ~Hasher() {
        BCryptDestroyHash(hash_);
        BCryptCloseAlgorithmProvider(algorithm_, 0);
    }
    Hasher(const Hasher&) = delete;
    Hasher& operator=(const Hasher&) = delete;

    void update(std::span<const std::byte> bytes) {
        constexpr std::size_t limit = std::numeric_limits<ULONG>::max();
        while (!bytes.empty()) {
            const std::size_t count = std::min(bytes.size(), limit);
            check(BCryptHashData(hash_, reinterpret_cast<PUCHAR>(const_cast<std::byte*>(bytes.data())),
                                 static_cast<ULONG>(count), 0),
                  "update");
            bytes = bytes.subspan(count);
        }
    }

    Sha256 finish() {
        Sha256 digest;
        check(BCryptFinishHash(hash_, digest.data(), static_cast<ULONG>(digest.size()), 0), "finish");
        return digest;
    }

private:
    BCRYPT_ALG_HANDLE algorithm_ = nullptr;
    BCRYPT_HASH_HANDLE hash_ = nullptr;
};

std::string display(const std::filesystem::path& path) {
    const std::u8string text = path.u8string();
    return {reinterpret_cast<const char*>(text.data()), text.size()};
}

}

Sha256 sha256(std::span<const std::byte> bytes) {
    Hasher hasher;
    hasher.update(bytes);
    return hasher.finish();
}

Sha256 sha256_segments(std::span<const std::span<const std::byte>> segments) {
    Hasher hasher;
    for (const std::span<const std::byte> segment : segments) {
        hasher.update(segment);
    }
    return hasher.finish();
}

Sha256 sha256_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Cannot open file for SHA-256: " + display(path));
    }
    constexpr std::size_t chunk = 1 << 20;
    const auto buffer = std::make_unique_for_overwrite<std::byte[]>(chunk);
    Hasher hasher;
    while (file) {
        file.read(reinterpret_cast<char*>(buffer.get()), static_cast<std::streamsize>(chunk));
        const std::streamsize count = file.gcount();
        if (count > 0) {
            hasher.update({buffer.get(), static_cast<std::size_t>(count)});
        }
    }
    if (file.bad() || !file.eof()) {
        throw std::runtime_error("Cannot read file for SHA-256: " + display(path));
    }
    return hasher.finish();
}

}
