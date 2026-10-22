#include <halide_onnx/detail/sha256.h>

#include <openssl/evp.h>

#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>

namespace halide_onnx::detail {
namespace {

class Hasher {
public:
    Hasher() : context_(EVP_MD_CTX_new()) {
        if (!context_ || EVP_DigestInit_ex(context_, EVP_sha256(), nullptr) != 1) {
            EVP_MD_CTX_free(context_);
            throw std::runtime_error("SHA-256 hash creation failed");
        }
    }
    ~Hasher() { EVP_MD_CTX_free(context_); }
    Hasher(const Hasher&) = delete;
    Hasher& operator=(const Hasher&) = delete;

    void update(std::span<const std::byte> bytes) {
        if (EVP_DigestUpdate(context_, bytes.data(), bytes.size()) != 1) {
            throw std::runtime_error("SHA-256 update failed");
        }
    }

    Sha256 finish() {
        Sha256 digest;
        if (EVP_DigestFinal_ex(context_, digest.data(), nullptr) != 1) {
            throw std::runtime_error("SHA-256 finish failed");
        }
        return digest;
    }

private:
    EVP_MD_CTX* context_;
};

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
        throw std::runtime_error("Cannot open file for SHA-256: " + path.string());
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
        throw std::runtime_error("Cannot read file for SHA-256: " + path.string());
    }
    return hasher.finish();
}

}
