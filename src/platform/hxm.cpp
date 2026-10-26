#include "halide_onnx/detail/hxm.h"

#include "hxm_master_key.h"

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
#include <cstring>
#include <stdexcept>
#include <string>

namespace halide_onnx {
namespace {

class EmbeddedKeys final : public ModelKeys {
public:
    MasterKey master(std::uint32_t key_id) const override {
        if (key_id != 0) {
            throw std::runtime_error("model key " + std::to_string(key_id) + " is not embedded in this binary");
        }
        MasterKey key;
        for (std::size_t i = 0; i < key.size(); ++i) {
            key[i] = detail::hxm_key_masked[i] ^ detail::hxm_key_mask[i];
        }
        return key;
    }
};

}

const ModelKeys& embedded_keys() {
    static const EmbeddedKeys keys;
    return keys;
}

}

namespace halide_onnx::detail {
namespace {

constexpr std::array<std::uint8_t, 4> magic{'H', 'X', 'M', '1'};
constexpr std::uint16_t version = 1;

void check(NTSTATUS status, const char* operation) {
    if (!BCRYPT_SUCCESS(status)) {
        char code[16];
        std::snprintf(code, sizeof(code), "0x%08lX", static_cast<unsigned long>(status));
        throw std::runtime_error(std::string("model crypto ") + operation + " failed with NTSTATUS " + code);
    }
}

template <std::size_t N>
void wipe(std::array<std::uint8_t, N>& bytes) noexcept {
    SecureZeroMemory(bytes.data(), bytes.size());
}

class Provider {
public:
    Provider(const wchar_t* algorithm, ULONG flags) {
        check(BCryptOpenAlgorithmProvider(&handle_, algorithm, nullptr, flags), "provider open");
    }
    ~Provider() { BCryptCloseAlgorithmProvider(handle_, 0); }
    Provider(const Provider&) = delete;
    Provider& operator=(const Provider&) = delete;
    BCRYPT_ALG_HANDLE get() const noexcept { return handle_; }

private:
    BCRYPT_ALG_HANDLE handle_ = nullptr;
};

class Mac {
public:
    explicit Mac(std::span<const std::uint8_t> key) : provider_(BCRYPT_SHA256_ALGORITHM, BCRYPT_ALG_HANDLE_HMAC_FLAG) {
        check(BCryptCreateHash(provider_.get(), &hash_, nullptr, 0, const_cast<PUCHAR>(key.data()),
                               static_cast<ULONG>(key.size()), 0),
              "HMAC creation");
    }
    ~Mac() { BCryptDestroyHash(hash_); }
    Mac(const Mac&) = delete;
    Mac& operator=(const Mac&) = delete;

    void update(std::span<const std::byte> bytes) {
        while (!bytes.empty()) {
            const std::size_t count = std::min<std::size_t>(bytes.size(), 1u << 30);
            check(BCryptHashData(hash_, reinterpret_cast<PUCHAR>(const_cast<std::byte*>(bytes.data())),
                                 static_cast<ULONG>(count), 0),
                  "HMAC update");
            bytes = bytes.subspan(count);
        }
    }
    Sha256 finish() {
        Sha256 digest;
        check(BCryptFinishHash(hash_, digest.data(), static_cast<ULONG>(digest.size()), 0), "HMAC finish");
        return digest;
    }

private:
    Provider provider_;
    BCRYPT_HASH_HANDLE hash_ = nullptr;
};

Sha256 derive(const MasterKey& master, std::string_view label, std::span<const std::byte> context) {
    Mac mac(master);
    mac.update(std::as_bytes(std::span(label)));
    mac.update(context);
    return mac.finish();
}

class Ctr {
public:
    Ctr(const Sha256& key, std::span<const std::byte, 16> nonce) : provider_(BCRYPT_AES_ALGORITHM, 0) {
        check(BCryptSetProperty(provider_.get(), BCRYPT_CHAINING_MODE, reinterpret_cast<PUCHAR>(const_cast<wchar_t*>(BCRYPT_CHAIN_MODE_ECB)),
                                sizeof(BCRYPT_CHAIN_MODE_ECB), 0),
              "ECB mode");
        check(BCryptGenerateSymmetricKey(provider_.get(), &key_, nullptr, 0, const_cast<PUCHAR>(key.data()),
                                         static_cast<ULONG>(key.size()), 0),
              "AES key");
        std::memcpy(counter_.data(), nonce.data(), counter_.size());
    }
    ~Ctr() {
        BCryptDestroyKey(key_);
        SecureZeroMemory(stream_.data(), stream_.size());
    }
    Ctr(const Ctr&) = delete;
    Ctr& operator=(const Ctr&) = delete;

    void apply(std::span<const std::byte> in, std::span<std::byte> out) {
        std::size_t done = 0;
        while (done < in.size()) {
            const std::size_t count = std::min(in.size() - done, stream_.size());
            const std::size_t blocks = (count + 15) / 16;
            for (std::size_t b = 0; b < blocks; ++b) {
                std::memcpy(stream_.data() + b * 16, counter_.data(), 16);
                for (int i = 15; i >= 0 && ++counter_[static_cast<std::size_t>(i)] == 0; --i) {
                }
            }
            ULONG written = 0;
            check(BCryptEncrypt(key_, stream_.data(), static_cast<ULONG>(blocks * 16), nullptr, nullptr, 0,
                                stream_.data(), static_cast<ULONG>(blocks * 16), &written, 0),
                  "AES block");
            for (std::size_t i = 0; i < count; ++i) {
                out[done + i] = in[done + i] ^ static_cast<std::byte>(stream_[i]);
            }
            done += count;
        }
    }

private:
    Provider provider_;
    BCRYPT_KEY_HANDLE key_ = nullptr;
    std::array<std::uint8_t, 16> counter_{};
    std::array<std::uint8_t, 1 << 16> stream_{};
};

void put(std::byte* at, std::uint64_t value, int bytes) {
    for (int i = 0; i < bytes; ++i) {
        at[i] = static_cast<std::byte>(value >> (8 * (bytes - 1 - i)));
    }
}

std::uint64_t get(const std::byte* at, int bytes) {
    std::uint64_t value = 0;
    for (int i = 0; i < bytes; ++i) {
        value = value << 8 | std::to_integer<std::uint64_t>(at[i]);
    }
    return value;
}

struct Keys {
    Sha256 enc;
    Sha256 mac;
    ~Keys() {
        wipe(enc);
        wipe(mac);
    }
};

Keys file_keys(const ModelKeys& provider, std::uint32_t key_id, const Sha256& model) {
    std::array<std::byte, 36> context;
    put(context.data(), key_id, 4);
    std::memcpy(context.data() + 4, model.data(), model.size());
    MasterKey master = provider.master(key_id);
    Keys keys{derive(master, "hxm-enc", context), derive(master, "hxm-mac", context)};
    wipe(master);
    return keys;
}

}

bool is_hxm(std::span<const std::byte> file) noexcept {
    return file.size() >= magic.size() && std::memcmp(file.data(), magic.data(), magic.size()) == 0;
}

std::vector<std::byte> hxm_seal(std::span<const std::span<const std::byte>> weights, const Sha256& model,
                                std::uint32_t key_id, const ModelKeys& provider) {
    std::size_t length = 0;
    for (const auto segment : weights) {
        length += segment.size();
    }
    std::vector<std::byte> file(hxm_header_bytes + length + hxm_tag_bytes);
    std::byte* header = file.data();
    std::memcpy(header, magic.data(), magic.size());
    put(header + 4, version, 2);
    put(header + 6, 0, 2);
    put(header + 8, key_id, 4);
    std::memcpy(header + 12, model.data(), model.size());
    check(BCryptGenRandom(nullptr, reinterpret_cast<PUCHAR>(header + 44), 16, BCRYPT_USE_SYSTEM_PREFERRED_RNG),
          "nonce");
    put(header + 60, length, 8);
    std::size_t offset = hxm_header_bytes;
    for (const auto segment : weights) {
        std::memcpy(file.data() + offset, segment.data(), segment.size());
        offset += segment.size();
    }
    const Keys keys = file_keys(provider, key_id, model);
    const std::span<std::byte> payload = std::span(file).subspan(hxm_header_bytes, length);
    Ctr(keys.enc, std::span<const std::byte, 16>(header + 44, 16)).apply(payload, payload);
    Mac mac(keys.mac);
    mac.update(std::span(file).first(offset));
    const Sha256 tag = mac.finish();
    std::memcpy(file.data() + offset, tag.data(), tag.size());
    return file;
}

void hxm_open(std::span<const std::byte> file, const Sha256& model, const ModelKeys& provider, std::span<std::byte> out) {
    if (file.size() < hxm_header_bytes + hxm_tag_bytes || !is_hxm(file)) {
        throw std::runtime_error("not an hxm model file");
    }
    if (get(file.data() + 4, 2) != version || get(file.data() + 6, 2) != 0) {
        throw std::runtime_error("unsupported hxm version");
    }
    const std::uint64_t length = get(file.data() + 60, 8);
    if (length != out.size() || file.size() != hxm_header_bytes + length + hxm_tag_bytes) {
        throw std::runtime_error("hxm payload length does not match the compiled model");
    }
    if (std::memcmp(file.data() + 12, model.data(), model.size()) != 0) {
        throw std::runtime_error("hxm file belongs to a different model");
    }
    const auto key_id = static_cast<std::uint32_t>(get(file.data() + 8, 4));
    const Keys keys = file_keys(provider, key_id, model);
    Mac mac(keys.mac);
    mac.update(file.first(hxm_header_bytes + length));
    const Sha256 tag = mac.finish();
    unsigned difference = 0;
    for (std::size_t i = 0; i < tag.size(); ++i) {
        difference |= tag[i] ^ std::to_integer<std::uint8_t>(file[hxm_header_bytes + length + i]);
    }
    if (difference != 0) {
        throw std::runtime_error("hxm authentication failed: wrong key or altered file");
    }
    Ctr ctr(keys.enc, std::span<const std::byte, 16>(file.data() + 44, 16));
    ctr.apply(file.subspan(hxm_header_bytes, length), out);
}

}
