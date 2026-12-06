#pragma once

#include <cstdint>

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

namespace p2c {

// 64-bit board hash (ARMv8.2-a hardware CRC32C when available, tableless scalar fallback otherwise).
// Always sets bit 0 (| 1ULL) to avoid colliding with zero-initialized empty TT slots.
inline uint64_t hash_board(uint64_t P, uint64_t O) noexcept {
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
    const uint32_t c1 = __crc32cd(0x12345678u, P);
    const uint32_t c2 = __crc32cd(c1, O);
    const uint32_t c3 = __crc32cd(c2, P);
    return ((static_cast<uint64_t>(c3) << 32) | static_cast<uint64_t>(c2)) | 1ULL;
#else
    uint64_t h1 = P * 0xBF58476D1CE4E5B9ULL;
    uint64_t h2 = O * 0x94D049BB133111EBULL;
    uint64_t h = (h1 ^ (h1 >> 30)) ^ ((h2 ^ (h2 >> 27)) * 0x9E3779B97F4A7C15ULL);
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 31;
    return h | 1ULL;
#endif
}

} // namespace p2c
