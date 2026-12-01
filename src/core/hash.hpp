#pragma once

#include <cstdint>

namespace p2c {

// Tableless 64-bit board hash (0 KiB L1D footprint, portable across ARM64 & x86-64).
// Always sets bit 0 (| 1ULL) to avoid colliding with zero-initialized empty TT slots.
inline uint64_t hash_board(uint64_t P, uint64_t O) noexcept {
    uint64_t h1 = P * 0xBF58476D1CE4E5B9ULL;
    uint64_t h2 = O * 0x94D049BB133111EBULL;
    uint64_t h = (h1 ^ (h1 >> 30)) ^ ((h2 ^ (h2 >> 27)) * 0x9E3779B97F4A7C15ULL);
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 31;
    return h | 1ULL;
}

} // namespace p2c
