#pragma once

#include <cstdint>

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

namespace p2c {

// 64-bit board hash:
//   ARMv8.2-a: dual coprime polynomials (Castagnoli __crc32cd + IEEE 802.3 __crc32d) -> full 64/64 GF(2) rank
//              for P alone and O alone in 4 hardware CRC instructions.
//   Fallback:  tableless SplitMix64-style scalar mixer.
// Always sets bit 0 (| 1ULL) to avoid colliding with zero-initialized empty TT slots
// and to preserve ((key >> 1) % 20) split semantics.
inline uint64_t hash_board(uint64_t P, uint64_t O) noexcept {
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
    const uint32_t lo = __crc32cd(__crc32cd(0x9E3779B9u, P), O);
    const uint32_t hi = __crc32d(__crc32d(0x85EBCA6Bu, O), P);
    return ((static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo)) | 1ULL;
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

// Architecture-independent D4-canonical 64-bit board hash (for Train/Val splitting & dedup).
// Guarantees all 8 D4 symmetries of (P, O) map to the exact same 64-bit hash across x86-64 and ARM64.
inline uint64_t hash_board_d4_canonical(uint64_t P, uint64_t O) noexcept {
    auto flip_h = [](uint64_t x) noexcept -> uint64_t {
        x = ((x >> 1) & 0x5555555555555555ULL) | ((x & 0x5555555555555555ULL) << 1);
        x = ((x >> 2) & 0x3333333333333333ULL) | ((x & 0x3333333333333333ULL) << 2);
        x = ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL) | ((x & 0x0F0F0F0F0F0F0F0FULL) << 4);
        return x;
    };
    auto flip_v = [](uint64_t x) noexcept -> uint64_t {
        return __builtin_bswap64(x);
    };
    auto transpose = [](uint64_t x) noexcept -> uint64_t {
        uint64_t t = (x ^ (x >> 7)) & 0x00AA00AA00AA00AAULL;
        x ^= t ^ (t << 7);
        t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCCULL;
        x ^= t ^ (t << 14);
        t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0ULL;
        x ^= t ^ (t << 28);
        return x;
    };

    const uint64_t Pt = transpose(P);
    const uint64_t Ot = transpose(O);
    const uint64_t candP[8] = {
        P, flip_h(P), flip_v(P), flip_h(flip_v(P)),
        Pt, flip_h(Pt), flip_v(Pt), flip_h(flip_v(Pt))
    };
    const uint64_t candO[8] = {
        O, flip_h(O), flip_v(O), flip_h(flip_v(O)),
        Ot, flip_h(Ot), flip_v(Ot), flip_h(flip_v(Ot))
    };

    uint64_t bestP = candP[0];
    uint64_t bestO = candO[0];
    for (int s = 1; s < 8; ++s) {
        if (candP[s] < bestP || (candP[s] == bestP && candO[s] < bestO)) {
            bestP = candP[s];
            bestO = candO[s];
        }
    }

    auto sm64 = [](uint64_t z) noexcept -> uint64_t {
        z += 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    const uint64_t h1 = sm64(bestP ^ 0x243F6A8885A308D3ULL);
    const uint64_t h2 = sm64(bestO ^ 0x13198A2E03707344ULL);
    return sm64(h1 ^ ((h2 << 13) | (h2 >> 51)));
}

} // namespace p2c
